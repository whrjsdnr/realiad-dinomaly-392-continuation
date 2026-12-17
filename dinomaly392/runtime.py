"""Use the pinned MV Dinomaly implementation without editing the original runner."""
from contextlib import ExitStack
from dataclasses import replace
import os
import resource
import sys
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from torchvision.transforms.functional import gaussian_blur

from .inputs import CAMERAS, image_bytes


def load_checkpoint(path):
    trusted_numpy = [np._core.multiarray._reconstruct, np.ndarray, np.dtype,
                     *(type(np.dtype(kind)) for kind in (np.uint32, np.int64, np.float64, np.float32))]
    with torch.serialization.safe_globals(trusted_numpy):
        return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def save_checkpoint(path, payload):
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        torch.save(payload, stream)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def five_view_input(batch, size, device):
    images = batch["images"]
    if (tuple(images.shape) != (1, len(CAMERAS), 3, size, size) or images.dtype != torch.float32
            or not torch.isfinite(images).all()):
        raise ValueError(f"Expected one finite five-view RGB product at {size} × {size}")
    views, targets = batch["views"], batch["targets"]
    if (views != [list(CAMERAS)] or len(targets) != 1 or len(targets[0]) != len(CAMERAS)
            or tuple(t["view"] for t in targets[0]) != CAMERAS
            or len({t["product_id"] for t in targets[0]}) != 1):
        raise ValueError("Expected one product in C1–C5 order")
    for target in targets[0]:
        meta = target["metadata"]
        if (meta["adapter_applied"] != "Dinomaly" or meta["normalization_applied"] != "imagenet"
                or meta["additional_center_crop_applied"] or tuple(meta["input_size"]) != (size, size)):
            raise ValueError("Invalid Dinomaly preprocessing contract")
    return images.flatten(0, 1).to(device, non_blocking=torch.device(device).type == "cuda")


def image_scores(output, size):
    maps = [F.interpolate((1 - F.cosine_similarity(a.float(), b.float())).unsqueeze(1),
                          size=(size, size), mode="bilinear", align_corners=True)
            for a, b in zip(*output[:2])]
    values = gaussian_blur(torch.stack(maps).mean(0), [5, 5], [4., 4.])[:, 0]
    k = max(1, int(size * size * .01))
    return values.flatten(1).topk(k, dim=1).values.mean(1)


class Runtime:
    def __init__(self, assets, roots, device, threads, steps, image_size=392):
        torch.set_num_threads(threads)
        self.roots = roots
        self.device = device
        self.image_size = image_size
        vendor, upstream = assets.prepare_runtime()
        sys.path.insert(0, str(vendor))
        from models.anomaly.dinomaly.integration import Integration
        from mv_analysis.data.adapters import get_adapter
        from mv_analysis.data.collate import five_view_collate
        from mv_analysis.experiments import gpu_anomaly

        self.gpu_anomaly = gpu_anomaly
        self.transform = get_adapter("Dinomaly")
        self.collate = five_view_collate
        self.baseline = assets.checked("epoch_0050.pt")
        class SizedIntegration(Integration):
            def preprocessing(self, batch, config=None):
                config = config or self.config
                return five_view_input(batch, config["input_resolution"][0], config["device"])

            def postprocess_output(self, output, batch):
                size = self.config["input_resolution"][0]
                scores = image_scores(output, size).tolist()
                return [{"view": target["view"], "score": score}
                        for target, score in zip(batch["targets"][0], scores, strict=True)]

        if image_size == 392:
            self.engine = Integration()
        elif image_size == 448:
            self.transform.spec = replace(self.transform.spec, size=image_size)
            self.engine = SizedIntegration()
        else:
            raise ValueError("Supported Dinomaly resolutions are 392 and 448")
        backbone = assets.checked("dinov2_vitb14_reg4_pretrain.pth")
        config = assets.model | {"device": device, "input_resolution": [image_size, image_size],
                                 "source_dir": str(upstream), "backbone_weights": str(backbone),
                                 "seed": assets.settings["seed"], "warmup_steps": 0, "total_steps": max(1, steps),
                                 "learning_rate": assets.settings["learning_rate"]}
        if device == "cuda:0" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Check the teammate's PyTorch/CUDA installation.")
        with self.device_context():
            self.model = self.engine.build_model(config)

    def device_context(self):
        stack = ExitStack()
        if self.device == "cpu":
            stack.enter_context(patch.object(self.gpu_anomaly, "require_cuda", return_value=torch.device("cpu")))
            stack.enter_context(patch.object(self.gpu_anomaly, "memory_snapshot",
                side_effect=lambda: {"cpu_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}))
        return stack

    def load_model(self, path, epoch):
        payload = load_checkpoint(path)
        if payload["epoch"] != epoch:
            raise ValueError(f"Expected epoch {epoch}, checkpoint contains {payload['epoch']}")
        if payload.get("continuation_identity", {}).get("image_size", 392) != self.image_size:
            if path.resolve() != self.baseline:
                raise ValueError("Checkpoint resolution differs from the evaluation run")
        self.model.load_state_dict(payload["model"], strict=True)
        self.engine.step = payload["step"]
        return payload

    def sample(self, row, *, crop, train=False):
        targets = []
        for camera in CAMERAS:
            view = row["views"][camera]
            with Image.open(image_bytes(self.roots, view)) as image:
                rgb = image.convert("RGB")
                if crop:
                    x0, y0, x1, y1 = bounds = view["approved_crop_xyxy"]
                    if not (0 <= x0 < x1 <= image.width and 0 <= y0 < y1 <= image.height):
                        raise ValueError(f"Invalid approved crop: {row['product']}/{camera}")
                    rgb = rgb.crop(bounds)
                pixels = torch.from_numpy(np.array(rgb)).permute(2, 0, 1).float().div_(255)
            targets.append(self.transform({
                "image": pixels, "boxes": torch.empty(0, 4), "labels": torch.empty(0, dtype=torch.long),
                "mask": None, "image_id": view.get("image_id", row["product"] + "/" + camera),
                "view": camera, "category": row["category"], "product_id": row["product"],
                "split": "train" if train else "validation", "status": view["label"],
                "metadata": {"image_contract": "RGB_FLOAT01_UNNORMALIZED",
                             "eligibility": {"anomaly_train_eligible": train, "anomaly_pixel_eval_eligible": False}},
            }))
        return {"images": torch.stack([target["image"] for target in targets]), "views": list(CAMERAS),
                "product_id": row["product"], "targets": targets, "metadata": {"complete": True}}

    def batch(self, row, *, crop, train=False):
        batch = self.collate([self.sample(row, crop=crop, train=train)])
        if tuple(batch["images"].shape) != (1, len(CAMERAS), 3, self.image_size, self.image_size):
            raise ValueError("Expected exactly one product with five RGB views at the configured resolution")
        return batch

    def probe(self, row, backward):
        batch = self.batch(row, crop=True, train=True)
        with self.device_context():
            if backward:
                self.model.train()
                self.model.encoder.eval()
                loss, _ = self.engine.loss(self.model, self.engine.preprocessing(batch))
                loss.backward()
                grads = [p.grad for p in self.engine.parameters if p.grad is not None]
                if not grads or not all(torch.isfinite(g).all().item() for g in grads):
                    raise ValueError("Preflight gradients are absent or nonfinite")
                self.engine.optimizer.zero_grad(set_to_none=True)
                value = float(loss.detach())
            else:
                value = self._validation_loss(batch)
        return {"loss": value, "input_shape": list(batch["images"].shape),
                "backward": backward, "optimizer_steps": 0}

    @torch.inference_mode()
    def _validation_loss(self, batch):
        self.model.eval()
        with self.device_context():
            encoder, decoder = self.model(self.engine.preprocessing(batch))[:2]
        # The official training loss installs gradient hooks. Its scalar
        # cosine loss is also measurable without creating a graph.
        losses = [(1 - F.cosine_similarity(a.float().flatten(1), b.float().flatten(1))).mean()
                  for a, b in zip(encoder, decoder)]
        value = float(torch.stack(losses).mean())
        if not np.isfinite(value):
            raise ValueError("Nonfinite normal validation loss")
        return value

    def validation_loss(self, row):
        return self._validation_loss(self.batch(row, crop=True))

    def predict(self, row):
        with self.device_context():
            output = self.engine.predict_original(self.model, self.batch(row, crop=False))
        values = {entry["view"]: float(entry["score"]) for entry in output}
        if set(values) != set(CAMERAS) or not np.isfinite(list(values.values())).all():
            raise ValueError(f"Invalid Dinomaly scores: {row['product']}")
        return values
