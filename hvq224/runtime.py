"""HVQ-Trans output-projection warm-start at 224 or 320 resolution."""
from contextlib import nullcontext
from importlib.util import module_from_spec, spec_from_file_location
import os

from PIL import Image
import torch
from torch.nn import functional as F

from .inputs import CAMERAS, image_bytes


def load_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def save_checkpoint(path, payload):
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        torch.save(payload, stream)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def baseline_weights(payload, image_size):
    weights = {k.removeprefix("module."): v for k, v in payload["state_dict"].items()}
    if image_size != 224:
        for name in ("pos_embed.row_embed.weight", "pos_embed.col_embed.weight"):
            table = weights[name]
            if table.ndim != 2 or table.shape[0] != 14:
                raise ValueError(f"Unexpected baseline positional table: {name}")
            weights[name] = F.interpolate(table.T.unsqueeze(0), size=image_size // 16,
                                          mode="linear", align_corners=False).squeeze(0).T.contiguous()
    return weights


class Runtime:
    def __init__(self, assets, roots, device, threads, steps, image_size=224):
        torch.set_num_threads(threads)
        torch.manual_seed(assets.settings["seed"])
        if device == "cuda:0" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Use the GPU PyTorch environment or select cpu.")
        self.device = device
        self.image_size = image_size
        self.roots = roots
        self.baseline_epoch = assets.settings["baseline"]
        self.baseline = assets.checked("hvq_best.pt")
        loader, source = assets.prepare_runtime()
        spec = spec_from_file_location("hvq_team_runtime", loader)
        self.hvq = module_from_spec(spec)
        spec.loader.exec_module(self.hvq)
        # Use restricted deserialization for the authenticated shared checkpoint.
        self.hvq.load_checkpoint_meta = load_checkpoint
        if image_size == 224:
            self.model, self.branches = self.hvq.build_model(self.baseline, self.device, source)
        elif image_size == 320:
            payload = load_checkpoint(self.baseline)
            if payload["epoch"] != self.baseline_epoch:
                raise ValueError("Unexpected HVQ baseline epoch")
            self.branches = dict(payload["branch_mapping"])
            backbone, transformer = self.hvq.load_snapshot_modules(source)
            grid = image_size // 16
            self.model = self.hvq._init_model(backbone, transformer, num_branches=len(self.branches),
                                              feature_size=(grid, grid))
            self.model.load_state_dict(baseline_weights(payload, image_size), strict=True)
            self.model.to(self.device)
            self.model.prepare_eval()
        else:
            raise ValueError("Supported HVQ resolutions are 224 and 320")
        self.model.requires_grad_(False).eval()
        self.projections = self.model.output_proj_list.requires_grad_(True)
        self.optimizer = torch.optim.AdamW(self.projections.parameters(), lr=assets.settings["learning_rate"],
                                           weight_decay=0.)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lambda _: 1.)
        self.scaler = torch.amp.GradScaler("cuda", enabled=False)
        self.engine = self
        self.epoch = self.baseline_epoch
        self.step = 0
        self.at_baseline = True

    def device_context(self):
        return nullcontext()

    def load_model(self, path, epoch):
        if self.at_baseline and path.resolve() == self.baseline and epoch == self.baseline_epoch:
            return None  # Model was loaded strictly by the baseline builder.
        payload = load_checkpoint(path)
        if payload["epoch"] != epoch:
            raise ValueError(f"Expected checkpoint epoch {epoch}, found {payload['epoch']}")
        if path.resolve() == self.baseline:
            weights = baseline_weights(payload, self.image_size)
            self.step = 0
        else:
            if payload.get("continuation_identity", {}).get("image_size", 224) != self.image_size:
                raise ValueError("Checkpoint resolution differs from the evaluation run")
            weights = payload["model"]
            self.step = payload["step"]
        self.model.load_state_dict(weights, strict=True)
        self.model.prepare_eval()
        self.at_baseline = path.resolve() == self.baseline
        return payload

    def batch(self, row, *, crop, train=False):
        images = []
        for camera in CAMERAS:
            view = row["views"][camera]
            if train and (row["label"] != "OK" or view["label"] != "OK" or view["storage"] != "real"):
                raise ValueError("Only original normal views may update HVQ projections")
            with Image.open(image_bytes(self.roots, view)) as source:
                image = source.convert("RGB")
                if crop:
                    left, top, right, bottom = view["approved_crop_xyxy"]
                    if not (0 <= left < right <= source.width and 0 <= top < bottom <= source.height):
                        raise ValueError(f"Invalid approved crop: {row['product']}/{camera}")
                    image = image.crop((left, top, right, bottom))
                images.append(image)
        images = self.hvq.preprocess(images, imgsz=self.image_size)
        if tuple(images.shape) != (5, 3, self.image_size, self.image_size):
            raise ValueError("A batch must consist of one product's five RGB views")
        branch = self.branches[row["category"]]
        return images.to(self.device), torch.full((5,), branch, dtype=torch.long, device=self.device), branch

    def _map(self, batch):
        images, labels, _ = batch
        self.model.proj_stack_w = torch.stack([p.weight for p in self.projections])
        self.model.proj_stack_b = torch.stack([p.bias for p in self.projections])
        pred = self.model(images, labels)
        if tuple(pred.shape) != (5, 1, self.image_size, self.image_size) or not torch.isfinite(pred).all():
            raise ValueError("Invalid HVQ reconstruction map")
        return pred

    def probe(self, row, backward):
        self.optimizer.zero_grad(set_to_none=True)
        batch = self.batch(row, crop=True, train=True)
        with torch.set_grad_enabled(backward):
            loss = self._map(batch).square().mean()
            if backward:
                loss.backward()
                self._check_gradients(batch[2])
                self.optimizer.zero_grad(set_to_none=True)
        return {"loss": float(loss.detach()), "input_shape": list(batch[0].shape),
                "backward": backward, "optimizer_steps": 0}

    def _check_gradients(self, branch):
        for field in self.projections[branch].parameters():
            if field.grad is None or not torch.isfinite(field.grad).all():
                raise ValueError("Missing/nonfinite HVQ projection gradient")

    def training_step(self, model, batch, recorder):
        self.optimizer.zero_grad(set_to_none=True)
        loss = self._map(batch).square().mean()
        loss.backward()
        branch = batch[2]
        self._check_gradients(branch)
        for index, head in enumerate(self.projections):
            if index != branch:
                for param in head.parameters():
                    param.grad = None
        self.optimizer.step()
        self.scheduler.step()
        self.step += 1
        self.at_baseline = False
        recorder.log(epoch=self.epoch, step=self.step, phase="train", loss=float(loss.detach()),
                     learning_rate=self.optimizer.param_groups[0]["lr"])

    @torch.inference_mode()
    def validation_loss(self, row):
        return float(self._map(self.batch(row, crop=True)).square().mean())

    @torch.inference_mode()
    def predict(self, row):
        heatmap = self._map(self.batch(row, crop=False))
        return dict(zip(CAMERAS, self.hvq.scores_from_pred(heatmap).tolist()))
