import hashlib
import json
from pathlib import Path
import tempfile
from contextlib import nullcontext
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from hvq224.evaluation import metrics, select_threshold, summarize
from hvq224.inputs import Assets, CAMERAS, TRAIN, image_bytes, product_key, safe_path


class ContractTests(unittest.TestCase):
    def test_threshold_respects_miss_cap_with_ties(self):
        values = [0.2, 0.5, 0.5, 0.9]
        truth = [False, False, True, True]
        cut = select_threshold(values, truth, cap=0.0)
        report = metrics(values, truth, cut)
        self.assertEqual(cut, 0.5)
        self.assertEqual((report["fp"], report["fn"]), (1, 0))

    def test_single_class_has_no_curve(self):
        report = metrics([0.1, 0.2], [False, False], 0.15)
        self.assertIsNone(report["auroc"])
        self.assertIsNone(report["auprc"])

    def test_fixed_cascade_reuses_the_same_product_scores(self):
        data = [dict(label="OK", rt=.1, hvq=.01), dict(label="NG", rt=.2, hvq=.3)]
        result = summarize(data, {"rt_cascade_threshold": .336, "rt_standalone_threshold": .4}, .15)
        self.assertEqual(result["rt"]["fn"], 1)
        self.assertEqual(result["rt_then_hvq"]["fn"], 0)

    def test_image_bytes_are_authenticated_and_paths_are_rooted(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "image.jpg").write_bytes(b"sample")
            record = dict(relative_path="image.jpg", storage="real", sha256=hashlib.sha256(b"sample").hexdigest())
            self.assertEqual(image_bytes({"real": root}, record).read(), b"sample")
            with self.assertRaises(ValueError):
                safe_path(root, "../outside.jpg")
            record["sha256"] = "0" * 64
            with self.assertRaises(ValueError):
                image_bytes({"real": root}, record)

    def test_train_rejects_defect_and_score_key_preserves_view_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            views = {camera: {"storage": "real", "label": "OK", "approved_crop_xyxy": [0, 0, 2, 2],
                              "sha256": str(i)} for i, camera in enumerate(CAMERAS)}
            row = {"product": "A", "category": "X", "label": "OK", "views": views}
            reordered = row | {"views": dict(reversed(list(views.items())))}
            self.assertEqual(product_key(row), product_key(reordered))
            views["C1"], views["C2"] = views["C2"], views["C1"]
            self.assertNotEqual(product_key(row), product_key(reordered))
            row["label"] = "NG"
            manifest = root / "train.jsonl"
            manifest.write_text(json.dumps(row) + "\n")
            (root / "index.json").write_text(json.dumps({
                "schema": "hvq224-assets-v1", "experiment": {},
                "model": {"name": "HVQ-Trans", "input_resolution": [224, 224], "views": list(CAMERAS)},
                "files": {manifest.name: {"size": manifest.stat().st_size,
                                         "sha256": hashlib.sha256(manifest.read_bytes()).hexdigest()}},
                "roles": {TRAIN: {"file": manifest.name, "products": 1, "defect": 1, "normal": 0}},
            }))
            with self.assertRaisesRegex(ValueError, "Normal-only"):
                Assets(root).rows(TRAIN)

    def test_resolution_stamps_and_cache_keys_are_separate(self):
        from hvq224.__main__ import bind_resolution, score_key
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bind_resolution(root, 320)
            bind_resolution(root, 320)
            with self.assertRaisesRegex(ValueError, "Output directory expects"):
                bind_resolution(root, 224)
            self.assertNotEqual(score_key("same-checkpoint", 224), score_key("same-checkpoint", 320))

    def test_high_resolution_baseline_resizes_only_the_two_hvq_position_tables(self):
        import torch
        from hvq224.runtime import baseline_weights

        row = torch.arange(28, dtype=torch.float32).reshape(14, 2)
        other = torch.ones(1)
        weights = {"pos_embed.row_embed.weight": row, "pos_embed.col_embed.weight": row,
                   "output_proj_list.0.weight": other}
        result = baseline_weights({"state_dict": weights}, 320)
        self.assertEqual(result["pos_embed.row_embed.weight"].shape, (20, 2))
        self.assertEqual(result["pos_embed.col_embed.weight"].shape, (20, 2))
        self.assertIs(result["output_proj_list.0.weight"], other)
        self.assertIs(baseline_weights({"state_dict": weights}, 224)["pos_embed.row_embed.weight"], row)

    def test_training_saves_two_milestones_without_fetching_test_roles(self):
        import torch
        from hvq224.__main__ import ready_checkpoints, train
        from hvq224.runtime import load_checkpoint

        class FakeAssets:
            identity = "frozen"
            settings = {"baseline": 79, "targets": [84, 89], "seed": 1}
            index = {"files": {"hvq_best.pt": {"sha256": "fixed"}}}

            def checked(self, name):
                return Path(name)

            def rows(self, role):
                if role not in ("train_ok", "training_validation_ok"):
                    raise AssertionError(f"Training requested {role}")
                return [{"label": "OK", "product": str(index)} for index in range(3 if role == TRAIN else 1)]

        class ToyRuntime:
            def __init__(self, *_):
                self.model = torch.nn.Linear(1, 1)
                optimizer = torch.optim.SGD(self.model.parameters(), lr=.01)
                self.engine = SimpleNamespace(optimizer=optimizer,
                    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.),
                    scaler=torch.amp.GradScaler("cuda", enabled=False),
                    step=0, training_step=self.training_step)

            def training_step(self, model, batch, recorder):
                assert isinstance(batch, dict) and "product" in batch
                self.engine.optimizer.zero_grad()
                model(torch.ones(1, 1)).square().mean().backward()
                self.engine.optimizer.step()
                self.engine.scheduler.step()
                self.engine.step += 1

            def load_model(self, path, epoch):
                self.engine.step = 52500

            def device_context(self):
                return nullcontext()

            def batch(self, rows, **kwargs):
                return rows

            def validation_loss(self, rows):
                return 0.1

        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            args = SimpleNamespace(out=output, device="cpu", threads=1, image_size=224, resume=False)
            assets = FakeAssets()
            with patch("hvq224.runtime.Runtime", ToyRuntime):
                train(args, assets, {})
            self.assertEqual(set(ready_checkpoints(args, assets)), {79, 84, 89})
            self.assertEqual(load_checkpoint(output / "epoch_0084.pt")["step"], 52515)
            self.assertEqual(load_checkpoint(output / "epoch_0089.pt")["step"], 52530)
            self.assertFalse((output / "tests").exists())
            self.assertFalse((output / "thresholds.json").exists())
