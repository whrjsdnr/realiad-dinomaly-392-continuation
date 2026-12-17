"""Prepare, train, calibrate and explicitly test the isolated experiment."""
import argparse
from collections import defaultdict
from contextlib import closing
import csv
import json
import os
from pathlib import Path
import random
import sqlite3
import time

from .inputs import (Assets, CALIBRATION, CAMERAS, DIAGNOSTICS, TESTS, TRAIN, VALIDATION,
                     image_bytes, product_key, read_json, run_lock, sha256, write_json)


BASE_SIZE = 392
HIGH_SIZE = 448


def verify(args, assets, roots):
    from PIL import Image

    assets.prepare_runtime()
    for name in ("epoch_0050.pt", "dinov2_vitb14_reg4_pretrain.pth"):
        assets.checked(name)
    counts = {}
    for role in (TRAIN, VALIDATION, *CALIBRATION, *TESTS, *DIAGNOSTICS):
        rows = assets.rows(role)
        for row in rows if args.all_images else rows[:1]:
            for camera in CAMERAS:
                with Image.open(image_bytes(roots, row["views"][camera])) as image:
                    image.verify()
        counts[role] = len(rows)
    print(json.dumps({"counts": counts, "image_check": "all" if args.all_images else "first product per role"}))


def preflight(args, assets, roots):
    from .runtime import Runtime

    row = assets.rows(TRAIN)[0]
    runtime = Runtime(assets, roots, args.device, args.threads, 1, args.image_size)
    runtime.load_model(assets.checked("epoch_0050.pt"), assets.settings["baseline"])
    start = time.monotonic()
    print(json.dumps(runtime.probe(row, args.backward) | {"seconds": time.monotonic() - start}))


class Recorder:
    def __init__(self, path):
        self.path = path

    def log(self, **data):
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(data, allow_nan=False) + "\n")


def checkpoint_path(out, epoch):
    return out / f"epoch_{epoch:04}.pt"


def train(args, assets, roots):
    from .runtime import Runtime, save_checkpoint
    import torch

    rows, validation = assets.rows(TRAIN), assets.rows(VALIDATION)
    baseline = assets.settings["baseline"]
    targets = assets.settings["targets"]
    last = max(targets)
    steps = (last - baseline) * len(rows)
    identity = {"assets": assets.identity, "baseline_sha256": assets.index["files"]["epoch_0050.pt"]["sha256"],
                "image_size": args.image_size, "batch_products": 1, "views_per_product": list(CAMERAS), "device": args.device, "threads": args.threads}
    latest = args.out / "latest.pt"
    state = args.out / "training.json"
    if latest.exists() != args.resume:
        raise ValueError("Use --resume only with an existing latest.pt, or choose a fresh output directory")
    if not args.resume and state.exists():
        raise ValueError("Output directory belongs to another training attempt; choose a new directory")
    runtime = Runtime(assets, roots, args.device, args.threads, steps, args.image_size)
    engine, model = runtime.engine, runtime.model
    initial_epoch = baseline
    if args.resume:
        from .runtime import load_checkpoint

        # The checkpoint is authoritative if shutdown happened between its write and the status update.
        initial_epoch = load_checkpoint(latest)["epoch"]
        saved = runtime.load_model(latest, initial_epoch)
        if resolution_contract(saved["continuation_identity"]) != identity or not baseline < initial_epoch <= last:
            raise ValueError("Resume checkpoint does not match the frozen continuation")
        engine.optimizer.load_state_dict(saved["optimizer"])
        engine.scheduler.load_state_dict(saved["scheduler"])
        engine.scaler.load_state_dict(saved["scaler"])
        torch.set_rng_state(saved["torch_rng"])
        if args.device == "cuda:0":
            torch.cuda.set_rng_state_all(saved["cuda_rng"])
        del saved
        milestone = checkpoint_path(args.out, initial_epoch)
        if initial_epoch in targets and not milestone.exists():
            os.link(latest, milestone)
    else:
        runtime.load_model(assets.checked("epoch_0050.pt"), baseline)
    log = Recorder(args.out / "training.jsonl")
    write_json(state, {"state": "RUNNING", "completed_epoch": initial_epoch, "contract": identity})
    try:
        for epoch in range(initial_epoch + 1, last + 1):
            engine.epoch = epoch
            ordered = rows.copy()
            random.Random(assets.settings["seed"] + epoch).shuffle(ordered)
            with runtime.device_context():
                for row in ordered:
                    engine.training_step(model, runtime.batch(row, crop=True, train=True), log)
            total_loss = sum(runtime.validation_loss(row) for row in validation)
            val_loss = total_loss / len(validation)
            log.log(epoch=epoch, phase="validation_normal", reconstruction_loss=val_loss)
            save_checkpoint(latest, {"model": model.state_dict(), "optimizer": engine.optimizer.state_dict(),
                                     "scheduler": engine.scheduler.state_dict(), "scaler": engine.scaler.state_dict(),
                                     "epoch": epoch, "step": engine.step, "continuation_identity": identity,
                                     "torch_rng": torch.get_rng_state(),
                                     "cuda_rng": torch.cuda.get_rng_state_all() if args.device == "cuda:0" else []})
            if epoch in targets:
                os.link(latest, checkpoint_path(args.out, epoch))
            write_json(state, {"state": "COMPLETE" if epoch == last else "RUNNING", "completed_epoch": epoch,
                              "normal_validation_loss": val_loss, "contract": identity})
            print(json.dumps({"epoch": epoch, "normal_validation_loss": val_loss}), flush=True)
    except Exception as error:
        write_json(state, read_json(state) | {"state": "FAILED", "error": str(error)})
        raise
    if initial_epoch == last:
        write_json(state, read_json(state) | {"state": "COMPLETE", "completed_epoch": last})


def resolution_contract(contract):
    return {"image_size": BASE_SIZE} | contract


def ready_checkpoints(args, assets):
    from .runtime import load_checkpoint

    state = read_json(args.out / "training.json")
    contract = resolution_contract(state["contract"])
    if (state["state"] != "COMPLETE" or contract["assets"] != assets.identity
            or contract["image_size"] != args.image_size):
        raise ValueError("Finish the frozen warm-start training first")
    paths = {assets.settings["baseline"]: assets.checked("epoch_0050.pt")}
    for epoch in assets.settings["targets"]:
        path = checkpoint_path(args.out, epoch)
        checkpoint = load_checkpoint(path)
        if checkpoint["epoch"] != epoch or resolution_contract(checkpoint["continuation_identity"]) != contract:
            raise ValueError(f"Unexpected continuation checkpoint at epoch {epoch}")
        paths[epoch] = path
    return paths


def score_key(fingerprint, image_size):
    return fingerprint if image_size == BASE_SIZE else f"{image_size}:{fingerprint}"


def scores(db, runtime, rows, key):
    result = []
    for index, row in enumerate(rows, start=1):
        identity = product_key(row)
        stored = db.execute("SELECT payload FROM score WHERE model=? AND product=?", (key, identity)).fetchone()
        if stored:
            values = json.loads(stored[0])
        else:
            values = runtime.predict(row)
            with db:
                db.execute("INSERT INTO score VALUES (?,?,?)", (key, identity, json.dumps(values, allow_nan=False)))
        result.append({"product": row["product"], "category": row["category"], "source": row["source"],
                       "label": row["label"], "rt": row["rt_score"], "dinomaly": max(values.values()),
                       "views": values})
        if index % 100 == 0:
            print(f"{index}/{len(rows)} products", flush=True)
    return result


def connect(out):
    db = sqlite3.connect(out / "inference.sqlite")
    db.execute("CREATE TABLE IF NOT EXISTS score (model TEXT, product TEXT, payload TEXT, PRIMARY KEY (model, product))")
    return db


def sensitivity_scope(rows, thresholds, limit):
    from .evaluation import summarize

    sources, categories = defaultdict(list), defaultdict(list)
    for row in rows:
        sources[row["source"]].append(row)
        categories[row["category"]].append(row)
    groups = dict(sources)
    for source in ("real_defect", "synthetic_defect"):
        if source in sources and "real_normal" in sources:
            groups[source + "_versus_original_normal"] = sources["real_normal"] + sources[source]
    return {"overall": summarize(rows, thresholds, limit),
            "by_source": {k: summarize(v, thresholds, limit) for k, v in groups.items()},
            "by_category": {k: summarize(v, thresholds, limit) for k, v in categories.items()}}


def calibrate(args, assets, roots):
    from .evaluation import select_threshold, summarize
    from .runtime import Runtime

    receipt = args.out / "thresholds.json"
    if receipt.exists():
        raise ValueError("Thresholds already frozen for this run")
    paths = ready_checkpoints(args, assets)
    rows = [row for role in CALIBRATION for row in assets.rows(role)]
    runtime = Runtime(assets, roots, args.device, args.threads, 1, args.image_size)
    contracts = {}
    with closing(connect(args.out)) as journal:
        for epoch, path in paths.items():
            runtime.load_model(path, epoch)
            fingerprint = sha256(path)
            predictions = scores(journal, runtime, rows, score_key(fingerprint, args.image_size))
            limit = select_threshold([r["dinomaly"] for r in predictions], [r["label"] == "NG" for r in rows])
            contracts[str(epoch)] = {"checkpoint_sha256": fingerprint, "threshold": limit,
                                      "fit_metrics": summarize(predictions, assets.settings, limit)}
    write_json(receipt, {"assets": assets.identity, "roles": list(CALIBRATION), "image_size": args.image_size,
                         "cohorts": {role: assets.index["files"][assets.index["roles"][role]["file"]]["sha256"]
                                     for role in CALIBRATION},
                         "score": "maximum C1–C5 Dinomaly", "target_fnr": .15, "contracts": contracts})


def write_predictions(path, rows):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(("product", "category", "source", "label", "rt", "dinomaly", *CAMERAS))
        for row in rows:
            writer.writerow([*(row[k] for k in ("product", "category", "source", "label", "rt", "dinomaly")),
                             *(row["views"][cam] for cam in CAMERAS)])
    temporary.replace(path)


def test(args, assets, roots):
    from .runtime import Runtime

    receipt = args.out / "thresholds.json"
    calibration = read_json(receipt)
    if (calibration["assets"] != assets.identity or calibration["roles"] != list(CALIBRATION)
            or calibration.get("image_size", BASE_SIZE) != args.image_size):
        raise ValueError("The frozen calibration contract does not match this asset set")
    paths = ready_checkpoints(args, assets)
    fingerprints = {epoch: sha256(path) for epoch, path in paths.items()}
    if any(fingerprints[e] != calibration["contracts"][str(e)]["checkpoint_sha256"] for e in paths):
        raise ValueError("A checkpoint changed after calibration")
    destination = args.out / "tests" / args.scope
    if (destination / "results.json").exists():
        raise ValueError("This test already has a complete result")
    rows = assets.rows(args.scope)
    destination.mkdir(parents=True, exist_ok=True)
    runtime = Runtime(assets, roots, args.device, args.threads, 1, args.image_size)
    summaries = {}
    with closing(connect(args.out)) as journal:
        for epoch, path in paths.items():
            runtime.load_model(path, epoch)
            data = scores(journal, runtime, rows, score_key(fingerprints[epoch], args.image_size))
            limit = calibration["contracts"][str(epoch)]["threshold"]
            write_predictions(destination / f"epoch_{epoch:04}.csv", data)
            summaries[str(epoch)] = {"threshold": limit, **sensitivity_scope(data, assets.settings, limit)}
    write_json(destination / "results.json", {"scope": args.scope, "products": len(rows), "image_size": args.image_size,
               "thresholds_sha256": sha256(receipt), "checkpoints": fingerprints, "epochs": summaries})


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--real-root", type=Path, required=True)
    parser.add_argument("--synthetic-root", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--image-size", type=int, choices=(BASE_SIZE, HIGH_SIZE), default=BASE_SIZE)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0")
    parser.add_argument("--threads", type=int, default=2)
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("verify").add_argument("--all-images", action="store_true")
    modes.add_parser("preflight").add_argument("--backward", action="store_true")
    modes.add_parser("train").add_argument("--resume", action="store_true")
    modes.add_parser("calibrate")
    modes.add_parser("test").add_argument("--scope", required=True, choices=(*TESTS, *DIAGNOSTICS))
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("Threads must be positive")
    return args


def bind_resolution(out, image_size):
    stamp = out / "resolution.json"
    if stamp.exists():
        previous = read_json(stamp)["image_size"]
    elif (out / "training.json").exists():
        previous = resolution_contract(read_json(out / "training.json")["contract"])["image_size"]
    else:
        previous = image_size
    if previous != image_size:
        raise ValueError(f"Output directory expects {previous} × {previous}; choose a separate --out")
    if not stamp.exists():
        write_json(stamp, {"image_size": image_size})


def main():
    args = arguments()
    args.out = (args.out or Path(f"runs/dinomaly{args.image_size}")).resolve()
    assets = Assets(args.assets)
    if args.out.is_relative_to(assets.folder):
        raise ValueError("Choose a run output directory outside the asset folder")
    roots = {"real": args.real_root.resolve()}
    if args.synthetic_root is not None:
        roots["synthetic"] = args.synthetic_root.resolve()
    if (args.mode == "verify" or (args.mode == "test" and args.scope != "original_test"
                                  and args.scope != "normal_reserve_diagnostic")) and "synthetic" not in roots:
        raise ValueError("--synthetic-root is required for this operation")
    commands = {"verify": verify, "preflight": preflight, "train": train, "calibrate": calibrate, "test": test}
    # One writer per run; separate training and Test remain explicit CLI operations.
    with run_lock(args.out):
        if args.mode in {"train", "calibrate", "test"}:
            bind_resolution(args.out, args.image_size)
        commands[args.mode](args, assets, roots)


if __name__ == "__main__":
    main()
