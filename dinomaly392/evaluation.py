"""Quantify operating points using a threshold fitted on calibration only."""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def select_threshold(values, truth, cap=0.15):
    values = np.asarray(values, dtype=float)
    truth = np.asarray(truth, dtype=bool)
    positives = int(truth.sum())
    if not positives or truth.all() or not np.isfinite(values).all():
        raise ValueError("Calibration needs both labels and finite scores")
    order = np.argsort(-values, kind="stable")
    ranked = values[order]
    boundaries = np.flatnonzero(np.r_[ranked[1:] != ranked[:-1], True])
    tp = np.cumsum(truth[order])[boundaries]
    fn, fp = positives - tp, boundaries + 1 - tp
    allowed = np.flatnonzero(fn <= int(positives * cap))
    best = allowed[np.lexsort((-ranked[boundaries][allowed], fn[allowed], fp[allowed]))[0]]
    return float(ranked[boundaries[best]])


def metrics(values, truth, threshold):
    values = np.asarray(values, dtype=float)
    truth = np.asarray(truth, dtype=bool)
    decision = values >= threshold
    tp = int(np.count_nonzero(decision & truth))
    tn = int(np.count_nonzero(~decision & ~truth))
    fp = int(np.count_nonzero(decision & ~truth))
    fn = int(np.count_nonzero(~decision & truth))
    normal, abnormal = tn + fp, tp + fn
    return {"normal": normal, "abnormal": abnormal, "tp": tp, "tn": tn, "fp": fp, "fn": fn,
            "fpr": fp / normal if normal else None, "fnr": fn / abnormal if abnormal else None,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
            "auroc": float(roc_auc_score(truth, values)) if normal and abnormal else None,
            "auprc": float(average_precision_score(truth, values)) if normal and abnormal else None}


def summarize(rows, thresholds, dino_limit):
    truth = [row["label"] == "NG" for row in rows]
    dino = [row["dinomaly"] for row in rows]
    results = {"dinomaly": metrics(dino, truth, dino_limit)}
    if all(row["rt"] is not None for row in rows):
        rt = np.asarray([row["rt"] for row in rows])
        dino = np.asarray(dino)
        dino_gate = dino / dino_limit if dino_limit > 0 else 1 + dino - dino_limit
        combined = np.maximum(rt / thresholds["rt_cascade_threshold"], dino_gate)
        results.update(rt=metrics(rt, truth, thresholds["rt_standalone_threshold"]),
                       rt_then_dinomaly=metrics(combined, truth, 1.))
    return results
