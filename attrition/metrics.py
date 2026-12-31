"""Thresholds are integer percentages throughout the CLI, web UI and API."""

import numpy as np
from sklearn.metrics import average_precision_score


def operating_points(y, scores):
    y = np.asarray(y, dtype=bool)
    predicted = np.asarray(scores)[:, None] >= np.arange(101) / 100
    hits = predicted[y].sum(axis=0)
    false = predicted[~y].sum(axis=0)
    points = []
    for cutoff, (tp, fp) in enumerate(zip(hits.tolist(), false.tolist())):
        fn = int(y.sum()) - tp
        tn = len(y) - tp - fp - fn
        points.append(
            {
                "threshold": cutoff,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
                "precision": round(tp / (tp + fp), 6) if tp + fp else None,
                "recall": round(tp / (tp + fn), 6) if tp + fn else None,
                "accuracy": round((tp + tn) / len(y), 6),
                "f1": round(2 * tp / (2 * tp + fp + fn), 6) if 2 * tp + fp + fn else 0,
            }
        )
    return points


def select_cutoff(y, oof_scores):
    """Maximise out-of-fold F1. Break ties toward fewer positive calls."""
    return max(operating_points(y, oof_scores), key=lambda p: (p["f1"], p["threshold"]))


def ap_interval(y, scores, samples=1000, seed=42):
    """Stratified resampling holds prevalence fixed and does not refit the model."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    scores = np.asarray(scores)
    groups = [np.flatnonzero(y == i) for i in (0, 1)]
    draws = []
    for _ in range(samples):
        ix = np.concatenate([rng.choice(g, len(g)) for g in groups])
        draws.append(average_precision_score(y[ix], scores[ix]))
    return np.quantile(draws, [0.025, 0.975]).round(4).tolist()
