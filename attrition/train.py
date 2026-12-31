"""Run the experiment with python -m attrition.train."""

import json

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from .data import CATEGORICAL, DIGEST, NUMERIC, ROOT, load
from .metrics import ap_interval, operating_points, select_cutoff

SEED = 42
REPORT = ROOT / "docs" / "report.json"


def candidates():
    return {
        "logistic": ("Logistic regression", LogisticRegression(C=0.3, max_iter=2000)),
        "forest": (
            "Random forest",
            RandomForestClassifier(
                n_estimators=300, min_samples_leaf=3, random_state=SEED, n_jobs=1
            ),
        ),
    }


def pipeline(model):
    prep = ColumnTransformer(
        [
            ("standardize", StandardScaler(), NUMERIC),
            ("encode", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ]
    )
    return make_pipeline(prep, model)


def split(X, y):
    return train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)


def experiment():
    X, y = load()
    train, test, labels, truth = split(X, y)
    folds = StratifiedKFold(5, shuffle=True, random_state=SEED)
    models = {}
    fitted = {}
    for key, (name, estimator) in candidates().items():
        pipe = pipeline(estimator)
        scores = cross_val_predict(
            pipe, train, labels, cv=folds, method="predict_proba"
        )[:, 1]
        best = select_cutoff(labels, scores)
        models[key] = {
            "name": name,
            "cv_ap": round(average_precision_score(labels, scores), 6),
            "cv_f1": best["f1"],
            "cutoff": best["threshold"],
        }
        fitted[key] = pipe.fit(train, labels)
    # Lock selection before evaluating either candidate on the holdout.
    winner = max(models, key=lambda key: models[key]["cv_ap"])
    for key, model in models.items():
        scores = fitted[key].predict_proba(test)[:, 1]
        model.update(
            ap=round(average_precision_score(truth, scores), 6),
            interval=ap_interval(truth, scores),
            roc=round(roc_auc_score(truth, scores), 6),
            brier=round(brier_score_loss(truth, scores), 6),
            points=operating_points(truth, scores),
        )
    baseline = np.full(len(test), labels.mean())
    return {
        "seed": SEED,
        "sha256": DIGEST,
        "train": len(train),
        "test": len(test),
        "positives": int(truth.sum()),
        "features": X.shape[1],
        "winner": winner,
        "baseline": {
            "ap": float(truth.mean()),
            "point": operating_points(truth, baseline)[50],
        },
        "models": models,
    }


def main():
    with threadpool_limits(limits=1):
        report = experiment()
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    for model in report["models"].values():
        print(model["name"], model["ap"], model["points"][model["cutoff"]])


if __name__ == "__main__":
    main()
