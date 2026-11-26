"""Train Decision Tree and Random Forest for both feature configs.

Writes models/diabetes_models.joblib (source of truth) and models/metrics.json.
Run: python src/train.py
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

# Allow "python src/train.py" — put the repo root on sys.path before src imports.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier

from src.data import binary_counts, load_raw
from src.model_store import artifact_hash
from src.paths import METRICS_PATH, MODEL_PATH, MODELS_DIR
from src.preprocess import (
    FEATURE_SETS, ZERO_AS_MISSING, compute_medians, impute, split_indices,
)

CONFIGS = ("6", "8")
N_ESTIMATORS = 200
HYPERPARAMS = {
    "dt": {"max_depth": 4, "min_samples_leaf": 10, "class_weight": "balanced", "random_state": 42},
    "rf": {"n_estimators": N_ESTIMATORS, "max_depth": 8, "min_samples_leaf": 5,
           "class_weight": "balanced", "random_state": 42},
}


def _make_models() -> dict:
    return {"dt": DecisionTreeClassifier(**HYPERPARAMS["dt"]),
            "rf": RandomForestClassifier(**HYPERPARAMS["rf"])}


def _scores(model, X, y) -> dict:
    from sklearn.metrics import accuracy_score, f1_score

    pred = model.predict(X)
    return {
        "accuracy": round(float(accuracy_score(y, pred)), 4),
        "f1_diabetik": round(float(f1_score(y, pred, pos_label=1, zero_division=0)), 4),
        "f1_macro": round(float(f1_score(y, pred, average="macro", zero_division=0)), 4),
    }


def _data_problems(df: pd.DataFrame) -> list[dict]:
    rows = []
    for column in ZERO_AS_MISSING:
        zeros = int((df[column] == 0).sum())
        rows.append({
            "kolom": column,
            "jumlah_nol": zeros,
            "persen": round(100 * zeros / len(df), 1),
            "tindakan": "Median",
        })
    pregnancies = int((df["Pregnancies"] == 0).sum())
    rows.append({
        "kolom": "Pregnancies",
        "jumlah_nol": pregnancies,
        "persen": round(100 * pregnancies / len(df), 1),
        "tindakan": "Dibiarkan (0 nyata)",
    })
    return rows


def run(save: bool = True) -> dict:
    df = load_raw()
    y = df["Outcome"]
    train_idx, val_idx, test_idx = split_indices(y)
    train_raw, val_raw, test_raw = df.loc[train_idx], df.loc[val_idx], df.loc[test_idx]

    features: dict[str, list[str]] = {}
    medians: dict[str, dict[str, float]] = {}
    models: dict[str, dict] = {}
    validation: dict[str, dict] = {}
    test: dict[str, dict] = {}
    cv: dict[str, dict] = {}

    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for config in CONFIGS:
        cols = FEATURE_SETS[config]
        features[config] = cols
        # Medians come from training rows only. They are measured for every
        # missing-prone column, not just the ones in this config, so switching
        # 6 <-> 8 in the UI never needs a new median.
        medians[config] = compute_medians(train_raw)

        tr = impute(train_raw, medians[config])[cols]
        va = impute(val_raw, medians[config])[cols]
        te = impute(test_raw, medians[config])[cols]

        models[config] = {}
        validation[config] = {}
        test[config] = {}
        cv[config] = {}
        for key, model in _make_models().items():
            # Fit on DataFrames so the models carry feature names; app.py then
            # predicts on named frames without sklearn warnings.
            model.fit(tr, y.loc[train_idx])
            models[config][key] = model
            validation[config][key] = _scores(model, va, y.loc[val_idx])
            test[config][key] = _scores(model, te, y.loc[test_idx])
            cv[config][key] = round(float(cross_val_score(
                _make_models()[key], tr, y.loc[train_idx], cv=folds,
                scoring="f1",
            ).mean()), 4)

    def mean_val_f1(config: str) -> float:
        return (validation[config]["dt"]["f1_diabetik"] + validation[config]["rf"]["f1_diabetik"]) / 2

    best_config = max(CONFIGS, key=mean_val_f1)

    # One real, complete test row for the "Isi contoh pasien" button.
    complete = test_raw[(test_raw[ZERO_AS_MISSING] != 0).all(axis=1)]
    example_row = (complete.iloc[0] if len(complete) else impute(test_raw, medians["8"]).iloc[0])
    example_row = {f: float(example_row[f]) for f in FEATURE_SETS["8"]}

    artifacts = {
        "version": 1,
        "features": features,
        "medians": medians,
        "models": models,
        "test_indices": [int(i) for i in test_idx],
        "default_config": best_config,
        "best_config": best_config,
        "sklearn_version": sklearn.__version__,
        "n_estimators": N_ESTIMATORS,
        "hyperparams": HYPERPARAMS,
        "example_row": example_row,
    }

    if save:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(artifacts, MODEL_PATH)
        metrics = {
            "artifact_hash": artifact_hash(MODEL_PATH),
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "validation": validation,
            "test": test,
            "cv": cv,
            "best_config": best_config,
            "counts": binary_counts(df),
            "data_problems": _data_problems(df),
        }
        METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        _print_table(validation, test, cv, best_config)

    return artifacts


def _print_table(validation, test, cv, best_config) -> None:
    print(f"{'split':<11}{'cfg':<5}{'model':<5}{'acc':>7}{'f1_diab':>9}{'f1_macro':>10}")
    for split_name, block in (("validation", validation), ("test", test)):
        for config in CONFIGS:
            for key in ("dt", "rf"):
                m = block[config][key]
                print(f"{split_name:<11}{config:<5}{key:<5}{m['accuracy']:>7.4f}"
                      f"{m['f1_diabetik']:>9.4f}{m['f1_macro']:>10.4f}")
    for config in CONFIGS:
        print(f"cv({config}) f1: dt={cv[config]['dt']:.4f} rf={cv[config]['rf']:.4f}")
    print(f"best_config (validation F1): {best_config}")


if __name__ == "__main__":
    run(save=True)