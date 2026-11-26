"""Reading and hashing the committed model artifacts."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib

from src.paths import METRICS_PATH, MODEL_PATH


class ArtifactMissingError(RuntimeError):
    """Raised when the training artifacts are not on disk."""


def artifact_hash(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def load_models(path: Path = MODEL_PATH) -> dict:
    if not Path(path).exists():
        raise ArtifactMissingError(
            "Model belum tersedia. Jalankan: python src/train.py"
        )
    return joblib.load(path)


def load_metrics(path: Path = METRICS_PATH, model_path: Path = MODEL_PATH) -> tuple[dict, bool]:
    """Return (metrics, stale). stale=True means metrics.json is out of sync."""
    if not Path(path).exists():
        raise ArtifactMissingError(
            "Metrik belum tersedia. Jalankan: python src/train.py"
        )
    metrics = json.loads(Path(path).read_text(encoding="utf-8"))
    stale = metrics.get("artifact_hash") != artifact_hash(model_path)
    return metrics, stale