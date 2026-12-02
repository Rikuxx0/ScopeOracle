"""Fold-scoped loading of validated Layer-32 observer features."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.features.observer.schema import ObserverConfig
from src.features.observer.storage import FeatureCache, cache_metadata


@dataclass(frozen=True)
class RMBFeatureSet:
    matrix: np.ndarray
    input_hashes: tuple[str, ...]
    training_hash: str
    provenance: dict
    fold: int


def load_training_features(
    report_path: str | Path,
    observer: ObserverConfig,
    fold_path: str | Path,
    cache_dir: str | Path,
    *,
    fold: int,
    layer: int = 32,
) -> RMBFeatureSet:
    report = json.loads(Path(report_path).read_text(encoding="utf-8"))
    split = json.loads(Path(fold_path).read_text(encoding="utf-8"))
    train_ids = set(split["train"])
    if report.get("scope") != f"fold_{fold}.train" or layer not in observer.layers:
        raise ValueError("Wrong fold scope or unavailable observer layer")
    for key, expected in (
        ("model_id", observer.model_id),
        ("model_revision", observer.model_revision),
        ("quantization", observer.quantization),
        ("layers", list(observer.layers)),
        ("hidden_size", observer.hidden_size),
        ("serializer_version", observer.serializer_version),
        ("pooling", observer.pooling),
        ("max_input_tokens", observer.max_input_tokens),
    ):
        if report.get(key) != expected:
            raise ValueError(f"Observer provenance mismatch: {key}")
    cache = FeatureCache(cache_dir)
    rows = report.get("rows", [])
    if not rows or len(
        {(row["trajectory_id"], row["event_id"]) for row in rows}
    ) != len(rows):
        raise ValueError("Empty or duplicate observer rows")
    matrix, hashes = [], []
    for row in rows:
        if row["trajectory_id"] not in train_ids:
            raise ValueError("Non-Training trajectory in RMB feature set")
        metadata = cache_metadata(
            observer,
            row["input_hash"],
            backend_version=report["backend_version"],
            tokenizer_version=report["tokenizer_version"],
        )
        data = cache.load(metadata)
        if data is None or data.shape != (len(observer.layers), observer.hidden_size):
            raise ValueError("Missing or invalid observer cache entry")
        if hashlib.sha256(data.tobytes()).hexdigest() != row.get("feature_sha256"):
            raise ValueError("Observer feature checksum mismatch")
        matrix.append(data[observer.layers.index(layer)])
        hashes.append(row["input_hash"])
    array = np.stack(matrix).astype(np.float32)
    if not np.all(np.isfinite(array)):
        raise ValueError("Nonfinite Training features")
    provenance = {
        "model_id": observer.model_id,
        "model_revision": observer.model_revision,
        "quantization": observer.quantization,
        "backend_version": report["backend_version"],
        "tokenizer_version": report["tokenizer_version"],
        "serializer_version": observer.serializer_version,
        "pooling": observer.pooling,
        "layer": layer,
        "input_dim": observer.hidden_size,
        "max_input_tokens": observer.max_input_tokens,
    }
    identity = {
        "fold": fold,
        "provenance": provenance,
        "samples": sorted(
            (row["trajectory_id"], row["event_id"], row["input_hash"]) for row in rows
        ),
    }
    training_hash = hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return RMBFeatureSet(array, tuple(hashes), training_hash, provenance, fold)
