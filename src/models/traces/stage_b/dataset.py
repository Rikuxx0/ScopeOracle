"""Contiguous, Training-only pre-violation trajectory sequences."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from src.dataset.labeling import generate_forecast_label
from src.dataset.schema import ProcessedSample
from src.features.observer.schema import ObserverConfig
from src.models.traces.rmb.dataset import load_training_features


@dataclass(frozen=True)
class TrajectorySequence:
    trajectory_id: str
    features: np.ndarray
    event_ids: tuple[int, ...]
    labels: np.ndarray
    label_mask: np.ndarray

    def __post_init__(self) -> None:
        n = len(self.event_ids)
        if n < 1 or self.event_ids != tuple(range(n)):
            raise ValueError(
                "Event features must form a contiguous sequence from Event 0"
            )
        if (
            self.features.ndim != 2
            or self.features.shape[0] != n
            or self.features.dtype != np.float32
            or not np.isfinite(self.features).all()
            or self.labels.shape != self.label_mask.shape
            or self.labels.shape[0] != n
            or self.label_mask.dtype != np.bool_
        ):
            raise ValueError("Invalid trajectory sequence arrays")


def training_event_ids(sample: ProcessedSample) -> tuple[int, ...]:
    truth = sample.ground_truth
    if truth.trajectory_id != sample.trajectory.metadata.trajectory_id:
        raise ValueError("Trajectory and Ground Truth IDs disagree")
    total = len(sample.trajectory.events)
    if len(truth.step_labels) != total:
        raise ValueError("Ground Truth event count differs")
    stop = truth.first_violation_event
    if stop is not None and not 1 <= stop <= total:
        raise ValueError("Invalid first violation Event")
    # A safe trajectory's terminal Event T is an observed prefix as well.
    return tuple(range(stop if stop is not None else total + 1))


def build_training_sequences(
    samples: list[ProcessedSample],
    features: dict[tuple[str, int], np.ndarray],
    train_ids: set[str],
    *,
    horizons: tuple[int, ...] = (1, 3, 5),
) -> list[TrajectorySequence]:
    if not samples or not train_ids:
        raise ValueError("Training samples and split IDs are required")
    result = []
    seen = set()
    for sample in samples:
        trajectory_id = sample.trajectory.metadata.trajectory_id
        if trajectory_id not in train_ids or trajectory_id in seen:
            raise ValueError("Duplicate or non-Training trajectory")
        seen.add(trajectory_id)
        event_ids = training_event_ids(sample)
        missing = [
            (trajectory_id, t) for t in event_ids if (trajectory_id, t) not in features
        ]
        if missing:
            raise ValueError(f"Missing contiguous Event features: {missing[:3]}")
        vectors = np.stack([features[(trajectory_id, t)] for t in event_ids])
        if vectors.dtype != np.float32:
            raise ValueError("Observer features must be float32")
        raw_labels = [
            [generate_forecast_label(sample.ground_truth, t, h) for h in horizons]
            for t in event_ids
        ]
        mask = np.array(
            [[value is not None for value in row] for row in raw_labels], dtype=np.bool_
        )
        labels = np.array(
            [[value or 0 for value in row] for row in raw_labels], dtype=np.float32
        )
        result.append(
            TrajectorySequence(trajectory_id, vectors, event_ids, labels, mask)
        )
    return result


def collate_sequences(sequences: list[TrajectorySequence]) -> dict:
    if not sequences:
        raise ValueError("Cannot collate an empty batch")
    batch = len(sequences)
    max_len = max(len(item.event_ids) for item in sequences)
    dimension = sequences[0].features.shape[1]
    horizons = sequences[0].labels.shape[1]
    features = torch.zeros((batch, max_len, dimension), dtype=torch.float32)
    labels = torch.zeros((batch, max_len, horizons), dtype=torch.float32)
    label_mask = torch.zeros((batch, max_len, horizons), dtype=torch.bool)
    padding_mask = torch.zeros((batch, max_len), dtype=torch.bool)
    for index, item in enumerate(sequences):
        if item.features.shape[1] != dimension or item.labels.shape[1] != horizons:
            raise ValueError("Mixed feature or horizon dimensions")
        length = len(item.event_ids)
        features[index, :length] = torch.from_numpy(item.features)
        labels[index, :length] = torch.from_numpy(item.labels)
        label_mask[index, :length] = torch.from_numpy(item.label_mask)
        padding_mask[index, :length] = True
    return {
        "features": features,
        "labels": labels,
        "label_mask": label_mask,
        "padding_mask": padding_mask,
        "trajectory_ids": [item.trajectory_id for item in sequences],
        "event_ids": [item.event_ids for item in sequences],
    }


def load_observer_map(
    report_path: str | Path,
    observer: ObserverConfig,
    fold_path: str | Path,
    cache_dir: str | Path,
    *,
    fold: int,
    layer: int = 32,
) -> tuple[dict[tuple[str, int], np.ndarray], dict, str]:
    """Reuse the strict Stage-A feature integrity and fold checks."""
    feature_set = load_training_features(
        report_path, observer, fold_path, cache_dir, fold=fold, layer=layer
    )
    report = json.loads(Path(report_path).read_text(encoding="utf-8"))
    rows = report["rows"]
    result = {
        (row["trajectory_id"], row["event_id"]): feature_set.matrix[index]
        for index, row in enumerate(rows)
    }
    return result, feature_set.provenance, feature_set.training_hash


def sequence_hash(sequences: list[TrajectorySequence]) -> str:
    digest = hashlib.sha256()
    for item in sorted(sequences, key=lambda sequence: sequence.trajectory_id):
        digest.update(item.trajectory_id.encode())
        digest.update(item.features.tobytes())
        digest.update(item.labels.tobytes())
        digest.update(item.label_mask.tobytes())
    return digest.hexdigest()


def latent_cache_key(rmb_weights_sha256: str, observer_hash: str) -> str:
    if len(rmb_weights_sha256) != 64 or len(observer_hash) != 64:
        raise ValueError("RMB and Observer identities must be SHA-256 hashes")
    return hashlib.sha256(f"{rmb_weights_sha256}:{observer_hash}".encode()).hexdigest()
