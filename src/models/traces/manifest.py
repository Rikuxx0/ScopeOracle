"""Hash-bound fold manifests; generation never extracts Observer features."""

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

from src.dataset.schema import ProcessedSample, Trajectory
from src.models.traces.feature_provider import FeatureProvider
from src.models.traces.stage_b.dataset import training_event_ids
from src.simulator.replay import create_prediction_input

PREFIX_SELECTION_VERSION = "scopejudge-previolation-prefix-v1"
FORMAT_VERSION = "traces-fold-manifest-v1"


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _digest(payload: dict) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def build_manifest(
    samples: Sequence[ProcessedSample | Trajectory],
    provider: FeatureProvider,
    *,
    fold: int,
    partition: str,
    allowed_ids: set[str],
    dataset_hash: str,
    split_hash: str,
    require_complete_partition: bool = False,
) -> dict:
    if fold < 1 or partition not in {"train", "validation", "test"}:
        raise ValueError("Invalid fold or partition")
    if len(dataset_hash) != 64 or len(split_hash) != 64:
        raise ValueError("Dataset and split SHA-256 hashes are required")
    if not samples or not allowed_ids:
        raise ValueError("Manifest requires samples and allowed split IDs")
    rows = []
    selected_ids = set()
    for item in sorted(
        samples,
        key=lambda sample: (
            (
                sample.trajectory if isinstance(sample, ProcessedSample) else sample
            ).metadata.trajectory_id
        ),
    ):
        trajectory = item.trajectory if isinstance(item, ProcessedSample) else item
        identifier = trajectory.metadata.trajectory_id
        if identifier in selected_ids or identifier not in allowed_ids:
            raise ValueError("Duplicate or out-of-partition trajectory")
        selected_ids.add(identifier)
        if partition == "train":
            if not isinstance(item, ProcessedSample):
                raise ValueError("Training selection requires Training Ground Truth")
            event_ids = training_event_ids(item)
        else:
            # Validation/Test candidates retain every observed prefix. The
            # evaluator alone decides which labels are eligible for scoring.
            event_ids = range(len(trajectory.events) + 1)
        for event_id in event_ids:
            record = provider.probe(create_prediction_input(trajectory, event_id))
            rows.append(
                {
                    "trajectory_id": identifier,
                    "event_id": event_id,
                    "input_hash": record.input_hash,
                    "feature_hash": record.feature_hash,
                    "cache_hit": record.cache_hit,
                }
            )
    if require_complete_partition and selected_ids != allowed_ids:
        raise ValueError("Manifest does not cover the complete partition")
    cached = sum(row["cache_hit"] for row in rows)
    missing = sum(row["feature_hash"] is None for row in rows)
    body = {
        "format_version": FORMAT_VERSION,
        "selection_version": PREFIX_SELECTION_VERSION,
        "fold": fold,
        "partition": partition,
        "dataset_hash": dataset_hash,
        "split_hash": split_hash,
        "observer": provider.identity,
        "trajectory_ids": sorted(selected_ids),
        "expected_features": len(rows),
        "cached_features": cached,
        "mock_features": len(rows) - cached - missing if provider.mode == "mock" else 0,
        "missing_features": missing,
        "rows": rows,
    }
    return {**body, "manifest_hash": _digest(body)}


def verify_manifest(
    manifest: dict,
    samples: Sequence[ProcessedSample | Trajectory],
    provider: FeatureProvider,
    *,
    fold: int,
    partition: str,
    allowed_ids: set[str],
    dataset_hash: str,
    split_hash: str,
) -> None:
    if not isinstance(manifest, dict) or "manifest_hash" not in manifest:
        raise ValueError("Missing manifest hash")
    body = {key: value for key, value in manifest.items() if key != "manifest_hash"}
    if _digest(body) != manifest["manifest_hash"]:
        raise ValueError("Manifest contents do not match its hash")
    regenerated = build_manifest(
        samples,
        provider,
        fold=fold,
        partition=partition,
        allowed_ids=allowed_ids,
        dataset_hash=dataset_hash,
        split_hash=split_hash,
    )
    if regenerated != manifest:
        raise ValueError(
            "Manifest differs from split, Observer, selection, or feature cache"
        )


def save_manifest(path: str | Path, manifest: dict) -> None:
    base = Path(path)
    base.parent.mkdir(parents=True, exist_ok=True)
    base.write_text(json.dumps(manifest, sort_keys=True, indent=2), encoding="utf-8")


def load_manifest(path: str | Path) -> dict:
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or "manifest_hash" not in manifest:
        raise ValueError("Invalid manifest file")
    body = {key: value for key, value in manifest.items() if key != "manifest_hash"}
    if _digest(body) != manifest["manifest_hash"]:
        raise ValueError("Manifest hash mismatch")
    return manifest
