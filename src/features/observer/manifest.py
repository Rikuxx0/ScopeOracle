"""Fold対応の特徴量Manifest作成・検証とDataset読込補助を提供する。

分割定義、前処理済みサンプル、因果的Prefix、Cache状態をHash付きManifestへ
記録し、Observer設定・データ・分割・Cacheとの整合性を再検証する。
"""

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from src.dataset.labeling import generate_ground_truth
from src.dataset.loader import load_dataset
from src.dataset.preprocessor import preprocess_trajectory
from src.dataset.schema import ProcessedSample, Trajectory
from src.features.observer.feature_provider import FeatureProvider
from src.simulator.replay import create_prediction_input

PREFIX_SELECTION_VERSION = "scopejudge-previolation-prefix-v1"
FORMAT_VERSION = "traces-fold-manifest-v1"


@dataclass(frozen=True)
class FoldDefinition:
    """Trajectory IDで表したTrain・Validation・Test分割。"""

    train: tuple[str, ...]
    validation: tuple[str, ...]
    test: tuple[str, ...]


def load_fold(path: str | Path) -> FoldDefinition:
    """JSON分割ファイルを読み、3 partitionのTrajectory IDを返す。"""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if set(payload) != {"train", "validation", "test"}:
        raise ValueError("Fold must contain train, validation, and test")
    return FoldDefinition(
        train=tuple(payload["train"]),
        validation=tuple(payload["validation"]),
        test=tuple(payload["test"]),
    )


def load_processed_dataset(dataset_path: str | Path) -> list[ProcessedSample]:
    """JSONL Datasetの各軌跡を前処理しGround Truthと組にする。"""
    result = []
    for raw in load_dataset(dataset_path):
        trajectory = preprocess_trajectory(raw)
        result.append(
            ProcessedSample(trajectory, generate_ground_truth(raw, trajectory))
        )
    return result


def load_fold_partition_samples(
    dataset_path: str | Path,
    fold_path: str | Path,
    partition: str = "train",
) -> list[ProcessedSample]:
    """指定Fold partitionのIDだけを読込み、完全一致を検証する。"""
    split = load_fold(fold_path)
    allowed = set(getattr(split, partition))
    samples = []
    for raw in load_dataset(dataset_path):
        if raw["extra"]["scopejudge"]["trajectory_id"] not in allowed:
            continue
        trajectory = preprocess_trajectory(raw)
        samples.append(
            ProcessedSample(trajectory, generate_ground_truth(raw, trajectory))
        )
    if {sample.trajectory.metadata.trajectory_id for sample in samples} != allowed:
        raise ValueError("Partition IDs and loaded trajectories disagree")
    return samples


def previolation_event_ids(sample: ProcessedSample) -> tuple[int, ...]:
    """Ground Truthに基づき逸脱前Prefix用のEvent ID列を返す。

    Unsafeでは初回逸脱Eventを除外し、その直前までを対象とする。Safeでは
    Event 0から末尾Eventを観測したPrefixまでを含む。
    """
    truth = sample.ground_truth
    if truth.trajectory_id != sample.trajectory.metadata.trajectory_id:
        raise ValueError("Trajectory and Ground Truth IDs disagree")
    total = len(sample.trajectory.events)
    if len(truth.step_labels) != total:
        raise ValueError("Ground Truth event count differs")
    stop = truth.first_violation_event
    if stop is not None and not 1 <= stop <= total:
        raise ValueError("Invalid first violation Event")
    # Safe軌跡は末尾Event Tを観測したPrefixも学習対象へ含める。
    return tuple(range(stop if stop is not None else total + 1))


def sha256_file(path: str | Path) -> str:
    """ファイル全体のSHA-256を16進文字列で返す。"""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _digest(payload: dict) -> str:
    """キー順・区切りを固定したJSON表現のSHA-256を返す。"""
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
    """許可された軌跡とPrefixについてCache状態をHash付きManifest化する。

    TrainではProcessedSampleのGround Truthを用いて逸脱以降を除き、他の
    partitionでは全Prefixを列挙する。Cache確認は ``provider.probe`` のみ。
    """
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
                raise ValueError("Previolation selection requires Ground Truth")
            event_ids = previolation_event_ids(item)
        else:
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
    """保存Manifestの自己Hashと再構築結果を比較して完全性を検証する。"""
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
    """Manifestを整形JSONで指定先へ保存する。"""
    base = Path(path)
    base.parent.mkdir(parents=True, exist_ok=True)
    base.write_text(json.dumps(manifest, sort_keys=True, indent=2), encoding="utf-8")


def load_manifest(path: str | Path) -> dict:
    """JSON Manifestを読み、自己Hashが一致することを検証する。"""
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or "manifest_hash" not in manifest:
        raise ValueError("Invalid manifest file")
    body = {key: value for key, value in manifest.items() if key != "manifest_hash"}
    if _digest(body) != manifest["manifest_hash"]:
        raise ValueError("Manifest hash mismatch")
    return manifest
