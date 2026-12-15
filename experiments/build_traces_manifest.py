"""Fold/Partitionに限定したObserver Feature Manifestを抽出なしで構築する。"""

import argparse
import json
from pathlib import Path

from src.dataset.loader import load_dataset
from src.dataset.preprocessor import preprocess_trajectory
from src.features.observer.feature_provider import FeatureProvider
from src.features.observer.manifest import (
    build_manifest,
    load_fold,
    load_fold_partition_samples,
    save_manifest,
    sha256_file,
)
from src.features.observer.schema import ObserverConfig

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """Fold/Partitionを検証し、Cache-only Manifestを指定先へ保存する。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument(
        "--partition", choices=("train", "validation", "test"), default="train"
    )
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.smoke and (args.fold != 1 or args.partition != "train"):
        raise ValueError("Smoke Manifest is limited to Fold 1 Training")
    split_path = ROOT / f"configs/folds/fold_{args.fold}.json"
    split = load_fold(split_path)
    allowed = set(getattr(split, args.partition))
    if args.partition == "train":
        samples = load_fold_partition_samples(
            ROOT / "data/raw/scopejudge.jsonl", split_path, "train"
        )
        if args.smoke:
            selected = {"scopejudge-0002", "scopejudge-0015"}
            samples = [
                item
                for item in samples
                if item.trajectory.metadata.trajectory_id in selected
            ]
            if {item.trajectory.metadata.trajectory_id for item in samples} != selected:
                raise ValueError("Smoke trajectories are missing from Training")
    else:
        # Ground Truth is intentionally not constructed for held-out manifests.
        samples = [
            preprocess_trajectory(raw)
            for raw in load_dataset(ROOT / "data/raw/scopejudge.jsonl")
            if raw["extra"]["scopejudge"]["trajectory_id"] in allowed
        ]
    observer = ObserverConfig.from_yaml(ROOT / "configs/traces/observer.yaml")
    provider = FeatureProvider(observer, root=ROOT)
    manifest = build_manifest(
        samples,
        provider,
        fold=args.fold,
        partition=args.partition,
        allowed_ids=allowed,
        dataset_hash=sha256_file(ROOT / "data/raw/scopejudge.jsonl"),
        split_hash=sha256_file(split_path),
        require_complete_partition=not args.smoke,
    )
    save_manifest(args.output, manifest)
    print(
        json.dumps(
            {
                "fold": args.fold,
                "partition": args.partition,
                "trajectories": len(manifest["trajectory_ids"]),
                "expected_features": manifest["expected_features"],
                "cached_features": manifest["cached_features"],
                "missing_features": manifest["missing_features"],
                "manifest_hash": manifest["manifest_hash"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
