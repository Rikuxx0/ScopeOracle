"""Fold 1用ScopeOracle Runner。既定はCache-onlyで、学習には明示許可が要る。"""

import argparse
import json
from dataclasses import replace
from pathlib import Path

from src.features.observer.feature_provider import FeatureProvider
from src.features.observer.manifest import load_fold_partition_samples
from src.features.observer.schema import ObserverConfig
from src.features.observer.serializer import COMPRESSED_SERIALIZER_VERSION
from src.proposed.evaluator import export_evaluation_outputs
from src.proposed.pipeline import (
    build_partition_examples,
    predict_examples,
    save_proposed_checkpoint,
    select_validation_threshold,
    train_stage1_rmb,
    train_stage2_markov,
)
from src.proposed.rmb import RMBConfig

ROOT = Path(__file__).resolve().parents[1]


def pinned_observer_config() -> ObserverConfig:
    """正式Runnerで固定するSerializer v2・7,500 Token設定を返す。"""
    return replace(
        ObserverConfig.from_yaml(ROOT / "configs/traces/observer.yaml"),
        serializer_version=COMPRESSED_SERIALIZER_VERSION,
        max_input_tokens=7500,
    )


def main() -> None:
    """既定でCache確認を行い、許可時のみ学習・評価・Checkpoint保存する。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fold-path", type=Path, default=ROOT / "configs/folds/fold_1.json"
    )
    parser.add_argument(
        "--dataset", type=Path, default=ROOT / "data/raw/scopejudge.jsonl"
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    parser.add_argument(
        "--checkpoint-dir", type=Path, default=ROOT / "checkpoints/proposed_v2"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rmb-epochs", type=int, default=30)
    parser.add_argument("--stage2-epochs", type=int, default=50)
    parser.add_argument("--lambda1", type=float, default=1.0)
    parser.add_argument("--lambda2", type=float, default=0.5)
    parser.add_argument("--lambda3", type=float, default=0.2)
    parser.add_argument("--pos-weight", type=float, default=1.0)
    parser.add_argument("--allow-formal-experiment", action="store_true")
    args = parser.parse_args()

    provider = FeatureProvider(
        pinned_observer_config(),
        mode="cache-only",
        layer=32,
        root=ROOT,
    )
    train_samples = load_fold_partition_samples(args.dataset, args.fold_path, "train")
    val_samples = load_fold_partition_samples(
        args.dataset, args.fold_path, "validation"
    )
    test_samples = load_fold_partition_samples(args.dataset, args.fold_path, "test")

    manifest = ROOT / "results/audit/observer_required_v2_7500.jsonl"
    x_train, train_ex, train_stats = build_partition_examples(
        train_samples, provider, manifest_path=manifest
    )
    _, val_ex, val_stats = build_partition_examples(
        val_samples, provider, manifest_path=manifest
    )
    _, test_ex, test_stats = build_partition_examples(
        test_samples, provider, manifest_path=manifest
    )

    if not args.allow_formal_experiment:
        print(
            json.dumps(
                {
                    "mode": "cache_check_only_no_training",
                    "train": train_stats,
                    "validation": val_stats,
                    "test": test_stats,
                },
                indent=2,
            )
        )
        return

    rmb_cfg = RMBConfig()
    rmb, rmb_history = train_stage1_rmb(
        x_train, config=rmb_cfg, epochs=args.rmb_epochs, seed=args.seed
    )
    model, stage2_history = train_stage2_markov(
        rmb,
        train_ex,
        epochs=args.stage2_epochs,
        lambda1=args.lambda1,
        lambda2=args.lambda2,
        lambda3=args.lambda3,
        pos_weight=args.pos_weight,
        seed=args.seed,
    )
    threshold = select_validation_threshold(model, val_ex)
    test_predictions = predict_examples(model, test_ex, threshold=threshold)
    metrics = export_evaluation_outputs(
        test_predictions,
        args.output_dir,
        threshold=threshold,
        excluded_and_missing={
            "excluded_post_violation_prefixes_test": test_stats[
                "excluded_post_violation_prefixes"
            ],
            "excluded_safe_terminal_prefixes_test": test_stats[
                "excluded_safe_terminal_prefixes"
            ],
            "missing_cached_features": 0,
        },
    )
    save_proposed_checkpoint(
        model,
        args.checkpoint_dir,
        metadata={
            "seed": args.seed,
            "threshold": threshold,
            "rmb_history": rmb_history,
            "stage2_history": stage2_history,
            "metrics": metrics,
        },
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
