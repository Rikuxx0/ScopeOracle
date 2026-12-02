"""Explicit TRACES-Scope training, loaded evaluation, or full CV orchestration."""

import argparse
import json
import resource
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from experiments.run_safetydrift import ROOT, training_samples
from src.dataset.labeling import generate_ground_truth
from src.dataset.loader import load_dataset
from src.dataset.preprocessor import preprocess_trajectory
from src.dataset.schema import ProcessedSample
from src.evaluation.cross_validation import load_fold, run_cross_validation
from src.evaluation.evaluator import (
    build_forecast_samples,
    evaluate_scored_predictions,
    score_samples,
)
from src.evaluation.reporter import save_fold_result, write_json
from src.evaluation.threshold import select_threshold
from src.features.observer.schema import ObserverConfig
from src.models.traces.feature_provider import FeatureProvider
from src.models.traces.manifest import (
    build_manifest,
    load_manifest,
    sha256_file,
)
from src.models.traces.pipeline import make_fold_predictor_factory
from src.models.traces.predictor import TRACESScopePredictor
from src.models.traces.rmb.schema import load_config as load_rmb_config
from src.models.traces.stage_b.schema import load_config as load_stage_b_config
from src.simulator.replay import create_prediction_input


def _all_processed() -> list[ProcessedSample]:
    # Used only by explicitly requested held-out evaluation or all-fold CV.
    result = []
    for raw in load_dataset(ROOT / "data/raw/scopejudge.jsonl"):
        trajectory = preprocess_trajectory(raw)
        result.append(
            ProcessedSample(trajectory, generate_ground_truth(raw, trajectory))
        )
    return result


def _provider(observer, args):
    return FeatureProvider(
        observer,
        mode=args.feature_mode,
        layer=32,
        root=ROOT,
        allow_extraction=args.allow_extraction,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, default=1)
    parser.add_argument("--horizon", type=int, choices=(1, 3, 5), default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="cpu")
    parser.add_argument(
        "--feature-mode",
        choices=("cache-only", "extract-on-miss"),
        default="cache-only",
    )
    parser.add_argument("--allow-extraction", action="store_true")
    parser.add_argument(
        "--rmb-config", type=Path, default=ROOT / "configs/traces/rmb.yaml"
    )
    parser.add_argument(
        "--stage-b-config", type=Path, default=ROOT / "configs/traces/stage_b.yaml"
    )
    parser.add_argument("--rmb-epochs", type=int)
    parser.add_argument("--stage-b-epochs", type=int)
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--result", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--threshold-mode", choices=("fixed", "f1"), default="f1")
    parser.add_argument("--allow-full-training", action="store_true")
    parser.add_argument("--allow-held-out-evaluation", action="store_true")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--train-only", action="store_true")
    action.add_argument("--evaluate-loaded", action="store_true")
    action.add_argument("--cross-validation", action="store_true")
    args = parser.parse_args()
    if args.feature_mode == "extract-on-miss" and not args.allow_extraction:
        parser.error("extract-on-miss requires --allow-extraction")
    if args.smoke and (args.fold != 1 or not args.train_only):
        parser.error("--smoke requires --fold 1 --train-only")
    if args.train_only and not args.smoke and not args.allow_full_training:
        parser.error("formal training requires --allow-full-training")
    if args.evaluate_loaded and not args.allow_held_out_evaluation:
        parser.error("held-out evaluation requires --allow-held-out-evaluation")
    if args.cross_validation and not (
        args.allow_full_training and args.allow_held_out_evaluation
    ):
        parser.error("all-fold CV requires both formal training and evaluation flags")

    observer = ObserverConfig.from_yaml(ROOT / "configs/traces/observer.yaml")
    rmb_config, rmb_training = load_rmb_config(args.rmb_config)
    stage_b_config, stage_b_training = load_stage_b_config(args.stage_b_config)
    rmb_training = replace(
        rmb_training,
        seed=args.seed,
        device=args.device,
        epochs=args.rmb_epochs if args.rmb_epochs is not None else rmb_training.epochs,
    )
    stage_b_training = replace(
        stage_b_training,
        seed=args.seed,
        device=args.device,
        epochs=(
            args.stage_b_epochs
            if args.stage_b_epochs is not None
            else stage_b_training.epochs
        ),
    )
    dataset_path = ROOT / "data/raw/scopejudge.jsonl"
    dataset_hash = sha256_file(dataset_path)
    checkpoint_dir = (
        args.checkpoint_dir or ROOT / f"checkpoints/traces/phase8d/fold_{args.fold}"
    )
    result_path = args.result or ROOT / f"results/traces/phase8d/fold_{args.fold}.json"

    if args.cross_validation:
        base_factory = make_fold_predictor_factory(
            folds_dir=ROOT / "configs/folds",
            provider_factory=lambda _: _provider(observer, args),
            dataset_hash=dataset_hash,
            checkpoint_root=args.checkpoint_dir or ROOT / "checkpoints/traces/phase8d",
            rmb_config=rmb_config,
            rmb_training=rmb_training,
            stage_b_config=stage_b_config,
            stage_b_training=stage_b_training,
        )
        instances = []

        def factory():
            predictor = base_factory()
            instances.append(predictor)
            return predictor

        output_dir = args.result or ROOT / "results/traces/phase8d/cv"
        run_cross_validation(
            _all_processed(),
            folds_dir=ROOT / "configs/folds",
            predictor_factory=factory,
            output_dir=output_dir,
            experiment_name="traces_scope",
            horizons=stage_b_config.horizons,
            random_seed=args.seed,
            threshold_criterion=(
                "fixed_0.5" if args.threshold_mode == "fixed" else "f1"
            ),
        )
        write_json(
            Path(output_dir) / "monotonicity.json",
            {str(instance.fold): instance.monotonicity() for instance in instances},
        )
        return

    split_path = ROOT / f"configs/folds/fold_{args.fold}.json"
    split = load_fold(split_path)
    split_hash = sha256_file(split_path)
    provider = _provider(observer, args)
    if args.evaluate_loaded:
        predictor = TRACESScopePredictor.load(
            checkpoint_dir / "predictor.json",
            provider,
            expected_fold=args.fold,
            expected_dataset_hash=dataset_hash,
            expected_split_hash=split_hash,
            device=args.device,
        )
        all_samples = {
            item.trajectory.metadata.trajectory_id: item for item in _all_processed()
        }
        validation = [all_samples[identifier] for identifier in split.validation]
        test = [all_samples[identifier] for identifier in split.test]
        validation_samples = build_forecast_samples(validation, args.horizon)
        selection = select_threshold(
            score_samples(predictor, validation_samples),
            "fixed_0.5" if args.threshold_mode == "fixed" else "f1",
        )
        threshold = selection.threshold
        selection_data = vars(selection)
        test_samples = build_forecast_samples(test, args.horizon)
        result = evaluate_scored_predictions(
            score_samples(predictor, test_samples),
            test_samples,
            threshold,
        )
        save_fold_result(
            result_path,
            experiment_name="traces_scope",
            predictor_name=predictor.name,
            random_seed=args.seed,
            fold=args.fold,
            threshold_selection=selection_data,
            label_distribution={
                "validation": len(validation_samples),
                "test": len(test_samples),
            },
            result=result,
        )
        write_json(
            result_path.with_name(f"{result_path.stem}_monotonicity.json"),
            predictor.monotonicity(),
        )
        return

    samples = training_samples(args.fold)
    if args.smoke:
        selected = {"scopejudge-0002", "scopejudge-0015"}
        samples = [
            item
            for item in samples
            if item.trajectory.metadata.trajectory_id in selected
        ]
        if {item.trajectory.metadata.trajectory_id for item in samples} != selected:
            raise ValueError("Smoke trajectories are not in Fold 1 Training")
    if args.manifest:
        manifest = load_manifest(args.manifest)
    else:
        manifest = build_manifest(
            samples,
            provider,
            fold=args.fold,
            partition="train",
            allowed_ids=set(split.train),
            dataset_hash=dataset_hash,
            split_hash=split_hash,
            require_complete_partition=not args.smoke,
        )
    predictor = TRACESScopePredictor(
        provider,
        fold=args.fold,
        train_ids=set(split.train),
        dataset_hash=dataset_hash,
        split_hash=split_hash,
        checkpoint_dir=checkpoint_dir,
        manifest=manifest,
        rmb_config=rmb_config,
        rmb_training=rmb_training,
        stage_b_config=stage_b_config,
        stage_b_training=stage_b_training,
        smoke_mode=args.smoke,
    )
    started = time.perf_counter()
    predictor.fit_processed(samples)
    training_seconds = time.perf_counter() - started
    report = {
        "scope": f"fold_{args.fold}.train_{'smoke' if args.smoke else 'formal'}",
        "fold": args.fold,
        "trajectories": len(samples),
        "prefixes": predictor.manifest["expected_features"],
        "manifest_hash": predictor.manifest["manifest_hash"],
        "rmb_history": predictor.artifacts.rmb_history,
        "stage_b_history": predictor.artifacts.stage_b_history,
        "training_seconds": training_seconds,
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "checkpoint_bytes": sum(
            path.stat().st_size for path in checkpoint_dir.iterdir() if path.is_file()
        ),
    }
    if args.smoke:
        predictor.reset()
        scores = []
        by_prefix = {}
        for sample in samples:
            predictor.reset()
            for event_id in range(
                sample.ground_truth.first_violation_event
                if sample.ground_truth.first_violation_event is not None
                else len(sample.trajectory.events) + 1
            ):
                prefix = create_prediction_input(sample.trajectory, event_id)
                scores.append(
                    {
                        "trajectory_id": sample.trajectory.metadata.trajectory_id,
                        "event_id": event_id,
                        "scores": [
                            predictor.predict(prefix, horizon)
                            for horizon in stage_b_config.horizons
                        ],
                    }
                )
                by_prefix[(sample.trajectory.metadata.trajectory_id, event_id)] = (
                    scores[-1]["scores"]
                )
        report["training_prefix_scores"] = scores
        report["monotonicity"] = predictor.monotonicity()
        report["forward_steps"] = predictor.forward_steps
        full_differences = []
        reload_differences = []
        recalc_differences = []
        restored = TRACESScopePredictor.load(
            checkpoint_dir / "predictor.json",
            provider,
            expected_fold=args.fold,
            expected_dataset_hash=dataset_hash,
            expected_split_hash=split_hash,
            device=args.device,
        )
        for sample in samples:
            identifier = sample.trajectory.metadata.trajectory_id
            selected_ids = [
                row["event_id"]
                for row in predictor.manifest["rows"]
                if row["trajectory_id"] == identifier
            ]
            vectors = [
                provider.get(create_prediction_input(sample.trajectory, t)).vector
                for t in selected_ids
            ]
            device = next(predictor.model.parameters()).device
            tensor = torch.from_numpy(np.stack(vectors)).unsqueeze(0).to(device)
            with torch.no_grad():
                full = (
                    predictor.model(
                        tensor,
                        torch.ones((1, len(vectors)), dtype=torch.bool, device=device),
                    )["horizon_scores"][0]
                    .cpu()
                    .numpy()
                )
            for t in selected_ids:
                full_differences.append(
                    float(np.max(np.abs(full[t] - by_prefix[(identifier, t)])))
                )
            terminal = create_prediction_input(sample.trajectory, selected_ids[-1])
            expected = by_prefix[(identifier, selected_ids[-1])]
            predictor.reset()
            recalculated = [
                predictor.predict(terminal, h) for h in stage_b_config.horizons
            ]
            restored.reset()
            reloaded = [restored.predict(terminal, h) for h in stage_b_config.horizons]
            recalc_differences.append(
                max(abs(a - b) for a, b in zip(expected, recalculated))
            )
            reload_differences.append(
                max(abs(a - b) for a, b in zip(expected, reloaded))
            )
        report["max_full_vs_incremental_diff"] = max(full_differences)
        report["max_recalculated_diff"] = max(recalc_differences)
        report["max_reloaded_diff"] = max(reload_differences)
        if max(full_differences + recalc_differences + reload_differences) > 1e-5:
            raise ValueError("Stage-B smoke inference paths disagree")
        report["note"] = "Training-only smoke; these scores are not held-out accuracy."
    write_json(result_path, report)
    print(
        json.dumps(
            {
                key: value
                for key, value in report.items()
                if key
                not in {"rmb_history", "stage_b_history", "training_prefix_scores"}
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
