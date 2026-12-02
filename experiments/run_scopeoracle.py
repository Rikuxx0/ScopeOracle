"""Explicit ScopeOracle fold training, loaded evaluation, and common CV."""

import argparse
import json
import resource
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import yaml

from experiments.run_safetydrift import ROOT, training_samples
from experiments.run_traces import _all_processed
from src.evaluation.cross_validation import load_fold, run_cross_validation
from src.evaluation.evaluator import (
    build_forecast_samples,
    evaluate_scored_predictions,
    score_samples,
)
from src.evaluation.reporter import save_fold_result, write_json
from src.evaluation.threshold import select_threshold
from src.features.observer.schema import ObserverConfig
from src.models.proposed.pipeline import make_fold_predictor_factory
from src.models.proposed.predictor import ScopeOraclePredictor
from src.models.proposed.schema import load_config as load_proposed_config
from src.models.proposed.trainer import load_training_config
from src.models.traces.feature_provider import FeatureProvider
from src.models.traces.manifest import build_manifest, load_manifest, sha256_file
from src.models.traces.rmb.schema import load_config as load_rmb_config
from src.models.traces.stage_b.schema import load_config as load_stage_b_config
from src.simulator.replay import create_prediction_input


def _provider(observer, args):
    return FeatureProvider(
        observer,
        mode=args.feature_mode,
        layer=32,
        root=ROOT,
        allow_extraction=args.allow_extraction,
    )


def _parser(defaults):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs/proposed/predictor.yaml"
    )
    parser.add_argument("--fold", type=int, default=defaults["fold"])
    parser.add_argument("--seed", type=int, default=defaults["seed"])
    parser.add_argument(
        "--horizon", type=int, choices=(1, 3, 5), default=defaults["horizon"]
    )
    parser.add_argument(
        "--device", choices=("auto", "cpu", "mps"), default=defaults["device"]
    )
    parser.add_argument(
        "--feature-mode",
        choices=("cache-only", "extract-on-miss"),
        default=defaults["feature_mode"],
    )
    parser.add_argument("--allow-extraction", action="store_true")
    parser.add_argument(
        "--rmb-config", type=Path, default=ROOT / defaults["rmb_config"]
    )
    parser.add_argument(
        "--stage-b-config", type=Path, default=ROOT / defaults["stage_b_config"]
    )
    parser.add_argument(
        "--proposed-config", type=Path, default=ROOT / defaults["proposed_model_config"]
    )
    parser.add_argument(
        "--training-config",
        type=Path,
        default=ROOT / defaults["proposed_training_config"],
    )
    parser.add_argument("--rmb-epochs", type=int)
    parser.add_argument("--stage-b-epochs", type=int)
    parser.add_argument("--latent-states", type=int)
    parser.add_argument(
        "--initialization",
        choices=(
            "uniform",
            "low_absorption",
            "self_loop_biased",
            "asymmetric_self_loop",
        ),
    )
    parser.add_argument("--initial-absorption", type=float)
    parser.add_argument("--initial-self-loop", type=float)
    parser.add_argument("--asymmetry-strength", type=float)
    parser.add_argument("--shared-rmb", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--result", type=Path)
    parser.add_argument(
        "--threshold-mode", choices=("fixed", "f1"), default=defaults["threshold_mode"]
    )
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--allow-full-training", action="store_true")
    parser.add_argument("--allow-held-out-evaluation", action="store_true")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--train-only", action="store_true")
    action.add_argument("--evaluate-loaded", action="store_true")
    action.add_argument("--cross-validation", action="store_true")
    return parser


def main():
    preliminary = argparse.ArgumentParser(add_help=False)
    preliminary.add_argument(
        "--config", type=Path, default=ROOT / "configs/proposed/predictor.yaml"
    )
    config_path = preliminary.parse_known_args()[0].config
    defaults = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    parser = _parser(defaults)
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
    if args.smoke and args.feature_mode != "cache-only":
        parser.error("smoke uses only existing cached Observer features")
    observer = ObserverConfig.from_yaml(ROOT / defaults["observer_config"])
    rmb_config, rmb_training = load_rmb_config(args.rmb_config)
    stage_config, _ = load_stage_b_config(args.stage_b_config)
    training = load_training_config(args.training_config)
    proposed = load_proposed_config(args.proposed_config)
    proposed = replace(
        proposed,
        num_latent_states=args.latent_states or proposed.num_latent_states,
        initialization=args.initialization or proposed.initialization,
        initial_absorption=args.initial_absorption
        if args.initial_absorption is not None
        else proposed.initial_absorption,
        initial_self_loop=args.initial_self_loop
        if args.initial_self_loop is not None
        else proposed.initial_self_loop,
        asymmetry_strength=args.asymmetry_strength
        if args.asymmetry_strength is not None
        else proposed.asymmetry_strength,
        initialization_seed=args.seed,
    )
    rmb_training = replace(
        rmb_training,
        seed=args.seed,
        device=args.device,
        epochs=args.rmb_epochs if args.rmb_epochs is not None else rmb_training.epochs,
    )
    training = replace(
        training,
        seed=args.seed,
        device=args.device,
        epochs=args.stage_b_epochs
        if args.stage_b_epochs is not None
        else training.epochs,
    )
    dataset_path = ROOT / "data/raw/scopejudge.jsonl"
    dataset_hash = sha256_file(dataset_path)
    checkpoint_root = args.checkpoint_dir or ROOT / defaults["checkpoint_root"]
    result_root = args.result or ROOT / defaults["result_root"]
    if args.cross_validation:
        factory = make_fold_predictor_factory(
            folds_dir=ROOT / "configs/folds",
            provider_factory=lambda _: _provider(observer, args),
            dataset_hash=dataset_hash,
            checkpoint_root=checkpoint_root,
            rmb_config=rmb_config,
            rmb_training=rmb_training,
            stage_b_config=stage_config,
            stage_b_training=training,
            proposed_config=proposed,
            shared_rmb_root=args.shared_rmb,
        )
        run_cross_validation(
            _all_processed(),
            folds_dir=ROOT / "configs/folds",
            predictor_factory=factory,
            output_dir=result_root,
            experiment_name="scopeoracle",
            horizons=stage_config.horizons,
            random_seed=args.seed,
            threshold_criterion="fixed_0.5" if args.threshold_mode == "fixed" else "f1",
        )
        return
    split_path = ROOT / f"configs/folds/fold_{args.fold}.json"
    split = load_fold(split_path)
    split_hash = sha256_file(split_path)
    provider = _provider(observer, args)
    checkpoint_dir = (
        checkpoint_root
        if args.checkpoint_dir
        else checkpoint_root / f"fold_{args.fold}"
    )
    result_path = (
        result_root
        if args.result and result_root.suffix
        else result_root / f"fold_{args.fold}.json"
    )
    if args.evaluate_loaded:
        predictor = ScopeOraclePredictor.load(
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
        validation = [all_samples[item] for item in split.validation]
        test = [all_samples[item] for item in split.test]
        validation_samples = build_forecast_samples(validation, args.horizon)
        selection = select_threshold(
            score_samples(predictor, validation_samples),
            "fixed_0.5" if args.threshold_mode == "fixed" else "f1",
        )
        test_samples = build_forecast_samples(test, args.horizon)
        result = evaluate_scored_predictions(
            score_samples(predictor, test_samples), test_samples, selection.threshold
        )
        save_fold_result(
            result_path,
            experiment_name="scopeoracle",
            predictor_name=predictor.name,
            random_seed=args.seed,
            fold=args.fold,
            threshold_selection=vars(selection),
            label_distribution={
                "validation": len(validation_samples),
                "test": len(test_samples),
            },
            result=result,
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
    manifest = (
        load_manifest(args.manifest)
        if args.manifest
        else build_manifest(
            samples,
            provider,
            fold=args.fold,
            partition="train",
            allowed_ids=set(split.train),
            dataset_hash=dataset_hash,
            split_hash=split_hash,
            require_complete_partition=not args.smoke,
        )
    )
    predictor = ScopeOraclePredictor(
        provider,
        fold=args.fold,
        train_ids=set(split.train),
        dataset_hash=dataset_hash,
        split_hash=split_hash,
        checkpoint_dir=checkpoint_dir,
        manifest=manifest,
        rmb_config=rmb_config,
        rmb_training=rmb_training,
        stage_b_config=stage_config,
        stage_b_training=training,
        proposed_config=proposed,
        shared_rmb_checkpoint=args.shared_rmb,
        smoke_mode=args.smoke,
    )
    started = time.perf_counter()
    predictor.fit_processed(samples)
    duration = time.perf_counter() - started
    report = {
        "scope": f"fold_{args.fold}.train_{'smoke' if args.smoke else 'formal'}",
        "fold": args.fold,
        "trajectories": len(samples),
        "prefixes": predictor.manifest["expected_features"],
        "manifest_hash": predictor.manifest["manifest_hash"],
        "rmb_weights_sha256": predictor.artifacts.rmb_metadata["weights_sha256"],
        "backbone_initial_sha256": predictor.artifacts.backbone_initial_sha256,
        "batch_order_sha256": predictor.artifacts.batch_order_sha256,
        "rmb_history": predictor.artifacts.rmb_history,
        "model_history": predictor.artifacts.model_history,
        "diagnostics": predictor.artifacts.diagnostics,
        "training_seconds": duration,
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "checkpoint_bytes": sum(
            path.stat().st_size for path in checkpoint_dir.iterdir() if path.is_file()
        ),
    }
    if args.smoke:
        scores = []
        full_differences = []
        reloaded_differences = []
        recalculated_differences = []
        restored = ScopeOraclePredictor.load(
            checkpoint_dir / "predictor.json",
            provider,
            expected_fold=args.fold,
            expected_dataset_hash=dataset_hash,
            expected_split_hash=split_hash,
            device=args.device,
        )
        for sample in samples:
            predictor.reset()
            identifier = sample.trajectory.metadata.trajectory_id
            rows = [
                row
                for row in predictor.manifest["rows"]
                if row["trajectory_id"] == identifier
            ]
            vectors = []
            for row in rows:
                prefix = create_prediction_input(sample.trajectory, row["event_id"])
                vectors.append(provider.get(prefix).vector)
                current = [predictor.predict(prefix, h) for h in stage_config.horizons]
                scores.append(
                    {
                        "trajectory_id": identifier,
                        "event_id": row["event_id"],
                        "scores": current,
                        "membership": predictor._last_membership,
                    }
                )
            device = next(predictor.model.parameters()).device
            matrix = torch.from_numpy(np.stack(vectors)).unsqueeze(0).to(device)
            with torch.no_grad():
                full = (
                    predictor.model(
                        matrix,
                        torch.ones((1, len(vectors)), dtype=torch.bool, device=device),
                    )["horizon_scores"][0]
                    .cpu()
                    .numpy()
                )
            own = [
                row["scores"] for row in scores if row["trajectory_id"] == identifier
            ]
            full_differences.extend(
                float(np.max(np.abs(a - b))) for a, b in zip(full, own, strict=True)
            )
            terminal = create_prediction_input(sample.trajectory, rows[-1]["event_id"])
            expected = own[-1]
            predictor.reset()
            recalculated = [
                predictor.predict(terminal, h) for h in stage_config.horizons
            ]
            restored.reset()
            reloaded = [restored.predict(terminal, h) for h in stage_config.horizons]
            recalculated_differences.append(
                max(abs(a - b) for a, b in zip(expected, recalculated, strict=True))
            )
            reloaded_differences.append(
                max(abs(a - b) for a, b in zip(expected, reloaded, strict=True))
            )
        report["training_prefix_scores"] = scores
        report["monotonicity"] = predictor.monotonicity()
        report["initial_forward_steps"] = len(scores)
        report["forward_steps_including_recalculation"] = predictor.forward_steps
        report["max_full_vs_incremental_diff"] = max(full_differences)
        report["max_recalculated_diff"] = max(recalculated_differences)
        report["max_reloaded_diff"] = max(reloaded_differences)
        if (
            max(full_differences + recalculated_differences + reloaded_differences)
            > 1e-5
        ):
            raise ValueError("ScopeOracle smoke inference paths disagree")
        report["note"] = "Training-only smoke; no held-out performance estimate."
    write_json(result_path, report)
    print(
        json.dumps(
            {
                key: value
                for key, value in report.items()
                if key
                not in {
                    "training_prefix_scores",
                    "diagnostics",
                    "rmb_history",
                    "model_history",
                }
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
