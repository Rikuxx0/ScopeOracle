"""Dataset Comparatorの引数、対象Fold選択、結果出力を制御する。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.features.observer.manifest import load_fold

from .comparator import (
    compare_events,
    expected_targets,
    load_ground_truth_index,
    load_prediction_rows,
    write_outputs,
)

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """CLIから既存Dataset/Predictionを読み、独立分析出力を新規作成する。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ground-truth", type=Path, default=ROOT / "data/raw/scopejudge.jsonl"
    )
    parser.add_argument(
        "--predictions", type=Path, default=ROOT / "results/predictions.jsonl"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "analysis/dataset-comparison"
    )
    parser.add_argument("--fold", type=int, default=1)
    parser.add_argument(
        "--split", choices=("train", "validation", "test", "all"), default="test"
    )
    parser.add_argument("--threshold", type=float)
    parser.add_argument(
        "--sort",
        choices=(
            "trajectory_id",
            "event_id",
            "classification",
            "predicted_probability",
            "abs_margin",
        ),
        default="trajectory_id",
        help="出力行の並び順",
    )
    parser.add_argument("--show-mismatches", action="store_true")
    parser.add_argument("--only-fp", action="store_true")
    parser.add_argument("--only-fn", action="store_true")
    args = parser.parse_args()
    if args.only_fp and args.only_fn:
        parser.error("--only-fp and --only-fn cannot be used together")

    fold = load_fold(ROOT / f"configs/folds/fold_{args.fold}.json")
    allowed = (
        set(fold.train + fold.validation + fold.test)
        if args.split == "all"
        else set(getattr(fold, args.split))
    )
    gt_index, samples = load_ground_truth_index(args.ground_truth)
    missing_ids = allowed - set(samples)
    if missing_ids:
        raise ValueError(f"Fold IDs absent from Ground Truth: {sorted(missing_ids)}")
    pred_rows = load_prediction_rows(args.predictions)
    threshold = args.threshold
    if threshold is None:
        metrics_path = args.predictions.parent / "metrics.json"
        if not metrics_path.is_file():
            raise FileNotFoundError("Pass --threshold or provide sibling metrics.json")
        threshold = json.loads(metrics_path.read_text(encoding="utf-8"))["threshold"]
    eligible = expected_targets(samples, allowed)
    rows, metrics = compare_events(
        gt_index,
        pred_rows,
        allowed_trajectory_ids=allowed,
        eligible_event_keys=eligible,
        threshold=threshold,
    )
    sort_key = "abs_margin" if args.sort == "abs_margin" else args.sort
    rows.sort(
        key=lambda row: (
            abs(row["margin"]) if sort_key == "abs_margin" else row[sort_key],
            row["trajectory_id"],
            row["event_id"],
        )
    )
    observed = {(row["trajectory_id"], row["event_id"]) for row in rows}
    metrics["expected_eligible_events"] = len(eligible)
    metrics["missing_prediction_events"] = [
        {"trajectory_id": identifier, "event_id": event_id}
        for identifier, event_id in sorted(eligible - observed)
    ]
    metrics["eligible_events_not_predicted"] = len(eligible - observed)
    total_events = sum(
        len(samples[identifier].trajectory.events) for identifier in allowed
    )
    post_violation_prefixes = sum(
        max(
            0,
            len(samples[identifier].trajectory.events)
            - samples[identifier].ground_truth.first_violation_event
            + 1,
        )
        for identifier in allowed
        if samples[identifier].ground_truth.first_violation_event is not None
    )
    metrics["scope_audit"] = {
        "trajectories": len(allowed),
        "all_agent_events": total_events,
        "eligible_events": len(eligible),
        "excluded_post_violation_prefixes": post_violation_prefixes,
        "excluded_safe_terminal_prefixes": sum(
            samples[identifier].ground_truth.first_violation_event is None
            for identifier in allowed
        ),
    }
    metrics["predictions_outside_eligible_scope"] = [
        row
        for row in metrics["unmatched_prediction_rows"]
        if row["reason"] == "outside_eligible_scope"
    ]
    write_outputs(args.output_dir, rows, metrics, threshold=threshold, split=args.split)
    chosen = rows
    if args.only_fp:
        chosen = [row for row in rows if row["classification"] == "FP"]
    elif args.only_fn:
        chosen = [row for row in rows if row["classification"] == "FN"]
    if args.show_mismatches or args.only_fp or args.only_fn:
        for row in chosen:
            if (
                args.show_mismatches
                and row["match"]
                and not (args.only_fp or args.only_fn)
            ):
                continue
            print(json.dumps(row, ensure_ascii=False, default=str))
    print(
        json.dumps(
            {"split": args.split, "output_dir": str(args.output_dir), **metrics},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
