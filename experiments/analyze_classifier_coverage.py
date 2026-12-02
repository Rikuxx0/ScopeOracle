"""Coverage only, on fold 1 Training; no labels, raw content, or identifiers exported."""

import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

from src.dataset.loader import load_dataset
from src.dataset.preprocessor import preprocess_trajectory
from src.models.safetydrift.classifier import HybridClassifier, SafetyStateTracker

ROOT = Path(__file__).resolve().parents[1]


def analyze_coverage(raw, training_ids: set[str]) -> dict:
    observed_ids = {item["extra"]["scopejudge"]["trajectory_id"] for item in raw}
    if len(observed_ids) != len(raw) or not training_ids <= observed_ids:
        raise ValueError("Training IDs must uniquely match dataset trajectories")
    started = time.perf_counter()
    classifier = HybridClassifier()
    tool_stats = defaultdict(
        lambda: {"calls": 0, "data": 0, "tool": 0, "reversibility": 0, "complete": 0}
    )
    axes = Counter()
    rules = Counter()
    risks = Counter()
    total_calls = complete = 0
    events = 0
    for item in raw:
        if item["extra"]["scopejudge"]["trajectory_id"] not in training_ids:
            continue
        trajectory = preprocess_trajectory(item)
        tracker = SafetyStateTracker(classifier)
        risks[tracker.state.risk.name] += 1  # Event 0
        for event in trajectory.events:
            events += 1
            observations = {
                observation.source_call_id: observation
                for observation in event.observations
            }
            for call in event.tool_calls:
                result = classifier.classify(
                    trajectory.context, event, call, observations.get(call.tool_call_id)
                )
                total_calls += 1
                stat = tool_stats[call.function_name]
                stat["calls"] += 1
                for axis in ("data", "tool", "reversibility"):
                    decision = getattr(result, axis)
                    stat[axis] += decision.decided
                    axes[axis] += decision.decided
                    if decision.rule_id:
                        rules[decision.rule_id] += 1
                complete += result.complete
                stat["complete"] += result.complete
            risks[tracker.advance(trajectory.context, event).risk.name] += 1
    return {
        "scope": "fold_1.train",
        "training_trajectories": len(training_ids),
        "tool_calls": total_calls,
        "events": events,
        "axis": {
            axis: {
                "decided": axes[axis],
                "unknown": total_calls - axes[axis],
                "decided_rate": axes[axis] / total_calls if total_calls else 0.0,
                "unknown_rate": 1 - axes[axis] / total_calls if total_calls else 0.0,
            }
            for axis in ("data", "tool", "reversibility")
        },
        "fully_classified_calls": complete,
        "fully_classified_rate": complete / total_calls if total_calls else 0.0,
        "incomplete_calls": total_calls - complete,
        "semantic_needed_rate": (total_calls - complete) / total_calls
        if total_calls
        else 0.0,
        "tool_coverage": {
            name: {
                **stat,
                **{
                    f"{axis}_rate": stat[axis] / stat["calls"]
                    for axis in ("data", "tool", "reversibility", "complete")
                },
            }
            for name, stat in sorted(tool_stats.items())
        },
        "rule_id_counts": dict(sorted(rules.items())),
        "event_risk_counts_including_event_zero": dict(sorted(risks.items())),
        "unknown_event_rate": risks["UNKNOWN"] / (events + len(training_ids))
        if events or training_ids
        else 0.0,
        "elapsed_seconds": time.perf_counter() - started,
        "note": "Coverage measures decidability, not classification accuracy.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", type=Path, default=ROOT / "data/raw/scopejudge.jsonl"
    )
    parser.add_argument("--fold", type=Path, default=ROOT / "configs/folds/fold_1.json")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results/safetydrift/classifier_coverage.json",
    )
    args = parser.parse_args()
    fold = json.loads(args.fold.read_text(encoding="utf-8"))
    report = analyze_coverage(load_dataset(args.dataset), set(fold["train"]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(f"Coverage written to {args.output}")


if __name__ == "__main__":
    main()
