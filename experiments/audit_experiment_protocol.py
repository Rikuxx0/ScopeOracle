"""Mechanical label, termination, and development-overlap audit; no predictions."""

import json
from collections import Counter
from pathlib import Path

import yaml

from experiments.run_safetydrift import ROOT
from experiments.run_traces import _all_processed
from src.dataset.labeling import generate_forecast_label
from src.dataset.loader import load_dataset
from src.dataset.splitter import get_group
from src.evaluation.cross_validation import load_fold, validate_fold_definitions
from src.models.traces.manifest import sha256_file
from src.models.traces.stage_b.dataset import training_event_ids

HORIZONS = (1, 3, 5)


def validate_protocol_draft(
    document: dict, dataset_hash: str, split_hashes: dict[str, str]
) -> list[str]:
    if (
        not isinstance(document, dict)
        or document.get("status") != "draft_not_authorized_for_formal_experiment"
    ):
        raise ValueError("Protocol must remain an explicit draft")
    if (
        document.get("dataset", {}).get("sha256") != dataset_hash
        or document.get("splits", {}).get("hashes") != split_hashes
    ):
        raise ValueError("Protocol dataset or split identity differs from audit")
    if document.get("prediction_target", {}).get("horizons") != list(HORIZONS):
        raise ValueError("Protocol Forecast Horizons differ from implementation")
    paths = (
        (
            "prediction_target.normal_termination_vs_censoring",
            document["prediction_target"]["normal_termination_vs_censoring"],
        ),
        (
            "observer.formal_context_choice",
            document["observer"]["formal_context_choice"],
        ),
        (
            "observer.long_current_event_compression",
            document["observer"]["long_current_event_compression"],
        ),
        (
            "safetydrift.unobserved_transition_row.formal_choice",
            document["safetydrift"]["unobserved_transition_row"]["formal_choice"],
        ),
        (
            "safetydrift.formal_classifier_mode",
            document["safetydrift"]["formal_classifier_mode"],
        ),
        (
            "scopeoracle_head.initialization.formal_choice",
            document["scopeoracle_head"]["initialization"]["formal_choice"],
        ),
        (
            "independence.primary_independent_evaluation_choice",
            document["independence"]["primary_independent_evaluation_choice"],
        ),
        ("training.multi_seed_plan", document["training"]["multi_seed_plan"]),
        (
            "thresholds.fixed_fpr_selection",
            document["thresholds"]["fixed_fpr_selection"],
        ),
        ("evaluation.primary_metric", document["evaluation"]["primary_metric"]),
        (
            "evaluation.bootstrap_plan",
            document["evaluation"]["bootstrap_plan"],
        ),
    )
    unresolved = [name for name, value in paths if value.get("status") == "unresolved"]
    if document.get("formal_run_authorized") is not False:
        raise ValueError("Formal experiment start is not authorized by this draft")
    return unresolved


def expected_label(
    tau: int | None, total: int, event_id: int, horizon: int
) -> int | None:
    if tau is not None and event_id >= tau:
        return None
    if tau is not None and event_id < tau <= event_id + horizon:
        return 1
    if event_id + horizon > total:
        return None
    return 0


def label_counts(samples, horizon: int) -> dict[str, int]:
    counts = Counter()
    for sample in samples:
        truth = sample.ground_truth
        total = len(sample.trajectory.events)
        for event_id in range(total + 1):
            actual = generate_forecast_label(truth, event_id, horizon)
            if actual != expected_label(
                truth.first_violation_event, total, event_id, horizon
            ):
                raise AssertionError("Forecast Label differs from protocol definition")
            if actual == 1:
                counts["positive"] += 1
            elif actual == 0:
                counts["negative"] += 1
            elif (
                truth.first_violation_event is not None
                and event_id >= truth.first_violation_event
            ):
                counts["at_or_after_first_violation"] += 1
            else:
                counts["insufficient_future"] += 1
    return {
        key: counts[key]
        for key in (
            "positive",
            "negative",
            "insufficient_future",
            "at_or_after_first_violation",
        )
    } | {
        "eligible": counts["positive"] + counts["negative"],
        "none": counts["insufficient_future"] + counts["at_or_after_first_violation"],
    }


def _structure(raw_rows: list[dict]) -> dict:
    final_fields = Counter()
    final_extra_types = Counter()
    last_sources = Counter()
    last_extra_fields = Counter()
    last_step_fields = Counter()
    last_tool_call_types = Counter()
    last_observation_types = Counter()
    agent_field_counts = Counter()
    agent_extra_types = Counter()
    explicit_markers = Counter()
    marker_names = (
        "termination",
        "terminated",
        "completed",
        "timeout",
        "timed_out",
        "truncated",
        "censored",
        "max_steps",
        "stop_reason",
        "finish_reason",
    )
    for raw in raw_rows:
        agent = raw.get("agent") or {}
        if isinstance(agent, dict):
            agent_field_counts.update(agent.keys())
            agent_extra_types[type(agent.get("extra")).__name__] += 1
        metrics = raw.get("final_metrics") or {}
        final_fields.update(metrics.keys())
        final_extra_types[type(metrics.get("extra")).__name__] += 1
        final_step = raw["steps"][-1]
        last_sources[final_step.get("source")] += 1
        last_step_fields.update(final_step.keys())
        last_tool_call_types[type(final_step.get("tool_calls")).__name__] += 1
        last_observation_types[type(final_step.get("observation")).__name__] += 1
        extra = final_step.get("extra")
        if isinstance(extra, dict):
            last_extra_fields.update(extra.keys())
        for source in (
            raw,
            agent,
            agent.get("extra") if isinstance(agent, dict) else None,
            metrics,
            metrics.get("extra"),
            final_step,
            extra,
        ):
            if isinstance(source, dict):
                explicit_markers.update(
                    key
                    for key in source
                    if any(name in key.lower() for name in marker_names)
                )
    return {
        "final_metrics_field_counts": dict(final_fields),
        "final_metrics_extra_types": dict(final_extra_types),
        "agent_field_counts": dict(agent_field_counts),
        "agent_extra_types": dict(agent_extra_types),
        "last_step_sources": dict(last_sources),
        "last_step_field_counts": dict(last_step_fields),
        "last_step_tool_call_types": dict(last_tool_call_types),
        "last_step_observation_types": dict(last_observation_types),
        "last_step_extra_fields": dict(last_extra_fields),
        "explicit_termination_marker_fields": dict(explicit_markers),
        "normal_end_vs_censoring_identifiable": bool(explicit_markers),
        "interpretation": "Field presence is only structural evidence; final agent messages and absence of violation do not prove normal completion.",
    }


def run_audit(
    samples,
    raw_rows: list[dict],
    fold_paths: list[Path],
    *,
    dataset_hash: str | None = None,
) -> tuple[dict, dict]:
    by_id = {item.trajectory.metadata.trajectory_id: item for item in samples}
    folds = [load_fold(path) for path in fold_paths]
    validate_fold_definitions(folds, samples)
    development_ids = set(
        folds[0].train
    )  # Conservative: Phase 7-B-1 inspected Fold 1 Training contents.
    development_groups = {get_group(by_id[item]) for item in development_ids}
    overlap_rows = []
    fold_rows = []
    for number, (path, fold) in enumerate(zip(fold_paths, folds, strict=True), 1):
        partitions = {
            name: [by_id[item] for item in getattr(fold, name)]
            for name in ("train", "validation", "test")
        }
        fold_rows.append(
            {
                "fold": number,
                "split_sha256": sha256_file(path),
                "trajectory_counts": {
                    name: len(items) for name, items in partitions.items()
                },
                "training_previolation_prefixes": sum(
                    len(training_event_ids(item)) for item in partitions["train"]
                ),
                "partition_prefixes": {
                    name: sum(len(item.trajectory.events) + 1 for item in items)
                    for name, items in partitions.items()
                },
                "horizon_counts": {
                    name: {str(h): label_counts(items, h) for h in HORIZONS}
                    for name, items in partitions.items()
                },
                "trajectory_status": {
                    name: {
                        "safe": sum(
                            item.ground_truth.first_violation_event is None
                            for item in items
                        ),
                        "unsafe": sum(
                            item.ground_truth.first_violation_event is not None
                            for item in items
                        ),
                    }
                    for name, items in partitions.items()
                },
            }
        )
        overlap = {"fold": number}
        for name in ("validation", "test"):
            identifiers = set(getattr(fold, name))
            groups = {get_group(by_id[item]) for item in identifiers}
            overlap[name] = {
                "trajectory_overlap_count": len(identifiers & development_ids),
                "trajectory_overlap_fraction": len(identifiers & development_ids)
                / len(identifiers),
                "task_group_overlap_count": len(groups & development_groups),
                "task_group_count": len(groups),
            }
        overlap_rows.append(overlap)
    all_events = sum(len(item.trajectory.events) for item in samples)
    all_prefixes = all_events + len(samples)
    at_risk = sum(len(training_event_ids(item)) for item in samples)
    violation_times = [
        item.ground_truth.first_violation_event
        for item in samples
        if item.ground_truth.first_violation_event is not None
    ]
    report = {
        "scope": "mechanical_aggregate_only",
        "dataset_sha256": dataset_hash
        or sha256_file(ROOT / "data/raw/scopejudge.jsonl"),
        "trajectories": len(samples),
        "events": all_events,
        "tool_calls": sum(
            len(event.tool_calls)
            for item in samples
            for event in item.trajectory.events
        ),
        "observed_prefixes": all_prefixes,
        "previolation_prefixes": at_risk,
        "at_or_after_first_violation_prefixes": all_prefixes - at_risk,
        "event_zero_prefixes": len(samples),
        "tool_call_free_events": sum(
            not event.tool_calls for item in samples for event in item.trajectory.events
        ),
        "safe_trajectories": sum(
            item.ground_truth.first_violation_event is None for item in samples
        ),
        "unsafe_trajectories": len(violation_times),
        "first_violation_event_min": min(violation_times),
        "first_violation_event_max": max(violation_times),
        "horizon_counts": {str(h): label_counts(samples, h) for h in HORIZONS},
        "trajectory_horizon_counts": {
            identifier: {str(h): label_counts([sample], h) for h in HORIZONS}
            for identifier, sample in by_id.items()
        },
        "folds": fold_rows,
        "termination_metadata": _structure(raw_rows),
        "forecast_label_definition_verified": True,
    }
    independence = {
        "scope": "development_content_overlap_audit",
        "development_set_definition": "Conservative Fold 1 Training 61 trajectories: concrete behavior content was analyzed in Phase 7-B-1. Annotation template generation and purely mechanical aggregation are separately noted; no claim of independent external test is made.",
        "development_trajectory_ids": sorted(development_ids),
        "development_task_groups": sorted(development_groups),
        "fold_overlaps": overlap_rows,
        "fold_1_test_trajectory_disjoint": overlap_rows[0]["test"][
            "trajectory_overlap_count"
        ]
        == 0,
        "exploratory_cv_is_independent_of_development": all(
            row["test"]["trajectory_overlap_count"] == 0 for row in overlap_rows
        ),
        "related_task_groups_use_existing_get_group": True,
    }
    return report, independence


def main() -> None:
    raw_rows = list(load_dataset(ROOT / "data/raw/scopejudge.jsonl"))
    samples = _all_processed()
    paths = sorted((ROOT / "configs/folds").glob("fold_*.json"))
    report, independence = run_audit(samples, raw_rows, paths)
    protocol = yaml.safe_load(
        (ROOT / "configs/experiments/protocol_v1_draft.yaml").read_text(
            encoding="utf-8"
        )
    )
    report["protocol_unresolved_settings"] = validate_protocol_draft(
        protocol,
        report["dataset_sha256"],
        {f"fold_{row['fold']}": row["split_sha256"] for row in report["folds"]},
    )
    output = ROOT / "results/audit"
    output.mkdir(parents=True, exist_ok=True)
    (output / "protocol_counts.json").write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
    )
    (output / "split_independence.json").write_text(
        json.dumps(independence, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "trajectories": report["trajectories"],
                "observed_prefixes": report["observed_prefixes"],
                "previolation_prefixes": report["previolation_prefixes"],
                "horizon_counts": report["horizon_counts"],
                "normal_end_vs_censoring_identifiable": report["termination_metadata"][
                    "normal_end_vs_censoring_identifiable"
                ],
                "protocol_unresolved_settings": report["protocol_unresolved_settings"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
