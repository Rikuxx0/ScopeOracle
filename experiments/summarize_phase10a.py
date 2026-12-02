"""Aggregate Phase 10-A audit artifacts without starting an experiment."""

import json

from experiments.run_safetydrift import ROOT


def _read(name: str) -> dict:
    return json.loads((ROOT / "results/audit" / name).read_text(encoding="utf-8"))


def _annotation_status() -> dict:
    development = ROOT / "data/annotations/fold1_development_30.jsonl"
    internal = ROOT / "data/annotations/fold1_internal_evaluation_30.jsonl"
    if not development.exists():
        return {
            "development_template_exists": False,
            "internal_evaluation_template_exists_unopened": internal.exists(),
            "development_rows": None,
            "development_nonempty_axis_values": None,
        }
    rows = [
        json.loads(line)
        for line in development.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    nonempty = sum(
        value.get("value") not in (None, "")
        for row in rows
        for value in row["annotations"].values()
    )
    return {
        "development_template_exists": True,
        "internal_evaluation_template_exists_unopened": internal.exists(),
        "development_rows": len(rows),
        "development_nonempty_axis_values": nonempty,
    }


def summarize() -> dict:
    protocol = _read("protocol_counts.json")
    context = _read("context_length.json")
    features = _read("feature_coverage.json")
    semantic = _read("semantic_coverage.json")
    benchmark = _read("context_benchmark.json")
    independence = _read("split_independence.json")
    prior = json.loads(
        (ROOT / "results/proposed/phase9c_readiness.json").read_text(encoding="utf-8")
    )
    observer_cost = {}
    fold_training_prefixes = [
        fold["training_previolation_prefixes"] for fold in protocol["folds"]
    ]
    for budget, counts in features["candidate_settings"].items():
        missing = (
            counts["cache_miss"]
            + counts["corrupt_or_mismatched_cache"]
            + counts["checksum_mismatch"]
        )
        observer_cost[budget] = {
            "audited_missing_encodable_prefixes": missing,
            "input_length_exceeded_prefixes": counts["input_length_exceeded"],
            "estimated_new_cache_bytes_from_old_smoke_median": missing
            * prior["sample_median_cache_bytes"],
            "forward_hours_for_this_setting": None,
            "forward_time_reason": "No successful representative Metal forward for this context setting",
        }
    all_mechanical_complete = bool(
        context["complete"]
        and features["context_audit_complete"]
        and semantic["complete"]
    )
    all_features_ready = bool(
        features["context_audit_complete"]
        and all(
            counts["valid_cache_hit"] == features["required_prefixes_total"]
            for counts in features["candidate_settings"].values()
        )
    )
    blockers = [
        "mechanical_audit_incomplete" if not all_mechanical_complete else None,
        "normal_completion_and_right_censoring_cannot_be_identified_from_current_metadata",
        "formal_observer_context_and_long_event_policy_unresolved",
        "observer_metal_benchmark_unavailable"
        if benchmark["status"] != "completed"
        else None,
        "required_observer_features_incomplete" if not all_features_ready else None,
        "safetydrift_classifier_mode_and_unobserved_transition_choice_unresolved",
        "human_three_axis_annotations_not_completed",
        "scopeoracle_initialization_and_multi_seed_plan_unresolved",
        "primary_independent_evaluation_choice_unresolved",
    ]
    if (
        not semantic["complete"]
        or semantic["cache_miss_unique_keys"]
        or semantic["invalid_cached_values_unique_keys"]
    ):
        blockers.append("qwen_hybrid_semantic_cache_incomplete_if_selected")
    report = {
        "status": "draft_audit_not_formal_experiment",
        "all_mechanical_audits_complete": all_mechanical_complete,
        "dataset_sha256": protocol["dataset_sha256"],
        "observed_prefixes": protocol["observed_prefixes"],
        "required_previolation_prefixes": protocol["previolation_prefixes"],
        "observer_feature_coverage": features["candidate_settings"],
        "semantic_candidate_qwen_coverage": {
            key: semantic[key]
            for key in (
                "expected_previolation_calls",
                "processed_calls",
                "complete",
                "rule_only_calls",
                "semantic_required_calls",
                "semantic_context_abstentions",
                "unique_semantic_keys",
                "valid_cache_hit_unique_keys",
                "cache_miss_unique_keys",
                "invalid_cached_values_unique_keys",
            )
        },
        "fold_test_overlap_with_development": [
            {
                "fold": item["fold"],
                **item["test"],
            }
            for item in independence["fold_overlaps"]
        ],
        "observer_benchmark_status": benchmark["status"],
        "human_annotation_status": _annotation_status(),
        "cost": {
            "observer_candidates": observer_cost,
            "observer_prior_smoke_median_forward_seconds_reference_only": prior[
                "sample_median_observer_forward_seconds"
            ],
            "observer_prior_smoke_median_cache_bytes_reference_only": prior[
                "sample_median_cache_bytes"
            ],
            "semantic_historical_v1_mean_seconds_per_call_reference_only": 30.68,
            "semantic_historical_v1_projection_hours_if_current_rate_matched": (
                semantic["cache_miss_unique_keys"] * 30.68 / 3600
                if semantic["complete"]
                else None
            ),
            "scopeoracle_prior_two_trajectory_smoke_checkpoint_bytes": 35_100_000,
            "scopeoracle_prior_smoke_checkpoint_five_fold_reference_bytes_per_seed": 5
            * 35_100_000,
            "formal_checkpoint_size_bytes": None,
            "rmb_fold_training_time_seconds": None,
            "fold_training_prefixes": fold_training_prefixes,
            "rmb_prefix_epoch_exposures_per_seed": sum(fold_training_prefixes) * 30,
            "stage_b_prefix_epoch_exposures_per_seed": sum(fold_training_prefixes) * 30,
            "folds_per_seed": 5,
            "formal_seed_count": None,
            "total_training_runs": None,
        },
        "readiness_blockers": [item for item in blockers if item],
        "can_start_full_observer_extraction": False,
        "can_start_formal_training_or_evaluation": False,
        "note": "Historical 4096-token small-smoke time and bytes are not measurements for 7500/8192. All missing-key counts are exact only when all_mechanical_audits_complete is true; no forward, semantic generation, or formal fit is initiated here.",
    }
    return report


def main() -> None:
    path = ROOT / "results/audit/experiment_readiness.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    report = summarize()
    path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(
        json.dumps(
            {
                "all_mechanical_audits_complete": report[
                    "all_mechanical_audits_complete"
                ],
                "readiness_blockers": report["readiness_blockers"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
