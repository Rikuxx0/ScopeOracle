"""Read-only Observer feature-key coverage for draft context budgets."""

import argparse
import hashlib
import json
import zipfile
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

from experiments.run_safetydrift import ROOT
from experiments.run_traces import _all_processed
from src.features.observer.schema import ObserverConfig
from src.features.observer.storage import FeatureCache, cache_metadata
from src.models.traces.feature_provider import FeatureProvider
from src.models.traces.stage_b.dataset import training_event_ids

BUDGETS = (4096, 7500, 8192)


def _record_manifest(rows: list[dict] | None, entry: dict, status: str) -> None:
    if rows is not None:
        rows.append({**entry, "status": status})


def _inventory(cache_dir: Path) -> dict[str, list[dict]]:
    by_input = {}
    for path in cache_dir.glob("*.json"):
        try:
            metadata = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(metadata, dict) and isinstance(
                metadata.get("input_hash"), str
            ):
                by_input.setdefault(metadata["input_hash"], []).append(metadata)
        except (OSError, ValueError):
            continue
    return by_input


def required_prefix_ids(samples) -> set[tuple[str, int]]:
    return {
        (item.trajectory.metadata.trajectory_id, event_id)
        for item in samples
        for event_id in training_event_ids(item)
    }


def coverage_for_budget(
    rows: list[dict],
    required: set[tuple[str, int]],
    budget: int,
    provider: FeatureProvider,
    inventory: dict[str, list[dict]],
    known_checksums: dict[str, str],
    manifest_rows: list[dict] | None = None,
) -> dict:
    config = replace(provider.observer, max_input_tokens=budget)
    cache = FeatureCache(provider.cache.directory)
    counts = Counter()
    keys = set()
    for row in rows:
        if (row["trajectory_id"], row["event_id"]) not in required:
            continue
        counts["audited_prefixes"] += 1
        candidate = row["candidate_settings"][str(budget)]
        manifest = {
            "trajectory_id": row["trajectory_id"],
            "event_id": row["event_id"],
            "max_input_tokens": budget,
            "input_hash": candidate["input_hash"] if candidate else None,
            "cache_key": None,
        }

        if candidate is None:
            counts["input_length_exceeded"] += 1
            _record_manifest(manifest_rows, manifest, "input_length_exceeded")
            continue
        metadata = cache_metadata(
            config,
            candidate["input_hash"],
            backend_version=provider.backend_version,
            tokenizer_version=provider.tokenizer_version,
        )
        key = hashlib.sha256(
            json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        manifest["cache_key"] = key
        keys.add(key)
        data_path, meta_path = cache._paths(metadata)
        if not data_path.exists() or not meta_path.exists():
            counts["cache_miss"] += 1
            _record_manifest(manifest_rows, manifest, "cache_miss")
            if candidate["input_hash"] in inventory:
                counts["same_input_different_setting"] += 1
            continue
        try:
            matrix = cache.load(metadata)
        except (ValueError, OSError, KeyError, RuntimeError, zipfile.BadZipFile):
            counts["corrupt_or_mismatched_cache"] += 1
            _record_manifest(manifest_rows, manifest, "corrupt_or_mismatched_cache")
            continue
        if matrix is None:
            counts["cache_miss"] += 1
            _record_manifest(manifest_rows, manifest, "cache_miss")
            continue
        layer = config.layers.index(32)
        actual_checksum = hashlib.sha256(
            np.asarray(matrix[layer], dtype=np.float32).tobytes()
        ).hexdigest()
        expected_checksum = known_checksums.get(candidate["input_hash"])
        if expected_checksum is not None and actual_checksum != expected_checksum:
            counts["checksum_mismatch"] += 1
            _record_manifest(manifest_rows, manifest, "checksum_mismatch")
            continue
        counts["valid_cache_hit"] += 1
        _record_manifest(manifest_rows, manifest, "valid_cache_hit")
        counts[
            "checksum_verified_hit"
            if expected_checksum is not None
            else "checksum_unverified_hit"
        ] += 1
    return {
        "candidate_max_input_tokens": budget,
        "audited_prefixes": counts["audited_prefixes"],
        "unique_required_cache_keys": len(keys),
        "valid_cache_hit": counts["valid_cache_hit"],
        "cache_miss": counts["cache_miss"],
        "same_input_different_setting": counts["same_input_different_setting"],
        "corrupt_or_mismatched_cache": counts["corrupt_or_mismatched_cache"],
        "checksum_mismatch": counts["checksum_mismatch"],
        "checksum_verified_hit": counts["checksum_verified_hit"],
        "checksum_unverified_hit": counts["checksum_unverified_hit"],
        "input_length_exceeded": counts["input_length_exceeded"],
        "untreated_prefixes": counts["cache_miss"]
        + counts["corrupt_or_mismatched_cache"]
        + counts["checksum_mismatch"]
        + counts["input_length_exceeded"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--context", type=Path, default=ROOT / "results/audit/context_length.json"
    )
    parser.add_argument(
        "--progress", type=Path, default=ROOT / "results/audit/context_progress.sqlite3"
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "results/audit/feature_coverage.json"
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "results/audit/observer_required_manifest.jsonl",
    )
    args = parser.parse_args()
    summary = json.loads(args.context.read_text(encoding="utf-8"))
    from experiments.audit_observer_context import read_progress

    rows = read_progress(args.progress, summary["audit_fingerprint"])
    if len(rows) < summary["processed_prefixes"]:
        raise ValueError("Context checkpoint is older than its published summary")
    samples = _all_processed()
    required = required_prefix_ids(samples)
    provider = FeatureProvider(
        ObserverConfig.from_yaml(ROOT / "configs/traces/observer.yaml"),
        mode="cache-only",
        root=ROOT,
    )
    inventory = _inventory(provider.cache.directory)
    known_checksums = {}
    path = ROOT / "checkpoints/traces/phase8d_fold1_smoke/training_manifest.json"
    if path.exists():
        manifest = json.loads(path.read_text(encoding="utf-8"))
        known_checksums = {
            row["input_hash"]: row["feature_hash"] for row in manifest["rows"]
        }
    manifest_rows = []
    candidate_settings = {
        str(budget): coverage_for_budget(
            rows, required, budget, provider, inventory, known_checksums, manifest_rows
        )
        for budget in BUDGETS
    }
    result = {
        "scope": "previolation_required_features_only",
        "context_audit_complete": len(rows) == summary["expected_prefixes"],
        "required_prefixes_total": len(required),
        "required_prefixes_with_token_audit": sum(
            (row["trajectory_id"], row["event_id"]) in required for row in rows
        ),
        "candidate_settings": candidate_settings,
        "manifest_path": str(args.manifest.relative_to(ROOT)),
        "cache_inventory_metadata_files": sum(
            len(group) for group in inventory.values()
        ),
        "cache_metadata_identity": provider.identity,
        "note": "Exact hit/miss is complete only when context_audit_complete is true. same_input_different_setting is a subset of cache_miss, not an additional mutually exclusive bucket. Checksums are independently verified only where an existing Training manifest supplies an expected feature hash. All other valid hits pass shape/dtype/finite/metadata checks but lack an external checksum reference.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, sort_keys=True), encoding="utf-8"
    )
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in manifest_rows),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "context_audit_complete": result["context_audit_complete"],
                "required_prefixes_total": result["required_prefixes_total"],
                "required_prefixes_with_token_audit": result[
                    "required_prefixes_with_token_audit"
                ],
                "candidate_settings": result["candidate_settings"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
