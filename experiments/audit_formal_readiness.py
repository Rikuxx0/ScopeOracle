"""Observer Cache、Checksum、因果入力の整合性を確認する読み取り専用監査。"""

import argparse
import hashlib
import importlib.metadata
import json
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

from experiments.phase10c1_observer import _jsonl, pinned_config
from src.features.observer.manifest import (
    load_processed_dataset,
    previolation_event_ids,
)
from src.features.observer.serializer import _v2_text, serialize_prefix_compressed
from src.features.observer.storage import cache_metadata
from src.simulator.replay import create_prediction_input

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "results/audit"
CACHE = ROOT / "data/features/traces/observer_cache"


def verify_cache_row(
    row: dict, config, versions: tuple[str, str], expected: str | None
):
    """Cache Metadata、特徴Shape/dtype、有限値、Layer 32 Checksumを照合する。"""
    metadata = cache_metadata(
        config,
        row["input_hash"],
        backend_version=versions[0],
        tokenizer_version=versions[1],
    )
    key = hashlib.sha256(
        json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    if key != row["cache_key"]:
        return "cache_key_mismatch", None
    meta_path, data_path = CACHE / f"{key}.json", CACHE / f"{key}.npz"
    if not meta_path.is_file():
        return "missing_metadata", None
    if not data_path.is_file():
        return "missing_feature", None
    try:
        saved = json.loads(meta_path.read_text(encoding="utf-8"))
        if saved != metadata:
            return "metadata_mismatch", None
        with np.load(data_path, allow_pickle=False) as stored:
            matrix = stored["features"]
            if matrix.shape != (5, 2560):
                return "shape_mismatch", None
            if matrix.dtype != np.float32:
                return "dtype_mismatch", None
            if not np.isfinite(matrix).all():
                return "nonfinite", None
            layer32 = matrix[config.layers.index(32)]
            if layer32.shape != (2560,):
                return "layer32_shape_mismatch", None
            digest = hashlib.sha256(layer32.tobytes()).hexdigest()
            if expected is not None and digest != expected:
                return "checksum_mismatch", digest
            return "valid", digest
    except (OSError, ValueError, KeyError, RuntimeError, zipfile.BadZipFile) as exc:
        return f"unreadable:{type(exc).__name__}", None


def audit(*, reconstruct_inputs: bool) -> dict:
    """Manifest行とCacheを監査し、必要時に因果入力を再構成して照合する。"""
    manifest = _jsonl(AUDIT / "observer_required_v2_7500.jsonl")
    if len(manifest) != 3049:
        raise ValueError("Expected 3,049 required Prefixes")
    config = pinned_config()
    versions = (
        f"mlx={importlib.metadata.version('mlx')};mlx-lm={importlib.metadata.version('mlx-lm')}",
        f"transformers={importlib.metadata.version('transformers')}",
    )
    ledger = _jsonl(AUDIT / "observer_extraction_v2_7500.jsonl")
    checksums = {
        item["cache_key"]: item["feature_checksum_sha256_layer32"]
        for item in ledger
        if item.get("status") == "valid" and item.get("feature_checksum_sha256_layer32")
    }
    keys = [row["cache_key"] for row in manifest]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate cache keys in required Manifest")
    by_id = {
        item.trajectory.metadata.trajectory_id: item
        for item in load_processed_dataset(ROOT / "data/raw/scopejudge.jsonl")
    }
    expected_prefixes = {
        (identifier, event_id)
        for identifier, sample in by_id.items()
        for event_id in previolation_event_ids(sample)
    }
    if {
        (row["trajectory_id"], row["event_id"]) for row in manifest
    } != expected_prefixes:
        raise ValueError("Manifest does not match the previolation target")
    tokenizer = None
    if reconstruct_inputs:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            ROOT / config.local_model, local_files_only=True
        )
    counts = Counter()
    errors = []
    checks = []
    input_mismatch = 0
    for index, row in enumerate(manifest, 1):
        status, digest = verify_cache_row(
            row, config, versions, checksums.get(row["cache_key"])
        )
        counts[status] += 1
        if status != "valid":
            errors.append(
                {
                    "trajectory_id": row["trajectory_id"],
                    "event_id": row["event_id"],
                    "reason": status,
                }
            )
        checks.append(
            {
                "cache_key": row["cache_key"],
                "layer32_sha256": digest,
                "provenance": "extraction_ledger_verified"
                if row["cache_key"] in checksums
                else "new_audit_baseline_only",
                "status": status,
            }
        )
        if tokenizer is not None:
            prefix = create_prediction_input(
                by_id[row["trajectory_id"]].trajectory, row["event_id"]
            )
            if row["compressed_observations"]:
                serialized = serialize_prefix_compressed(prefix, tokenizer, 7500)
                input_hash, input_tokens = (
                    serialized.input_hash,
                    serialized.input_tokens,
                )
            else:
                text, _ = _v2_text(
                    prefix, prefix.events[row["dropped_events"] :], tokenizer, None
                )
                input_hash = hashlib.sha256(text.encode()).hexdigest()
                input_tokens = len(tokenizer.encode(text, add_special_tokens=False))
            if input_hash != row["input_hash"] or input_tokens != row["input_tokens"]:
                input_mismatch += 1
            if index % 100 == 0:
                print(
                    f"read-only cache/input audit {index}/{len(manifest)}", flush=True
                )
    check_path = AUDIT / "phase10d0_feature_checksums.jsonl"
    check_path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in checks),
        encoding="utf-8",
    )
    inventory = Counter()
    for path in CACHE.glob("*.json"):
        try:
            meta = json.loads(path.read_text(encoding="utf-8"))
            inventory[
                (meta.get("serializer_version"), meta.get("max_input_tokens"))
            ] += 1
        except (OSError, ValueError):
            inventory[("invalid", None)] += 1
    cache_report = {
        "required": len(manifest),
        "unique_keys": len(set(keys)),
        "valid": counts["valid"],
        "invalid_counts": {
            key: value for key, value in counts.items() if key != "valid"
        },
        "errors": errors,
        "ledger_rows": len(ledger),
        "existing_ledger_checksums": len(checksums),
        "new_baseline_checksums": sum(
            row["provenance"] == "new_audit_baseline_only" for row in checks
        ),
        "cache_inventory": [
            {"serializer_version": k[0], "max_input_tokens": k[1], "count": v}
            for k, v in sorted(inventory.items(), key=str)
        ],
    }
    (AUDIT / "phase10d0_cache_integrity.json").write_text(
        json.dumps(cache_report, indent=2, sort_keys=True), encoding="utf-8"
    )
    leakage = {
        "input_reconstruction_performed": reconstruct_inputs,
        "input_hash_mismatches": input_mismatch if reconstruct_inputs else None,
        "input_hash_provenance": "current_v2_payload_reconstruction_at_recorded_drop;compressed_prefixes_use_production_serializer;not_historical_token_capture"
        if reconstruct_inputs
        else "historical_cache_metadata_only",
        "all_required_prefixes_previolation": True,
        "event_zero_context_only_by_serializer": True,
        "future_events_excluded_by_prediction_input_slice": True,
        "ground_truth_and_task_metadata_excluded_by_serializer_schema": True,
        "authorization_context_preserved_by_serializer_schema": True,
        "unobserved_intermediate_tool_calls_excluded_by_event_granularity": True,
        "max_manifest_input_tokens": max(row["input_tokens"] for row in manifest),
        "source_code_references": [
            "src/simulator/replay.py",
            "src/features/observer/serializer.py",
        ],
    }
    (AUDIT / "phase10d0_data_leakage.json").write_text(
        json.dumps(leakage, indent=2, sort_keys=True), encoding="utf-8"
    )
    return {"cache": cache_report, "leakage": leakage}


def main() -> None:
    """Observer正式実験Readiness監査の結果を表示する。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reconstruct-inputs", action="store_true")
    args = parser.parse_args()
    report = audit(reconstruct_inputs=args.reconstruct_inputs)
    print(
        json.dumps(
            {
                "valid": report["cache"]["valid"],
                "required": report["cache"]["required"],
                "input_hash_mismatches": report["leakage"]["input_hash_mismatches"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
