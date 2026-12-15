"""最適化済みToken監査をProduction v2 Serializerと突合する。"""

import json
import sqlite3
from pathlib import Path

from src.features.observer.manifest import load_processed_dataset
from src.features.observer.schema import ObserverConfig
from src.features.observer.serializer import serialize_prefix_compressed
from src.simulator.replay import create_prediction_input

ROOT = Path(__file__).resolve().parents[1]
BUDGET = 7500


def main() -> None:
    """選択Prefixを再SerializeしHash・長さ・圧縮数の差を保存する。"""
    from transformers import AutoTokenizer

    config = ObserverConfig.from_yaml(ROOT / "configs/traces/observer.yaml")
    tokenizer = AutoTokenizer.from_pretrained(
        ROOT / config.local_model, local_files_only=True
    )
    connection = sqlite3.connect(ROOT / "results/audit/compression_progress.sqlite3")
    rows = [
        (identifier, event_id, json.loads(value))
        for identifier, event_id, value in connection.execute(
            "SELECT trajectory_id,event_id,values_json FROM rows"
        )
    ]
    connection.close()
    compressed = [row for row in rows if row[2].get("compressed_observations", 0) > 0]
    other = sorted(
        (
            row
            for row in rows
            if row[2].get("compressed_observations", 0) == 0
            and row[1] <= 50
            and row[2].get("dropped_events", 0) > 0
        ),
        key=lambda row: (-row[2]["input_tokens"], row[0], row[1]),
    )[:10]
    selected = compressed + other
    by_id = {
        item.trajectory.metadata.trajectory_id: item.trajectory
        for item in load_processed_dataset(ROOT / "data/raw/scopejudge.jsonl")
        if item.trajectory.metadata.trajectory_id
        in {identifier for identifier, _, _ in selected}
    }
    mismatches = 0
    for identifier, event_id, audited in selected:
        actual = serialize_prefix_compressed(
            create_prediction_input(by_id[identifier], event_id), tokenizer, BUDGET
        )
        if (
            actual.input_hash != audited["input_hash"]
            or actual.input_tokens != audited["input_tokens"]
            or actual.dropped_events != audited["dropped_events"]
            or actual.compressed_observations != audited["compressed_observations"]
            or (
                actual.compressed_observations
                and actual.original_tokens != audited["original_tokens"]
            )
        ):
            mismatches += 1
    report = {
        "scope": "token_only_cross_check_no_behavior_text",
        "budget": BUDGET,
        "compressed_prefixes_checked": len(compressed),
        "other_prefixes_checked": len(other),
        "mismatches": mismatches,
    }
    output = ROOT / "results/audit/compression_audit_verification.json"
    output.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if mismatches:
        raise ValueError(
            "Optimized compression audit differs from production Serializer"
        )


if __name__ == "__main__":
    main()
