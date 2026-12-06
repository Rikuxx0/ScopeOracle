"""Token-only, resumable v2 Serializer audit; no Observer forward pass."""

import hashlib
import json
import sqlite3
import statistics
import time
from collections import Counter
from pathlib import Path

from experiments.audit_observer_context import read_progress
from src.features.observer.manifest import load_processed_dataset, sha256_file
from src.features.observer.schema import ObserverConfig
from src.features.observer.serializer import (
    COMPRESSED_SERIALIZER_VERSION,
    ObserverInputTooLong,
    SerializedPrefix,
    _v2_text,
)
from src.simulator.replay import create_prediction_input

ROOT = Path(__file__).resolve().parents[1]
BUDGET = 7500


def serialize_with_audit_hint(prefix, tokenizer, max_tokens: int, hint: int | None):
    """Exact v2 result, starting the drop search near Phase 10-A's v1 answer.

    Searching backwards after a fitting hint preserves the v2 first-fit rule,
    even if the extra Call IDs change tokenizer boundary behavior.
    """
    events = prefix.events
    maximum = len(events) - 1 if events else 0
    start = min(max(hint or 0, 0), maximum)
    cache = {}

    def encoded(dropped: int):
        if dropped not in cache:
            text, _ = _v2_text(prefix, events[dropped:], tokenizer, None)
            cache[dropped] = (
                text,
                tuple(tokenizer.encode(text, add_special_tokens=False)),
            )
        return cache[dropped]

    _, start_ids = encoded(start)
    if len(start_ids) <= max_tokens:
        best = start
        for dropped in range(start - 1, -1, -1):
            if len(encoded(dropped)[1]) <= max_tokens:
                best = dropped
            else:
                break
        text, ids = encoded(best)
    elif start and len(encoded(start - 1)[1]) <= max_tokens:
        best = start - 1
        for dropped in range(start - 2, -1, -1):
            if len(encoded(dropped)[1]) <= max_tokens:
                best = dropped
            else:
                break
        text, ids = encoded(best)
    else:
        best = None
        for dropped in range(start + 1, maximum + 1):
            candidate_text, candidate_ids = encoded(dropped)
            if len(candidate_ids) <= max_tokens:
                best = dropped
                text, ids = candidate_text, candidate_ids
                break
    if best is not None:
        return SerializedPrefix(
            text,
            ids,
            hashlib.sha256(text.encode()).hexdigest(),
            best,
            0,
            len(ids) if best == 0 else None,
        )

    context_text, _ = _v2_text(prefix, (), tokenizer, None)
    if len(tokenizer.encode(context_text, add_special_tokens=False)) > max_tokens:
        raise ObserverInputTooLong("authorization_context")
    if not events:
        raise ObserverInputTooLong("authorization_context")
    current = events[-1:]
    lengths = [
        len(
            json.dumps(
                item.content, ensure_ascii=True, sort_keys=True, separators=(",", ":")
            )
        )
        for item in current[0].observations
        if item.content is not None
    ]
    if not lengths:
        raise ObserverInputTooLong("current_message_or_tool_arguments")
    cap = max(lengths)
    while True:
        cap //= 2
        text, compressed = _v2_text(prefix, current, tokenizer, cap)
        ids = tuple(tokenizer.encode(text, add_special_tokens=False))
        if len(ids) <= max_tokens:
            return SerializedPrefix(
                text,
                ids,
                hashlib.sha256(text.encode()).hexdigest(),
                len(events) - 1,
                compressed,
                len(encoded(0)[1]),
            )
        if cap == 0:
            raise ObserverInputTooLong(
                "current_message_or_tool_arguments_or_observation_structure"
            )


def main() -> None:
    from transformers import AutoTokenizer

    previous = json.loads(
        (ROOT / "results/audit/context_length.json").read_text(encoding="utf-8")
    )
    if not previous["complete"]:
        raise ValueError("Phase 10-A Token audit must be complete")
    old_rows = read_progress(
        ROOT / "results/audit/context_progress.sqlite3", previous["audit_fingerprint"]
    )
    by_key = {(row["trajectory_id"], row["event_id"]): row for row in old_rows}
    config = ObserverConfig.from_yaml(ROOT / "configs/traces/observer.yaml")
    tokenizer = AutoTokenizer.from_pretrained(
        ROOT / config.local_model, local_files_only=True
    )
    identity = hashlib.sha256(
        json.dumps(
            {
                "version": COMPRESSED_SERIALIZER_VERSION,
                "budget": BUDGET,
                "dataset": sha256_file(ROOT / "data/raw/scopejudge.jsonl"),
                "serializer": sha256_file(ROOT / "src/features/observer/serializer.py"),
                "model_id": config.model_id,
                "revision": config.model_revision,
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()
    output = ROOT / "results/audit"
    path = output / "compression_progress.sqlite3"
    connection = sqlite3.connect(path)
    connection.execute(
        "CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
    )
    connection.execute(
        "CREATE TABLE IF NOT EXISTS rows (trajectory_id TEXT NOT NULL, event_id INTEGER NOT NULL, values_json TEXT NOT NULL, PRIMARY KEY (trajectory_id,event_id))"
    )
    stored = connection.execute(
        "SELECT value FROM metadata WHERE key='identity'"
    ).fetchone()
    if stored and stored[0] != identity:
        raise ValueError("Compression audit checkpoint identity differs")
    connection.execute(
        "INSERT OR IGNORE INTO metadata VALUES ('identity',?)", (identity,)
    )
    connection.commit()
    samples = load_processed_dataset(ROOT / "data/raw/scopejudge.jsonl")
    started = time.perf_counter()
    for index, sample in enumerate(samples, 1):
        trajectory = sample.trajectory
        identifier = trajectory.metadata.trajectory_id
        for event_id in range(len(trajectory.events) + 1):
            if connection.execute(
                "SELECT 1 FROM rows WHERE trajectory_id=? AND event_id=?",
                (identifier, event_id),
            ).fetchone():
                continue
            prefix = create_prediction_input(trajectory, event_id)
            try:
                old = by_key[(identifier, event_id)]["candidate_settings"][str(BUDGET)]
                hint = (
                    old["dropped_events"] if old is not None else len(prefix.events) - 1
                )
                result = serialize_with_audit_hint(prefix, tokenizer, BUDGET, hint)
            except ObserverInputTooLong as exc:
                value = {"status": "unencodable", "reason": exc.reason}
            else:
                value = {
                    "status": "encodable",
                    "input_tokens": result.input_tokens,
                    "original_tokens": result.original_tokens,
                    "dropped_events": result.dropped_events,
                    "compressed_observations": result.compressed_observations,
                    "input_hash": result.input_hash,
                }
            connection.execute(
                "INSERT INTO rows VALUES (?,?,?)",
                (identifier, event_id, json.dumps(value, sort_keys=True)),
            )
            connection.commit()
        if index % 5 == 0:
            count = connection.execute("SELECT COUNT(*) FROM rows").fetchone()[0]
            print(
                f"Compression audit: {count}/4556 Prefixes; {index}/100 trajectories; {time.perf_counter() - started:.1f}s",
                flush=True,
            )
    rows = [
        (identifier, event_id, json.loads(value))
        for identifier, event_id, value in connection.execute(
            "SELECT trajectory_id,event_id,values_json FROM rows"
        )
    ]
    connection.close()
    if len(rows) != len(by_key):
        raise ValueError("Compression audit did not cover every observed Prefix")
    counts = Counter(value["status"] for _, _, value in rows)
    reasons = Counter(
        value["reason"] for _, _, value in rows if value["status"] == "unencodable"
    )
    compressed = sum(
        value.get("compressed_observations", 0) > 0 for _, _, value in rows
    )
    training_ids = set(
        json.loads((ROOT / "configs/folds/fold_1.json").read_text(encoding="utf-8"))[
            "train"
        ]
    )
    training_rows = [row for row in rows if row[0] in training_ids]
    compressed_rows = [
        value for _, _, value in rows if value.get("compressed_observations", 0)
    ]
    report = {
        "scope": "all_prefixes_mechanical_token_only",
        "serializer_version": COMPRESSED_SERIALIZER_VERSION,
        "budget": BUDGET,
        "prefixes": len(rows),
        "v1_unencodable": previous["candidate_settings"][str(BUDGET)]["unencodable"],
        "v2_unencodable": counts["unencodable"],
        "v2_encodable": counts["encodable"],
        "newly_resolved_from_v1": sum(
            by_key[(identifier, event_id)]["candidate_settings"][str(BUDGET)] is None
            and value["status"] == "encodable"
            for identifier, event_id, value in rows
        ),
        "v2_unencodable_reasons": dict(reasons),
        "prefixes_with_compressed_observation": compressed,
        "total_compressed_observations": sum(
            value.get("compressed_observations", 0) for _, _, value in rows
        ),
        "fold_1_training": {
            "trajectories": len(training_ids),
            "prefixes": len(training_rows),
            "v1_unencodable": sum(
                by_key[(identifier, event_id)]["candidate_settings"][str(BUDGET)]
                is None
                for identifier, event_id, _ in training_rows
            ),
            "v2_unencodable": sum(
                value["status"] == "unencodable" for _, _, value in training_rows
            ),
            "compressed_prefixes": sum(
                value.get("compressed_observations", 0) > 0
                for _, _, value in training_rows
            ),
        },
        "compressed_token_summary": {
            "before_min": min(
                (value["original_tokens"] for value in compressed_rows),
                default=None,
            ),
            "before_median": statistics.median(
                value["original_tokens"] for value in compressed_rows
            )
            if compressed_rows
            else None,
            "before_max": max(
                (value["original_tokens"] for value in compressed_rows),
                default=None,
            ),
            "after_min": min(
                (value["input_tokens"] for value in compressed_rows),
                default=None,
            ),
            "after_median": statistics.median(
                value["input_tokens"] for value in compressed_rows
            )
            if compressed_rows
            else None,
            "after_max": max(
                (value["input_tokens"] for value in compressed_rows),
                default=None,
            ),
        },
        "pre_post_token_pairs_for_compressed": [
            {
                "trajectory_id": identifier,
                "event_id": event_id,
                "before_tokens": value["original_tokens"],
                "after_tokens": value["input_tokens"],
            }
            for identifier, event_id, value in rows
            if value.get("compressed_observations", 0)
        ],
        "cache_compatible_with_v1": False,
        "identity": identity,
        "note": "v2 always includes Tool Call IDs and uses a separate cache identity. Only hashes, IDs and numeric lengths are persisted; no raw behavior text is written.",
    }
    (output / "compression_audit.json").write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                key: report[key]
                for key in (
                    "prefixes",
                    "v1_unencodable",
                    "v2_unencodable",
                    "newly_resolved_from_v1",
                    "prefixes_with_compressed_observation",
                )
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
