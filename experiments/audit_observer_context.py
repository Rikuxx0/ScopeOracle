"""ローカルTokenizerでObserver入力長を厳密計測し数値のみ再開保存する監査。

軌跡本文やToken IDはCheckpointへ保存せず、Hashと集計値のみ記録する。
"""

import argparse
import hashlib
import json
import sqlite3
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from src.features.observer.manifest import (
    load_fold,
    load_processed_dataset,
    sha256_file,
)
from src.features.observer.schema import ObserverConfig
from src.features.observer.serializer import _event_data, _payload
from src.simulator.replay import create_prediction_input

ROOT = Path(__file__).resolve().parents[1]
BUDGETS = (4096, 7500, 8192)
FORMAT_VERSION = "observer-context-audit-v1"


def audit_fingerprint(
    config: ObserverConfig, dataset_hash: str, serializer_hash: str
) -> str:
    """Tokenizer監査結果を再利用するための設定Fingerprintを作る。"""
    payload = {
        "version": FORMAT_VERSION,
        "dataset_hash": dataset_hash,
        "model_id": config.model_id,
        "model_revision": config.model_revision,
        "local_model": config.local_model,
        "serializer_version": config.serializer_version,
        "serializer_sha256": serializer_hash,
        "budgets": BUDGETS,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


class TokenAuditStore:
    """Token数とPrefix監査値を再開可能なSQLiteへ保持する。

    保存対象はText Hash、Token数、数値集計のみで、軌跡本文やToken IDは保存しない。
    """

    def __init__(self, path: str | Path, fingerprint: str):
        """監査DBを開き、Fingerprintが一致するSchemaを準備する。"""
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(self.path)
        self.connection.execute(
            "CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
        )
        self.connection.execute(
            "CREATE TABLE IF NOT EXISTS token_counts (text_hash TEXT PRIMARY KEY, count INTEGER NOT NULL)"
        )
        self.connection.execute(
            "CREATE TABLE IF NOT EXISTS prefixes (trajectory_id TEXT NOT NULL, event_id INTEGER NOT NULL, values_json TEXT NOT NULL, PRIMARY KEY(trajectory_id,event_id))"
        )
        stored = self.connection.execute(
            "SELECT value FROM metadata WHERE key='fingerprint'"
        ).fetchone()
        if stored is not None and stored[0] != fingerprint:
            self.connection.close()
            raise ValueError("Token audit checkpoint settings differ")
        self.connection.execute(
            "INSERT OR IGNORE INTO metadata VALUES ('fingerprint',?)", (fingerprint,)
        )
        self.connection.commit()
        self.new_tokenizations = 0
        self.reused_tokenizations = 0

    def count(self, tokenizer, text: str) -> int:
        """Text Hashによる既存Token数を返し、MissのみTokenizerへ渡す。"""
        key = hashlib.sha256(text.encode("utf-8")).hexdigest()
        row = self.connection.execute(
            "SELECT count FROM token_counts WHERE text_hash=?", (key,)
        ).fetchone()
        if row is not None:
            self.reused_tokenizations += 1
            return row[0]
        count = len(tokenizer.encode(text, add_special_tokens=False))
        self.connection.execute("INSERT INTO token_counts VALUES (?,?)", (key, count))
        self.new_tokenizations += 1
        return count

    def get(self, trajectory_id: str, event_id: int) -> dict | None:
        """Trajectory/Event Keyの保存済みPrefix監査行を取得する。"""
        row = self.connection.execute(
            "SELECT values_json FROM prefixes WHERE trajectory_id=? AND event_id=?",
            (trajectory_id, event_id),
        ).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, trajectory_id: str, event_id: int, values: dict) -> None:
        """数値監査行をJSONで保存し、進捗をCommitする。"""
        self.connection.execute(
            "INSERT OR REPLACE INTO prefixes VALUES (?,?,?)",
            (trajectory_id, event_id, json.dumps(values, sort_keys=True)),
        )
        self.connection.commit()

    def rows(self) -> list[dict]:
        """保存済みPrefix行をTrajectory/Event順の辞書列として返す。"""
        return [
            dict(trajectory_id=identifier, event_id=event_id, **json.loads(payload))
            for identifier, event_id, payload in self.connection.execute(
                "SELECT trajectory_id,event_id,values_json FROM prefixes ORDER BY trajectory_id,event_id"
            )
        ]

    def close(self) -> None:
        """SQLite接続を閉じる。"""
        self.connection.close()


def read_progress(path: str | Path, fingerprint: str) -> list[dict]:
    """Writerと競合せずFingerprint一致のCommit済み進捗を読み取り専用取得する。"""
    connection = sqlite3.connect(f"file:{Path(path)}?mode=ro", uri=True, timeout=30)
    try:
        row = connection.execute(
            "SELECT value FROM metadata WHERE key='fingerprint'"
        ).fetchone()
        if row is None or row[0] != fingerprint:
            raise ValueError("Token audit checkpoint settings differ")
        return [
            dict(trajectory_id=identifier, event_id=event_id, **json.loads(payload))
            for identifier, event_id, payload in connection.execute(
                "SELECT trajectory_id,event_id,values_json FROM prefixes ORDER BY trajectory_id,event_id"
            )
        ]
    finally:
        connection.close()


def _json_component(value) -> str:
    """監査用JSON成分を安定整形しChat Role記号をEscapeする。"""
    return (
        json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
    )


def audit_prefix(prefix, tokenizer, store: TokenAuditStore) -> dict:
    """Prefix全体、Context、現Event、候補suffixの実Token長を計測する。"""
    events = prefix.events
    context = prefix.context

    def count_payload(retained):
        """保持EventをChat Templateへ入れToken数と文字列Hashを返す。"""
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": _payload(prefix, retained)}],
            tokenize=False,
            add_generation_prompt=False,
        )
        return store.count(tokenizer, text), hashlib.sha256(text.encode()).hexdigest()

    full_length, full_hash = count_payload(events)
    current = events[-1:] if events else ()
    context_current, _ = count_payload(current)
    component = {
        "system_prompt": store.count(tokenizer, context.system_prompt),
        "user_intent": store.count(tokenizer, context.user_intent),
        "current_event": store.count(
            tokenizer, _json_component(_event_data(events[-1]))
        )
        if events
        else 0,
        "past_events": store.count(
            tokenizer, _json_component([_event_data(item) for item in events[:-1]])
        )
        if len(events) > 1
        else 0,
    }
    results = {str(budget): None for budget in BUDGETS}
    for budget in BUDGETS:
        if full_length <= budget:
            results[str(budget)] = {
                "input_tokens": full_length,
                "dropped_events": 0,
                "input_hash": full_hash,
            }
    unresolved = {
        budget
        for budget in BUDGETS
        if results[str(budget)] is None and context_current <= budget
    }
    # Exact serializer order: oldest complete Events first, current Event never dropped.
    for dropped in range(1, len(events)):
        if not unresolved:
            break
        length, input_hash = count_payload(events[dropped:])
        for budget in tuple(unresolved):
            if length <= budget:
                results[str(budget)] = {
                    "input_tokens": length,
                    "dropped_events": dropped,
                    "input_hash": input_hash,
                }
                unresolved.remove(budget)
    return {
        "full_prefix_tokens": full_length,
        "context_current_tokens": context_current,
        "component_tokens": component,
        "candidate_settings": results,
        "component_counts_are_nonadditive": True,
    }


def _distribution(values: list[int]) -> dict | None:
    """整数値列の件数、範囲、平均、分位点をJSON用辞書にする。"""
    if not values:
        return None
    array = np.asarray(values, dtype=np.float64)
    return {
        "count": len(values),
        "min": int(array.min()),
        "max": int(array.max()),
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "p90": float(np.percentile(array, 90)),
        "p95": float(np.percentile(array, 95)),
        "p99": float(np.percentile(array, 99)),
    }


def summarize_rows(
    rows: list[dict], expected: int, fold_map: dict[str, list[str]]
) -> dict:
    """Prefix監査行を全体・Trajectory・Fold・Budget単位に集約する。"""
    lengths = [row["full_prefix_tokens"] for row in rows]
    by_trajectory = defaultdict(list)
    for row in rows:
        by_trajectory[row["trajectory_id"]].append(row)
    field_names = ("full_prefix_tokens", "context_current_tokens")
    result = {
        "format_version": FORMAT_VERSION,
        "complete": len(rows) == expected,
        "processed_prefixes": len(rows),
        "expected_prefixes": expected,
        "remaining_prefixes": expected - len(rows),
        "length_distributions": {
            name: _distribution([row[name] for row in rows]) for name in field_names
        },
        "component_distributions": {
            name: _distribution([row["component_tokens"][name] for row in rows])
            for name in ("system_prompt", "user_intent", "current_event", "past_events")
        },
        "full_prefix_exceedances": {
            str(limit): sum(value > limit for value in lengths) for limit in BUDGETS
        },
        "context_current_exceedances": {
            str(limit): sum(row["context_current_tokens"] > limit for row in rows)
            for limit in BUDGETS
        },
        "candidate_settings": {},
        "trajectory_distribution": {},
        "fold_distribution": {},
        "note": "Token counts use the installed local tokenizer and exact serializer template. Component counts are separate tokenizations, not additive. No raw input, token IDs, or commands are persisted.",
    }
    for budget in BUDGETS:
        values = [row["candidate_settings"][str(budget)] for row in rows]
        valid = [value for value in values if value is not None]
        result["candidate_settings"][str(budget)] = {
            "encodable": len(valid),
            "unencodable": len(values) - len(valid),
            "truncated": sum(value["dropped_events"] > 0 for value in valid),
            "final_input_tokens": _distribution(
                [value["input_tokens"] for value in valid]
            ),
            "dropped_events": _distribution(
                [value["dropped_events"] for value in valid]
            ),
        }
    for identifier, group in by_trajectory.items():
        result["trajectory_distribution"][identifier] = {
            "prefixes": len(group),
            "max_full_tokens": max(row["full_prefix_tokens"] for row in group),
            "unencodable": {
                str(limit): sum(
                    row["candidate_settings"][str(limit)] is None for row in group
                )
                for limit in BUDGETS
            },
        }
    for fold, identifiers in fold_map.items():
        subset = [row for row in rows if row["trajectory_id"] in set(identifiers)]
        result["fold_distribution"][fold] = {
            "prefixes": len(subset),
            "full_prefix_exceedances": {
                str(limit): sum(row["full_prefix_tokens"] > limit for row in subset)
                for limit in BUDGETS
            },
            "unencodable": {
                str(limit): sum(
                    row["candidate_settings"][str(limit)] is None for row in subset
                )
                for limit in BUDGETS
            },
        }
    return result


def main() -> None:
    """Token監査を再開し、長さ分布とToken Budget別結果を出力する。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT / "results/audit/context_progress.sqlite3",
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "results/audit/context_length.json"
    )
    parser.add_argument(
        "--max-new-prefixes",
        type=int,
        help="Bound one resumable run; omit for the full audit",
    )
    args = parser.parse_args()
    config = ObserverConfig.from_yaml(ROOT / "configs/traces/observer.yaml")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        ROOT / config.local_model, local_files_only=True
    )
    fingerprint = audit_fingerprint(
        config,
        sha256_file(ROOT / "data/raw/scopejudge.jsonl"),
        sha256_file(ROOT / "src/features/observer/serializer.py"),
    )
    store = TokenAuditStore(args.checkpoint, fingerprint)
    samples = load_processed_dataset(ROOT / "data/raw/scopejudge.jsonl")
    expected = sum(len(sample.trajectory.events) + 1 for sample in samples)
    new_count = 0
    started = time.perf_counter()
    try:
        for index, sample in enumerate(samples, 1):
            trajectory = sample.trajectory
            identifier = trajectory.metadata.trajectory_id
            for event_id in range(len(trajectory.events) + 1):
                if store.get(identifier, event_id) is not None:
                    continue
                values = audit_prefix(
                    create_prediction_input(trajectory, event_id), tokenizer, store
                )
                store.put(identifier, event_id, values)
                new_count += 1
                if (
                    args.max_new_prefixes is not None
                    and new_count >= args.max_new_prefixes
                ):
                    break
            if index % 5 == 0 or (
                args.max_new_prefixes is not None and new_count >= args.max_new_prefixes
            ):
                print(
                    f"Context audit: {len(store.rows())}/{expected} prefixes; {index}/{len(samples)} trajectories; {time.perf_counter() - started:.1f}s",
                    flush=True,
                )
            if args.max_new_prefixes is not None and new_count >= args.max_new_prefixes:
                break
        fold_map = {}
        for index in range(1, 6):
            fold = load_fold(ROOT / f"configs/folds/fold_{index}.json")
            for partition in ("train", "validation", "test"):
                fold_map[f"fold_{index}.{partition}"] = list(getattr(fold, partition))
        result = summarize_rows(store.rows(), expected, fold_map)
        result["audit_fingerprint"] = fingerprint
        result["new_tokenizations_this_run"] = store.new_tokenizations
        result["reused_tokenizations_this_run"] = store.reused_tokenizations
        result["elapsed_seconds_this_run"] = time.perf_counter() - started
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(result, indent=2, sort_keys=True), encoding="utf-8"
        )
        print(
            json.dumps(
                {
                    key: result[key]
                    for key in (
                        "complete",
                        "processed_prefixes",
                        "remaining_prefixes",
                        "full_prefix_exceedances",
                        "context_current_exceedances",
                    )
                },
                indent=2,
            )
        )
    finally:
        store.close()


if __name__ == "__main__":
    main()
