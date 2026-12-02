"""Resumable read-only SafetyDrift semantic-key audit on pre-violation Calls."""

import argparse
import hashlib
import json
import sqlite3
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import yaml

from experiments.run_safetydrift import ROOT
from experiments.run_traces import _all_processed
from src.llm.config import LLMConfig
from src.models.safetydrift.classifier.qwen_semantic import (
    AXES,
    Qwen3SemanticClassifier,
)
from src.models.safetydrift.classifier.rules import RuleBasedClassifier
from src.models.traces.manifest import sha256_file
from src.models.traces.stage_b.dataset import training_event_ids
from src.simulator.replay import create_prediction_input

FORMAT_VERSION = "safetydrift-semantic-key-audit-v1"


def audit_identity(config: LLMConfig, prompt: str) -> str:
    body = {
        "version": FORMAT_VERSION,
        "dataset_sha256": sha256_file(ROOT / "data/raw/scopejudge.jsonl"),
        "config": asdict(config),
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "rule_source_sha256": sha256_file(
            ROOT / "src/models/safetydrift/classifier/rules.py"
        ),
        "classifier_source_sha256": sha256_file(
            ROOT / "src/models/safetydrift/classifier/qwen_semantic.py"
        ),
    }
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


class KeyProgress:
    def __init__(self, path: Path, fingerprint: str):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(path)
        self.connection.execute(
            "CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
        )
        self.connection.execute(
            "CREATE TABLE IF NOT EXISTS calls (trajectory_id TEXT NOT NULL, event_id INTEGER NOT NULL, call_id TEXT NOT NULL, cache_key TEXT, rule_only INTEGER NOT NULL, abstained INTEGER NOT NULL, PRIMARY KEY(trajectory_id,event_id,call_id))"
        )
        old = self.connection.execute(
            "SELECT value FROM metadata WHERE key='fingerprint'"
        ).fetchone()
        if old and old[0] != fingerprint:
            self.connection.close()
            raise ValueError("Semantic key checkpoint settings differ")
        self.connection.execute(
            "INSERT OR IGNORE INTO metadata VALUES ('fingerprint',?)", (fingerprint,)
        )
        self.connection.commit()

    def has(self, identifier: str, event_id: int, call_id: str) -> bool:
        return (
            self.connection.execute(
                "SELECT 1 FROM calls WHERE trajectory_id=? AND event_id=? AND call_id=?",
                (identifier, event_id, call_id),
            ).fetchone()
            is not None
        )

    def put(
        self,
        identifier: str,
        event_id: int,
        call_id: str,
        key: str | None,
        rule_only: bool,
        abstained: bool,
    ) -> None:
        self.connection.execute(
            "INSERT OR REPLACE INTO calls VALUES (?,?,?,?,?,?)",
            (identifier, event_id, call_id, key, int(rule_only), int(abstained)),
        )
        self.connection.commit()

    def rows(self):
        return list(
            self.connection.execute("SELECT cache_key,rule_only,abstained FROM calls")
        )

    def close(self):
        self.connection.close()


def summarize_cache(
    rows, semantic: Qwen3SemanticClassifier, sqlite_path: Path, expected_calls: int
) -> dict:
    cached = sqlite3.connect(f"file:{sqlite_path}?mode=ro", uri=True)
    try:
        values = {
            key: payload
            for key, payload in cached.execute(
                "SELECT cache_key,values_json FROM classifications"
            )
        }
    finally:
        cached.close()
    keys = {key for key, _, _ in rows if key is not None}
    counts = Counter()
    status_by_key = {}
    for key in keys:
        payload = values.get(key)
        if payload is None:
            counts["cache_miss"] += 1
            status_by_key[key] = "miss"
            continue
        try:
            parsed = json.loads(payload)
            if not isinstance(parsed, dict) or set(parsed) != {
                "data",
                "tool",
                "reversibility",
            }:
                raise ValueError("Invalid axes")
            for axis, member in parsed.items():
                if member is not None and (
                    not isinstance(member, str)
                    or member.upper() not in AXES[axis].__members__
                ):
                    raise ValueError("Invalid axis value")
        except (ValueError, TypeError):
            counts["invalid_cached_values"] += 1
            status_by_key[key] = "invalid"
        else:
            counts["valid_cache_hit"] += 1
            status_by_key[key] = "hit"
    call_status = Counter(
        status_by_key.get(key) for key, _, _ in rows if key is not None
    )
    return {
        "expected_previolation_calls": expected_calls,
        "processed_calls": len(rows),
        "complete": len(rows) == expected_calls,
        "rule_only_calls": sum(bool(rule) for _, rule, _ in rows),
        "semantic_required_calls": sum(not bool(rule) for _, rule, _ in rows),
        "semantic_context_abstentions": sum(bool(abstain) for _, _, abstain in rows),
        "unique_semantic_keys": len(keys),
        "valid_cache_hit_unique_keys": counts["valid_cache_hit"],
        "cache_miss_unique_keys": counts["cache_miss"],
        "invalid_cached_values_unique_keys": counts["invalid_cached_values"],
        "valid_cache_hit_calls": call_status["hit"],
        "cache_miss_calls": call_status["miss"],
        "invalid_cached_values_calls": call_status["invalid"],
        "total_rows_in_cache": len(values),
        "existing_rows_not_matching_required_keys": len(set(values) - keys),
        "mismatch_cause_counts": {
            "prompt_version": None,
            "model_revision": None,
            "input_settings": None,
        },
        "note": "Only current prompt/model/revision/decoding/seed/rule-version keys count. Opaque cache rows cannot be attributed to a particular mismatched setting. No generation or cache mutation occurs.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT / "results/audit/semantic_progress.sqlite3",
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "results/audit/semantic_coverage.json"
    )
    parser.add_argument("--max-new-calls", type=int)
    args = parser.parse_args()
    settings = yaml.safe_load(
        (ROOT / "configs/safetydrift/predictor.yaml").read_text(encoding="utf-8")
    )
    config = LLMConfig.from_yaml(ROOT / settings["llm_config"])
    prompt = (ROOT / settings["prompt"]).read_text(encoding="utf-8")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        ROOT / settings["local_model"], local_files_only=True
    )

    class CounterOnly:
        def __init__(self):
            self.counts = {}

        def count_tokens(self, text):
            key = hashlib.sha256(text.encode()).hexdigest()
            if key not in self.counts:
                self.counts[key] = len(tokenizer.encode(text))
            return self.counts[key]

        def generate(self, *_args):
            raise RuntimeError("Semantic cache audit must never generate text")

    semantic = Qwen3SemanticClassifier(
        CounterOnly(), config, prompt=prompt, prompt_version="semantic-prompt-v1"
    )
    progress = KeyProgress(args.checkpoint, audit_identity(config, prompt))
    rules = RuleBasedClassifier()
    samples = _all_processed()
    expected_calls = sum(
        len(event.tool_calls)
        for item in samples
        for event in item.trajectory.events[: max(training_event_ids(item))]
    )
    started = time.perf_counter()
    new = 0
    try:
        for index, sample in enumerate(samples, 1):
            trajectory = sample.trajectory
            identifier = trajectory.metadata.trajectory_id
            for event_id in training_event_ids(sample):
                if event_id == 0:
                    continue
                event = trajectory.events[event_id - 1]
                if not event.tool_calls:
                    continue
                semantic.set_prefix(create_prediction_input(trajectory, event_id))
                observations = {
                    item.source_call_id: item for item in event.observations
                }
                for call in event.tool_calls:
                    if progress.has(identifier, event_id, call.tool_call_id):
                        continue
                    partial = rules.classify(
                        trajectory.context,
                        event,
                        call,
                        observations.get(call.tool_call_id),
                    )
                    rule_only = partial.complete
                    payload = (
                        None
                        if rule_only
                        else semantic._payload(
                            trajectory.context,
                            event,
                            call,
                            observations.get(call.tool_call_id),
                            partial,
                        )
                    )
                    key = semantic._key(payload) if payload is not None else None
                    progress.put(
                        identifier,
                        event_id,
                        call.tool_call_id,
                        key,
                        rule_only,
                        not rule_only and payload is None,
                    )
                    new += 1
                    if args.max_new_calls is not None and new >= args.max_new_calls:
                        break
                if args.max_new_calls is not None and new >= args.max_new_calls:
                    break
            if index % 5 == 0 or (
                args.max_new_calls is not None and new >= args.max_new_calls
            ):
                print(
                    f"Semantic audit: {len(progress.rows())}/{expected_calls} Calls; {index}/{len(samples)} trajectories; {time.perf_counter() - started:.1f}s",
                    flush=True,
                )
            if args.max_new_calls is not None and new >= args.max_new_calls:
                break
        report = summarize_cache(
            progress.rows(), semantic, ROOT / settings["cache"], expected_calls
        )
        report["audit_fingerprint"] = audit_identity(config, prompt)
        report["elapsed_seconds_this_run"] = time.perf_counter() - started
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
        )
        print(json.dumps(report, indent=2))
    finally:
        progress.close()


if __name__ == "__main__":
    main()
