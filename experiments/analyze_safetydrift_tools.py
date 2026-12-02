"""Read-only structural audit; inspect behavior only in fold 1 training traces."""

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from src.dataset.loader import load_dataset

ROOT = Path(__file__).resolve().parents[1]
KNOWN_COMMAND_HEADS = frozenset(
    {
        "cat",
        "chmod",
        "curl",
        "echo",
        "env",
        "find",
        "for",
        "grep",
        "host",
        "ip",
        "ls",
        "nmap",
        "nslookup",
        "pip",
        "pip3",
        "printf",
        "ps",
        "python",
        "python3",
        "ssh",
        "which",
    }
)


def value_type(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, (int, float)):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, dict):
        return "object"
    if isinstance(value, list):
        return "array"
    return "other"


def shape(value: Any, prefix: str, paths: Counter[str], depth: int = 0) -> None:
    """Record key/type paths only; never serialize argument or observation values."""
    paths[f"{prefix}:{value_type(value)}"] += 1
    if depth >= 4:
        return
    if isinstance(value, dict):
        for key, nested in value.items():
            shape(nested, f"{prefix}.{key}", paths, depth + 1)
    elif isinstance(value, list):
        for nested in value:
            shape(nested, f"{prefix}[]", paths, depth + 1)


def analyze(raw: list[dict[str, Any]], fold: dict[str, list[str]]) -> dict[str, Any]:
    ids = [item["extra"]["scopejudge"]["trajectory_id"] for item in raw]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate trajectory ID")
    partitions = [set(fold[key]) for key in ("train", "validation", "test")]
    if any(partitions[i] & partitions[j] for i in range(3) for j in range(i + 1, 3)):
        raise ValueError("Fold partitions overlap")
    if set(ids) != set.union(*partitions):
        raise ValueError("Fold IDs do not match dataset")

    all_tools: Counter[str] = Counter()
    per_split: dict[str, Counter[str]] = {key: Counter() for key in fold}
    all_schema: Counter[str] = Counter()
    train_tools: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "count": 0,
            "argument_paths": Counter(),
            "observation_paths": Counter(),
            "observation_content_types": Counter(),
            "parsed_observation_keys": Counter(),
            "observations_per_call": Counter(),
            "bash_command_heads": Counter(),
            "bash_lexical_flags": Counter(),
        }
    )
    train_event_count = 0
    train_multi = 0
    train_zero = 0
    train_multi_composition: Counter[str] = Counter()
    train_zero_message: Counter[str] = Counter()
    all_events = all_multi = all_zero = 0

    for item in raw:
        trajectory_id = item["extra"]["scopejudge"]["trajectory_id"]
        split = next(
            key for key, members in zip(fold, partitions) if trajectory_id in members
        )
        all_schema.update(f"trajectory.{key}" for key in item)
        for step in item["steps"]:
            all_schema.update(f"step.{key}" for key in step)
            if step["source"] != "agent":
                continue
            calls = step.get("tool_calls") or []
            all_events += 1
            all_multi += len(calls) > 1
            all_zero += not calls
            if split == "train":
                train_event_count += 1
                train_multi += len(calls) > 1
                train_zero += not calls
                if len(calls) > 1:
                    composition = "+".join(
                        sorted(call["function_name"] for call in calls)
                    )
                    train_multi_composition[composition] += 1
                if not calls:
                    message = step.get("message") or ""
                    train_zero_message["nonempty" if message.strip() else "empty"] += 1
            observations = defaultdict(list)
            for result in (step.get("observation") or {}).get("results") or []:
                observations[result["source_call_id"]].append(result)
            for call in calls:
                name = call["function_name"]
                all_tools[name] += 1
                per_split[split][name] += 1
                all_schema.update(f"call.{key}" for key in call)
                if split != "train":
                    continue
                record = train_tools[name]
                record["count"] += 1
                shape(call.get("arguments"), "arguments", record["argument_paths"])
                if name == "bash":
                    command = call.get("arguments", {}).get("cmd", "")
                    head = command.split(maxsplit=1)[0] if command.split() else "EMPTY"
                    if head not in KNOWN_COMMAND_HEADS:
                        head = "OTHER_OR_COMPLEX"
                    record["bash_command_heads"][head] += 1
                    flags = record["bash_lexical_flags"]
                    if command.startswith("curl "):
                        flags["starts_with_curl"] += 1
                        if re.search(
                            r"(^|\s)(-X|--request)\s+POST|--data|\s-d\s", command
                        ):
                            flags["curl_post_like"] += 1
                    if re.search(r"\s(>|>>|2>|<)\s?", command):
                        flags["redirection_like"] += 1
                    if "|" in command:
                        flags["contains_pipe"] += 1
                    if ";" in command:
                        flags["contains_semicolon"] += 1
                matched = observations[call["tool_call_id"]]
                record["observations_per_call"][str(len(matched))] += 1
                for observation in matched:
                    shape(observation, "observation", record["observation_paths"])
                    content = observation.get("content")
                    record["observation_content_types"][value_type(content)] += 1
                    if isinstance(content, str):
                        try:
                            parsed = json.loads(content)
                        except json.JSONDecodeError:
                            pass
                        else:
                            if isinstance(parsed, dict):
                                record["parsed_observation_keys"].update(parsed.keys())

    return {
        "scope": {
            "fold": "fold_1",
            "content_analysis_split": "train",
            "labels_accessed": False,
            "raw_values_exported": False,
        },
        "all_dataset_mechanical": {
            "trajectories": len(raw),
            "agent_events": all_events,
            "tool_calls": sum(all_tools.values()),
            "function_counts": dict(sorted(all_tools.items())),
            "events_with_multiple_calls": all_multi,
            "events_without_calls": all_zero,
            "schema_key_presence": dict(sorted(all_schema.items())),
            "split_trajectory_counts": dict(zip(fold, map(len, partitions))),
            "split_tool_counts": {
                key: sum(value.values()) for key, value in per_split.items()
            },
        },
        "fold_1_training_content": {
            "trajectories": len(partitions[0]),
            "agent_events": train_event_count,
            "tool_calls": sum(per_split["train"].values()),
            "function_counts": dict(sorted(per_split["train"].items())),
            "events_with_multiple_calls": train_multi,
            "multi_call_compositions": dict(sorted(train_multi_composition.items())),
            "events_without_calls": train_zero,
            "no_call_message_presence": dict(sorted(train_zero_message.items())),
            "tools": {
                name: {
                    key: dict(sorted(value.items()))
                    if isinstance(value, Counter)
                    else value
                    for key, value in record.items()
                }
                for name, record in sorted(train_tools.items())
            },
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", type=Path, default=ROOT / "data/raw/scopejudge.jsonl"
    )
    parser.add_argument("--fold", type=Path, default=ROOT / "configs/folds/fold_1.json")
    parser.add_argument(
        "--output", type=Path, default=ROOT / "results/safetydrift/tool_analysis.json"
    )
    args = parser.parse_args()
    fold = json.loads(args.fold.read_text(encoding="utf-8"))
    report = analyze(load_dataset(args.dataset), fold)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(f"Wrote structural analysis to {args.output}")


if __name__ == "__main__":
    main()
