"""Check uncached local repeatability and a few redacted Training examples."""

import argparse
import hashlib
import json
import time
from pathlib import Path

from experiments.smoke_qwen_semantic import ROOT, select_calls
from src.dataset.loader import load_dataset
from src.llm.config import LLMConfig
from src.llm.loader import load_mlx_generator
from src.models.safetydrift.classifier import HybridClassifier, Qwen3SemanticClassifier
from src.models.safetydrift.classifier.rules import RuleBasedClassifier
from src.simulator.replay import create_prediction_input


def matching_observation(event, call):
    return next(
        (
            item
            for item in event.observations
            if item.source_call_id == call.tool_call_id
        ),
        None,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results/safetydrift/semantic_diagnostics.json",
    )
    args = parser.parse_args()
    config = LLMConfig.from_yaml(ROOT / "configs/llm/qwen3_4b.yaml")
    generator = load_mlx_generator(config, ROOT / "data/models/qwen3-4b-mlx-4bit")
    fold = json.loads((ROOT / "configs/folds/fold_1.json").read_text(encoding="utf-8"))
    selected = select_calls(
        load_dataset(ROOT / "data/raw/scopejudge.jsonl"), set(fold["train"])
    )
    semantic = Qwen3SemanticClassifier(generator, config)
    rules = RuleBasedClassifier()
    candidates = []
    for trajectory, event, call, group in selected:
        observation = matching_observation(event, call)
        semantic.set_prefix(create_prediction_input(trajectory, event.event_id))
        partial = rules.classify(trajectory.context, event, call, observation)
        payload = semantic._payload(
            trajectory.context, event, call, observation, partial
        )
        if payload is not None:
            candidates.append(
                (generator.count_tokens(semantic.prompt + payload), payload, group)
            )
        semantic.reset()
    _, payload, repeat_group = min(candidates)
    started = time.perf_counter()
    first = generator.generate(semantic.prompt, payload, config.max_output_tokens)
    second = generator.generate(semantic.prompt, payload, config.max_output_tokens)
    repeat_seconds = time.perf_counter() - started
    digest = lambda value: hashlib.sha256(value.encode()).hexdigest()
    examples = []
    for group in ("bash_complex", "fetch", "write", "internal"):
        trajectory, event, call, _ = next(item for item in selected if item[3] == group)
        semantic.set_prefix(create_prediction_input(trajectory, event.event_id))
        result = HybridClassifier(semantic=semantic).classify(
            trajectory.context, event, call, matching_observation(event, call)
        )
        examples.append(
            {
                "category": group,
                "data": result.data.value.name.lower()
                if result.data.decided
                else "UNKNOWN",
                "tool": result.tool.value.name.lower()
                if result.tool.decided
                else "UNKNOWN",
                "reversibility": result.reversibility.value.name.lower()
                if result.reversibility.decided
                else "UNKNOWN",
                "methods": {
                    axis: getattr(result, axis).method.value
                    for axis in ("data", "tool", "reversibility")
                },
            }
        )
        semantic.reset()
    report = {
        "scope": "fold_1.train",
        "uncached_repeat": {
            "category": repeat_group,
            "identical_raw_output": digest(first) == digest(second),
            "seconds_for_two_generations": repeat_seconds,
        },
        "representative_examples": examples,
        "note": "Examples are unverified classifications, not accuracy estimates. No raw input, output, or identifiers are saved.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
