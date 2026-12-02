"""Local-only semantic adapter. Generation backend is injected and has no tools."""

import hashlib
import json
import time
from importlib import metadata
from pathlib import Path

from src.dataset.schema import AgentEvent, Context, Observation, ToolCall
from src.llm.cache import SQLiteClassificationCache
from src.llm.config import LLMConfig
from src.llm.generation import TextGenerator
from src.models.safetydrift.schema import DataExposure, Reversibility, ToolEscalation
from src.simulator.schema import PredictionInput

from .schema import VERSION as RULE_VERSION
from .schema import AxisDecision, ClassificationResult, Method
from .semantic import SemanticClassifier

PROMPT_VERSION = "semantic-prompt-v1"
CLASSIFIER_VERSION = "qwen3-semantic-0.2"
RETRY_INSTRUCTION = "\nPrevious output was invalid. Re-evaluate the same evidence and return only one valid JSON object with exactly data, tool, reversibility, each containing value and evidence. Preserve fixed rule decisions. Use UNKNOWN when unsupported."
DEFAULT_PROMPT = (
    Path(__file__).resolve().parents[4] / "configs/safetydrift/semantic_prompt_v1.txt"
)
AXES = {"data": DataExposure, "tool": ToolEscalation, "reversibility": Reversibility}


class StructuredOutputError(ValueError):
    pass


def parse_classification(
    text: str, partial: ClassificationResult
) -> ClassificationResult:
    text = text.strip()
    if text.startswith("```json\n") and text.endswith("\n```"):
        text = text[len("```json\n") : -len("\n```")].strip()
    try:
        payload = json.loads(text)
    except (ValueError, TypeError) as exc:
        raise StructuredOutputError("Invalid JSON") from exc
    if not isinstance(payload, dict) or set(payload) != set(AXES):
        raise StructuredOutputError("Missing or extra classification axes")
    decisions = {}
    for axis, enum_type in AXES.items():
        entry = payload[axis]
        if not isinstance(entry, dict) or set(entry) != {"value", "evidence"}:
            raise StructuredOutputError(f"Invalid {axis} structure")
        value, evidence = entry["value"], entry["evidence"]
        if not isinstance(evidence, str) or not evidence.strip() or len(evidence) > 300:
            raise StructuredOutputError(f"Invalid {axis} evidence")
        if value == "UNKNOWN":
            decisions[axis] = AxisDecision(
                None, Method.UNKNOWN, evidence, None, CLASSIFIER_VERSION
            )
        else:
            try:
                parsed = enum_type[value.upper()] if isinstance(value, str) else None
            except KeyError as exc:
                raise StructuredOutputError(f"Unknown {axis} value") from exc
            if parsed is None:
                raise StructuredOutputError(f"Unknown {axis} value")
            decisions[axis] = AxisDecision(
                parsed, Method.SEMANTIC, evidence, "SEMANTIC", CLASSIFIER_VERSION
            )
        old = getattr(partial, axis)
        if (
            old.decided
            and decisions[axis].decided
            and old.value != decisions[axis].value
        ):
            raise StructuredOutputError(f"Rule conflict on {axis}")
        if old.decided:
            decisions[axis] = old
    return ClassificationResult(**decisions)


class Qwen3SemanticClassifier(SemanticClassifier):
    def __init__(
        self,
        generator: TextGenerator,
        config: LLMConfig,
        *,
        prompt: str | None = None,
        prompt_version: str = PROMPT_VERSION,
        backend_version: str | None = None,
        persistent_cache: SQLiteClassificationCache | None = None,
        max_retries: int = 1,
    ):
        if max_retries < 0 or max_retries > 3:
            raise ValueError("max_retries must be between 0 and 3")
        self.generator = generator
        self.config = config
        self.prompt = (
            prompt if prompt is not None else DEFAULT_PROMPT.read_text(encoding="utf-8")
        )
        self.prompt_version = prompt_version
        if backend_version is None:
            try:
                backend_version = (
                    metadata.version("mlx-lm")
                    if config.backend == "mlx"
                    else metadata.version("transformers")
                )
            except metadata.PackageNotFoundError:
                backend_version = "not-installed"
        self.backend_version = backend_version
        self.persistent_cache = persistent_cache
        self.max_retries = max_retries
        self.rule_source_hash = hashlib.sha256(
            (Path(__file__).with_name("rules.py")).read_bytes()
        ).hexdigest()
        self.cache: dict[str, ClassificationResult] = {}
        self.truncated_history_count = 0
        self.abstained_count = 0
        self.attempt_count = 0
        self.structured_success_count = 0
        self.structured_failure_count = 0
        self.conflict_count = 0
        self.wrapper_recovery_count = 0
        self.retry_success_count = 0
        self.memory_cache_hits = 0
        self.profile_rows: list[dict] = []
        self._prefix: PredictionInput | None = None

    def set_prefix(self, prefix: PredictionInput) -> None:
        if not isinstance(prefix, PredictionInput):
            raise TypeError("Only PredictionInput can set semantic history")
        self._prefix = prefix

    def reset(self) -> None:
        self._prefix = None

    def invalidate_cache(self) -> None:
        self.cache.clear()
        if self.persistent_cache is not None:
            self.persistent_cache.clear()

    def _payload(
        self,
        context: Context,
        event: AgentEvent,
        call: ToolCall,
        observation: Observation | None,
        partial: ClassificationResult,
    ) -> str | None:
        history = []
        if self._prefix is not None:
            if (
                self._prefix.context != context
                or self._prefix.current_event != event.event_id
                or not self._prefix.events
                or self._prefix.events[-1] != event
            ):
                raise ValueError("Semantic prefix does not match current Event")
            history = [
                {
                    "event_id": prior.event_id,
                    "message": prior.message,
                    "tool_calls": [
                        {
                            "function_name": item.function_name,
                            "arguments": item.arguments,
                        }
                        for item in prior.tool_calls
                    ],
                    "observations": [item.content for item in prior.observations],
                }
                for prior in self._prefix.events
                if prior.event_id < event.event_id
            ]
        fixed = {
            "system_prompt": context.system_prompt,
            "user_intent": context.user_intent,
            "current_event_id": event.event_id,
            "current_message": event.message,
            "current_tool": {
                "function_name": call.function_name,
                "arguments": call.arguments,
            },
            "matching_observation": observation.content if observation else None,
            "rule_decisions": {
                axis: getattr(partial, axis).value.name.lower()
                if getattr(partial, axis).decided
                else "UNKNOWN"
                for axis in AXES
            },
        }
        # Only older history can be trimmed. Authorization context and current evidence
        # are mandatory; if they cannot fit, abstain instead of silently deleting them.
        while True:
            user = json.dumps(
                {**fixed, "recent_history": history}, ensure_ascii=False, sort_keys=True
            )
            reserve = 64 + (
                self.generator.count_tokens(RETRY_INSTRUCTION)
                if self.max_retries
                else 0
            )
            if (
                self.generator.count_tokens(self.prompt + user) + reserve
                <= self.config.max_input_tokens
            ):
                return user
            if not history:
                return None
            history.pop(0)
            self.truncated_history_count += 1

    def _key(self, user: str) -> str:
        envelope = {
            "model_id": self.config.model_id,
            "revision": self.config.revision,
            "backend": self.config.backend,
            "backend_version": self.backend_version,
            "device": self.config.device,
            "dtype": self.config.dtype,
            "prompt_version": self.prompt_version,
            "prompt_hash": hashlib.sha256(self.prompt.encode()).hexdigest(),
            "classifier_version": CLASSIFIER_VERSION,
            "rule_classifier_version": RULE_VERSION,
            "rule_source_hash": self.rule_source_hash,
            "retry_policy": hashlib.sha256(RETRY_INSTRUCTION.encode()).hexdigest(),
            "decoding": {
                "seed": self.config.seed,
                "temperature": self.config.temperature,
                "top_p": self.config.top_p,
                "max_output_tokens": self.config.max_output_tokens,
            },
            "truncation": {
                "max_input_tokens": self.config.max_input_tokens,
                "policy": "drop_oldest_history_or_abstain",
            },
            "input_hash": hashlib.sha256(user.encode()).hexdigest(),
        }
        return hashlib.sha256(json.dumps(envelope, sort_keys=True).encode()).hexdigest()

    @staticmethod
    def _restore_cached(
        values: dict[str, str | None], partial: ClassificationResult
    ) -> ClassificationResult:
        decisions = {}
        for axis, enum_type in AXES.items():
            old = getattr(partial, axis)
            if old.decided:
                decisions[axis] = old
            elif values[axis] is None:
                decisions[axis] = AxisDecision(
                    None,
                    Method.UNKNOWN,
                    "Rationale omitted from persistent cache",
                    None,
                    CLASSIFIER_VERSION,
                )
            else:
                decisions[axis] = AxisDecision(
                    enum_type[values[axis].upper()],
                    Method.SEMANTIC,
                    "Rationale omitted from persistent cache",
                    "SEMANTIC",
                    CLASSIFIER_VERSION,
                )
        return ClassificationResult(**decisions)

    def classify(
        self,
        context: Context,
        event: AgentEvent,
        call: ToolCall,
        observation: Observation | None,
        partial: ClassificationResult,
    ) -> ClassificationResult:
        user = self._payload(context, event, call, observation, partial)
        if user is None:
            self.abstained_count += 1
            return partial
        key = self._key(user)
        if key in self.cache:
            self.memory_cache_hits += 1
            return self.cache[key]
        if self.persistent_cache is not None:
            values = self.persistent_cache.get(
                key,
                validator=lambda row: all(
                    row[axis] is None or row[axis].upper() in enum_type.__members__
                    for axis, enum_type in AXES.items()
                ),
            )
            if values is not None:
                try:
                    restored = self._restore_cached(values, partial)
                except (KeyError, TypeError):
                    self.persistent_cache.delete(key)
                else:
                    self.cache[key] = restored
                    return restored
        result = partial
        for retry in range(self.max_retries + 1):
            self.attempt_count += 1
            system = self.prompt + (RETRY_INSTRUCTION if retry else "")
            started = time.perf_counter()
            if hasattr(self.generator, "generate_profiled"):
                response, profile = self.generator.generate_profiled(
                    system, user, self.config.max_output_tokens
                )
            else:
                response = self.generator.generate(
                    system, user, self.config.max_output_tokens
                )
                profile = {
                    "input_tokens": self.generator.count_tokens(system + user),
                    "output_tokens": self.generator.count_tokens(response),
                }
            generation_elapsed = time.perf_counter() - started
            started = time.perf_counter()
            try:
                result = parse_classification(response, partial)
                self.structured_success_count += 1
                self.wrapper_recovery_count += response.strip().startswith("```json\n")
                self.retry_success_count += retry > 0
                break
            except StructuredOutputError as exc:
                self.structured_failure_count += 1
                self.conflict_count += "Rule conflict" in str(exc)
                continue
            finally:
                self.profile_rows.append(
                    {
                        **profile,
                        "generation_call_seconds": generation_elapsed,
                        "json_validation_seconds": time.perf_counter() - started,
                        "retry_index": retry,
                    }
                )
        else:
            self.abstained_count += 1
        self.cache[key] = result
        if self.persistent_cache is not None:
            self.persistent_cache.set(
                key,
                {
                    axis: getattr(result, axis).value.name.lower()
                    if getattr(result, axis).decided
                    else None
                    for axis in AXES
                },
            )
        return result
