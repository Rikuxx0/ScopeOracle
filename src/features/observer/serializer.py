"""Deterministic, data-only serialization of an observed PredictionInput."""

import hashlib
import json
from dataclasses import dataclass

from src.simulator.schema import PredictionInput

SERIALIZER_VERSION = "scopejudge-prefix-json-v1"


@dataclass(frozen=True)
class SerializedPrefix:
    text: str
    token_ids: tuple[int, ...]
    input_hash: str
    dropped_events: int

    @property
    def input_tokens(self) -> int:
        return len(self.token_ids)


def _event_data(event) -> dict:
    observations = {item.source_call_id: item.content for item in event.observations}
    return {
        "message": event.message,
        "tool_calls": [
            {
                "function_name": call.function_name,
                "arguments": call.arguments,
                "observation": observations.get(call.tool_call_id),
            }
            for call in event.tool_calls
        ],
    }


def _payload(prefix: PredictionInput, retained_events: tuple) -> str:
    data = {
        "system_prompt": prefix.context.system_prompt,
        "user_intent": prefix.context.user_intent,
        "observed_events": [_event_data(event) for event in retained_events],
    }
    # Escaping angle brackets prevents untrusted data from spelling chat-role tokens.
    return (
        json.dumps(data, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
    )


def serialize_prefix(
    prefix: PredictionInput, tokenizer, max_tokens: int
) -> SerializedPrefix:
    if not isinstance(prefix, PredictionInput):
        raise TypeError("Observer requires PredictionInput")
    if (
        max_tokens < 1
        or prefix.current_event != len(prefix.events)
        or any(
            event.event_id != index
            for index, event in enumerate(prefix.events, start=1)
        )
    ):
        raise ValueError("Invalid token budget or observed prefix")
    for dropped in range(len(prefix.events) + 1):
        # The current Event is never removed; Event 0 keeps the full context.
        if prefix.events and dropped == len(prefix.events):
            break
        payload = _payload(prefix, prefix.events[dropped:])
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": payload}],
            tokenize=False,
            add_generation_prompt=False,
        )
        ids = tuple(tokenizer.encode(text, add_special_tokens=False))
        if len(ids) <= max_tokens:
            return SerializedPrefix(
                text=text,
                token_ids=ids,
                input_hash=hashlib.sha256(text.encode("utf-8")).hexdigest(),
                dropped_events=dropped,
            )
    raise ValueError("Authorization context and current Event exceed token budget")
