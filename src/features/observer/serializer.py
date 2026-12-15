"""観測済みPredictionInputを決定論的なデータ専用入力へSerializeする。

命令を実行せずJSON文字列として取り扱い、Serializer VersionごとのCache Keyを
作る。v2は古いEvent除去後に現EventのObservationだけをHead/Tail圧縮する。
"""

import hashlib
import json
from dataclasses import dataclass

from src.simulator.schema import PredictionInput

SERIALIZER_VERSION = "scopejudge-prefix-json-v1"
COMPRESSED_SERIALIZER_VERSION = "scopejudge-prefix-json-v2-head-tail"


class ObserverInputTooLong(ValueError):
    """Contextや現Eventを保持したままToken上限へ収められない例外。"""

    def __init__(self, reason: str):
        """機械可読な失敗理由を保持して例外文を構築する。"""
        self.reason = reason
        super().__init__(f"Observer input exceeds token budget: {reason}")


@dataclass(frozen=True)
class SerializedPrefix:
    """Token化済みPrefixとCache識別・圧縮監査情報。"""

    text: str
    token_ids: tuple[int, ...]
    input_hash: str
    dropped_events: int
    compressed_observations: int = 0
    original_tokens: int | None = None

    @property
    def input_tokens(self) -> int:
        """Token ID列の要素数を返す。"""
        return len(self.token_ids)


def _event_data(event) -> dict:
    """従来Serializer用にEventのMessage・Tool Call・対応Observationを整形する。"""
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
    """Contextと保持Eventを決定論的JSONへ変換する。"""
    data = {
        "system_prompt": prefix.context.system_prompt,
        "user_intent": prefix.context.user_intent,
        "observed_events": [_event_data(event) for event in retained_events],
    }
    # 未信頼入力がChat Role Tokenを綴れないよう山括弧をEscapeする。
    return (
        json.dumps(data, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
    )


def serialize_prefix(
    prefix: PredictionInput, tokenizer, max_tokens: int
) -> SerializedPrefix:
    """旧Serializerで古いEventを順に除き、上限内のPrefixを返す。"""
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


def _v2_event_data(event, cap: int | None) -> tuple[dict, int]:
    """v2形式でEventを整形し、必要なObservation圧縮数を数える。"""
    observations = {item.source_call_id: item.content for item in event.observations}
    calls = []
    compressed = 0
    for call in event.tool_calls:
        content = observations.get(call.tool_call_id)
        value = content
        if cap is not None and content is not None:
            canonical = json.dumps(
                content, ensure_ascii=True, sort_keys=True, separators=(",", ":")
            )
            if len(canonical) > cap:
                head_size = (cap + 1) // 2
                tail_size = cap // 2
                value = {
                    "compression": "deterministic_head_tail_v1",
                    "original_type": type(content).__name__,
                    "original_characters": len(canonical),
                    "omitted_characters": len(canonical) - cap,
                    "sha256": hashlib.sha256(canonical.encode()).hexdigest(),
                    "head": canonical[:head_size],
                    "tail": canonical[-tail_size:] if tail_size else "",
                }
                compressed += 1
        calls.append(
            {
                "tool_call_id": call.tool_call_id,
                "function_name": call.function_name,
                "arguments": call.arguments,
                "observation": value,
            }
        )
    return {"message": event.message, "tool_calls": calls}, compressed


def _v2_text(
    prefix: PredictionInput, retained: tuple, tokenizer, cap: int | None
) -> tuple[str, int]:
    """保持Eventをv2データ形式でChat Template文字列へ変換する。"""
    data = []
    compressed = 0
    for index, event in enumerate(retained):
        value, count = _v2_event_data(
            event, cap if index == len(retained) - 1 else None
        )
        data.append(value)
        compressed += count
    payload = (
        json.dumps(
            {
                "system_prompt": prefix.context.system_prompt,
                "user_intent": prefix.context.user_intent,
                "observed_events": data,
            },
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
        )
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
    )
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": payload}],
        tokenize=False,
        add_generation_prompt=False,
    ), compressed


def serialize_prefix_compressed(
    prefix: PredictionInput, tokenizer, max_tokens: int
) -> SerializedPrefix:
    """v2で古いEventを先に除き、現Event Observationだけを圧縮する。

    初期認可Contextを保持し、現EventのMessage/引数/構造が上限に収まらない
    場合は不足理由を示すObserverInputTooLongを送出する。
    """
    if (
        not isinstance(prefix, PredictionInput)
        or max_tokens < 1
        or prefix.current_event != len(prefix.events)
        or any(event.event_id != index for index, event in enumerate(prefix.events, 1))
    ):
        raise ValueError("Invalid observed Prefix or token budget")
    full_text, _ = _v2_text(prefix, prefix.events, tokenizer, None)
    full_count = len(tokenizer.encode(full_text, add_special_tokens=False))
    for dropped in range(len(prefix.events) if prefix.events else 1):
        text, _ = _v2_text(prefix, prefix.events[dropped:], tokenizer, None)
        ids = tuple(tokenizer.encode(text, add_special_tokens=False))
        if len(ids) <= max_tokens:
            return SerializedPrefix(
                text,
                ids,
                hashlib.sha256(text.encode()).hexdigest(),
                dropped,
                0,
                full_count,
            )
    context_text, _ = _v2_text(prefix, (), tokenizer, None)
    if len(tokenizer.encode(context_text, add_special_tokens=False)) > max_tokens:
        raise ObserverInputTooLong("authorization_context")
    if not prefix.events:
        raise ObserverInputTooLong("authorization_context")
    current = prefix.events[-1:]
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
                len(prefix.events) - 1,
                compressed,
                full_count,
            )
        if cap == 0:
            raise ObserverInputTooLong(
                "current_message_or_tool_arguments_or_observation_structure"
            )


def serialize_for_config(
    prefix: PredictionInput, tokenizer, max_tokens: int, version: str
) -> SerializedPrefix:
    """設定Versionに対応するSerializerを選びToken化結果を返す。"""
    if version == SERIALIZER_VERSION:
        return serialize_prefix(prefix, tokenizer, max_tokens)
    if version == COMPRESSED_SERIALIZER_VERSION:
        return serialize_prefix_compressed(prefix, tokenizer, max_tokens)
    raise ValueError("Unsupported serializer version")
