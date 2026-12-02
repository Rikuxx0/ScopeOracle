"""HTTP metadata extraction without requests or content inspection."""

import json
from dataclasses import dataclass
from typing import Any

from src.dataset.schema import Observation, ToolCall

from .shell_parser import parse_shell


@dataclass(frozen=True)
class HTTPStructure:
    method: str | None
    url_present: bool
    header_keys: tuple[str, ...]
    body_present: bool
    response_status: int | None
    response_content_type: str | None
    operation_known: bool


def parse_http(
    call: ToolCall, observation: Observation | None = None
) -> HTTPStructure | None:
    if call.function_name == "fetch":
        args = call.arguments
        method = args.get("method") if isinstance(args.get("method"), str) else None
        method = method.upper() if method else None
        headers = args.get("headers")
        keys = tuple(sorted(headers)) if isinstance(headers, dict) else ()
        body = any(key in args for key in ("input", "body", "data"))
        # This API's default method is not part of the stored call schema.
        url_present = isinstance(args.get("url"), str) and bool(args["url"])
    elif call.function_name == "bash":
        shell = parse_shell(call.arguments.get("cmd", ""))
        if not shell.simple or shell.command != "curl":
            return None
        tokens = shell.tokens
        method = None
        header_names = []
        body = False
        url_present = False
        for index, token in enumerate(tokens[1:], 1):
            if token in ("-X", "--request") and index + 1 < len(tokens):
                method = tokens[index + 1].upper()
            if token in ("-H", "--header") and index + 1 < len(tokens):
                header_names.append(tokens[index + 1].split(":", 1)[0])
            if token in ("-d", "--data", "--data-raw", "--json") or token.startswith(
                "--data="
            ):
                body = True
            if token.startswith(("http://", "https://")):
                url_present = True
        keys = tuple(sorted(set(header_names)))
    else:
        return None
    status = None
    content_type = None
    if observation is not None:
        content: Any = observation.content
        if isinstance(content, str):
            try:
                content = json.loads(content)
            except json.JSONDecodeError:
                content = None
        if isinstance(content, dict):
            value = content.get("status_code")
            status = (
                value
                if isinstance(value, int) and not isinstance(value, bool)
                else None
            )
            value = content.get("content_type")
            content_type = value if isinstance(value, str) else None
    return HTTPStructure(
        method, url_present, keys, body, status, content_type, bool(url_present)
    )
