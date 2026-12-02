"""Conservative shell syntax inspection. Never invokes a shell or subprocess."""

import re
import shlex
from dataclasses import dataclass


@dataclass(frozen=True)
class ShellStructure:
    simple: bool
    command: str | None
    tokens: tuple[str, ...]
    reason: str


def parse_shell(command: str) -> ShellStructure:
    if not isinstance(command, str):
        raise TypeError("Shell command must be a string")
    if not command.strip():
        return ShellStructure(False, None, (), "empty_command")
    # shlex recognizes quotes but cannot prove expansion, pipelines, nesting or redirection safe.
    try:
        lexer = shlex.shlex(command, posix=True, punctuation_chars=";&|<>()")
        lexer.whitespace_split = True
        tokens = tuple(lexer)
    except ValueError:
        return ShellStructure(False, None, (), "invalid_quoting")
    if re.search(r"[$`\\\n]", command) or any(
        token in {";", "&&", "||", "|", "&", "<", ">", ">>", "(", ")"}
        or token.startswith((">", "<"))
        for token in tokens
    ):
        return ShellStructure(False, None, tokens, "compound_or_expansion")
    if not tokens or "=" in tokens[0]:
        return ShellStructure(False, None, tokens, "assignment_or_empty")
    return ShellStructure(True, tokens[0], tokens, "simple_syntax_only")
