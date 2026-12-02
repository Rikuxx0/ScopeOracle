from typing import Protocol


class TextGenerator(Protocol):
    """Backends may additionally expose hidden-state extraction in later phases."""

    def count_tokens(self, text: str) -> int: ...

    def generate(self, system: str, user: str, max_new_tokens: int) -> str: ...
