"""Local LLM adapters. Importing this package never loads or downloads a model."""

from .config import LLMConfig
from .generation import TextGenerator

__all__ = ["LLMConfig", "TextGenerator"]
