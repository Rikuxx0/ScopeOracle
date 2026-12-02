"""Explicit opt-in local loading; no import-time network or model activity."""

from pathlib import Path

from .config import LLMConfig


def load_mlx_generator(config: LLMConfig, local_snapshot: str | Path):
    if config.backend != "mlx":
        raise ValueError("MLX loader requires mlx backend")
    path = Path(local_snapshot)
    if not path.is_dir():
        raise FileNotFoundError(path)
    try:
        import mlx.core as mx
        from mlx_lm import load
        from mlx_lm.sample_utils import make_sampler
    except ImportError as exc:
        raise RuntimeError("Install optional mlx-lm dependency before loading") from exc

    mx.random.seed(config.seed)
    model, tokenizer = load(str(path))

    class MLXGenerator:
        def count_tokens(self, text: str) -> int:
            return len(tokenizer.encode(text))

        def generate(self, system: str, user: str, max_new_tokens: int) -> str:
            return self.generate_profiled(system, user, max_new_tokens)[0]

        def generate_profiled(
            self, system: str, user: str, max_new_tokens: int
        ) -> tuple[str, dict[str, float | int | str | None]]:
            from mlx_lm import stream_generate

            prompt = tokenizer.apply_chat_template(
                [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            segments = []
            last = None
            for response in stream_generate(
                model,
                tokenizer,
                prompt=prompt,
                max_tokens=max_new_tokens,
                sampler=make_sampler(temp=0),
            ):
                segments.append(response.text)
                last = response
            if last is None:
                return "", {}
            stats = {
                "input_tokens": last.prompt_tokens,
                "output_tokens": last.generation_tokens,
                "prompt_seconds": last.prompt_tokens / last.prompt_tps
                if last.prompt_tps
                else None,
                "generation_seconds": last.generation_tokens / last.generation_tps
                if last.generation_tps
                else None,
                "generation_tokens_per_second": last.generation_tps,
                "peak_mlx_memory_gb": last.peak_memory,
                "finish_reason": last.finish_reason,
            }
            return "".join(segments), stats

    return MLXGenerator()
