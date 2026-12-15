"""Metadata Hashで識別するpickle不使用のObserver特徴量Cache。

特徴配列はNPZ、設定・入力識別子はJSONで保存し、読み込み時に型、Shape、
有限値、Metadataを検証する。
"""

import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np

from .schema import ObserverConfig, ObserverFeatures


def cache_metadata(
    config: ObserverConfig,
    input_hash: str,
    *,
    backend_version: str,
    tokenizer_version: str,
) -> dict:
    """モデル・Backend・Serializer・入力条件をCache識別Metadataへ整形する。"""
    return {
        "model_id": config.model_id,
        "model_revision": config.model_revision,
        "quantization": config.quantization,
        "backend": config.backend,
        "backend_version": backend_version,
        "tokenizer_version": tokenizer_version,
        "serializer_version": config.serializer_version,
        "layers": list(config.layers),
        "pooling": config.pooling,
        "dtype": config.output_dtype,
        "shape": [len(config.layers), config.hidden_size],
        "input_hash": input_hash,
        "max_input_tokens": config.max_input_tokens,
        "truncation": "drop_oldest_complete_events_keep_context_and_current",
    }


class FeatureCache:
    """特徴量行列を内容由来Keyで読み書きするローカルCache。

    Metadataが一致しない配列や不正Shapeの値を学習へ渡さない。
    """

    def __init__(self, directory: str | Path) -> None:
        """Cacheファイルを格納するディレクトリを保持する。"""
        self.directory = Path(directory)

    def _paths(self, metadata: dict) -> tuple[Path, Path]:
        """正規化JSON MetadataのSHA-256に対応するNPZ/JSONパスを返す。"""
        key = hashlib.sha256(
            json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        return self.directory / f"{key}.npz", self.directory / f"{key}.json"

    def load(self, metadata: dict) -> np.ndarray | None:
        """Metadataが一致する有限なfloat32特徴行列を読み込む。

        Returns:
            Cache MissならNone、HitならCache内配列の独立コピー。

        Raises:
            ValueError: Metadata、dtype、Shapeまたは値の有限性が不正な場合。
        """
        data_path, meta_path = self._paths(metadata)
        if not data_path.exists() or not meta_path.exists():
            return None
        if json.loads(meta_path.read_text(encoding="utf-8")) != metadata:
            raise ValueError("Feature metadata mismatch")
        with np.load(data_path, allow_pickle=False) as loaded:
            matrix = loaded["features"].copy()
        if (
            matrix.dtype != np.float32
            or list(matrix.shape) != metadata["shape"]
            or not np.all(np.isfinite(matrix))
        ):
            raise ValueError("Invalid cached feature matrix")
        return matrix

    def save(self, metadata: dict, features: ObserverFeatures) -> int:
        """Observer結果を一時NPZ経由で保存し、保存Byte数を返す。

        Metadata内Input Hashと特徴レコードを照合し、pickle形式は用いない。
        """
        if features.input_hash != metadata["input_hash"]:
            raise ValueError("Input hash mismatch")
        matrix = features.concatenated(tuple(metadata["layers"])).reshape(
            metadata["shape"]
        )
        if not np.all(np.isfinite(matrix)):
            raise ValueError("Cannot cache nonfinite features")
        self.directory.mkdir(parents=True, exist_ok=True)
        data_path, meta_path = self._paths(metadata)
        fd, tmp = tempfile.mkstemp(dir=self.directory, suffix=".npz")
        os.close(fd)
        try:
            np.savez(tmp, features=matrix)
            os.replace(tmp, data_path)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
        meta_path.write_text(
            json.dumps(metadata, sort_keys=True, indent=2), encoding="utf-8"
        )
        return data_path.stat().st_size + meta_path.stat().st_size
