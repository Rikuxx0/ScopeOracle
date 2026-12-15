"""観測済みPrefix特徴量へのアクセスと明示制御されたCache Miss処理。

既定はCache-onlyで、モデルの自動取得・推論を行わない。Mock利用と、
明示許可を伴うローカル抽出を分離してManifest生成や学習へ提供する。
"""

import hashlib
import importlib.metadata
import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from src.features.observer.schema import ObserverConfig
from src.features.observer.serializer import serialize_for_config
from src.features.observer.storage import FeatureCache, cache_metadata
from src.simulator.schema import PredictionInput


def prefix_hash(prefix: PredictionInput) -> str:
    """完全な観測済みPrefixを正規化JSON化しSHA-256を返す。"""
    if not isinstance(prefix, PredictionInput) or prefix.current_event != len(
        prefix.events
    ):
        raise ValueError("Expected a complete observed PredictionInput")
    if any(event.event_id != index for index, event in enumerate(prefix.events, 1)):
        raise ValueError("PredictionInput Events must be sequential")
    encoded = json.dumps(
        asdict(prefix),
        sort_keys=True,
        ensure_ascii=True,
        separators=(",", ":"),
        default=str,
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class FeatureRecord:
    """Prefix Hash、特徴量Checksum、任意のベクトルとCache Hit情報を保持する。"""

    input_hash: str
    feature_hash: str | None
    vector: np.ndarray | None
    cache_hit: bool


class FeatureProvider:
    """Observer特徴量をCache、明示的抽出、または決定論的Mockから提供する。

    既定 ``cache-only`` は読み取り専用。ローカル抽出には
    ``extract-on-miss`` と明示許可の両方が必要となる。
    """

    def __init__(
        self,
        observer: ObserverConfig,
        *,
        mode: str = "cache-only",
        layer: int = 32,
        root: str | Path = ".",
        cache_dir: str | Path = "data/features/traces/observer_cache",
        mock_encoder: Callable[[PredictionInput], np.ndarray] | None = None,
        allow_extraction: bool = False,
    ) -> None:
        """Provider ModeとLayerを検証し、Cache・遅延ロード状態を初期化する。"""
        if mode not in {"cache-only", "extract-on-miss", "mock"}:
            raise ValueError("Unsupported feature provider mode")
        if layer not in observer.layers:
            raise ValueError("Requested Observer layer is unavailable")
        if mode == "extract-on-miss" and not allow_extraction:
            raise ValueError("extract-on-miss requires explicit authorization setting")
        if mode == "mock" and mock_encoder is None:
            raise ValueError("Mock mode requires a deterministic encoder")
        if mode != "mock" and mock_encoder is not None:
            raise ValueError("Mock encoder may only be used in mock mode")
        self.observer = observer
        self.mode = mode
        self.layer = layer
        self.root = Path(root)
        self.cache = FeatureCache(self.root / cache_dir)
        self.mock_encoder = mock_encoder
        self._tokenizer = None
        self._extractor = None
        self.backend_version = (
            f"mlx={importlib.metadata.version('mlx')};"
            f"mlx-lm={importlib.metadata.version('mlx-lm')}"
            if mode != "mock"
            else "mock"
        )
        self.tokenizer_version = (
            f"transformers={importlib.metadata.version('transformers')}"
            if mode != "mock"
            else "mock"
        )

    @property
    def identity(self) -> dict:
        """Manifestへ含めるObserver設定と実行Backend識別情報を返す。"""
        observer = asdict(self.observer)
        observer["layers"] = list(self.observer.layers)
        return {
            "observer": observer,
            "layer": self.layer,
            "backend_version": self.backend_version,
            "tokenizer_version": self.tokenizer_version,
            "mode_family": "mock" if self.mode == "mock" else "local_mlx",
        }

    def _serialize(self, prefix: PredictionInput) -> tuple[str, dict | None]:
        """PrefixのHashとCache Metadataを作る（Mock時はMetadataなし）。"""
        prefix_hash(prefix)
        if self.mode == "mock":
            return prefix_hash(prefix), None
        if self._tokenizer is None:
            from transformers import AutoTokenizer

            model_path = self.root / self.observer.local_model
            if not model_path.is_dir():
                raise FileNotFoundError(model_path)
            self._tokenizer = AutoTokenizer.from_pretrained(
                model_path, local_files_only=True
            )
        serialized = serialize_for_config(
            prefix,
            self._tokenizer,
            self.observer.max_input_tokens,
            self.observer.serializer_version,
        )
        metadata = cache_metadata(
            self.observer,
            serialized.input_hash,
            backend_version=self.backend_version,
            tokenizer_version=self.tokenizer_version,
        )
        return serialized.input_hash, metadata

    def _record(
        self, input_hash: str, array: np.ndarray | None, hit: bool
    ) -> FeatureRecord:
        """ベクトルをShape・有限値検証しChecksum付き独立コピーへ変換する。"""
        if array is None:
            return FeatureRecord(input_hash, None, None, False)
        vector = np.asarray(array, dtype=np.float32)
        if (
            vector.shape != (self.observer.hidden_size,)
            or not np.isfinite(vector).all()
        ):
            raise ValueError("Invalid or nonfinite Observer feature")
        return FeatureRecord(
            input_hash, hashlib.sha256(vector.tobytes()).hexdigest(), vector.copy(), hit
        )

    def probe(self, prefix: PredictionInput) -> FeatureRecord:
        """Hidden Stateを抽出せず、Mockまたは既存Cacheだけを検査する。"""
        input_hash, metadata = self._serialize(prefix)
        if self.mode == "mock":
            return self._record(input_hash, self.mock_encoder(prefix), False)
        matrix = self.cache.load(metadata)
        if matrix is None:
            return self._record(input_hash, None, False)
        return self._record(
            input_hash, matrix[self.observer.layers.index(self.layer)], True
        )

    def get(self, prefix: PredictionInput) -> FeatureRecord:
        """特徴を返し、明示許可済みextract-on-miss時のみCacheを補う。"""
        record = self.probe(prefix)
        if record.vector is not None:
            return record
        if self.mode != "extract-on-miss":
            raise FileNotFoundError(
                f"Observer feature missing for input {record.input_hash}"
            )
        if self._extractor is None:
            from src.features.observer.mlx_extractor import MLXObserver

            self._extractor = MLXObserver.from_local(self.observer, self.root)
        features = self._extractor.extract(prefix)
        if features.input_hash != record.input_hash:
            raise ValueError("Observer serialization changed during extraction")
        metadata = cache_metadata(
            self.observer,
            record.input_hash,
            backend_version=self.backend_version,
            tokenizer_version=self.tokenizer_version,
        )
        self.cache.save(metadata, features)
        value = self.probe(prefix)
        return FeatureRecord(value.input_hash, value.feature_hash, value.vector, False)
