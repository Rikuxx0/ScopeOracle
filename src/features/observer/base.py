"""Observerの共通契約、Prefix実行、特徴量検証を定義する。

Tokenizerで決定論的に作った入力をBackend固有Forwardへ渡し、指定Layerの
最終有効Token表現をfloat32のObserverFeaturesとして返す。
"""

import time
from abc import ABC, abstractmethod

import numpy as np

from src.simulator.schema import PredictionInput

from .schema import ObserverConfig, ObserverFeatures
from .serializer import (
    COMPRESSED_SERIALIZER_VERSION,
    SERIALIZER_VERSION,
    serialize_for_config,
)


def last_valid_token(hidden: np.ndarray, attention_mask: np.ndarray) -> np.ndarray:
    """[batch=1, token, hidden]配列からMask上の最後の有効Tokenを抽出する。

    Args:
        hidden: Observerの隠れ状態配列。
        attention_mask: ``[1, tokens]`` の有効位置Mask。

    Returns:
        ``[hidden_size]`` のfloat32ベクトル。

    Raises:
        ValueError: Shape不一致または有効Tokenがない場合。
    """
    if (
        hidden.ndim != 3
        or hidden.shape[0] != 1
        or attention_mask.shape != hidden.shape[:2]
    ):
        raise ValueError("Expected [1, tokens, hidden] and matching attention mask")
    indices = np.flatnonzero(attention_mask[0])
    if not len(indices):
        raise ValueError("No unmasked tokens")
    return np.asarray(hidden[0, indices[-1], :], dtype=np.float32)


class Observer(ABC):
    """Backend非依存のHidden State抽出基底クラス。

    Args:
        config: Model、Layer、Serializer、入力長の固定設定。
        tokenizer: 入力テンプレートとToken化を担うTokenizer。

    サブクラスは ``forward_selected`` のみを実装し、生成テキストではなく
    選択Layerの最終Tokenベクトルを返す。
    """

    def __init__(self, config: ObserverConfig, tokenizer) -> None:
        """設定とTokenizerを保持し、Serializer Versionを検証する。"""
        if config.serializer_version not in {
            SERIALIZER_VERSION,
            COMPRESSED_SERIALIZER_VERSION,
        }:
            raise ValueError("Unsupported serializer version")
        self.config = config
        self.tokenizer = tokenizer

    @abstractmethod
    def forward_selected(self, token_ids: tuple[int, ...]) -> dict[int, np.ndarray]:
        """選択Layerの最終Token表現だけを計算するBackend契約。

        Args:
            token_ids: 1 Prefixを表すToken ID列。

        Returns:
            Layer番号をキー、``[hidden_size]`` ベクトルを値とする辞書。
            生成テキストは返さない。
        """

    def extract(self, prefix: PredictionInput) -> ObserverFeatures:
        """PrefixをSerializeし、Forwardと特徴量の有限値・Shapeを検証する。

        Args:
            prefix: Ground Truthや未来Eventを含まない観測済み入力。

        Returns:
            各設定Layerのfloat32ベクトル、入力Hash、Token数、時間をまとめた値。
        """
        serialized = serialize_for_config(
            prefix,
            self.tokenizer,
            self.config.max_input_tokens,
            self.config.serializer_version,
        )
        start = time.perf_counter()
        vectors = self.forward_selected(serialized.token_ids)
        seconds = time.perf_counter() - start
        if set(vectors) != set(self.config.layers):
            raise ValueError("Observer returned the wrong layers")
        normalized = {}
        for layer, vector in vectors.items():
            array = np.asarray(vector, dtype=np.float32)
            if array.shape != (self.config.hidden_size,) or not np.all(
                np.isfinite(array)
            ):
                raise ValueError("Invalid or nonfinite hidden-state vector")
            normalized[layer] = array
        return ObserverFeatures(
            normalized,
            serialized.input_hash,
            serialized.input_tokens,
            serialized.dropped_events,
            seconds,
        )
