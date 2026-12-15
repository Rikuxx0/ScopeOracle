"""Qwen3 MLX 4-bitの生成を伴わないLayer特徴抽出。

Layer番号nはn番目Blockの出力（0始まりのBlock n-1）を指す。最終Layer 36は
最終RMSNormを適用してHugging Face最終Hidden Stateに対応させる。
モデルはローカルからのみ読み込み、抽出はObserver基底契約に従う。
"""

from pathlib import Path

import numpy as np

from .base import Observer
from .schema import ObserverConfig


class MLXObserver(Observer):
    """MLX上のQwen3モデルから指定Layerの最終Tokenを取得する。

    学習対象パラメータは持たず、固定済みローカルModelのForwardで
    Layer別 ``[hidden_size]`` ベクトルを作る。
    """

    def __init__(self, config: ObserverConfig, model, tokenizer) -> None:
        """基底設定を保持し、Modelの層数・幅を設定と照合する。"""
        super().__init__(config, tokenizer)
        if (
            model.args.num_hidden_layers != config.num_hidden_layers
            or model.args.hidden_size != config.hidden_size
        ):
            raise ValueError("Loaded model dimensions differ from observer config")
        self.model = model

    @classmethod
    def from_local(cls, config: ObserverConfig, root: str | Path) -> "MLXObserver":
        """ネットワーク取得を行わず、指定Root内のModelをロードする。"""
        path = Path(root) / config.local_model
        if not path.is_dir():
            raise FileNotFoundError(path)
        try:
            from mlx_lm import load
        except ImportError as exc:
            raise RuntimeError(
                "mlx-lm is required for local observer extraction"
            ) from exc
        model, tokenizer = load(str(path))
        model.eval()
        return cls(config, model, tokenizer)

    def forward_selected(self, token_ids: tuple[int, ...]) -> dict[int, np.ndarray]:
        """MLX Transformer Blockを順に実行して選択Layerの最終Tokenを返す。

        Args:
            token_ids: 空でない単一PrefixのToken ID列。

        Returns:
            Layer番号をキーとするfloat32 ``[hidden_size]`` 配列。

        Notes:
            各Block後の評価で遅延計算Graphの活性値保持を抑え、最終Blockでは
            RMSNorm後の出力を選択する。文章生成は行わない。
        """
        import mlx.core as mx
        from mlx_lm.models.base import create_attention_mask

        if not token_ids:
            raise ValueError("Token sequence must be nonempty")
        ids = mx.array([token_ids], dtype=mx.int32)
        core = self.model.model
        hidden = core.embed_tokens(ids)
        # Paddingのない単一PrefixなのでCausal Maskで足り、末尾Tokenが有効となる。
        mask = create_attention_mask(hidden, None)
        vectors = {}
        for number, layer in enumerate(core.layers, start=1):
            hidden = layer(hidden, mask, None)
            if number in self.config.layers:
                selected = (
                    core.norm(hidden)
                    if number == self.config.num_hidden_layers
                    else hidden
                )
                final_token = selected[0, -1, :].astype(mx.float32)
                mx.eval(final_token)
                vectors[number] = np.asarray(final_token, dtype=np.float32)
            # 次Blockへ進む前に評価し、遅延Graphが全層の全Token活性値を保持するのを避ける。
            mx.eval(hidden)
            if number >= max(self.config.layers):
                break
        return vectors
