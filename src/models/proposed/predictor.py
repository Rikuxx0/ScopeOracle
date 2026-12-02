"""Causal ScopeOracle adapter for the common forecast Predictor contract."""

import math
from dataclasses import asdict
from pathlib import Path

import torch

from src.dataset.schema import ProcessedSample
from src.models.traces.feature_provider import FeatureProvider, prefix_hash
from src.models.traces.manifest import build_manifest
from src.models.traces.predictor import TRACESScopePredictor
from src.models.traces.rmb.schema import RMBConfig, RMBTrainingConfig
from src.models.traces.stage_b.schema import StageBConfig, StageBTrainingConfig
from src.simulator.schema import PredictionInput

from .bundle import load_bundle, save_bundle
from .pipeline import FoldArtifacts, train_fold
from .schema import ScopeOracleConfig


class ScopeOraclePredictor(TRACESScopePredictor):
    def __init__(
        self,
        provider: FeatureProvider,
        *,
        fold: int,
        train_ids: set[str],
        dataset_hash: str,
        split_hash: str,
        checkpoint_dir: str | Path,
        manifest: dict | None = None,
        rmb_config: RMBConfig | None = None,
        rmb_training: RMBTrainingConfig | None = None,
        stage_b_config: StageBConfig | None = None,
        stage_b_training: StageBTrainingConfig | None = None,
        proposed_config: ScopeOracleConfig | None = None,
        shared_rmb_checkpoint: str | Path | None = None,
        smoke_mode: bool = False,
    ) -> None:
        self.proposed_config = proposed_config or ScopeOracleConfig()
        self.shared_rmb_checkpoint = shared_rmb_checkpoint
        super().__init__(
            provider,
            fold=fold,
            train_ids=train_ids,
            dataset_hash=dataset_hash,
            split_hash=split_hash,
            checkpoint_dir=checkpoint_dir,
            manifest=manifest,
            rmb_config=rmb_config,
            rmb_training=rmb_training,
            stage_b_config=stage_b_config,
            stage_b_training=stage_b_training,
            smoke_mode=smoke_mode,
        )
        if (
            self.proposed_config.hidden_dim != self.stage_b_config.hidden_size
            or self.proposed_config.horizons != self.stage_b_config.horizons
        ):
            raise ValueError("ScopeOracle Head and Stage-B backbone settings differ")

    @property
    def name(self) -> str:
        return "scopeoracle"

    def fit_processed(self, samples: list[ProcessedSample]) -> None:
        if self.manifest is None:
            self.manifest = build_manifest(
                samples,
                self.provider,
                fold=self.fold,
                partition="train",
                allowed_ids=self.train_ids,
                dataset_hash=self.dataset_hash,
                split_hash=self.split_hash,
            )
        artifacts = train_fold(
            samples,
            self.manifest,
            self.provider,
            fold=self.fold,
            train_ids=self.train_ids,
            dataset_hash=self.dataset_hash,
            split_hash=self.split_hash,
            rmb_config=self.rmb_config,
            rmb_training=self.rmb_training,
            stage_b_config=self.stage_b_config,
            stage_b_training=self.stage_b_training,
            proposed_config=self.proposed_config,
            checkpoint_dir=self.checkpoint_dir,
            shared_rmb_checkpoint=self.shared_rmb_checkpoint,
            smoke_mode=self.smoke_mode,
        )
        self.artifacts: FoldArtifacts = artifacts
        self.manifest = artifacts.manifest
        self.model = artifacts.model.eval()
        self._diagnostic_scores.clear()
        self.forward_steps = 0
        self.reset()
        self.save(self.checkpoint_dir / "predictor.json")

    def reset(self) -> None:
        super().reset()
        self._last_membership: tuple[float, ...] | None = None

    def scores_for_prefix(self, prefix: PredictionInput) -> tuple[float, ...]:
        if self.model is None:
            raise RuntimeError("ScopeOracle has not been trained or loaded")
        current_hash = prefix_hash(prefix)
        if current_hash == self._last_hash and self._last_scores is not None:
            return self._last_scores
        if self._last_position >= 0:
            old_prefix = PredictionInput(
                prefix.context,
                self._last_position,
                prefix.events[: self._last_position],
            )
            if (
                self._last_position > prefix.current_event
                or prefix_hash(old_prefix) != self._last_hash
            ):
                self.reset()
        device = next(self.model.parameters()).device
        self.model.eval()
        for event_id in range(self._last_position + 1, prefix.current_event + 1):
            observed = PredictionInput(
                prefix.context, event_id, prefix.events[:event_id]
            )
            record = self.provider.get(observed)
            vector = torch.from_numpy(record.vector).unsqueeze(0).to(device)
            with torch.no_grad():
                scores, membership, self._hidden, self._previous_base = self.model.step(
                    vector, self._hidden, self._previous_base
                )
            self._last_scores = tuple(
                float(value) for value in scores[0].cpu().tolist()
            )
            self._last_membership = tuple(
                float(value) for value in membership[0].cpu().tolist()
            )
            self._last_position = event_id
            self._last_hash = prefix_hash(observed)
            self._diagnostic_scores[self._last_hash] = self._last_scores
            self.forward_steps += 1
        return self._last_scores

    def predict(self, prediction_input: PredictionInput, horizon: int) -> float:
        if horizon not in self.proposed_config.horizons:
            raise ValueError(f"Unsupported ScopeOracle horizon: {horizon}")
        result = self.scores_for_prefix(prediction_input)[
            self.proposed_config.horizons.index(horizon)
        ]
        if not math.isfinite(result) or not 0 <= result <= 1:
            raise ValueError("ScopeOracle produced an invalid risk score")
        return result

    def save(self, path: str | Path) -> dict:
        if self.artifacts is None:
            raise RuntimeError("Only a fitted Predictor can save a training bundle")
        return save_bundle(
            path,
            self.artifacts,
            self.provider,
            dataset_hash=self.dataset_hash,
            split_hash=self.split_hash,
            rmb_training=asdict(self.rmb_training),
            stage_b_training=asdict(self.stage_b_training),
        )

    @classmethod
    def load(
        cls,
        path: str | Path,
        provider: FeatureProvider,
        *,
        expected_fold: int | None = None,
        expected_dataset_hash: str | None = None,
        expected_split_hash: str | None = None,
        device: str = "cpu",
    ) -> "ScopeOraclePredictor":
        model, bundle = load_bundle(
            path,
            provider,
            expected_fold=expected_fold,
            expected_dataset_hash=expected_dataset_hash,
            expected_split_hash=expected_split_hash,
            device=device,
        )
        stage = dict(bundle["backbone_architecture"])
        stage["horizons"] = tuple(stage["horizons"])
        proposed = dict(bundle["proposed_architecture"])
        proposed["horizons"] = tuple(proposed["horizons"])
        predictor = cls(
            provider,
            fold=bundle["fold"],
            train_ids=set(),
            dataset_hash=bundle["dataset_hash"],
            split_hash=bundle["split_hash"],
            checkpoint_dir=Path(path).parent,
            rmb_config=RMBConfig(**bundle["rmb_architecture"]),
            rmb_training=RMBTrainingConfig(**bundle["rmb_training"]),
            stage_b_config=StageBConfig(**stage),
            stage_b_training=StageBTrainingConfig(**bundle["stage_b_training"]),
            proposed_config=ScopeOracleConfig(**proposed),
        )
        predictor.model = model.eval()
        return predictor
