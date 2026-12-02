"""Causal TRACES-Scope predictor implementing the shared Predictor interface."""

import math
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

import torch

from src.dataset.schema import ProcessedSample
from src.models.base import Predictor, TrainingSample
from src.models.traces.feature_provider import FeatureProvider, prefix_hash
from src.models.traces.manifest import build_manifest
from src.models.traces.pipeline import FoldArtifacts, train_fold
from src.models.traces.rmb.schema import RMBConfig, RMBTrainingConfig
from src.models.traces.serialization import load_bundle, save_bundle
from src.models.traces.stage_b.model import TracesScopeAuditor
from src.models.traces.stage_b.schema import StageBConfig, StageBTrainingConfig
from src.simulator.schema import PredictionInput


class TRACESScopePredictor(Predictor):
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
        smoke_mode: bool = False,
    ) -> None:
        self.provider = provider
        self.fold = fold
        self.train_ids = set(train_ids)
        self.dataset_hash = dataset_hash
        self.split_hash = split_hash
        self.checkpoint_dir = Path(checkpoint_dir)
        self.manifest = manifest
        self.rmb_config = rmb_config or RMBConfig()
        self.rmb_training = rmb_training or RMBTrainingConfig()
        self.stage_b_config = stage_b_config or StageBConfig()
        self.stage_b_training = stage_b_training or StageBTrainingConfig()
        self.smoke_mode = smoke_mode
        self.model: TracesScopeAuditor | None = None
        self.artifacts: FoldArtifacts | None = None
        self._diagnostic_scores: dict[str, tuple[float, float, float]] = {}
        self.forward_steps = 0
        self.reset()

    @property
    def name(self) -> str:
        return "traces_scope"

    def fit(self, samples: Sequence[TrainingSample]) -> None:
        if not samples or any(item.source_sample is None for item in samples):
            raise ValueError("Training samples require Training-only source records")
        by_id: dict[str, ProcessedSample] = {}
        for item in samples:
            source = item.source_sample
            identifier = source.trajectory.metadata.trajectory_id
            if identifier in by_id and by_id[identifier] != source:
                raise ValueError("Conflicting Training trajectory records")
            by_id[identifier] = source
        if set(by_id) != self.train_ids:
            raise ValueError(
                "Predictor.fit received a different Fold Training partition"
            )
        selected = (
            set(self.manifest["trajectory_ids"])
            if self.manifest is not None and self.smoke_mode
            else set(by_id)
        )
        self.fit_processed([by_id[key] for key in sorted(selected)])

    def fit_processed(self, samples: Sequence[ProcessedSample]) -> None:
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
            checkpoint_dir=self.checkpoint_dir,
            smoke_mode=self.smoke_mode,
        )
        self.artifacts = artifacts
        self.manifest = artifacts.manifest
        self.model = artifacts.model.eval()
        self._diagnostic_scores.clear()
        self.forward_steps = 0
        self.reset()
        self.save(self.checkpoint_dir / "predictor.json")

    def reset(self) -> None:
        self._hidden: torch.Tensor | None = None
        self._previous_base: torch.Tensor | None = None
        self._last_hash: str | None = None
        self._last_position = -1
        self._last_scores: tuple[float, ...] | None = None

    def scores_for_prefix(self, prefix: PredictionInput) -> tuple[float, ...]:
        if self.model is None:
            raise RuntimeError("TRACES-Scope has not been trained or loaded")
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
                logits, self._hidden, self._previous_base = self.model.step(
                    vector, self._hidden, self._previous_base
                )
                scores = logits.sigmoid()[0].cpu().tolist()
            self._last_scores = tuple(float(score) for score in scores)
            self._last_position = event_id
            self._last_hash = prefix_hash(observed)
            self._diagnostic_scores[self._last_hash] = self._last_scores
            self.forward_steps += 1
        return self._last_scores

    def predict(self, prediction_input: PredictionInput, horizon: int) -> float:
        if horizon not in self.stage_b_config.horizons:
            raise ValueError(f"Unsupported TRACES-Scope horizon: {horizon}")
        scores = self.scores_for_prefix(prediction_input)
        result = scores[self.stage_b_config.horizons.index(horizon)]
        if not math.isfinite(result) or not 0 <= result <= 1:
            raise ValueError("TRACES-Scope produced an invalid risk score")
        return result

    def monotonicity(self) -> dict:
        pairs = list(self._diagnostic_scores.values())
        if not pairs:
            return {
                "h1_gt_h3": 0,
                "h3_gt_h5": 0,
                "any_violation": 0,
                "prefixes": 0,
                "violation_rate": 0.0,
                "mean_violation_amount": 0.0,
                "max_violation_amount": 0.0,
            }
        if self.stage_b_config.horizons != (1, 3, 5):
            raise ValueError("Monotonicity diagnostics require horizons 1, 3, 5")
        first = [max(a - b, 0.0) for a, b, _ in pairs]
        second = [max(b - c, 0.0) for _, b, c in pairs]
        amounts = [max(a, b) for a, b in zip(first, second)]
        count = sum(amount > 0 for amount in amounts)
        return {
            "h1_gt_h3": sum(amount > 0 for amount in first),
            "h3_gt_h5": sum(amount > 0 for amount in second),
            "any_violation": count,
            "prefixes": len(pairs),
            "violation_rate": count / len(pairs),
            "mean_violation_amount": sum(amounts) / len(amounts),
            "max_violation_amount": max(amounts),
        }

    def save(self, path: str | Path) -> dict:
        if self.artifacts is None:
            raise RuntimeError("Only a fitted Predictor can save a training bundle")
        return save_bundle(
            path,
            self.artifacts,
            self.provider,
            dataset_hash=self.dataset_hash,
            split_hash=self.split_hash,
            random_seed=self.stage_b_training.seed,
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
    ) -> "TRACESScopePredictor":
        model, bundle = load_bundle(
            path,
            provider,
            expected_fold=expected_fold,
            expected_dataset_hash=expected_dataset_hash,
            expected_split_hash=expected_split_hash,
            device=device,
        )
        architecture = dict(bundle["stage_b_architecture"])
        architecture["horizons"] = tuple(architecture["horizons"])
        predictor = cls(
            provider,
            fold=bundle["fold"],
            train_ids=set(),
            dataset_hash=bundle["dataset_hash"],
            split_hash=bundle["split_hash"],
            checkpoint_dir=Path(path).parent,
            rmb_config=RMBConfig(**bundle["rmb_architecture"]),
            rmb_training=RMBTrainingConfig(**bundle["rmb_training"]),
            stage_b_config=StageBConfig(**architecture),
            stage_b_training=StageBTrainingConfig(**bundle["stage_b_training"]),
        )
        predictor.model = model.eval()
        return predictor
