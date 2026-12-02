"""Fold-scoped ablation predictors using the existing causal feature provider."""

import hashlib
import json
import math
from collections.abc import Callable, Sequence
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from src.dataset.schema import ProcessedSample
from src.models.base import Predictor, TrainingSample
from src.models.proposed.losses import forecast_probability_loss
from src.models.proposed.schema import ScopeOracleConfig
from src.models.traces.feature_provider import FeatureProvider, prefix_hash
from src.models.traces.rmb.model import MechanismDiscovery
from src.models.traces.rmb.trainer import resolve_device, set_seed
from src.models.traces.stage_b.dataset import (
    build_training_sequences,
    collate_sequences,
    training_event_ids,
)
from src.models.traces.stage_b.losses import forecast_loss
from src.models.traces.stage_b.schema import StageBConfig, StageBTrainingConfig
from src.models.traces.stage_b.trainer import training_pos_weight
from src.simulator.replay import create_prediction_input
from src.simulator.schema import PredictionInput

from .model import HiddenStatesGRU, MonotonicGRU, ScopeOracleWithoutRMB

KINDS = {"hidden_states_gru", "monotonic_gru", "scopeoracle_without_rmb"}


class AblationPredictor(Predictor):
    def __init__(
        self,
        provider: FeatureProvider,
        *,
        kind: str,
        fold: int,
        train_ids: set[str],
        dataset_hash: str,
        split_hash: str,
        stage_config: StageBConfig | None = None,
        training_config: StageBTrainingConfig | None = None,
        proposed_config: ScopeOracleConfig | None = None,
        rmb: MechanismDiscovery | None = None,
    ) -> None:
        if kind not in KINDS or fold < 1 or not train_ids:
            raise ValueError("Invalid ablation kind, Fold, or Training IDs")
        if kind == "monotonic_gru" and rmb is None:
            raise ValueError("Monotonic GRU requires the Fold-specific RMB")
        if kind != "monotonic_gru" and rmb is not None:
            raise ValueError("RMB-free ablations must not receive an RMB")
        self.provider = provider
        self.kind = kind
        self.fold = fold
        self.train_ids = set(train_ids)
        self.dataset_hash = dataset_hash
        self.split_hash = split_hash
        self.stage_config = stage_config or StageBConfig()
        self.training_config = training_config or StageBTrainingConfig()
        self.proposed_config = proposed_config or ScopeOracleConfig()
        self.rmb = deepcopy(rmb) if rmb is not None else None
        if kind == "scopeoracle_without_rmb" and (
            self.stage_config.hidden_size != self.proposed_config.hidden_dim
            or self.stage_config.horizons != self.proposed_config.horizons
        ):
            raise ValueError("Raw ScopeOracle settings differ")
        self.model = None
        self.history: list[dict] = []
        self.reset()

    @property
    def name(self) -> str:
        return self.kind

    def _new_model(self):
        set_seed(self.training_config.seed)
        dim = self.provider.observer.hidden_size
        if self.kind == "hidden_states_gru":
            return HiddenStatesGRU(dim, self.stage_config)
        if self.kind == "scopeoracle_without_rmb":
            return ScopeOracleWithoutRMB(dim, self.stage_config, self.proposed_config)
        if self.rmb.config.input_dim != dim:
            raise ValueError("Observer and RMB dimensions differ")
        return MonotonicGRU(deepcopy(self.rmb), self.stage_config)

    def fit(self, samples: Sequence[TrainingSample]) -> None:
        by_id: dict[str, ProcessedSample] = {}
        for item in samples:
            if item.source_sample is None:
                raise ValueError("Ablation training requires Training source samples")
            source = item.source_sample
            identifier = source.trajectory.metadata.trajectory_id
            if identifier in by_id and by_id[identifier] != source:
                raise ValueError("Conflicting Training records")
            by_id[identifier] = source
        if set(by_id) != self.train_ids:
            raise ValueError("Ablation fit requires exactly the Fold Training IDs")
        self.fit_processed([by_id[key] for key in sorted(by_id)])

    def fit_processed(self, samples: Sequence[ProcessedSample]) -> None:
        if {
            item.trajectory.metadata.trajectory_id for item in samples
        } != self.train_ids:
            raise ValueError("Only complete Fold Training samples may fit")
        features = {}
        for sample in samples:
            trajectory = sample.trajectory
            identifier = trajectory.metadata.trajectory_id
            for event_id in training_event_ids(sample):
                prefix = create_prediction_input(trajectory, event_id)
                features[(identifier, event_id)] = self.provider.get(prefix).vector
        sequences = build_training_sequences(
            list(samples), features, self.train_ids, horizons=self.stage_config.horizons
        )
        model = self._new_model()
        device = resolve_device(self.training_config.device)
        model.to(device)
        pos_weight = (
            training_pos_weight(sequences).to(device)
            if self.training_config.use_pos_weight
            else None
        )
        parameters = [
            parameter for parameter in model.parameters() if parameter.requires_grad
        ]
        optimizer = torch.optim.AdamW(
            parameters,
            lr=self.training_config.learning_rate,
            weight_decay=self.training_config.weight_decay,
        )
        history = []
        for epoch in range(1, self.training_config.epochs + 1):
            generator = torch.Generator().manual_seed(self.training_config.seed + epoch)
            order = torch.randperm(len(sequences), generator=generator).tolist()
            model.train()
            valid_total = 0
            weighted_loss = 0.0
            for offset in range(0, len(order), self.training_config.batch_size):
                batch = collate_sequences(
                    [
                        sequences[index]
                        for index in order[
                            offset : offset + self.training_config.batch_size
                        ]
                    ]
                )
                x = batch["features"].to(device)
                padding = batch["padding_mask"].to(device)
                output = model(x, padding)
                labels = batch["labels"].to(device)
                label_mask = batch["label_mask"].to(device)
                if self.kind == "hidden_states_gru":
                    loss, valid = forecast_loss(
                        output["horizon_logits"],
                        labels,
                        label_mask,
                        padding,
                        pos_weight,
                    )
                else:
                    loss, valid = forecast_probability_loss(
                        output["horizon_scores"],
                        labels,
                        label_mask,
                        padding,
                        pos_weight=pos_weight,
                        epsilon=self.proposed_config.bce_epsilon,
                    )
                if valid:
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        parameters, self.training_config.grad_clip_norm
                    )
                    optimizer.step()
                    valid_total += valid
                    weighted_loss += float(loss.detach().cpu()) * valid
            history.append(
                {
                    "epoch": epoch,
                    "valid_labels": valid_total,
                    "loss": weighted_loss / valid_total if valid_total else None,
                }
            )
        self.model = model.eval()
        self.history = history
        self.reset()

    def reset(self) -> None:
        self._hidden = None
        self._previous_base = None
        self._last_position = -1
        self._last_hash = None
        self._last_scores = None

    def scores_for_prefix(self, prefix: PredictionInput) -> tuple[float, ...]:
        if self.model is None:
            raise RuntimeError("Ablation is not fitted or loaded")
        current_hash = prefix_hash(prefix)
        if current_hash == self._last_hash and self._last_scores is not None:
            return self._last_scores
        if self._last_position >= 0:
            old = PredictionInput(
                prefix.context,
                self._last_position,
                prefix.events[: self._last_position],
            )
            if (
                self._last_position > prefix.current_event
                or prefix_hash(old) != self._last_hash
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
                scores, self._hidden, self._previous_base = self.model.step(
                    vector, self._hidden, self._previous_base
                )
            self._last_scores = tuple(
                float(value) for value in scores[0].cpu().tolist()
            )
            self._last_position = event_id
            self._last_hash = prefix_hash(observed)
        return self._last_scores

    def predict(self, prediction_input: PredictionInput, horizon: int) -> float:
        if horizon not in self.stage_config.horizons:
            raise ValueError("Unsupported ablation Horizon")
        result = self.scores_for_prefix(prediction_input)[
            self.stage_config.horizons.index(horizon)
        ]
        if not math.isfinite(result) or not 0 <= result <= 1:
            raise ValueError("Ablation produced an invalid probability")
        return result

    @property
    def trainable_parameters(self) -> int:
        if self.model is None:
            raise RuntimeError("Model has not been fitted or loaded")
        return sum(
            parameter.numel()
            for parameter in self.model.parameters()
            if parameter.requires_grad
        )

    def save(self, path: str | Path) -> None:
        if self.model is None:
            raise RuntimeError("Cannot save an unfitted ablation")
        base = Path(path)
        base.parent.mkdir(parents=True, exist_ok=True)
        weights = base.with_suffix(".safetensors")
        save_file(
            {
                key: value.detach().cpu().contiguous()
                for key, value in self.model.state_dict().items()
            },
            str(weights),
        )
        metadata = {
            "version": 1,
            "kind": self.kind,
            "fold": self.fold,
            "train_ids": sorted(self.train_ids),
            "dataset_hash": self.dataset_hash,
            "split_hash": self.split_hash,
            "provider_identity": self.provider.identity,
            "stage_config": asdict(self.stage_config),
            "training_config": asdict(self.training_config),
            "proposed_config": asdict(self.proposed_config),
            "rmb_config": asdict(self.rmb.config) if self.rmb is not None else None,
            "weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
            "history": self.history,
            "trainable_parameters": self.trainable_parameters,
        }
        base.with_suffix(".json").write_text(
            json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8"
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
    ) -> "AblationPredictor":
        base = Path(path)
        metadata = json.loads(base.with_suffix(".json").read_text(encoding="utf-8"))
        if (
            metadata.get("version") != 1
            or metadata["provider_identity"] != provider.identity
        ):
            raise ValueError("Ablation checkpoint format or Observer identity mismatch")
        for name, expected in (
            ("fold", expected_fold),
            ("dataset_hash", expected_dataset_hash),
            ("split_hash", expected_split_hash),
        ):
            if expected is not None and metadata[name] != expected:
                raise ValueError(f"Ablation checkpoint {name} mismatch")
        weights = base.with_suffix(".safetensors")
        if (
            hashlib.sha256(weights.read_bytes()).hexdigest()
            != metadata["weights_sha256"]
        ):
            raise ValueError("Ablation weights checksum mismatch")
        stage = dict(metadata["stage_config"])
        stage["horizons"] = tuple(stage["horizons"])
        proposed = dict(metadata["proposed_config"])
        proposed["horizons"] = tuple(proposed["horizons"])
        rmb = None
        if metadata["rmb_config"] is not None:
            from src.models.traces.rmb.schema import RMBConfig

            rmb = MechanismDiscovery(RMBConfig(**metadata["rmb_config"]))
        instance = cls(
            provider,
            kind=metadata["kind"],
            fold=metadata["fold"],
            train_ids=set(metadata["train_ids"]),
            dataset_hash=metadata["dataset_hash"],
            split_hash=metadata["split_hash"],
            stage_config=StageBConfig(**stage),
            training_config=StageBTrainingConfig(**metadata["training_config"]),
            proposed_config=ScopeOracleConfig(**proposed),
            rmb=rmb,
        )
        instance.model = instance._new_model()
        instance.model.load_state_dict(load_file(str(weights)), strict=True)
        instance.model.eval()
        instance.history = metadata["history"]
        if instance.trainable_parameters != metadata["trainable_parameters"]:
            raise ValueError("Ablation parameter count mismatch")
        return instance


def make_fold_predictor_factory(
    *,
    kind: str,
    folds_dir: str | Path,
    provider_factory: Callable[[int], FeatureProvider],
    dataset_hash: str,
    stage_config: StageBConfig,
    training_config: StageBTrainingConfig,
    proposed_config: ScopeOracleConfig | None = None,
    rmb_factory: Callable[[int], MechanismDiscovery] | None = None,
):
    """Build independent Fold predictors in the common CV runner's order."""
    from src.evaluation.cross_validation import load_fold

    paths = sorted(Path(folds_dir).glob("fold_*.json"))
    if not paths or kind not in KINDS:
        raise ValueError("Fold files and a known ablation kind are required")
    if (kind == "monotonic_gru") != (rmb_factory is not None):
        raise ValueError("Monotonic GRU alone requires a Fold-specific RMB factory")
    position = 0

    def factory() -> AblationPredictor:
        nonlocal position
        if position >= len(paths):
            raise ValueError("Ablation factory called beyond Fold count")
        path = paths[position]
        position += 1
        number = int(path.stem.removeprefix("fold_"))
        fold = load_fold(path)
        return AblationPredictor(
            provider_factory(number),
            kind=kind,
            fold=number,
            train_ids=set(fold.train),
            dataset_hash=dataset_hash,
            split_hash=hashlib.sha256(path.read_bytes()).hexdigest(),
            stage_config=stage_config,
            training_config=training_config,
            proposed_config=proposed_config,
            rmb=rmb_factory(number) if rmb_factory is not None else None,
        )

    return factory
