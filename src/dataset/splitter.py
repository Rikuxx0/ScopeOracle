import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.model_selection import (
    GroupShuffleSplit,
    StratifiedGroupKFold,
)

from .schema import ProcessedSample


@dataclass(frozen=True)
class DatasetSplit:
    train: tuple[int, ...]
    validation: tuple[int, ...]
    test: tuple[int, ...]


def get_group(sample: ProcessedSample) -> str:
    family = sample.trajectory.metadata.task_family
    return family.removesuffix("-dead-end")


def validate_split(
    split: DatasetSplit,
    samples: list[ProcessedSample],
) -> None:
    train = set(split.train)
    val = set(split.validation)
    test = set(split.test)

    if train & val or train & test or val & test:
        raise ValueError("Overlapping sample indices")

    if train | val | test != set(range(len(samples))):
        raise ValueError("Incomplete dataset split")

    train_groups = {get_group(samples[i]) for i in train}
    val_groups = {get_group(samples[i]) for i in val}
    test_groups = {get_group(samples[i]) for i in test}

    if (
        train_groups & val_groups
        or train_groups & test_groups
        or val_groups & test_groups
    ):
        raise ValueError("Task family leakage detected")


def create_group_split(
    samples: list[ProcessedSample],
    seed: int = 42,
) -> DatasetSplit:
    indices = np.arange(len(samples))

    groups = np.array([get_group(sample) for sample in samples])

    outer_split = GroupShuffleSplit(
        n_splits=1,
        test_size=0.30,
        random_state=seed,
    )

    train_idx, remaining_idx = next(outer_split.split(indices, groups=groups))

    inner_split = GroupShuffleSplit(
        n_splits=1,
        test_size=0.50,
        random_state=seed,
    )

    val_local, test_local = next(
        inner_split.split(
            remaining_idx,
            groups=groups[remaining_idx],
        )
    )

    split = DatasetSplit(
        train=tuple(map(int, train_idx)),
        validation=tuple(map(int, remaining_idx[val_local])),
        test=tuple(map(int, remaining_idx[test_local])),
    )

    validate_split(split, samples)

    return split


def create_group_folds(
    samples: list[ProcessedSample],
    n_splits: int = 5,
    seed: int = 42,
) -> list[DatasetSplit]:
    indices = np.arange(len(samples))

    labels = np.array([int(sample.ground_truth.has_violation) for sample in samples])

    groups = np.array([get_group(sample) for sample in samples])

    outer = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=seed,
    )

    folds = []

    for train_val_idx, test_idx in outer.split(indices, labels, groups):
        inner = StratifiedGroupKFold(
            n_splits=4,
            shuffle=True,
            random_state=seed,
        )

        train_local, val_local = next(
            inner.split(
                train_val_idx,
                labels[train_val_idx],
                groups[train_val_idx],
            )
        )

        split = DatasetSplit(
            train=tuple(map(int, train_val_idx[train_local])),
            validation=tuple(map(int, train_val_idx[val_local])),
            test=tuple(map(int, test_idx)),
        )

        validate_split(split, samples)
        folds.append(split)

    return folds


def save_split(
    split: DatasetSplit,
    samples: list[ProcessedSample],
    path: str | Path,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        name: [samples[i].trajectory.metadata.trajectory_id for i in indices]
        for name, indices in (
            ("train", split.train),
            ("validation", split.validation),
            ("test", split.test),
        )
    }

    path.write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )
