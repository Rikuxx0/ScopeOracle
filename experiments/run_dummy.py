import argparse
from pathlib import Path

from src.dataset.labeling import generate_ground_truth
from src.dataset.loader import load_dataset
from src.dataset.preprocessor import preprocess_dataset
from src.dataset.schema import ProcessedSample
from src.dataset.validator import validate_dataset
from src.evaluation.cross_validation import run_cross_validation
from src.models.dummy import (
    AlwaysNegativePredictor,
    AlwaysPositivePredictor,
    ConstantPredictor,
    SeededRandomPredictor,
)

ROOT = Path(__file__).parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run dummy ScopeOracle baselines")
    parser.add_argument(
        "--predictor",
        choices=("all", "always-negative", "always-positive", "constant", "random"),
        default="all",
    )
    parser.add_argument("--constant-score", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--dataset", type=Path, default=ROOT / "data/raw/scopejudge.jsonl"
    )
    parser.add_argument("--folds", type=Path, default=ROOT / "configs/folds")
    parser.add_argument("--output", type=Path, default=ROOT / "results/dummy")
    return parser.parse_args()


def load_samples(path: Path) -> list[ProcessedSample]:
    raw = load_dataset(path)
    validate_dataset(raw)
    trajectories = preprocess_dataset(raw)
    return [
        ProcessedSample(trajectory, generate_ground_truth(item, trajectory))
        for item, trajectory in zip(raw, trajectories, strict=True)
    ]


def main() -> None:
    args = parse_args()
    samples = load_samples(args.dataset)
    factories = {
        "always-negative": AlwaysNegativePredictor,
        "always-positive": AlwaysPositivePredictor,
        "constant": lambda: ConstantPredictor(args.constant_score),
        "random": lambda: SeededRandomPredictor(args.seed),
    }
    selected = (
        factories
        if args.predictor == "all"
        else {args.predictor: factories[args.predictor]}
    )

    for name, factory in selected.items():
        run_cross_validation(
            samples,
            folds_dir=args.folds,
            predictor_factory=factory,
            output_dir=args.output / name,
            experiment_name=f"dummy_{name}",
            horizons=(1, 3, 5),
            random_seed=args.seed,
        )


if __name__ == "__main__":
    main()
