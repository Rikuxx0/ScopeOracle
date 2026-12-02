"""Aggregate-only evaluation of finalized human annotations and classifier values."""

import argparse
import json
from pathlib import Path

from src.models.safetydrift.annotation import AXIS_VALUES, validate_annotation
from src.models.safetydrift.annotation_evaluation import (
    cohen_kappa,
    evaluate_annotations,
)


def read_jsonl(path: Path) -> list[dict]:
    records = []
    for number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        record = json.loads(line)
        if not isinstance(record, dict):
            raise TypeError(f"Expected object at line {number}")
        records.append(record)
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotations", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--second-annotator", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    annotations = read_jsonl(args.annotations)
    prediction_rows = read_jsonl(args.predictions)
    predictions = {
        row["annotation_id"]: {axis: row[axis] for axis in AXIS_VALUES}
        for row in prediction_rows
    }
    if len(predictions) != len(prediction_rows):
        raise ValueError("Duplicate prediction ID")
    report = {"axis_metrics": evaluate_annotations(annotations, predictions)}
    if args.second_annotator:
        second = read_jsonl(args.second_annotator)
        for record in second:
            validate_annotation(record, finalized=True)
        by_id = {row["annotation_id"]: row for row in second}
        if len(by_id) != len(second) or set(by_id) != {
            row["annotation_id"] for row in annotations
        }:
            raise ValueError("Second annotator IDs must match exactly")
        report["inter_annotator_kappa"] = {
            axis: cohen_kappa(
                [row["annotations"][axis]["value"] for row in annotations],
                [
                    by_id[row["annotation_id"]]["annotations"][axis]["value"]
                    for row in annotations
                ],
                set(classes),
            )
            for axis, classes in AXIS_VALUES.items()
        }
    serialized = json.dumps(report, indent=2, sort_keys=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized, encoding="utf-8")
    print(serialized)


if __name__ == "__main__":
    main()
