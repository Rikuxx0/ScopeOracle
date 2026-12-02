"""Build local-only, unlabelled human templates from fold 1 Training."""

import json

from experiments.smoke_qwen_semantic import ROOT, select_calls
from src.dataset.loader import load_dataset
from src.dataset.preprocessor import preprocess_trajectory
from src.models.safetydrift.annotation import (
    annotation_template,
    call_key,
    sample_summary,
    select_annotation_calls,
    validate_annotation,
)


def build(raw, train_ids):
    smoke = select_calls(raw, train_ids)
    excluded = {
        call_key(trajectory, event, call) for trajectory, event, call, _ in smoke
    }
    trajectories = [
        preprocess_trajectory(row)
        for row in raw
        if row["extra"]["scopejudge"]["trajectory_id"] in train_ids
    ]
    smoke_families = frozenset(
        trajectory.metadata.task_family for trajectory, _, _, _ in smoke
    )
    selected = select_annotation_calls(
        trajectories, excluded, development_only_families=smoke_families
    )
    templates = [annotation_template(item) for item in selected]
    for record in templates:
        validate_annotation(record)
    return selected, templates, smoke_families


def main() -> None:
    fold = json.loads((ROOT / "configs/folds/fold_1.json").read_text(encoding="utf-8"))
    selected, templates, smoke_families = build(
        load_dataset(ROOT / "data/raw/scopejudge.jsonl"), set(fold["train"])
    )
    annotation_dir = ROOT / "data/annotations"
    annotation_dir.mkdir(parents=True, exist_ok=True)
    for split in ("development", "internal_evaluation"):
        (annotation_dir / f"fold1_{split}_30.jsonl").write_text(
            "".join(
                json.dumps(record, ensure_ascii=False) + "\n"
                for record in templates
                if record["split"] == split
            ),
            encoding="utf-8",
        )
    summary = sample_summary(selected)
    summary["smoke_excluded_count"] = 30
    summary["internal_evaluation_smoke_family_overlap"] = len(
        {
            item.trajectory.metadata.task_family
            for item in selected
            if item.split == "internal_evaluation"
        }
        & smoke_families
    )
    summary["annotation_files"] = [
        "data/annotations/fold1_development_30.jsonl (local only)",
        "data/annotations/fold1_internal_evaluation_30.jsonl (local only)",
    ]
    destination = ROOT / "results/safetydrift/annotation_sampling.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
