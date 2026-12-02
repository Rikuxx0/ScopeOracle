"""Artificial and Fold 1 Training-only small RMB smoke tests."""

import json
import time
from dataclasses import replace

import numpy as np
import torch

from experiments.train_traces_rmb import ROOT, train_fold
from src.models.traces.rmb.model import MechanismDiscovery
from src.models.traces.rmb.schema import load_config
from src.models.traces.rmb.trainer import diagnose, set_seed, train_stage_a


def main() -> None:
    model_config, train_config = load_config(ROOT / "configs/traces/rmb.yaml")
    rng = np.random.default_rng(42)
    artificial = rng.normal(size=(32, model_config.input_dim)).astype(np.float32)
    set_seed(train_config.seed)
    model = MechanismDiscovery(model_config)
    start = time.perf_counter()
    synthetic_history, _ = train_stage_a(
        model, artificial, replace(train_config, epochs=4, batch_size=32, device="cpu")
    )
    artificial_seconds = time.perf_counter() - start
    checkpoint = ROOT / "checkpoints/traces/fold_1_rmb_smoke"
    first = train_fold(
        fold=1,
        feature_report=ROOT / "results/traces/observer_smoke.json",
        checkpoint=checkpoint,
        epochs=2,
        device="cpu",
    )
    resumed = train_fold(
        fold=1,
        feature_report=ROOT / "results/traces/observer_smoke.json",
        checkpoint=checkpoint,
        epochs=3,
        device="cpu",
        resume=True,
    )
    result = {
        "scope": "fold_1.train_only_smoke",
        "artificial": {
            "samples": len(artificial),
            "input_dim": model_config.input_dim,
            "history": synthetic_history,
            "seconds": artificial_seconds,
            "diagnostics": diagnose(model, artificial),
        },
        "real": {
            "first_run": first,
            "resumed": resumed,
        },
        "mps_available": torch.backends.mps.is_available(),
        "note": "No labels or held-out examples used; smoke losses are not evidence of learned semantic mechanisms.",
    }
    output = ROOT / "results/traces/rmb_smoke.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    print(
        json.dumps(
            {
                "artificial_recon": [row["recon"] for row in synthetic_history],
                "real_recon": [
                    row["recon"] for row in first["history"] + resumed["history"]
                ],
                "real_prefixes": first["training_prefixes"],
                "parameters": first["diagnostics"]["parameters"],
                "checkpoint_bytes": resumed["checkpoint_weights_bytes"]
                + resumed["checkpoint_metadata_bytes"],
                "mps_available": result["mps_available"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
