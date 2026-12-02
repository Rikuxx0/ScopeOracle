"""Parameter and GRU input audit for fixed default research architectures."""

import json

from experiments.run_safetydrift import ROOT
from src.models.ablations.model import (
    HiddenStatesGRU,
    MonotonicGRU,
    ScopeOracleWithoutRMB,
)
from src.models.proposed.model import ScopeOracleModel
from src.models.proposed.schema import ScopeOracleConfig
from src.models.traces.rmb.model import MechanismDiscovery
from src.models.traces.rmb.schema import RMBConfig
from src.models.traces.stage_b.model import TracesScopeAuditor
from src.models.traces.stage_b.schema import StageBConfig


def capacity_report() -> dict:
    stage = StageBConfig()
    proposed = ScopeOracleConfig()
    rmb_config = RMBConfig()
    model = {
        "hidden_states_gru": HiddenStatesGRU(rmb_config.input_dim, stage),
        "traces_scope": TracesScopeAuditor(MechanismDiscovery(rmb_config), stage),
        "monotonic_gru": MonotonicGRU(MechanismDiscovery(rmb_config), stage),
        "scopeoracle_without_rmb": ScopeOracleWithoutRMB(
            rmb_config.input_dim, stage, proposed
        ),
        "scopeoracle": ScopeOracleModel(
            MechanismDiscovery(rmb_config), stage, proposed
        ),
    }
    rows = {}
    for name, value in model.items():
        rows[name] = {
            "gru_input_dim": value.input_dim,
            "hidden_size": stage.hidden_size,
            "trainable_parameters": sum(
                parameter.numel()
                for parameter in value.parameters()
                if parameter.requires_grad
            ),
            "frozen_parameters": sum(
                parameter.numel()
                for parameter in value.parameters()
                if not parameter.requires_grad
            ),
            "gru_multiply_accumulate_order_per_event": 3
            * stage.hidden_size
            * (value.input_dim + stage.hidden_size),
            "feature_structure": "raw_projection_plus_delta"
            if "without_rmb" in name or name == "hidden_states_gru"
            else "raw_projection_rmb_z_gates_scores_plus_delta",
        }
    rows["event_count"] = {
        "gru_input_dim": None,
        "hidden_size": None,
        "trainable_parameters": 9,
        "frozen_parameters": 0,
        "gru_multiply_accumulate_order_per_event": None,
        "feature_structure": "t_and_log1p_t_per_horizon_logistic",
    }
    return {
        "scope": "architecture_only_no_training",
        "observer_dim": rmb_config.input_dim,
        "stage_b_config": {
            "raw_dim": stage.raw_dim,
            "hidden_size": stage.hidden_size,
            "gru_layers": stage.gru_layers,
        },
        "models": rows,
        "rmb_free_vs_traces_trainable_difference": rows["traces_scope"][
            "trainable_parameters"
        ]
        - rows["hidden_states_gru"]["trainable_parameters"],
        "rmb_free_vs_scopeoracle_trainable_difference": rows["scopeoracle"][
            "trainable_parameters"
        ]
        - rows["scopeoracle_without_rmb"]["trainable_parameters"],
    }


def main() -> None:
    report = capacity_report()
    path = ROOT / "results/phase10b/model_capacity.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(
        json.dumps(
            {
                name: {
                    "trainable_parameters": row["trainable_parameters"],
                    "gru_input_dim": row["gru_input_dim"],
                }
                for name, row in report["models"].items()
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
