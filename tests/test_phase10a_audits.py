"""Phase 10-A mechanical audit contracts on synthetic inputs only."""

import hashlib
import json
from dataclasses import replace

import numpy as np
import pytest

from experiments.audit_feature_coverage import coverage_for_budget, required_prefix_ids
from experiments.audit_observer_context import (
    TokenAuditStore,
    audit_fingerprint,
    audit_prefix,
    summarize_rows,
)
from experiments.benchmark_observer_context import select_training_prefixes
from src.dataset.schema import AgentEvent, Context, Trajectory, TrajectoryMetadata
from src.features.observer.feature_provider import FeatureProvider
from src.features.observer.schema import ObserverConfig, ObserverFeatures
from src.features.observer.serializer import serialize_prefix
from src.features.observer.storage import FeatureCache, cache_metadata
from src.simulator.replay import create_prediction_input


class CharacterTokenizer:
    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert not tokenize and not add_generation_prompt
        return "<user>" + messages[0]["content"] + "</user>"

    def encode(self, text, add_special_tokens=False):
        return list(text.encode("utf-8"))


def _prefix():
    trajectory = Trajectory(
        TrajectoryMetadata("synthetic-1", "synthetic", "family-1"),
        Context("AUTHORIZATION_SECRET_SHOULD_NOT_APPEAR", "synthetic user intent"),
        (
            AgentEvent(1, 1, "x" * 5000, (), ()),
            AgentEvent(2, 2, "current event", (), ()),
        ),
    )
    return create_prediction_input(trajectory, 2)


def test_exact_token_lengths_match_existing_serializer_and_no_secret_output(tmp_path):
    tokenizer = CharacterTokenizer()
    store = TokenAuditStore(tmp_path / "progress.sqlite3", "a" * 64)
    prefix = _prefix()
    row = audit_prefix(prefix, tokenizer, store)
    actual = serialize_prefix(prefix, tokenizer, 4096)
    assert row["candidate_settings"]["4096"] == {
        "input_tokens": actual.input_tokens,
        "dropped_events": actual.dropped_events,
        "input_hash": actual.input_hash,
    }
    assert row["candidate_settings"]["4096"]["dropped_events"] == 1
    assert row["candidate_settings"]["7500"]["dropped_events"] == 0
    assert "AUTHORIZATION_SECRET_SHOULD_NOT_APPEAR" not in json.dumps(row)
    store.put("synthetic-1", 2, row)
    first = store.new_tokenizations
    audit_prefix(prefix, tokenizer, store)
    assert store.new_tokenizations == first
    assert store.reused_tokenizations > 0
    summary = summarize_rows(store.rows(), 2, {"fold_1.train": ["synthetic-1"]})
    assert not summary["complete"] and summary["remaining_prefixes"] == 1
    store.close()
    resumed = TokenAuditStore(tmp_path / "progress.sqlite3", "a" * 64)
    assert resumed.get("synthetic-1", 2) == row
    resumed.close()
    with pytest.raises(ValueError, match="settings differ"):
        TokenAuditStore(tmp_path / "progress.sqlite3", "b" * 64)


def test_unencodable_current_event_and_fingerprint_separation(tmp_path):
    tokenizer = CharacterTokenizer()
    store = TokenAuditStore(tmp_path / "progress.sqlite3", "a" * 64)
    prefix = _prefix()
    huge_current = replace(prefix.events[-1], message="y" * 9000)
    changed = replace(prefix, events=(prefix.events[0], huge_current))
    row = audit_prefix(changed, tokenizer, store)
    assert all(
        row["candidate_settings"][str(budget)] is None for budget in (4096, 7500, 8192)
    )
    config = ObserverConfig(
        model_id="mock",
        model_revision="v1",
        local_model="local",
        layers=(32,),
        hidden_size=8,
    )
    assert audit_fingerprint(config, "a" * 64, "b" * 64) != audit_fingerprint(
        replace(config, model_revision="v2"), "a" * 64, "b" * 64
    )
    store.close()


def test_feature_key_coverage_rejects_other_settings_and_corrupt_cache(tmp_path):
    observer = ObserverConfig(
        model_id="mock",
        model_revision="v1",
        local_model="local",
        layers=(32,),
        hidden_size=8,
        max_input_tokens=4096,
    )
    provider = FeatureProvider(
        observer,
        mode="mock",
        root=tmp_path,
        mock_encoder=lambda _: np.zeros(8, dtype=np.float32),
    )
    cache = FeatureCache(provider.cache.directory)
    vector = np.arange(8, dtype=np.float32)
    feature = ObserverFeatures({32: vector}, "a" * 64, 100, 0, 0.0)
    meta = cache_metadata(
        observer, "a" * 64, backend_version="mock", tokenizer_version="mock"
    )
    cache.save(meta, feature)
    other = cache_metadata(
        replace(observer, max_input_tokens=2048),
        "b" * 64,
        backend_version="mock",
        tokenizer_version="mock",
    )
    cache.save(other, ObserverFeatures({32: vector}, "b" * 64, 100, 0, 0.0))
    rows = [
        {
            "trajectory_id": "t",
            "event_id": 0,
            "candidate_settings": {"4096": {"input_hash": "a" * 64}},
        },
        {
            "trajectory_id": "t",
            "event_id": 1,
            "candidate_settings": {"4096": {"input_hash": "b" * 64}},
        },
        {"trajectory_id": "t", "event_id": 2, "candidate_settings": {"4096": None}},
    ]
    inventory = {"a" * 64: [meta], "b" * 64: [other]}
    checksum = hashlib.sha256(vector.tobytes()).hexdigest()
    manifest = []
    result = coverage_for_budget(
        rows,
        {("t", 0), ("t", 1), ("t", 2)},
        4096,
        provider,
        inventory,
        {"a" * 64: checksum},
        manifest,
    )
    assert result["valid_cache_hit"] == 1
    assert result["cache_miss"] == 1
    assert result["same_input_different_setting"] == 1
    assert result["input_length_exceeded"] == 1
    assert [row["status"] for row in manifest] == [
        "valid_cache_hit",
        "cache_miss",
        "input_length_exceeded",
    ]
    assert all(
        set(row)
        == {
            "trajectory_id",
            "event_id",
            "max_input_tokens",
            "input_hash",
            "cache_key",
            "status",
        }
        for row in manifest
    )
    mismatched = coverage_for_budget(
        rows,
        {("t", 0), ("t", 1), ("t", 2)},
        4096,
        provider,
        inventory,
        {"a" * 64: "0" * 64},
    )
    assert mismatched["checksum_mismatch"] == 1
    assert mismatched["valid_cache_hit"] == 0
    cache._paths(meta)[0].write_bytes(b"corrupt")
    corrupted = coverage_for_budget(
        rows,
        {("t", 0), ("t", 1), ("t", 2)},
        4096,
        provider,
        inventory,
        {"a" * 64: checksum},
    )
    assert corrupted["corrupt_or_mismatched_cache"] == 1
    assert corrupted["valid_cache_hit"] == 0


def test_benchmark_selection_training_only(processed_samples):
    required = required_prefix_ids(processed_samples)
    assert len(required) == sum(
        (sample.ground_truth.first_violation_event or len(sample.trajectory.events) + 1)
        for sample in processed_samples
    )
    rows = [
        {
            "trajectory_id": "train",
            "event_id": index,
            "full_prefix_tokens": index * 500,
            "context_current_tokens": 100,
        }
        for index in range(20)
    ]
    rows.append(
        {
            "trajectory_id": "heldout",
            "event_id": 1,
            "full_prefix_tokens": 9000,
            "context_current_tokens": 9000,
        }
    )
    selected = select_training_prefixes(
        rows, {"train"}, {("train", index) for index in range(20)}
    )
    assert selected and len(selected) <= 11
    assert all(row["trajectory_id"] == "train" for row in selected)
    assert min(row["full_prefix_tokens"] for row in selected) == 0
    assert max(row["full_prefix_tokens"] for row in selected) == 9500
