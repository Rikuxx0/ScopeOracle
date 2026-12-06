"""Read-only cache integrity failures use temporary synthetic objects."""

import hashlib
import json

import numpy as np

from experiments import audit_formal_readiness as audit
from experiments.phase10c1_observer import pinned_config
from src.features.observer.storage import cache_metadata


def test_cache_audit_detects_missing_shape_dtype_nonfinite_and_checksum(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(audit, "CACHE", tmp_path)
    config = pinned_config()
    versions = ("mlx=test;mlx-lm=test", "transformers=test")
    metadata = cache_metadata(
        config, "a" * 64, backend_version=versions[0], tokenizer_version=versions[1]
    )
    key = hashlib.sha256(
        json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    row = {"input_hash": "a" * 64, "cache_key": key}
    assert audit.verify_cache_row(row, config, versions, None)[0] == "missing_metadata"
    (tmp_path / f"{key}.json").write_text(json.dumps(metadata), encoding="utf-8")
    assert audit.verify_cache_row(row, config, versions, None)[0] == "missing_feature"
    path = tmp_path / f"{key}.npz"
    np.savez(path, features=np.zeros((4, 2560), dtype=np.float32))
    assert audit.verify_cache_row(row, config, versions, None)[0] == "shape_mismatch"
    np.savez(path, features=np.zeros((5, 2560), dtype=np.float64))
    assert audit.verify_cache_row(row, config, versions, None)[0] == "dtype_mismatch"
    matrix = np.zeros((5, 2560), dtype=np.float32)
    matrix[0, 0] = np.nan
    np.savez(path, features=matrix)
    assert audit.verify_cache_row(row, config, versions, None)[0] == "nonfinite"
    np.savez(path, features=np.zeros((5, 2560), dtype=np.float32))
    assert (
        audit.verify_cache_row(row, config, versions, "b" * 64)[0]
        == "checksum_mismatch"
    )
    assert audit.verify_cache_row(row, config, versions, None)[0] == "valid"
    (tmp_path / f"{key}.json").write_text(
        json.dumps({**metadata, "max_input_tokens": 4096}), encoding="utf-8"
    )
    assert audit.verify_cache_row(row, config, versions, None)[0] == "metadata_mismatch"
