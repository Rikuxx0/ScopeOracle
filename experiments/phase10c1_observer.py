"""固定Serializer v2 Manifest、限定Metal検証、再開可能な特徴抽出を管理する。"""

import argparse
import hashlib
import json
import resource
import zipfile
from dataclasses import replace
from pathlib import Path

import numpy as np

from src.features.observer.feature_provider import FeatureProvider
from src.features.observer.manifest import load_processed_dataset
from src.features.observer.schema import ObserverConfig
from src.features.observer.serializer import (
    COMPRESSED_SERIALIZER_VERSION,
    SERIALIZER_VERSION,
    serialize_prefix_compressed,
)
from src.features.observer.storage import cache_metadata
from src.simulator.replay import create_prediction_input

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "results/audit"
MANIFEST = AUDIT / "observer_required_v2_7500.jsonl"
SMOKE = AUDIT / "compressed_metal_smoke.json"
LEDGER = AUDIT / "observer_extraction_v2_7500.jsonl"


def pinned_config() -> ObserverConfig:
    """Observer Model設定からSerializer v2・7,500 Tokenを固定して返す。"""
    return replace(
        ObserverConfig.from_yaml(ROOT / "configs/traces/observer.yaml"),
        serializer_version=COMPRESSED_SERIALIZER_VERSION,
        max_input_tokens=7500,
    )


def _jsonl(path: Path) -> list[dict]:
    """JSONLファイルを空行を除いて辞書列として読み込む。"""
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]


def _key(metadata: dict) -> str:
    """正規化MetadataのSHA-256 Cache Keyを返す。"""
    return hashlib.sha256(
        json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def build_manifest() -> list[dict]:
    """保存済みToken監査とFold設定から3,049 PrefixのCache Manifestを構築する。"""
    import sqlite3

    summary = json.loads((AUDIT / "compression_audit.json").read_text(encoding="utf-8"))
    if (
        summary["prefixes"] != 4556
        or summary["v2_unencodable"] != 0
        or summary["serializer_version"] != COMPRESSED_SERIALIZER_VERSION
    ):
        raise ValueError("Complete pinned v2 token audit is required")
    required = [
        row
        for row in _jsonl(AUDIT / "observer_required_manifest.jsonl")
        if row["max_input_tokens"] == 7500
    ]
    if len(required) != 3049:
        raise ValueError("Expected 3,049 initial previolation Prefixes")
    training_ids = set(
        json.loads((ROOT / "configs/folds/fold_1.json").read_text(encoding="utf-8"))[
            "train"
        ]
    )
    provider = FeatureProvider(pinned_config(), mode="cache-only", root=ROOT)
    connection = sqlite3.connect(AUDIT / "compression_progress.sqlite3")
    rows = []
    for previous in required:
        identifier, event_id = previous["trajectory_id"], previous["event_id"]
        value = connection.execute(
            "SELECT values_json FROM rows WHERE trajectory_id=? AND event_id=?",
            (identifier, event_id),
        ).fetchone()
        if value is None:
            raise ValueError("Missing v2 audit Prefix")
        audited = json.loads(value[0])
        if audited["status"] != "encodable" or audited["input_tokens"] > 7500:
            raise ValueError("Required Prefix is not encodable")
        metadata = cache_metadata(
            provider.observer,
            audited["input_hash"],
            backend_version=provider.backend_version,
            tokenizer_version=provider.tokenizer_version,
        )
        rows.append(
            {
                "trajectory_id": identifier,
                "event_id": event_id,
                "partition": "fold_1_training"
                if identifier in training_ids
                else "other",
                "input_hash": audited["input_hash"],
                "input_tokens": audited["input_tokens"],
                "original_tokens": audited["original_tokens"],
                "dropped_events": audited["dropped_events"],
                "compressed_observations": audited["compressed_observations"],
                "v1_7500_input_length_exceeded": previous["status"]
                == "input_length_exceeded",
                "cache_key": _key(metadata),
            }
        )
    connection.close()
    if len(rows) != 3049 or len({row["cache_key"] for row in rows}) != 3049:
        raise ValueError("Required v2 keys are incomplete or duplicated")
    rows.sort(key=lambda row: (row["trajectory_id"], row["event_id"]))
    payload = "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows)
    if MANIFEST.exists() and MANIFEST.read_text(encoding="utf-8") != payload:
        raise ValueError("Pinned manifest differs from current model or cache identity")
    MANIFEST.write_text(payload, encoding="utf-8")
    return rows


def compressed_training(rows: list[dict]) -> list[dict]:
    """Training内でv1不可・v2 Observation圧縮対象となるPrefixを選ぶ。"""
    selected = [
        row
        for row in rows
        if row["partition"] == "fold_1_training"
        and row["compressed_observations"] > 0
        and row["v1_7500_input_length_exceeded"]
    ]
    if not selected:
        raise ValueError("No qualifying Fold 1 Training compressed Prefixes")
    return selected


def _context_kept(text: str, prefix) -> bool:
    """Serialize後もSystem PromptとUser Intentの全内容が残るか検証する。"""
    return all(
        json.dumps(value, ensure_ascii=True)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        in text
        for value in (prefix.context.system_prompt, prefix.context.user_intent)
    )


def smoke(rows: list[dict], *, compare_normal: bool) -> None:
    """Metal上で圧縮対象の限定Forwardと任意の通常Prefix比較を行う。"""
    import mlx.core as mx

    if not mx.metal.is_available():
        raise RuntimeError("Metal is unavailable; run this command on the MacBook")
    from src.features.observer.mlx_extractor import MLXObserver

    selected = compressed_training(rows)
    provider = FeatureProvider(pinned_config(), mode="cache-only", root=ROOT)
    observer = MLXObserver.from_local(provider.observer, ROOT)
    samples = {
        sample.trajectory.metadata.trajectory_id: sample.trajectory
        for sample in load_processed_dataset(ROOT / "data/raw/scopejudge.jsonl")
    }
    records = []
    first_vector = None
    for row in selected:
        prefix = create_prediction_input(samples[row["trajectory_id"]], row["event_id"])
        serialized = serialize_prefix_compressed(prefix, observer.tokenizer, 7500)
        if (
            serialized.input_hash != row["input_hash"]
            or serialized.compressed_observations == 0
        ):
            raise ValueError("Smoke input differs from the pinned manifest")
        kept = _context_kept(serialized.text, prefix)
        if not kept:
            raise ValueError("Authorization context was not retained")
        legacy_metadata = cache_metadata(
            replace(
                provider.observer,
                serializer_version=SERIALIZER_VERSION,
                max_input_tokens=4096,
            ),
            serialized.input_hash,
            backend_version=provider.backend_version,
            tokenizer_version=provider.tokenizer_version,
        )
        cache_separated = row["cache_key"] != _key(legacy_metadata)
        if not cache_separated:
            raise ValueError("v1 and v2 cache keys unexpectedly coincide")
        mx.reset_peak_memory()
        try:
            feature = observer.extract(prefix)
            matrix = np.stack(
                [feature.vectors[layer] for layer in provider.observer.layers]
            )
            record = {
                "trajectory_id": row["trajectory_id"],
                "event_id": row["event_id"],
                "success": True,
                "before_tokens": row["original_tokens"],
                "after_tokens": feature.input_tokens,
                "shape": list(matrix.shape),
                "layer32_shape": list(feature.vectors[32].shape),
                "dtype": str(matrix.dtype),
                "nonfinite": int((~np.isfinite(matrix)).sum()),
                "forward_seconds": feature.forward_seconds,
                "cache_key": row["cache_key"],
                "feature_checksum_sha256": hashlib.sha256(matrix.tobytes()).hexdigest(),
                "authorization_context_kept": kept,
                "cache_separated_from_v1_4096": cache_separated,
            }
            if first_vector is None:
                first_vector = feature.vectors[32].copy()
                repeat = observer.extract(prefix).vectors[32]
                record["repeat_layer32_exact_equal"] = bool(
                    np.array_equal(first_vector, repeat)
                )
                record["repeat_layer32_max_abs_difference"] = float(
                    np.max(np.abs(first_vector - repeat))
                )
        except (ValueError, RuntimeError, MemoryError) as exc:
            record = {
                "trajectory_id": row["trajectory_id"],
                "event_id": row["event_id"],
                "success": False,
                "error_type": type(exc).__name__,
                "error": str(exc)[:160],
            }
        record["metal_peak_bytes"] = int(mx.get_peak_memory())
        record["process_peak_rss_bytes"] = resource.getrusage(
            resource.RUSAGE_SELF
        ).ru_maxrss
        records.append(record)
        print(
            f"compressed smoke {len(records)}/{len(selected)}: {'ok' if record['success'] else 'failed'}",
            flush=True,
        )
    comparisons = []
    if compare_normal:
        normal = [
            row
            for row in rows
            if row["partition"] == "fold_1_training"
            and row["compressed_observations"] == 0
            and row["event_id"] > 0
        ]
        normal = sorted(
            normal,
            key=lambda row: (
                abs(row["input_tokens"] - 5000),
                row["trajectory_id"],
                row["event_id"],
            ),
        )[:3]
        smaller = MLXObserver(
            replace(provider.observer, max_input_tokens=4096),
            observer.model,
            observer.tokenizer,
        )
        for row in normal:
            prefix = create_prediction_input(
                samples[row["trajectory_id"]], row["event_id"]
            )
            a = smaller.extract(prefix).vectors[32].astype(np.float64)
            b = observer.extract(prefix).vectors[32].astype(np.float64)
            denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
            comparisons.append(
                {
                    "trajectory_id": row["trajectory_id"],
                    "event_id": row["event_id"],
                    "cosine_similarity": float(np.dot(a, b) / denominator)
                    if denominator
                    else None,
                    "l2_distance": float(np.linalg.norm(a - b)),
                    "max_abs_difference": float(np.max(np.abs(a - b))),
                }
            )
    SMOKE.write_text(
        json.dumps(
            {
                "scope": "fold_1_training_compressed_previolation_only",
                "serializer_version": COMPRESSED_SERIALIZER_VERSION,
                "max_input_tokens": 7500,
                "model_id": provider.observer.model_id,
                "model_revision": provider.observer.model_revision,
                "compressed": records,
                "normal_comparisons": comparisons,
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    print(
        f"saved {SMOKE}; successes={sum(row['success'] for row in records)}/{len(records)}"
    )


def cache_status(rows: list[dict], *, execute: bool) -> None:
    """必須Cacheを照合し、明示execute時のみ欠損特徴を抽出してLedgerへ記録する。"""
    if execute:
        import mlx.core as mx

        if not mx.metal.is_available():
            raise RuntimeError(
                "Metal is unavailable; full extraction requires the MacBook"
            )
    provider = FeatureProvider(
        pinned_config(),
        mode="extract-on-miss" if execute else "cache-only",
        root=ROOT,
        allow_extraction=execute,
    )
    samples = {
        sample.trajectory.metadata.trajectory_id: sample.trajectory
        for sample in load_processed_dataset(ROOT / "data/raw/scopejudge.jsonl")
    }
    expected_checksums = (
        {
            entry["cache_key"]: entry["feature_checksum_sha256_layer32"]
            for entry in _jsonl(LEDGER)
            if entry.get("status") == "valid"
        }
        if LEDGER.exists()
        else {}
    )
    hit = miss = failed = 0
    ledger = LEDGER.open("a", encoding="utf-8") if execute else None
    try:
        for index, row in enumerate(rows, 1):
            prefix = create_prediction_input(
                samples[row["trajectory_id"]], row["event_id"]
            )
            try:
                record = provider.probe(prefix)
                if record.input_hash != row["input_hash"]:
                    raise ValueError(
                        "Manifest input hash differs from current Serializer"
                    )
                was_hit = record.cache_hit
                expected = expected_checksums.get(row["cache_key"])
                if (
                    record.vector is not None
                    and expected is not None
                    and record.feature_hash != expected
                ):
                    raise ValueError(
                        "Cached Layer 32 checksum differs from extraction ledger"
                    )
                if record.vector is None:
                    miss += 1
                    if execute:
                        record = provider.get(prefix)
                else:
                    hit += 1
                if execute:
                    if record.vector is None or record.feature_hash is None:
                        raise ValueError(
                            "Extraction produced no valid Layer 32 feature"
                        )
                    entry = {
                        "trajectory_id": row["trajectory_id"],
                        "event_id": row["event_id"],
                        "cache_key": row["cache_key"],
                        "cache_hit": was_hit,
                        "feature_checksum_sha256_layer32": record.feature_hash,
                        "status": "valid",
                    }
                    ledger.write(json.dumps(entry, sort_keys=True) + "\n")
                    ledger.flush()
            except (
                ValueError,
                RuntimeError,
                MemoryError,
                OSError,
                KeyError,
                zipfile.BadZipFile,
            ) as exc:
                failed += 1
                if execute:
                    ledger.write(
                        json.dumps(
                            {
                                "trajectory_id": row["trajectory_id"],
                                "event_id": row["event_id"],
                                "cache_key": row["cache_key"],
                                "status": "failed",
                                "error_type": type(exc).__name__,
                                "error": str(exc)[:160],
                            },
                            sort_keys=True,
                        )
                        + "\n"
                    )
                    ledger.flush()
            if index % 25 == 0 or index == len(rows):
                print(
                    f"processed={index}/{len(rows)} remaining={len(rows) - index} cache_hit={hit} miss={miss} failed={failed}",
                    flush=True,
                )
    finally:
        if ledger is not None:
            ledger.close()
    print(
        json.dumps(
            {
                "required": len(rows),
                "cache_hit": hit,
                "cache_miss": miss,
                "failed": failed,
                "remaining": miss if not execute else failed,
                "complete": (miss == 0 and failed == 0) if not execute else failed == 0,
            },
            indent=2,
        )
    )


def main() -> None:
    """Manifest、限定Smoke、Cache状態、または明示指定抽出のCLIを実行する。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("manifest", "smoke", "status", "extract"))
    parser.add_argument("--compare-normal", action="store_true")
    parser.add_argument(
        "--execute", action="store_true", help="Required for full extraction"
    )
    args = parser.parse_args()
    rows = build_manifest()
    if args.mode == "manifest":
        print(
            json.dumps(
                {
                    "required": len(rows),
                    "compressed_fold1_training": len(compressed_training(rows)),
                    "manifest": str(MANIFEST),
                },
                indent=2,
            )
        )
    elif args.mode == "smoke":
        smoke(rows, compare_normal=args.compare_normal)
    else:
        cache_status(rows, execute=args.mode == "extract" and args.execute)


if __name__ == "__main__":
    main()
