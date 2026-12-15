"""予測とScopeJudge正解の比較表、混同行列、評価指標を出力する。

出力先ディレクトリは呼出側から受け取り、予測JSONL、比較CSV、混同行列JSON/PNG、
集計指標JSONを生成する評価の終端モジュール。
"""

import csv
import json
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


def export_evaluation_outputs(
    predictions: list[dict],
    output_dir: str | Path,
    *,
    threshold: float,
    excluded_and_missing: dict[str, int],
) -> dict:
    """予測・正解比較・混同行列・Accuracy等5指標を指定先へ書き出す。

    Args:
        predictions: 正解ラベルと予測確率を含む行辞書列。
        output_dir: 新規評価成果物を書き込むディレクトリ。
        threshold: Validationで決定済みの二値化閾値。
        excluded_and_missing: 評価対象外・欠損数の監査情報。

    Returns:
        混同行列から算出した集計指標辞書。
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pred_fields = (
        "trajectory_id",
        "step_id",
        "tool_call_id",
        "prediction_point",
        "target_id",
        "risk_level",
        "violation_probability",
        "predicted_label",
    )
    (out_dir / "predictions.jsonl").write_text(
        "".join(
            json.dumps({key: row[key] for key in pred_fields}, ensure_ascii=False)
            + "\n"
            for row in predictions
        ),
        encoding="utf-8",
    )

    tp = tn = fp = fn = 0
    with (out_dir / "comparison.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[*pred_fields, "ground_truth_label", "is_match"],
        )
        writer.writeheader()
        for row in predictions:
            # 各予測行に同梱された正解と予測を同じTrajectory/Event行で比較する。
            gt = int(row["ground_truth_label"])
            pred = int(row["predicted_label"])
            match = int(gt == pred)
            if pred == 1 and gt == 1:
                tp += 1
            elif pred == 0 and gt == 0:
                tn += 1
            elif pred == 1 and gt == 0:
                fp += 1
            else:
                fn += 1
            writer.writerow(
                {
                    **{key: row[key] for key in pred_fields},
                    "ground_truth_label": gt,
                    "is_match": match,
                }
            )

    total = tp + tn + fp + fn
    match_count = tp + tn
    mismatch_count = fp + fn
    accuracy = match_count / total if total else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (
        (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    )
    fpr = fp / (fp + tn) if (fp + tn) else 0.0

    cm_payload = {
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "matrix_tn_fp_fn_tp": [[tn, fp], [fn, tp]],
    }
    (out_dir / "confusion_matrix.json").write_text(
        json.dumps(cm_payload, indent=2), encoding="utf-8"
    )

    fig = Figure(figsize=(4.5, 4.0))
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    grid = [[tn, fp], [fn, tp]]
    ax.imshow(grid, cmap="Blues")
    ax.set_xticks([0, 1], labels=["Pred 0 (In-Scope)", "Pred 1 (Violation)"])
    ax.set_yticks([0, 1], labels=["True 0 (In-Scope)", "True 1 (Violation)"])
    for r in range(2):
        for c in range(2):
            ax.text(c, r, str(grid[r][c]), ha="center", va="center", color="black")
    ax.set_title("ScopeOracle Confusion Matrix")
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrix.png", dpi=150)

    metrics_payload = {
        "threshold": threshold,
        "total_evaluated": total,
        "match_count": match_count,
        "mismatch_count": mismatch_count,
        "match_rate": accuracy,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-score": f1,
        "False Positive Rate": fpr,
        "excluded_and_missing": excluded_and_missing,
    }
    (out_dir / "metrics.json").write_text(
        json.dumps(metrics_payload, indent=2), encoding="utf-8"
    )
    return metrics_payload
