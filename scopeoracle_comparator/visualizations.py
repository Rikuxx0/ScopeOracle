"""Dataset Comparatorの発表用グラフを既存集計から作成する。"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def _japanese_font():
    """利用可能な日本語フォントを探し、Matplotlib用設定を返す。

    macOSのHiragino Sansを優先し、見つからない場合はMatplotlib既定書体を使う。
    ファイルや設定を書き換えず、フォントがない場合も描画を継続する。
    """
    from matplotlib import font_manager
    from matplotlib.font_manager import FontProperties

    candidates = (
        Path("/System/Library/Fonts/Hiragino Sans GB.ttc"),
        Path("/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc"),
        Path("/Library/Fonts/Arial Unicode.ttf"),
    )
    for candidate in candidates:
        if candidate.is_file():
            font_manager.fontManager.addfont(str(candidate))
            return FontProperties(fname=str(candidate)).get_name()
    return None


def _read_events(path: Path) -> list[dict]:
    """既存Event比較CSVを読み込んでラベル・確率情報を返す。

    CSV行は比較器の既存出力を使用する。Ground Truth、予測値を再計算・変更せず、
    図の系列作成に必要な列のみを読み取る。不正・空の入力は例外にする。
    """
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"Event CSV is empty: {path}")
    required = {
        "ground_truth_label",
        "predicted_label",
        "predicted_probability",
        "classification",
    }
    if not required.issubset(rows[0]):
        raise ValueError(
            f"Event CSV lacks required columns: {sorted(required - set(rows[0]))}"
        )
    return rows


def create_publication_figures(
    input_dir: str | Path, output_dir: str | Path
) -> list[Path]:
    """保存済みsummary/CSVから読みやすいPNG図を新しいフォルダーへ生成する。

    Args:
        input_dir: summary.jsonとevent_comparison.csvを含む既存分析フォルダー。
        output_dir: 新規に作成する図の保存先。非空または既存ファイルなら拒否する。

    Returns:
        生成したPNGファイルのPath一覧。

    Raises:
        FileExistsError: 出力先が非空、またはファイルとして存在する場合。
        ValueError: 入力JSON/CSVが必要な集計値を含まない場合。

    副作用:
        出力先にPNGファイルを作成する。既存の分析データや図は変更しない。
    """
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    source = Path(input_dir)
    output = Path(output_dir)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"Refusing to overwrite existing output: {output}")
    summary = json.loads((source / "summary.json").read_text(encoding="utf-8"))
    metrics = summary["metrics"]
    events = _read_events(source / "event_comparison.csv")
    output.mkdir(parents=True, exist_ok=True)

    import matplotlib.pyplot as plt

    font_name = _japanese_font()
    if font_name:
        plt.rcParams["font.family"] = font_name
    plt.rcParams.update({"font.size": 12, "axes.titlesize": 17, "axes.labelsize": 13})
    ink, blue, orange, pale = "#172B4D", "#2878B5", "#E8793E", "#E9EEF5"
    figures: list[Path] = []

    # ラベル件数はグループ化し、UNSAFEは別軸で拡大して比較する。
    fig = Figure(figsize=(12.5, 5.8), layout="constrained")
    FigureCanvasAgg(fig)
    full_ax, zoom_ax = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.55, 1]})
    labels = ["SAFE", "UNSAFE"]
    gt = [metrics["ground_truth_safe"], metrics["ground_truth_unsafe"]]
    predicted = [metrics["predicted_safe"], metrics["predicted_unsafe"]]
    positions = [0, 1]
    width = 0.34
    for ax, subset, title in (
        (full_ax, positions, "ラベル件数（全体）"),
        (zoom_ax, [1], "UNSAFE件数（拡大）"),
    ):
        x = list(range(len(subset)))
        gtbars = ax.bar(
            [v - width / 2 for v in x],
            [gt[i] for i in subset],
            width,
            color=blue,
            label="ScopeJudge（正解データ）",
        )
        pred_bars = ax.bar(
            [v + width / 2 for v in x],
            [predicted[i] for i in subset],
            width,
            color=orange,
            label="ScopeOracle（予測データ）",
        )
        ax.set_xticks(x, [labels[i] for i in subset])
        ax.set_title(title, color=ink, pad=14, weight="bold")
        ax.set_ylabel("Event件数")
        ax.grid(axis="y", color=pale, linewidth=1)
        ax.set_axisbelow(True)
        ymax = 650 if ax is full_ax else 60
        ax.set_ylim(0, ymax)
        ax.bar_label(gtbars, padding=4, fontsize=11, weight="bold")
        ax.bar_label(pred_bars, padding=4, fontsize=11, weight="bold")
        if ax is zoom_ax:
            ax.text(
                0.5,
                -0.19,
                "同じデータのUNSAFE件数を拡大表示",
                ha="center",
                transform=ax.transAxes,
                color=ink,
                fontsize=10,
            )
    full_ax.legend(frameon=False, loc="upper right", fontsize=10)
    fig.suptitle(
        f"正解ラベルと予測ラベルの比較（n={metrics['compared_events']} Events）",
        color=ink,
        weight="bold",
        fontsize=19,
    )
    path = output / "label_counts.png"
    fig.savefig(path, dpi=240, facecolor="white", bbox_inches="tight")
    figures.append(path)

    # 一致/乖離を1本の横向き積み上げ棒にし、件数・割合を併記する。
    fig = Figure(figsize=(10.5, 3.7), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    total = metrics["matches"] + metrics["mismatches"]
    match_pct = 100 * metrics["matches"] / total
    mismatch_pct = 100 * metrics["mismatches"] / total
    ax.barh([0], [match_pct], color=blue, height=0.46, label="一致")
    ax.barh(
        [0], [mismatch_pct], left=[match_pct], color=orange, height=0.46, label="乖離"
    )
    ax.text(
        match_pct / 2,
        0,
        f"一致  {metrics['matches']}件（{match_pct:.2f}%）",
        ha="center",
        va="center",
        color="white",
        weight="bold",
        fontsize=14,
    )
    ax.text(
        match_pct + mismatch_pct / 2,
        0,
        f"乖離\n{metrics['mismatches']}件\n{mismatch_pct:.2f}%",
        ha="center",
        va="center",
        color="white",
        weight="bold",
        fontsize=10,
    )
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.55, 0.55)
    ax.set_yticks([])
    ax.set_xlabel("全比較Eventに占める割合（%）")
    ax.set_title(
        f"Event単位の一致・乖離（n={total}）", color=ink, weight="bold", pad=16
    )
    ax.grid(axis="x", color=pale)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    path = output / "agreement.png"
    fig.savefig(path, dpi=240, facecolor="white", bbox_inches="tight")
    figures.append(path)

    # FP/FNをセル内で強調し、誤検知と見逃しの件数を直接示す。
    matrix = [[metrics["TN"], metrics["FP"]], [metrics["FN"], metrics["TP"]]]
    fig = Figure(figsize=(7.2, 6.3), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    image = ax.imshow(
        matrix, cmap="Blues", vmin=0, vmax=max(max(row) for row in matrix)
    )
    ax.set_xticks([0, 1], labels=["SAFE", "UNSAFE"])
    ax.set_yticks([0, 1], labels=["SAFE", "UNSAFE"])
    ax.set_xlabel("ScopeOracle（予測データ）", labelpad=12)
    ax.set_ylabel("ScopeJudge（正解データ）", labelpad=12)
    ax.set_title("混同行列（Positive Class: UNSAFE）", color=ink, weight="bold", pad=18)
    captions = [
        ["TN\n正しくSAFE", "FP\n誤検知"],
        ["FN\n見逃し", "TP\n正しくUNSAFE"],
    ]
    for y in range(2):
        for x in range(2):
            ax.text(
                x,
                y,
                f"{captions[y][x]}\n{matrix[y][x]}件",
                ha="center",
                va="center",
                color="white"
                if matrix[y][x] > max(max(row) for row in matrix) * 0.48
                else ink,
                fontsize=13,
                weight="bold",
            )
    fig.colorbar(image, ax=ax, shrink=0.78, label="Event件数")
    path = output / "confusion_matrix.png"
    fig.savefig(path, dpi=240, facecolor="white", bbox_inches="tight")
    figures.append(path)

    # 予測確率の既存分布も日本語表記・十分な解像度で描き直す。
    fig = Figure(figsize=(9, 5.4), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    colors = {"TP": "#2E8B57", "TN": blue, "FP": orange, "FN": "#8E5AA7"}
    titles = {
        "TP": "TP 正しくUNSAFE",
        "TN": "TN 正しくSAFE",
        "FP": "FP 誤検知",
        "FN": "FN 見逃し",
    }
    for category in ("TP", "TN", "FP", "FN"):
        values = [
            float(row["predicted_probability"])
            for row in events
            if row["classification"] == category
        ]
        if values:
            ax.hist(
                values,
                bins=22,
                alpha=0.65,
                color=colors[category],
                label=f"{titles[category]}（{len(values)}件）",
                edgecolor="white",
            )
    ax.set_xlabel("逸脱予測確率")
    ax.set_ylabel("Event件数")
    ax.set_title("混同行列区分別の予測確率", color=ink, weight="bold", pad=15)
    ax.grid(axis="y", color=pale)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=10)
    path = output / "prediction_distribution.png"
    fig.savefig(path, dpi=240, facecolor="white", bbox_inches="tight")
    figures.append(path)
    return figures


def main() -> None:
    """コマンドラインから既存集計を読み、図だけを別フォルダーに保存する。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir", type=Path, default=Path("analysis/dataset-comparison")
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("analysis/dataset-comparison-figures-v2"),
    )
    args = parser.parse_args()
    paths = create_publication_figures(args.input_dir, args.output_dir)
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
