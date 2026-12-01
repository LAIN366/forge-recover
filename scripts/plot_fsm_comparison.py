#!/usr/bin/env python3
"""Create a paired quantitative figure comparing the fixed FSM with Ours."""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path


FSM = "b0_fixed_fsm"
OURS = "ours"


def wilson_interval(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if not total:
        return 0.0, 0.0
    proportion = successes / total
    denominator = 1.0 + z * z / total
    center = (proportion + z * z / (2.0 * total)) / denominator
    radius = z * math.sqrt(proportion * (1.0 - proportion) / total + z * z / (4.0 * total * total)) / denominator
    return max(0.0, center - radius), min(1.0, center + radius)


def condition_label(row: dict[str, str]) -> str:
    severity = row.get("severity", "")
    return row["fault"] if not severity else f"{row['fault']}\nseverity={float(severity):g}"


def summarize(rows: list[dict[str, str]], fsm: str = FSM, ours: str = OURS) -> list[dict[str, object]]:
    episodes: dict[tuple[str, str], dict[str, dict[str, bool]]] = defaultdict(dict)
    labels: dict[tuple[str, str], str] = {}
    for row in rows:
        if row.get("policy") not in {fsm, ours}:
            continue
        key = (row["fault"], row.get("severity", ""))
        labels[key] = condition_label(row)
        episodes[key].setdefault(row["seed"], {})[row["policy"]] = str(row["success"]).lower() in {"1", "true", "yes"}

    summary = []
    for key in sorted(episodes):
        paired = [outcomes for outcomes in episodes[key].values() if fsm in outcomes and ours in outcomes]
        if not paired:
            continue
        fsm_successes = sum(item[fsm] for item in paired)
        ours_successes = sum(item[ours] for item in paired)
        fsm_low, fsm_high = wilson_interval(fsm_successes, len(paired))
        ours_low, ours_high = wilson_interval(ours_successes, len(paired))
        summary.append({
            "condition": labels[key],
            "paired_trials": len(paired),
            "fsm_success_rate": fsm_successes / len(paired),
            "fsm_ci_low": fsm_low,
            "fsm_ci_high": fsm_high,
            "ours_success_rate": ours_successes / len(paired),
            "ours_ci_low": ours_low,
            "ours_ci_high": ours_high,
            "both_fail": sum(not item[fsm] and not item[ours] for item in paired),
            "fsm_only": sum(item[fsm] and not item[ours] for item in paired),
            "ours_only": sum(not item[fsm] and item[ours] for item in paired),
            "both_success": sum(item[fsm] and item[ours] for item in paired),
        })
    if not summary:
        raise ValueError("no paired b0_fixed_fsm and ours episodes were found")
    return summary


def write_summary(path: Path, summary: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)


def plot(summary: list[dict[str, object]], output: Path) -> None:
    try:
        import matplotlib.pyplot as plt
        from matplotlib.font_manager import FontProperties
    except ImportError as error:
        raise RuntimeError("install the optional plotting dependency: python3 -m pip install -r requirements-plot.txt") from error

    labels = [str(item["condition"]) for item in summary]
    x = list(range(len(summary)))
    width = 0.36
    fig, (success_ax, paired_ax) = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)

    fsm_rates = [float(item["fsm_success_rate"]) for item in summary]
    ours_rates = [float(item["ours_success_rate"]) for item in summary]
    fsm_error = [[rate - float(item["fsm_ci_low"]) for rate, item in zip(fsm_rates, summary)], [float(item["fsm_ci_high"]) - rate for rate, item in zip(fsm_rates, summary)]]
    ours_error = [[rate - float(item["ours_ci_low"]) for rate, item in zip(ours_rates, summary)], [float(item["ours_ci_high"]) - rate for rate, item in zip(ours_rates, summary)]]
    success_ax.bar([value - width / 2 for value in x], fsm_rates, width, yerr=fsm_error, capsize=4, color="#bd4f4a", label="B0 fixed FSM")
    success_ax.bar([value + width / 2 for value in x], ours_rates, width, yerr=ours_error, capsize=4, color="#277a78", label="Ours")
    success_ax.set(title="Final task success", ylabel="Success rate", ylim=(0, 1.16), xticks=x, xticklabels=labels)
    success_ax.grid(axis="y", alpha=0.25)
    success_ax.legend(frameon=False, loc="upper left")
    for offset, rates in ((-width / 2, fsm_rates), (width / 2, ours_rates)):
        for index, rate in enumerate(rates):
            success_ax.text(index + offset, rate + 0.04, f"{rate:.0%}", ha="center", va="bottom", fontsize=9)

    categories = (("Both fail", "both_fail", "#9a9a9a"), ("FSM only", "fsm_only", "#bd4f4a"), ("Ours only", "ours_only", "#277a78"), ("Both succeed", "both_success", "#5fae6d"))
    bottom = [0.0] * len(summary)
    for label, key, color in categories:
        values = [int(item[key]) / int(item["paired_trials"]) for item in summary]
        paired_ax.bar(x, values, bottom=bottom, color=color, label=label)
        bottom = [start + value for start, value in zip(bottom, values)]
    paired_ax.set(title="Paired-seed outcomes", ylabel="Proportion of paired trials", ylim=(0, 1), xticks=x, xticklabels=labels)
    paired_ax.grid(axis="y", alpha=0.25)
    paired_ax.legend(frameon=False, loc="upper left", fontsize=9)

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300, bbox_inches="tight")
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")


def plot_simple_chinese(summary: list[dict[str, object]], output: Path) -> None:
    try:
        import matplotlib.pyplot as plt
        from matplotlib.font_manager import FontProperties
    except ImportError as error:
        raise RuntimeError("install the optional plotting dependency: python3 -m pip install -r requirements-plot.txt") from error

    total = sum(int(item["paired_trials"]) for item in summary)
    fsm_successes = sum(round(float(item["fsm_success_rate"]) * int(item["paired_trials"])) for item in summary)
    ours_successes = sum(round(float(item["ours_success_rate"]) * int(item["paired_trials"])) for item in summary)
    font_path = next((path for path in (
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        Path("C:/Windows/Fonts/msyh.ttc"),
    ) if path.is_file()), None)
    chinese_font = FontProperties(fname=str(font_path)) if font_path else None
    text_style = {"fontproperties": chinese_font} if chinese_font else {}
    fig, axis = plt.subplots(figsize=(7, 5), constrained_layout=True)
    rates = [fsm_successes / total, ours_successes / total]
    labels = ["固定 FSM", "信念协作任务图"]
    bars = axis.bar(labels, rates, color=["#bd4f4a", "#277a78"], width=0.55)
    axis.set(ylim=(0, 1.18))
    axis.set_title("运输滑落后的任务完成率", **text_style)
    axis.set_ylabel("任务成功率", **text_style)
    axis.set_xticks(labels)
    axis.set_xticklabels(labels, **text_style)
    axis.grid(axis="y", alpha=0.25)
    for bar, successes, rate in zip(bars, (fsm_successes, ours_successes), rates):
        axis.text(bar.get_x() + bar.get_width() / 2, rate + 0.04, f"{successes}/{total}\n{rate:.0%}", ha="center", va="bottom", fontsize=13)
    axis.annotate("故障诊断 → 搜索 → 重抓 → 续运", xy=(1, 0.82), xytext=(0.35, 1.05), arrowprops={"arrowstyle": "->"}, ha="center", fontsize=11, **text_style)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300, bbox_inches="tight")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True, help="episodes.csv from run_dual_arm_experiments.py")
    parser.add_argument("--output", type=Path, required=True, help="PNG output path")
    parser.add_argument("--summary", type=Path, help="CSV summary path")
    parser.add_argument("--simple-chinese", type=Path, help="simple Chinese PNG output path")
    args = parser.parse_args()
    with args.input.open(newline="", encoding="utf-8") as stream:
        summary = summarize(list(csv.DictReader(stream)))
    write_summary(args.summary or args.output.with_name("fsm_vs_ours_summary.csv"), summary)
    plot(summary, args.output)
    if args.simple_chinese is not None:
        plot_simple_chinese(summary, args.simple_chinese)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
