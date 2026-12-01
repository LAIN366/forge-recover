import argparse
import csv
import math

import matplotlib.pyplot as plt
from matplotlib import font_manager


NAMES = {
    "b1_task_graph": "任务图",
    "b2_belief_graph": "信念图",
    "ours": "信念协作任务图",
}
COLORS = {
    "b1_task_graph": "#3498db",
    "b2_belief_graph": "#e67e22",
    "ours": "#c0392b",
}


def wilson_interval(successes, total):
    z = 1.96
    proportion = successes / total
    denominator = 1 + z * z / total
    center = (proportion + z * z / (2 * total)) / denominator
    margin = z * math.sqrt(
        proportion * (1 - proportion) / total + z * z / (4 * total * total)
    ) / denominator
    return 100 * (center - margin), 100 * (center + margin)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("--font")
    args = parser.parse_args()
    if args.font:
        font_manager.fontManager.addfont(args.font)
        plt.rcParams["font.family"] = font_manager.FontProperties(
            fname=args.font
        ).get_name()
    with open(args.input, encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    severities = sorted({float(row["severity"]) for row in rows})
    figure, axis = plt.subplots(figsize=(8, 5))
    offsets = {"b1_task_graph": -0.025, "b2_belief_graph": 0.0, "ours": 0.025}
    for policy, name in NAMES.items():
        gains = []
        errors = [[], []]
        labels = []
        for severity in severities:
            baseline = [row["success"] == "True" for row in rows if row["policy"] == "b0_fixed_fsm" and float(row["severity"]) == severity]
            values = [row["success"] == "True" for row in rows if row["policy"] == policy and float(row["severity"]) == severity]
            successes = sum(values)
            gain = 100 * (successes / len(values) - sum(baseline) / len(baseline))
            low, high = wilson_interval(successes, len(values))
            gains.append(gain)
            errors[0].append(gain - low)
            errors[1].append(high - gain)
            labels.append(f"{successes}/{len(values)}")
        positions = [severity + offsets[policy] for severity in severities]
        axis.errorbar(positions, gains, yerr=errors, fmt="o-", capsize=4, linewidth=2, label=name, color=COLORS[policy])
        label_offsets = {
            "b1_task_graph": (0, 10),
            "b2_belief_graph": (-10, 10),
            "ours": (10, -18),
        }
        for x, y, label in zip(positions, gains, labels):
            axis.annotate(label, (x, y), xytext=label_offsets[policy], textcoords="offset points", ha="center", fontsize=8)
    axis.axhline(0, color="black", linewidth=1)
    axis.set_xlabel("滑落严重度")
    axis.set_ylabel("相对固定 FSM 的成功率增益（百分点）")
    axis.set_xticks(severities)
    axis.set_ylim(-3, 85)
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(args.output, dpi=220)


if __name__ == "__main__":
    main()
