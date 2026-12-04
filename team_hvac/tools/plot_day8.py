"""Create the report figures from saved PPO and evaluation logs."""

from collections import defaultdict
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from team_hvac.rl.run_day7 import E2A, RESULTS, read_json


def training_figure():
    comparison = read_json(RESULTS / "day7/comparison.json")
    paths = [E2A, RESULTS / "day7/e2b_mean_0.2", RESULTS / "day7/e2b_mean_0.4"]
    fig, axes = plt.subplots(3, 1, figsize=(8, 9), sharex=True, layout="constrained")
    axes[0].axhline(comparison["pid_only"], color="0.4", linestyle="--", label="PID nền")
    for (name, result), path in zip(comparison["runs"].items(), paths, strict=True):
        scores = {int(k): v for k, v in result["scores_by_update"].items() if k != "pid_only"}
        line, = axes[0].plot([320 * k for k in scores], list(scores.values()), marker="o", label=name)
        history = read_json(path / "training.json")
        for ax, metric in zip(axes[1:], ("joint_clip_fraction", "effective_action_diff"), strict=True):
            ax.plot([row["simulator_steps"] for row in history], [row[metric] for row in history],
                    color=line.get_color(), alpha=0.85, linewidth=1)
    axes[0].set(ylabel="Điểm Val-Fast", title="Residual PPO trên 5 kịch bản Val-Fast × 2.016 bước")
    axes[1].set_ylabel("Clip fraction (joint)")
    axes[2].set(xlabel="Số bước mô phỏng khi train", ylabel="Thay đổi lệnh thực tế")
    for ax in axes:
        ax.grid(alpha=0.2)
    axes[0].legend()
    fig.savefig(RESULTS / "day8/e2_diagnostics.png", dpi=300)
    plt.close(fig)


def climate_figure():
    comparison = read_json(RESULTS / "day9/comparison.json")
    rows = comparison["scores_by_candidate"]
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    climates = sorted({name.split("/")[1].rsplit("_", 1)[0] for name in rows["pid_best"]})
    for offset, (label, name) in enumerate((("PID gốc (BTC)", "pid_water"),
                                           ("PID nền", "pid_best"),
                                           ("Residual tốt nhất", comparison["best_residual"]))):
        groups = defaultdict(list)
        for scenario, row in rows[name].items():
            groups[scenario.split("/")[1].rsplit("_", 1)[0]].append(row["score"])
        ax.bar([i + (offset - 1) * 0.26 for i in range(len(climates))],
               [mean(groups[name]) for name in climates], width=0.26, label=label)
    ax.set(xticks=range(len(climates)), xticklabels=[name.title() for name in climates],
           ylabel="Điểm Val-Full", title="Val-Full theo khí hậu, 2 tòa × 8.640 bước")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    fig.savefig(RESULTS / "day9/val_full_by_climate.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    training_figure()
    if (RESULTS / "day9/comparison.json").is_file():
        climate_figure()
