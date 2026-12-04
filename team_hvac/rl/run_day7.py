"""Score Day 7 checkpoints as they appear and compare both E2b runs with E2a."""

from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
import math
from pathlib import Path
from statistics import mean
from time import monotonic, sleep

from .run_day5 import write_json
from .run_e2 import ROOT, score_one


RESULTS = ROOT / "team_hvac/results"
DAY7 = RESULTS / "day7"
E2A = RESULTS / "day6/e2a_precondition60_provisional"
CHECKPOINTS = (0, 25, 50, 75, 100, 120)
METRICS = (
    "param_delta_norm", "clip_fraction", "approx_kl", "joint_clip_fraction", "joint_approx_kl",
    "saturation_masked_frac", "effective_action_diff",
)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def summarize_run(directory, scores, baseline):
    history = read_json(directory / "training.json")
    assert len(history) == 120 and history[-1]["simulator_steps"] == 38400, directory
    best = min((key for key in scores["mean_scores"] if key != "pid_only"), key=scores["mean_scores"].get)
    best_scores = {name: row[best] for name, row in scores["scores_by_scenario"].items()}
    best_score = scores["mean_scores"][best]
    return {
        "config": read_json(directory / "run.json")["config"],
        "best_update": int(best), "best_score": best_score,
        "best_change_vs_pid_pct": 100 * (best_score / baseline - 1),
        "last_score": scores["mean_scores"]["120"],
        "scores_by_update": scores["mean_scores"],
        "best_scores_by_scenario": best_scores,
        "train_metrics_mean": {key: mean(row[key] for row in history) for key in METRICS},
        "mean_action_diff_updates_76_to_80": mean(row["effective_action_diff"] for row in history[75:80]),
        "updates_joint_clip_above_40pct": sum(row["joint_clip_fraction"] > 0.4 for row in history),
    }


def learning_curve(report):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    baseline = report["pid_only"]
    ax.axhline(baseline, color="0.4", linestyle="--", linewidth=1, label="PID nền")
    steps = [update * 320 for update in CHECKPOINTS]
    for label, row in report["runs"].items():
        scores = [row["scores_by_update"][str(update)] for update in CHECKPOINTS]
        ax.plot(steps, scores, marker="o", linewidth=1.8, label=label)
    ax.set(xlabel="Số bước mô phỏng khi train", ylabel="Điểm Val-Fast (thấp hơn tốt hơn)",
           title="Residual PPO trên 5 kịch bản Val-Fast × 2.016 bước")
    ax.grid(alpha=0.2)
    ax.legend()
    fig.savefig(DAY7 / "val_fast_learning_curve.png", dpi=300)
    plt.close(fig)


def main():
    reference = read_json(RESULTS / "day6/e2a_val_fast/scores.json")
    e2a_run = read_json(E2A / "run.json")
    configs = {scale: DAY7 / f"e2b_mean_{scale}" for scale in (0.2, 0.4)}
    scenarios = list(reference["scores_by_scenario"])
    baseline = reference["mean_scores"]["pid_only"]
    pending = {(update, scale) for update in CHECKPOINTS for scale in configs}
    results = {scale: {name: {"pid_only": row["pid_only"]}
                       for name, row in reference["scores_by_scenario"].items()} for scale in configs}
    deadline = monotonic() + 3 * 3600

    with ProcessPoolExecutor(max_workers=5) as pool:
        while pending:
            ready = [(update, scale) for update, scale in sorted(pending)
                     if (configs[scale] / f"actor_{update:04d}.json").is_file()]
            if not ready:
                if monotonic() >= deadline:
                    raise TimeoutError(f"Training did not produce checkpoints: {sorted(pending)}")
                sleep(10)
                continue
            update, scale = ready[0]
            label = str(update)
            directory = configs[scale]
            run = read_json(directory / "run.json")
            expected = {**e2a_run["config"], "log_ratio_reduction": "mean", "delta_scale": scale}
            if run != {**e2a_run, "config": expected, "delta_scale": scale}:
                raise ValueError(f"E2b settings differ unexpectedly from E2a: {directory}")
            path = directory / f"actor_{update:04d}.json"
            initial = read_json(path) if update == 0 else None
            if initial is not None and initial == read_json(E2A / path.name):
                head = initial["layers"][-1]
                if any(value != 0.0 for row in head["weight"] for value in row) or any(head["bias"]):
                    raise ValueError("Initial actor must have zero residual to reuse baseline")
                for row in results[scale].values():
                    row[label] = row["pid_only"]
            else:
                evaluate = partial(score_one, steps=reference["steps_per_scenario"], seed=reference["seed"],
                                   policy=run["pid_policy"], params=run["pid_params"],
                                   actor_paths=[(label, path)], scale=scale, include_baseline=False)
                for name, row in pool.map(evaluate, scenarios):
                    results[scale][name].update(row)
            means = {key: mean(row[key] for row in results[scale].values())
                     for key in next(iter(results[scale].values()))}
            report = {**reference, "delta_scale": scale, "scores_by_scenario": results[scale], "mean_scores": means}
            write_json(DAY7 / f"e2b_mean_{scale}_val_fast.json", report)
            print(f"E2b .mean/{scale} update {update}: {means[label]:.6f}", flush=True)
            pending.remove((update, scale))

    for directory in configs.values():
        while not (directory / "training.json").is_file():
            if monotonic() >= deadline:
                raise TimeoutError(f"Missing training log: {directory}")
            sleep(5)
    runs = {"E2a .sum/0.2": summarize_run(E2A, reference, baseline)}
    for scale, directory in configs.items():
        scores = read_json(DAY7 / f"e2b_mean_{scale}_val_fast.json")
        runs[f"E2b .mean/{scale}"] = summarize_run(directory, scores, baseline)
    assert all(math.isfinite(row["best_score"]) for row in runs.values())
    report = {"split": "val_fast", "steps_per_scenario": reference["steps_per_scenario"],
              "pid_only": baseline, "runs": runs, "winner": min(runs, key=lambda name: runs[name]["best_score"])}
    write_json(DAY7 / "comparison.json", report)
    learning_curve(report)
    print(f"Best checkpoint: {report['winner']}, update {runs[report['winner']]['best_update']}", flush=True)


if __name__ == "__main__":
    main()
