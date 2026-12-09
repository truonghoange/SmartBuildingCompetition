"""Screen E4_PID against Precondition60PID on Dev-Fast and Val-Fast."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
from statistics import mean

import numpy as np

from team_hvac.controllers.e4_pid import OccupiedQuantilePID
from team_hvac.controllers.rule_pid import Precondition60PID
from team_hvac.rl.ppo_trainer import open_scenarios
from team_hvac.rl.run_day11 import ROOT, save

OUT = ROOT / "team_hvac/results/day11/chien_e4_pid.json"
STEPS, SEED = 2016, 42
BASELINE = "precondition60"
CANDIDATE = "e4_occ_quantile85"
POLICIES = {BASELINE: Precondition60PID, CANDIDATE: OccupiedQuantilePID}


def run_one(policy_key, scenario):
    total = 0.0
    with open_scenarios((scenario,), 0.0, POLICIES[policy_key]) as envs:
        env = envs[scenario]
        env.reset(seed=SEED)
        zero = np.zeros(env.action_space.shape, dtype=np.float32)
        for step in range(1, STEPS + 1):
            _, reward, terminated, truncated, _ = env.step(zero)
            if not math.isfinite(reward) or ((terminated or truncated) and step < STEPS):
                raise ValueError(f"{policy_key}/{scenario}: invalid rollout at step {step}")
            total += float(reward)
    score = abs(total / STEPS)
    print(f"{policy_key:18} {scenario:32} {score:.8f}", flush=True)
    return {"score": score, "steps": STEPS}


def evaluate_split(name, scenarios, pool, saved):
    split = saved.setdefault(name, {"steps_per_scenario": STEPS, "seed": SEED, "scores": {}})
    if (split["steps_per_scenario"], split["seed"]) != (STEPS, SEED):
        raise ValueError(f"{name}: saved results use a different seed or horizon")
    scores = split["scores"]
    for policy in POLICIES:
        scores.setdefault(policy, {})

    print(f"Running E4_PID on {name} ({len(scenarios)} scenarios x {STEPS:,} steps)...", flush=True)
    jobs = {
        pool.submit(run_one, policy, scenario): (policy, scenario)
        for policy in POLICIES
        for scenario in scenarios
        if scenario not in scores[policy]
    }
    for future in as_completed(jobs):
        policy, scenario = jobs[future]
        scores[policy][scenario] = future.result()
        save(OUT, saved)

    means = {policy: mean(scores[policy][case]["score"] for case in scenarios) for policy in POLICIES}
    split["mean_scores"] = means
    split["change_pct"] = 100 * (means[CANDIDATE] / means[BASELINE] - 1)
    return split["change_pct"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()

    splits = json.loads((ROOT / "day3/input/splits.json").read_text(encoding="utf-8"))
    saved = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {
        "experiment": "E4_PID — OccupiedQuantilePID (q=0.85 during comfort/preconditioning)",
        "baseline": "Precondition60PID",
        "promotion_rule": "Both dev_fast and val_fast mean scores must improve by >= 1.0%; no Hold-out tuning.",
    }
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        dev = evaluate_split("dev_fast", splits["dev_fast"], pool, saved)
        val = evaluate_split("val_fast", splits["val_fast"], pool, saved)

    promoted = max(dev, val) <= -1.0
    saved["decision"] = {
        "dev_fast_change_pct": dev,
        "val_fast_change_pct": val,
        "status": "promote_to_val_full" if promoted else "rejected_at_screen",
        "keep_locked_pid_best": not promoted,
    }
    save(OUT, saved)
    print(json.dumps(saved["decision"], indent=2), flush=True)


if __name__ == "__main__":
    main()
