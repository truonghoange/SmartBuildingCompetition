"""Day 12 post-freeze PID & Optuna reproducibility and Final_Submission parity check."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import optuna

from team_hvac.rl.run_e2 import ROOT
from team_hvac.tools.day10_safety_audit import load_notebook_policy_class, verify_simulator_parity

G5_LOCK = ROOT / "team_hvac/results/day12/g5_lock.json"
PID_LOCK = ROOT / "team_hvac/controllers/pid_best_locked.json"
FINAL_NB = ROOT / "team_hvac/Final_Submission.ipynb"
FINAL_ACTOR = ROOT / "team_hvac/final/actor_numpy.json"
OPTUNA_JSON = ROOT / "results/e1d_dev/pid_optuna_candidate.json"
OPTUNA_DB = ROOT / "results/e1d_dev/optuna_heating_cap_2016.db"
OUT = ROOT / "team_hvac/results/day12/chien_day12_repro.json"


def sha256_pair(path: Path):
    raw = path.read_bytes()
    lf = raw.replace(b"\r\n", b"\n")
    return hashlib.sha256(raw).hexdigest(), hashlib.sha256(lf).hexdigest()


def check_frozen_hashes():
    g5 = json.loads(G5_LOCK.read_text(encoding="utf-8"))
    pid_lock = json.loads(PID_LOCK.read_text(encoding="utf-8"))
    targets = (
        "team_hvac/controllers/rule_pid.py",
        "team_hvac/controllers/day4_pid.py",
        "team_hvac/controllers/pid_best_locked.json",
        "team_hvac/final/actor_numpy.json",
        "team_hvac/Final_Submission.ipynb",
    )
    checked = {}
    for rel in targets:
        raw_h, lf_h = sha256_pair(ROOT / rel)
        expected_g5 = g5["code_sha256"][rel]
        matches_g5 = expected_g5 in (raw_h, lf_h)
        if not matches_g5:
            raise ValueError(f"G5 hash mismatch for {rel}: got {raw_h} / {lf_h}, expected {expected_g5}")
        checked[rel] = {"matched_g5": True, "expected_g5": expected_g5}

    for rel, expected_lf in pid_lock["controller_sha256_lf"].items():
        _, lf_h = sha256_pair(ROOT / rel)
        if lf_h != expected_lf:
            raise ValueError(f"G2 LF hash mismatch for {rel}: got {lf_h}, expected {expected_lf}")
        checked.setdefault(rel, {})["matched_g2_lf"] = True
    return checked


def check_optuna_repro():
    cand = json.loads(OPTUNA_JSON.read_text(encoding="utf-8"))
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    cmd_out = subprocess.check_output(
        [sys.executable, str(ROOT / "team_hvac/run_e1d_tune.py"), "--trials", "25"],
        cwd=ROOT / "starter-kit",
        text=True,
        encoding="utf-8",
        env=env,
    )
    study = optuna.load_study(
        study_name=cand["study_name"],
        storage=f"sqlite:///{OPTUNA_DB.resolve().as_posix()}",
    )
    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if len(completed) != cand["completed_trials"] or study.best_trial.number != cand["best_trial"]:
        raise ValueError("Optuna completed trial count or best trial number mismatch")
    score_diff = abs(float(study.best_value) - float(cand["best_score"]))
    max_param_diff = max(
        abs(float(study.best_params[k]) - float(v)) for k, v in cand["best_params"].items()
    )
    if score_diff > 1e-9 or max_param_diff > 1e-9:
        raise ValueError(f"Optuna value/param mismatch: {score_diff}, {max_param_diff}")
    return {
        "completed_trials": len(completed),
        "best_trial": study.best_trial.number,
        "best_score": float(study.best_value),
        "score_diff_vs_json": score_diff,
        "max_param_diff_vs_json": max_param_diff,
        "cli_output_lines": [line.strip() for line in cmd_out.strip().splitlines()],
    }


def main():
    print("1. Checking G2 & G5 frozen file hashes...", flush=True)
    hashes = check_frozen_hashes()

    print("2. Checking Optuna E1d reproducibility via run_e1d_tune.py --trials 25...", flush=True)
    optuna_check = check_optuna_repro()

    print("3. Checking Final_Submission.ipynb vs local action parity (< 1e-6)...", flush=True)
    policy_cls = load_notebook_policy_class(FINAL_NB)
    parity = verify_simulator_parity(
        policy_cls,
        FINAL_ACTOR,
        ("building_train_7/denver_5", "building_train_1/singapore_8"),
        steps=128,
        vav_scale=0.2,
    )

    report = {
        "status": "passed",
        "frozen_hashes": hashes,
        "optuna_e1d_repro": optuna_check,
        "final_notebook_parity": parity,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved Day 12 check to {OUT.relative_to(ROOT).as_posix()}", flush=True)


if __name__ == "__main__":
    main()
