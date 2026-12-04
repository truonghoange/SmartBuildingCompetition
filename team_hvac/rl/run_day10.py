"""Wait for Day 8 results, verify the notebook, freeze G4, then score Hold-out."""

from concurrent.futures import ProcessPoolExecutor
import hashlib
import math
import os
import subprocess
import sys
from time import monotonic, sleep

from team_hvac.tools.build_residual_submission import build, verify

from .run_day5 import write_json
from .run_day7 import E2A, RESULTS, read_json
from .run_e2 import ROOT, SPLITS
from .score_candidates import score


DAY8 = RESULTS / "day8"
DAY9 = RESULTS / "day9"
DAY10 = RESULTS / "day10"


def wait_for(path):
    deadline = monotonic() + 6 * 3600
    while True:
        try:
            return read_json(path)
        except (FileNotFoundError, ValueError):
            if monotonic() > deadline:
                raise TimeoutError(f"Did not receive {path}")
            sleep(15)


def check_episodes(scores, scenarios, steps):
    assert set(scores) == set(scenarios)
    assert all(row["steps"] == steps and math.isfinite(row["score"]) for row in scores.values())


def official_check(directory, policies):
    tree = directory / "score_tree"
    for policy, scores in policies.items():
        for scenario, row in scores.items():
            target = tree / scenario / policy / "summary.json"
            target.parent.mkdir(parents=True, exist_ok=True)
            write_json(target, {"total_reward": -row["steps"] * row["score"], "total_steps": row["steps"]})
    logs = []
    for policy, scores in policies.items():
        logs.append(subprocess.check_output(
            [sys.executable, str(ROOT / "starter-kit/score_leaderboard.py"), str(tree),
             "--policy", policy, "--expect", str(len(scores))], text=True, encoding="utf-8",
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        ))
    (directory / "score_leaderboard.log").write_text("\n".join(logs), encoding="utf-8")


def main():
    DAY9.mkdir(parents=True, exist_ok=True)
    DAY10.mkdir(parents=True, exist_ok=True)
    splits = read_json(SPLITS)
    print("Waiting for the two Day 8 Val-Full results.", flush=True)
    a = wait_for(DAY8 / "e2a_val_full/scores.json")
    c = wait_for(DAY8 / "e2c/val_full.json")
    chosen_c = read_json(DAY8 / "e2c/selection.json")
    steps = splits["steps"]["val_full"]
    assert a["steps_per_scenario"] == c["steps_per_scenario"] == steps and a["seed"] == c["seed"] == 42
    policies = {
        "pid_water": {},
        "pid_best": {name: {"score": row["pid_only"], "steps": steps} for name, row in a["scores_by_scenario"].items()},
        "e2a": {name: {"score": row["75"], "steps": steps} for name, row in a["scores_by_scenario"].items()},
        "e2c": c["scenarios"],
    }
    # The shipped PID reference is plotted separately. Final selection compares three paired runs.
    shipped = read_json(ROOT / "starter-kit/baseline_returns.json")
    policies["pid_water"] = {name: {"score": abs(shipped[name]["pid_water"]) / steps, "steps": steps}
                             for name in splits["val_full"]}
    for rows in policies.values():
        check_episodes(rows, splits["val_full"], steps)
    official_check(DAY9, policies)
    means = {"pid_best": a["mean_scores"]["pid_only"], "e2a": a["mean_scores"]["75"], "e2c": c["mean_score"]}
    residual = min(("e2a", "e2c"), key=means.__getitem__)
    candidate = residual if means[residual] < means["pid_best"] else "pid_best"
    actors = {"e2a": E2A / "actor_0075.json", "e2c": ROOT / chosen_c["actor_path"].replace("\\", "/")}
    residual_actor = actors[residual]
    notebook = DAY9 / "Residual_Val_Full_Winner.ipynb"
    build(residual_actor, notebook)
    parity = verify(notebook, residual_actor, ("building_train_7/denver_5", "building_train_2/phoenix_6"))
    write_json(DAY9 / "comparison.json", {
        "split": "val_full", "steps_per_scenario": steps, "mean_scores": means,
        "pid_water_shipped_reference": sum(row["score"] for row in policies["pid_water"].values()) / len(policies["pid_water"]),
        "scores_by_candidate": policies, "best_residual": residual, "g4_candidate": candidate,
        "notebook_verification": parity,
        "e2c_training_selection": chosen_c,
    })
    print(f"Val-Full: {means}; strongest residual {residual}; G4 candidate {candidate}.", flush=True)

    lock = {
        "selected_on": "val_full", "selection_rule": "lowest paired mean score, keep PID on a tie",
        "selected": candidate, "best_residual": residual, "mean_scores": means,
        "actor": residual_actor.relative_to(ROOT).as_posix(),
        "actor_sha256": hashlib.sha256(residual_actor.read_bytes()).hexdigest(),
        "pid_lock_sha256": hashlib.sha256((ROOT / "team_hvac/controllers/pid_best_locked.json").read_bytes()).hexdigest(),
    }
    lock_file = DAY10 / "g4_lock.json"
    if lock_file.exists() and read_json(lock_file) != lock:
        raise ValueError("G4 is already locked to a different candidate")
    if not lock_file.exists():
        write_json(lock_file, lock)
    if candidate == "pid_best":
        write_json(DAY10 / "submission_plan.json", {"status": "reuse_identical_pid_submission", "submission_ref": 59304501,
                   "public_score": 0.07231, "reason": "The exact locked PID already ran as Submission #2."})
    else:
        upload = DAY10 / "kaggle_upload"
        upload.mkdir(exist_ok=True)
        notebook_name = "Submission_3_Val_Full_Winner.ipynb"
        (upload / notebook_name).write_bytes(notebook.read_bytes())
        write_json(upload / "kernel-metadata.json", {"id": "truonghoangeee/day-10-smart-buildings",
                   "title": "Day 10 Smart Buildings", "code_file": notebook_name, "language": "python",
                   "kernel_type": "notebook", "is_private": True, "enable_gpu": False, "enable_internet": False,
                   "dataset_sources": [], "competition_sources": ["neurips-2026-smart-buildings"], "kernel_sources": []})
        write_json(DAY10 / "submission_plan.json", {"status": "ready", "candidate": candidate, "notebook": notebook_name})

    scenarios = splits["holdout"]
    steps = splits["steps"]["holdout"]
    assert len(scenarios) == 10 and steps == 8640 and not set(scenarios) & set(splits["val_full"])
    print("G4 frozen. Starting the first Day 10 Hold-out evaluation.", flush=True)
    holdout = {}
    with ProcessPoolExecutor(max_workers=7) as pool:
        for kind in ("pid_water", "pid_best", residual):
            saved = DAY10 / f"holdout_{kind}.json"
            if saved.exists():
                row = read_json(saved)
            else:
                config = {"actor_path": residual_actor} if kind == residual else {}
                row = score(scenarios, steps, pool=pool, kind=kind, **config)
                write_json(saved, row)
            check_episodes(row["scenarios"], scenarios, steps)
            holdout[kind] = row
    official_check(DAY10, {kind: row["scenarios"] for kind, row in holdout.items()})
    write_json(DAY10 / "holdout_comparison.json", {"selection": lock, "scores": holdout})
    print("Hold-out:", {kind: row["mean_score"] for kind, row in holdout.items()}, flush=True)


if __name__ == "__main__":
    main()
