"""Freeze a concrete final notebook after the prespecified E4 decision."""

from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    from team_hvac.tools.build_residual_submission import build, verify
    decision = json.loads((ROOT / "team_hvac/results/day11/decision.json").read_text(encoding="utf-8"))
    if decision["status"].startswith("pending"):
        raise ValueError("E4 decision is incomplete")
    actor = ROOT / "team_hvac/results/day6/e2a_precondition60_provisional/actor_0075.json"
    scale = decision["selected_scale"]
    final = ROOT / "team_hvac/Final_Submission.ipynb"
    if scale == .2:
        shipped = ROOT / "team_hvac/results/day10/kaggle_upload/Submission_3_Val_Full_Winner.ipynb"
        expected = json.loads((ROOT / "team_hvac/results/day10/kaggle_upload_status.json").read_text(encoding="utf-8"))["sha256"]
        if digest(shipped) != expected:
            raise ValueError("Previously uploaded notebook changed")
        shutil.copy2(shipped, final)
    else:
        build(actor, final, vav_scale=scale)
    folder = ROOT / "team_hvac/final"
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copy2(actor, folder / "actor_numpy.json")
    core = [*sorted((ROOT / "team_hvac/controllers").glob("*.py")),
            *sorted((ROOT / "team_hvac/rl").glob("*.py")),
            ROOT / "team_hvac/Final_Submission.ipynb", ROOT / "team_hvac/final/actor_numpy.json",
            ROOT / "team_hvac/controllers/pid_best_locked.json"]
    lock = {"locked_at_local": datetime.now(ZoneInfo("Asia/Ho_Chi_Minh")).isoformat(),
            "selection": "E2a checkpoint 75" if scale == .2 else "E4 scale 0.1",
            "selected_scale": scale, "decision_source": "team_hvac/results/day11/decision.json",
            "actor_sha256": digest(actor), "notebook_sha256": digest(final),
            "reused_kaggle_submission": 59343573 if scale == .2 else None,
            "code_sha256": {p.relative_to(ROOT).as_posix(): digest(p) for p in core}}
    target = ROOT / "team_hvac/results/day12/g5_lock.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(lock, indent=2), encoding="utf-8")
    (folder / "config.json").write_text(json.dumps({"pid": "Precondition60PID", "actor": "actor_numpy.json",
        "scale": scale, "seed": 42, "g5_lock": "../results/day12/g5_lock.json"}, indent=2), encoding="utf-8")
    parity = verify(final, folder / "actor_numpy.json",
                    ("building_train_7/denver_5", "building_train_2/phoenix_6"), steps=384, vav_scale=scale)
    if any(row["p95_policy_ms"] >= 5 for row in parity.values()):
        raise ValueError("Notebook exceeds the target P95 inference budget")
    check = ROOT / "team_hvac/results/day13/notebook_verification.json"
    check.parent.mkdir(parents=True, exist_ok=True)
    check.write_text(json.dumps({"notebook_sha256": digest(final), "scenarios": parity}, indent=2), encoding="utf-8")
    print(json.dumps({"lock": str(target), "parity": parity}))


if __name__ == "__main__":
    main()
