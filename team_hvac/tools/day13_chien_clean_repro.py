"""Day 13 independent cross-machine clean reproduction check on Chien's machine.

Copies frozen team_hvac source + starter-kit into an isolated output directory,
runs README commands without PYTHONPATH, checks Final_Submission.ipynb parity
over 384 steps without requiring nbformat, and compares smoke score against
Hoang's Day 13 baseline.
"""

from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from zoneinfo import ZoneInfo

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HOANG_REPRO = ROOT / "team_hvac/results/day13/clean_repro.json"
OUT = ROOT / "team_hvac/results/day13/chien_clean_repro.json"


def sha256_pair(path: Path):
    raw = path.read_bytes()
    lf = raw.replace(b"\r\n", b"\n")
    return hashlib.sha256(raw).hexdigest(), hashlib.sha256(lf).hexdigest()


def main():
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    clean = ROOT / "output" / f"day13_chien_clean_{stamp}"
    clean.mkdir(parents=True)

    for path in (ROOT / "team_hvac").rglob("*.py"):
        if "__pycache__" in path.parts:
            continue
        target = clean / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)

    selected = (
        "team_hvac/final/actor_numpy.json",
        "team_hvac/final/config.json",
        "team_hvac/controllers/pid_best_locked.json",
        "team_hvac/Final_Submission.ipynb",
        "team_hvac/results/day12/g5_lock.json",
        "day3/input/splits.json",
    )
    for name in selected:
        target = clean / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, target)

    print("Copying starter-kit to isolated directory...", flush=True)
    shutil.copytree(
        ROOT / "starter-kit",
        clean / "starter-kit",
        ignore=shutil.ignore_patterns(".git", "__pycache__", ".venv", ".numba-cache"),
    )

    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    env.pop("PYTHONPATH", None)
    logs = clean / "checks"
    logs.mkdir()
    checks = []

    def run(label: str, arguments: list[str]):
        print(f"Running isolated check: {label}...", flush=True)
        log_file = logs / f"{label}.log"
        with log_file.open("w", encoding="utf-8") as stream:
            res = subprocess.run(
                [sys.executable, *arguments],
                cwd=clean,
                env=env,
                stdout=stream,
                stderr=subprocess.STDOUT,
            )
        checks.append(
            {
                "check": label,
                "returncode": res.returncode,
                "log": log_file.relative_to(ROOT).as_posix(),
            }
        )
        if res.returncode != 0:
            raise RuntimeError(f"{label} failed; inspect {log_file}")

    run(
        "import_origin",
        [
            "-c",
            "from pathlib import Path; import team_hvac.rl.wrapper as w, team_hvac.controllers.rule_pid as p; "
            "root = Path.cwd().resolve(); "
            "assert Path(w.__file__).resolve().is_relative_to(root); "
            "assert Path(p.__file__).resolve().is_relative_to(root); "
            "print('Isolated imports verified inside:', root)",
        ],
    )
    run("unit_tests", ["-m", "unittest", "discover", "-s", "team_hvac/tests", "-v"])
    run(
        "smoke_score",
        [
            "-m",
            "team_hvac.evaluate_final",
            "--steps",
            "384",
            "--workers",
            "1",
            "--output",
            "checks/smoke_score.json",
        ],
    )
    parity_code = (
        "import json; from pathlib import Path; "
        "from team_hvac.tools.day10_safety_audit import load_notebook_policy_class, verify_simulator_parity; "
        "cfg = json.loads(Path('team_hvac/final/config.json').read_text(encoding='utf-8')); "
        "cls = load_notebook_policy_class(Path('team_hvac/Final_Submission.ipynb')); "
        "res = verify_simulator_parity(cls, Path('team_hvac/final/actor_numpy.json'), "
        "('building_train_7/denver_5',), steps=384, vav_scale=cfg['scale']); "
        "Path('checks/notebook_parity.json').write_text(json.dumps(res, indent=2), encoding='utf-8'); "
        "print(res)"
    )
    run("notebook_parity_384", ["-c", parity_code])

    lock = json.loads((clean / "team_hvac/results/day12/g5_lock.json").read_text(encoding="utf-8"))
    crlf_normalized_files = []
    for name, expected in lock["code_sha256"].items():
        candidate = clean / name
        if candidate.is_file():
            raw_h, lf_h = sha256_pair(candidate)
            if expected == raw_h:
                continue
            if expected == lf_h:
                crlf_normalized_files.append(name)
                continue
            raise AssertionError(f"SHA-256 mismatch on {name}")

    smoke = json.loads((clean / "checks/smoke_score.json").read_text(encoding="utf-8"))
    parity = json.loads((clean / "checks/notebook_parity.json").read_text(encoding="utf-8"))

    cross_machine_diff = None
    if HOANG_REPRO.exists():
        hoang = json.loads(HOANG_REPRO.read_text(encoding="utf-8"))
        hoang_denver = float(hoang["smoke_score"]["scenarios"]["building_train_7/denver_5"]["score"])
        chien_denver = float(smoke["scenarios"]["building_train_7/denver_5"]["score"])
        cross_machine_diff = abs(chien_denver - hoang_denver)

    record = {
        "status": "passed",
        "reviewer": "Chien",
        "checked_at_local": datetime.now(ZoneInfo("Asia/Ho_Chi_Minh")).isoformat(),
        "isolated_root": clean.relative_to(ROOT).as_posix(),
        "machine_environment": {
            "python_executable": sys.executable,
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy_version": np.__version__,
        },
        "checks": checks,
        "g5_sha256_verified": True,
        "crlf_to_lf_normalized_count": len(crlf_normalized_files),
        "smoke_score": smoke,
        "cross_machine_denver_384_abs_diff_vs_hoang": cross_machine_diff,
        "notebook_parity": parity,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "status": "passed",
                "output": OUT.relative_to(ROOT).as_posix(),
                "denver_384_score": smoke["mean_score"],
                "diff_vs_hoang_machine": cross_machine_diff,
                "max_action_error": parity["building_train_7/denver_5"]["max_action_error"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
