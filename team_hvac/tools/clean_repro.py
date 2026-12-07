"""Check an isolated copy of the frozen source using the installed environment.

This is deliberately labelled a source-isolation check, not a fresh installation.
"""

from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]


def main():
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    clean = ROOT / "output" / f"day13_clean_{stamp}"
    clean.mkdir(parents=True)
    for path in (ROOT / "team_hvac").rglob("*.py"):
        if "__pycache__" in path.parts:
            continue
        target = clean / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    selected = ["team_hvac/final/actor_numpy.json", "team_hvac/final/config.json",
                "team_hvac/controllers/pid_best_locked.json", "team_hvac/Final_Submission.ipynb",
                "team_hvac/results/day12/g5_lock.json", "day3/input/splits.json"]
    for name in selected:
        target = clean / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, target)
    # A real copy also checks that no absolute workspace import is required.
    shutil.copytree(ROOT / "starter-kit", clean / "starter-kit",
                    ignore=shutil.ignore_patterns(".git", "__pycache__", ".venv", ".numba-cache"))
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    env.pop("PYTHONPATH", None)
    logs = clean / "checks"
    logs.mkdir()
    results = []

    def run(label, arguments):
        with (logs / f"{label}.log").open("w", encoding="utf-8") as stream:
            result = subprocess.run([sys.executable, *arguments], cwd=clean, env=env, stdout=stream, stderr=subprocess.STDOUT)
        results.append({"check": label, "returncode": result.returncode, "log": str((logs / f"{label}.log").relative_to(ROOT))})
        if result.returncode:
            raise RuntimeError(f"{label} failed; see {logs / (label + '.log')}")

    run("import_origin", ["-c", "from pathlib import Path; import team_hvac.rl.wrapper as w; "
         "p=Path(w.__file__).resolve(); print(p); assert p.is_relative_to(Path.cwd().resolve())"])
    run("unit_tests", ["-m", "unittest", "discover", "-s", "team_hvac/tests", "-v"])
    run("smoke_score", ["-m", "team_hvac.evaluate_final", "--steps", "384", "--workers", "1", "--output", "checks/smoke_score.json"])
    code = ("import json; from pathlib import Path; from team_hvac.tools.build_residual_submission import verify; "
            "c=json.loads(Path('team_hvac/final/config.json').read_text()); "
            "r=verify(Path('team_hvac/Final_Submission.ipynb'),Path('team_hvac/final/actor_numpy.json'),"
            "('building_train_7/denver_5',),steps=384,vav_scale=c['scale']); "
            "Path('checks/notebook_parity.json').write_text(json.dumps(r,indent=2)); print(r)")
    run("notebook_parity", ["-c", code])
    lock = json.loads((ROOT / "team_hvac/results/day12/g5_lock.json").read_text(encoding="utf-8"))
    for name, expected in lock["code_sha256"].items():
        if (clean / name).is_file():
            assert hashlib.sha256((clean / name).read_bytes()).hexdigest() == expected, name
    record = {"status": "passed", "checked_at_local": datetime.now(ZoneInfo("Asia/Ho_Chi_Minh")).isoformat(),
              "isolated_root": str(clean.relative_to(ROOT)), "checks": results,
              "python": sys.executable, "source_sha256_match": True,
              "scope": "Isolated source and copied simulator/data; same installed dependencies.",
              "not_claimed": ["fresh environment install", "another physical machine", "independent human reviewer"],
              "smoke_score": json.loads((logs / "smoke_score.json").read_text()),
              "notebook_parity": json.loads((logs / "notebook_parity.json").read_text())}
    path = ROOT / "team_hvac/results/day13/clean_repro.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps({"status": "passed", "isolated_root": str(clean), "checks": len(results)}))


if __name__ == "__main__":
    main()
