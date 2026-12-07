"""Package reviewed deliverables without secrets, caches or simulator data."""

from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
from zipfile import ZipFile, ZIP_DEFLATED
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "output/day14"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    lock = json.loads((ROOT / "team_hvac/results/day12/g5_lock.json").read_text(encoding="utf-8"))
    for name, expected in lock["code_sha256"].items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"Frozen source changed: {name}")
    for file in ("number_audit.json", "clean_repro.json", "pdf_review.json"):
        report = json.loads((ROOT / f"team_hvac/results/day13/{file}").read_text(encoding="utf-8"))
        if report["status"] != "passed":
            raise ValueError(f"Check not passed: {file}")
    OUT.mkdir(parents=True, exist_ok=True)
    files = set()
    team = ROOT / "team_hvac"
    for pattern in ("*.py", "*.md", "requirements.txt"):
        files.update(p for p in team.rglob(pattern) if "__pycache__" not in p.parts)
    for folder in ("final", "results/day11", "results/day12", "results/day13"):
        files.update(p for p in (team / folder).rglob("*") if p.is_file() and p.suffix in (".json", ".csv", ".log"))
    for name in ("Final_Submission.ipynb", "controllers/pid_best_locked.json", "Baseline_PIDWater.ipynb",
                 "results/day12/neurips-2026-smart-buildings.zip",
                 "results/day6/Submission_2_Precondition60.ipynb", "results/day6/e2a_precondition60_provisional/run.json",
                 "results/day6/e2a_precondition60_provisional/training.json", "results/day6/e2a_precondition60_provisional/actor_0075.json",
                 "results/day6/e2a_val_fast/scores.json", "results/day7/comparison.json", "results/day7/vav_probe.json",
                 "results/day8/e2a_val_full/scores.json", "results/day8/e2c/run.json", "results/day8/e2c/val_full.json",
                 "results/day8/e2c/selection.json", "results/day9/comparison.json", "results/day10/g4_lock.json",
                 "results/day10/holdout_comparison.json", "results/day10/score_leaderboard.log"):
        files.add(team / name)
    for folder in ("day3/code", "day3/output/reports", "day4/code", "day4/output/reports", "day5/output/reports"):
        files.update(p for p in (ROOT / folder).rglob("*") if p.suffix in (".py", ".md"))
    for path in (ROOT / "day5/output/val_full").glob("*.csv"):
        files.add(path)
    for name in ("day3/input/splits.json", "day4/input/splits.json", "day4/input/chien/results/e1d_dev/pid_optuna_candidate.json",
                 "day1&2_upload/DATA_NOTE.md", "day1&2_upload/day2_e0_full_8640_metrics.csv"):
        files.add(ROOT / name)
    # Include isolated-run logs, not the duplicated source tree or junction.
    repro = json.loads((team / "results/day13/clean_repro.json").read_text())
    files.update((ROOT / repro["isolated_root"] / "checks").glob("*"))
    missing = [str(p) for p in files if not p.is_file()]
    if missing:
        raise FileNotFoundError(missing)
    manifest = {p.relative_to(ROOT).as_posix(): digest(p) for p in sorted(files)}
    write_manifest = {"created_at_local": datetime.now(ZoneInfo("Asia/Ho_Chi_Minh")).isoformat(),
                      "files": manifest, "frozen_source_match": True}
    (OUT / "source_manifest.json").write_text(json.dumps(write_manifest, indent=2), encoding="utf-8")
    with ZipFile(OUT / "code.zip", "w", compression=ZIP_DEFLATED) as archive:
        for path in sorted(files):
            archive.write(path, path.relative_to(ROOT).as_posix())
        archive.write(OUT / "source_manifest.json", "source_manifest.json")
        archive.write(ROOT / "starter-kit/LICENSE", "THIRD_PARTY_STARTER_KIT_LICENSE.txt")
    with ZipFile(OUT / "code.zip") as archive:
        assert archive.testzip() is None
        assert not any(part in p.lower().split("/") for p in archive.namelist() for part in (".venv", ".git", ".kaggle", "__pycache__"))
    shutil.copy2(team / "Final_Submission.ipynb", OUT / "Final_Submission.ipynb")
    shutil.copy2(team / "README.md", OUT / "README.md")
    shutil.copy2(team / "docs/ghi_chu_bao_ve.md", OUT / "Ghi_Chu_Bao_Ve.md")
    completion = {
        "local_deliverables": "complete", "day11": "one E4 experiment completed and decision recorded",
        "day12": "G5 frozen; exact notebook reuses verified Kaggle Submission #3 if scale remains 0.2",
        "day13": "source-isolation tests, final notebook parity, number audit and PDF review passed",
        "day14": "local code/report/notebook handover packaged; human defense and school submission not claimed",
        "external_remaining": ["Select the two final Private LB submissions in Kaggle UI, considering the separate physics branch.",
                               "Human team review and defense; submit to the instructor at the actual destination."],
        "unchanged": ["starter-kit", "separate temp physics branch", "existing user edits and Git history"],
        "artifacts": {p.name: digest(p) for p in OUT.iterdir() if p.is_file() and p.name not in ("Ban_Giao_Ngay_14.zip", "completion.json")},
    }
    (OUT / "completion.json").write_text(json.dumps(completion, ensure_ascii=False, indent=2), encoding="utf-8")
    with ZipFile(OUT / "Ban_Giao_Ngay_14.zip", "w", compression=ZIP_DEFLATED) as archive:
        for name in ("code.zip", "Report.pdf", "Report.html", "Final_Submission.ipynb", "README.md", "Ghi_Chu_Bao_Ve.md", "source_manifest.json", "completion.json"):
            archive.write(OUT / name, name)
        for path in sorted((OUT / "figures").glob("*.png")):
            archive.write(path, f"figures/{path.name}")
    with ZipFile(OUT / "Ban_Giao_Ngay_14.zip") as archive:
        assert archive.testzip() is None
    print(json.dumps({"files": len(files), "package": str(OUT / "Ban_Giao_Ngay_14.zip"),
                      "bytes": (OUT / "Ban_Giao_Ngay_14.zip").stat().st_size}))


if __name__ == "__main__":
    main()
