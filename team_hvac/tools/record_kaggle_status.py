"""Read Kaggle submission status without submitting or changing selections."""

import csv
from datetime import datetime
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]


def main():
    result = subprocess.run([sys.executable, "-m", "kaggle.cli", "competitions", "submissions",
                             "neurips-2026-smart-buildings", "--csv", "--page-size", "30"],
                            capture_output=True, text=True, check=True, encoding="utf-8")
    rows = list(csv.DictReader(StringIO(result.stdout.replace("\r\r\n", "\n"))))
    record = {"observed_at_local": datetime.now(ZoneInfo("Asia/Ho_Chi_Minh")).isoformat(),
              "competition": "neurips-2026-smart-buildings", "source": "Kaggle CLI ListSubmissions API",
              "submissions": rows}
    selected = next(row for row in rows if row["ref"] == "59343573")
    if selected["status"] != "SubmissionStatus.COMPLETE" or float(selected["publicScore"]) != .07085:
        raise ValueError(f"Unexpected Day 10 submission result: {selected}")
    record["day10_verified"] = selected
    path = ROOT / "team_hvac/results/day12/kaggle_status.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(selected))


if __name__ == "__main__":
    main()
