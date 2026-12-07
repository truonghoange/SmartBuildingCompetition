"""One prespecified E4 experiment: halve the locked actor's inference scale.

Select on Dev/Validation only. Hold-out is evaluated only after a new lock.
Run from the repository root: python -m team_hvac.rl.run_day11
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
import hashlib
import json
from pathlib import Path
from statistics import mean

from .score_candidates import measure

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "team_hvac/results/day11"
ACTOR = ROOT / "team_hvac/results/day6/e2a_precondition60_provisional/actor_0075.json"


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def batch(split, scenarios, steps, scales, workers):
    path = OUT / f"{split}.json"
    report = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {
        "split": split, "steps_per_scenario": steps, "seed": 42,
        "actor_sha256": hashlib.sha256(ACTOR.read_bytes()).hexdigest(), "scores": {},
    }
    if report["steps_per_scenario"] != steps or report["actor_sha256"] != hashlib.sha256(ACTOR.read_bytes()).hexdigest():
        raise ValueError("Existing result has different inputs")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending = {}
        for scale in scales:
            key = str(scale)
            report["scores"].setdefault(key, {})
            for scenario in scenarios:
                if scenario not in report["scores"][key]:
                    future = pool.submit(measure, scenario, steps=steps, seed=42,
                                         kind="e2a", actor_path=ACTOR, vav_scale=scale)
                    pending[future] = key
        for future in as_completed(pending):
            scenario, row = future.result()
            report["scores"][pending[future]][scenario] = row
            save(path, report)
    for key, rows in report["scores"].items():
        if set(rows) != set(scenarios) or any(row["steps"] != steps for row in rows.values()):
            raise ValueError(f"Incomplete evaluation: {split}/{key}")
    report["mean_scores"] = {key: mean(row["score"] for row in rows.values())
                             for key, rows in report["scores"].items()}
    save(path, report)
    return report


def change(report):
    return 100 * (report["mean_scores"]["0.1"] / report["mean_scores"]["0.2"] - 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    splits = json.loads((ROOT / "day3/input/splits.json").read_text(encoding="utf-8"))
    protocol_path = OUT / "protocol.json"
    if not protocol_path.exists():
        save(protocol_path, {
            "created_at": datetime.now().astimezone().isoformat(),
            "hypothesis": "Scale 0.1 reduces harmful overcorrection relative to the locked E2a scale 0.2.",
            "changed_variable": "inference VAV residual scale only; no retraining",
            "candidates": [0.2, 0.1], "actor_sha256": hashlib.sha256(ACTOR.read_bytes()).hexdigest(),
            "screen": "Dev-Fast and Val-Fast, 2016 steps, seed 42. Promote if both mean scores improve >=1%.",
            "full_gate": "Val-Full 8640: mean improves >=1% and worst scenario regression <=3%; keep G4 on a tie.",
            "holdout": "No Hold-out used for selection. Evaluate new candidate only after G5 lock.",
            "budget": "Exactly one new E4 candidate, scale 0.1; no further parameter search.",
        })
    dev = batch("dev_fast", splits["dev_fast"], 2016, (0.2, 0.1), args.workers)
    val = batch("val_fast", splits["val_fast"], 2016, (0.2, 0.1), args.workers)
    decision = {"experiment": "E4 conservative residual", "dev_change_pct": change(dev),
                "val_fast_change_pct": change(val), "selected_scale": 0.2,
                "status": "rejected_at_screen", "full_evaluation_required": False}
    if change(dev) <= -1 and change(val) <= -1:
        decision["status"] = "pending_val_full"
        decision["full_evaluation_required"] = True
        save(OUT / "decision.json", decision)
        # Reuse the paired G4 evaluation of the unchanged scale 0.2.
        full = batch("val_full", splits["val_full"], 8640, (0.1,), args.workers)
        old = json.loads((ROOT / "team_hvac/results/day8/e2a_val_full/scores.json").read_text(encoding="utf-8"))
        reference = old["scores_by_scenario"]
        key = "75" if "75" in next(iter(reference.values())) else "e2a"
        base = {s: row[key] for s, row in reference.items()}
        delta = 100 * (full["mean_scores"]["0.1"] / mean(base.values()) - 1)
        worst = max(100 * (row["score"] / base[s] - 1) for s, row in full["scores"]["0.1"].items())
        decision.update(val_full_change_pct=delta, worst_scenario_regression_pct=worst,
                        status="accepted" if delta <= -1 and worst <= 3 else "rejected_at_val_full")
        if decision["status"] == "accepted":
            decision["selected_scale"] = 0.1
    save(OUT / "decision.json", decision)
    print(json.dumps(decision, indent=2), flush=True)


if __name__ == "__main__":
    main()
