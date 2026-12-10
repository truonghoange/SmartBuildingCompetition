"""CLI chấm điểm chuẩn trên 4 tập (`dev / val_full / holdout / stress`) cho `final_solution` (PHẦN 3 — CHÂU).

Ví dụ sử dụng (từ thư mục gốc dự án):
  ./.venv/Scripts/python.exe final_solution/evaluation/run_benchmark.py --mode final --split val_full --workers 4
  ./.venv/Scripts/python.exe final_solution/evaluation/run_benchmark.py --mode v10 --split holdout --workers 4
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
from statistics import mean
import sys
import time
from typing import Any

for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

ROOT = Path(__file__).resolve().parents[2]
SK = ROOT / "starter-kit"
for p in (str(ROOT), str(SK)):
    if p not in sys.path:
        sys.path.insert(0, p)

from final_solution.evaluation.splits import get_split


def _run_scenario(
    scen_root: Path,
    building: str,
    scenario: str,
    steps: int,
    mode: str,
    weights_path: str | None,
) -> dict[str, Any]:
    os.environ.setdefault("NUMBA_CACHE_DIR", str(ROOT / ".numba-cache"))
    os.chdir(SK)
    from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment
    from final_solution.physics import LOCKED_V10_PARAMS, PhysicsOptimalPolicyV10
    from final_solution.rl import HierarchicalRLPhysicsV10, load_final_actor

    folder = scen_root / building / scenario
    env = load_hybrid_environment(folder / "config.gin")
    try:
        env.metrics_path = None
        env._occupancy_normalization_constant = 125.0
        meta = create_building_meta_data(env, folder)
        spec = env.action_spec()

        if mode == "v10":
            ctrl = PhysicsOptimalPolicyV10(meta, spec, **LOCKED_V10_PARAMS)
            actor = None
        else:
            actor = load_final_actor(weights_path)
            cfg = dict(actor.controller_cfg)
            cfg["mode"] = actor.mode
            ctrl = HierarchicalRLPhysicsV10(meta, spec, **cfg)

        obs, _ = env.reset(seed=42)
        t0 = time.perf_counter()
        inf_s = 0.0
        total_reward = 0.0
        occ_checksum = 0
        max_dev_occ = 0.0
        fp = tp = 0
        for _ in range(steps):
            ti = time.perf_counter()
            action = ctrl.get_action(obs) if actor is None else ctrl.get_action(obs, actor=actor)
            inf_s += time.perf_counter() - ti
            obs, reward, term, trunc, _ = env.step(action)
            total_reward += float(reward)
            rinfo = env.building.reward_info
            z_occ_tot = 0
            if rinfo is not None and rinfo.zone_reward_infos:
                for _, zri in rinfo.zone_reward_infos.items():
                    oz = int(round(zri.average_occupancy))
                    z_occ_tot += oz
                    if oz > 0:
                        dv = max(
                            0.0,
                            zri.heating_setpoint_temperature - zri.zone_air_temperature,
                            zri.zone_air_temperature - zri.cooling_setpoint_temperature,
                        )
                        if dv > max_dev_occ:
                            max_dev_occ = dv
                if ctrl._occ_leaving and z_occ_tot > 0:
                    for pos, ti_idx in enumerate(ctrl.all_zone_t_idxs):
                        zri = rinfo.zone_reward_infos.get(ctrl._room_by_tidx[ti_idx])
                        if zri is None:
                            continue
                        is_emp = int(round(zri.average_occupancy)) == 0
                        if bool(ctrl._occ_released[pos]):
                            if is_emp:
                                tp += 1
                            else:
                                fp += 1
            occ_checksum += z_occ_tot
            if term or trunc:
                break

        return {
            "building": building,
            "scenario": scenario,
            "total_steps": steps,
            "total_reward": total_reward,
            "score": abs(total_reward) / steps,
            "max_dev_k": max_dev_occ,
            "occ_checksum": occ_checksum,
            "fp": fp,
            "tp": tp,
            "mean_inference_ms": (inf_s * 1000.0) / steps,
            "seconds": round(time.perf_counter() - t0, 2),
        }
    finally:
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark chuẩn cho final_solution")
    parser.add_argument("--mode", choices=["v10", "final"], default="final")
    parser.add_argument("--split", default="val10_fast")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--weights", type=str, default=None)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    scenarios, steps = get_split(args.split, args.steps)
    available = [(r, b, w) for r, b, w in scenarios if (r / b / w / "config.gin").exists()]
    if not available:
        raise FileNotFoundError(f"Không tìm thấy dữ liệu kịch bản cho split={args.split}")

    t0 = time.monotonic()
    results: dict[str, dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=min(args.workers, len(available))) as pool:
        futs = {
            pool.submit(_run_scenario, r, b, w, steps, args.mode, args.weights): f"{b}/{w}"
            for r, b, w in available
        }
        for fut in as_completed(futs):
            k = futs[fut]
            results[k] = fut.result()
            r = results[k]
            print(f"  {k:32s}: score={r['score']:.6f} | fp={r['fp']:2d} | max_dev={r['max_dev_k']:.3f} K | {r['seconds']}s")

    mean_score = mean(r["score"] for r in results.values())
    total_fp = sum(int(r["fp"]) for r in results.values())
    max_dev = max(float(r["max_dev_k"]) for r in results.values())
    summary = {
        "mode": args.mode,
        "split": args.split,
        "steps": steps,
        "n_scenarios": len(results),
        "mean_score": mean_score,
        "total_fp": total_fp,
        "max_dev_k": max_dev,
        "wall_seconds": round(time.monotonic() - t0, 2),
        "scenarios": {k: results[k] for k in sorted(results)},
    }
    print(f"\nSUMMARY [{args.mode} | {args.split} | {steps} steps]: mean_score={mean_score:.6f} | total_fp={total_fp} | max_dev={max_dev:.3f} K | {summary['wall_seconds']}s")
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
