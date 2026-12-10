"""Giai đoạn 2: Tinh chỉnh Paired-Seed CRN Antithetic OpenAI-ES trên 2 Tòa Dev (`59557525 = 0.00917`) (PHẦN 2 — HOÀNG).

LƯU Ý: Chỉ dùng để chạy trên Kaggle CPU Cloud (không chạy train nặng trên máy cá nhân).
Điểm mấu chốt: Tái tạo `load_hybrid_environment()` mới cho mỗi lần đánh giá vì `env.reset()` không reset RNG nội bộ của occupancy/Numba convection.

Starts from a proven Stage-1 PPO actor JSON (e.g., ppo18 = 0.00918 LB, 388 policy-head weights)
and runs true Common-Random-Numbers (fresh load_hybrid_environment per eval) Antithetic ES across
BOTH DEV buildings (building_train_1 + building_train_2) optimizing exact Direct Leaderboard mean loss
with strict FP & maxDev guards, then reports full DEV-10 and Unseen Val-10 (2,880 steps).
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import asdict, dataclass
import json
import multiprocessing as mp
import os
from pathlib import Path
from statistics import mean
import sys
import time
from typing import Any

for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SK = ROOT / "starter-kit"
TEMP = ROOT / "temp"
for _p in (str(TEMP), str(SK)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from final_solution.rl.inference_actor import NumpyContextAHUActor  # noqa: E402

DEV4_MULTI_BLDG = (
    "building_train_1/fairbanks_1",
    "building_train_2/fairbanks_2",
    "building_train_1/phoenix_5",
    "building_train_2/singapore_1",
)

DEV10_SCENARIOS = (
    "building_train_1/fairbanks_1",
    "building_train_1/phoenix_5",
    "building_train_1/singapore_8",
    "building_train_1/denver_7",
    "building_train_1/atlanta_2",
    "building_train_2/fairbanks_2",
    "building_train_2/phoenix_6",
    "building_train_2/singapore_1",
    "building_train_2/denver_8",
    "building_train_2/atlanta_3",
)

VAL10_SCENARIOS = (
    "building_train_7/atlanta_8",
    "building_train_7/denver_5",
    "building_train_7/fairbanks_7",
    "building_train_7/phoenix_3",
    "building_train_7/singapore_6",
    "building_train_8/atlanta_1",
    "building_train_8/denver_6",
    "building_train_8/fairbanks_8",
    "building_train_8/phoenix_4",
    "building_train_8/singapore_7",
)


def get_v3_head_vector(artifact: dict[str, Any]) -> np.ndarray:
    parts = [
        np.asarray(artifact["zone_actor"]["weight"], dtype=np.float64).ravel(),
        np.asarray(artifact["zone_actor"]["bias"], dtype=np.float64).ravel(),
        np.asarray(artifact["ahu_actor"]["weight"], dtype=np.float64).ravel(),
        np.asarray(artifact["ahu_actor"]["bias"], dtype=np.float64).ravel(),
    ]
    return np.concatenate(parts)


def with_v3_head_vector(
    base_artifact: dict[str, Any], vec: np.ndarray, meta_extra: dict[str, Any] | None = None
) -> dict[str, Any]:
    art = deepcopy(base_artifact)
    zw_shape = np.asarray(art["zone_actor"]["weight"]).shape
    zb_shape = np.asarray(art["zone_actor"]["bias"]).shape
    aw_shape = np.asarray(art["ahu_actor"]["weight"]).shape
    ab_shape = np.asarray(art["ahu_actor"]["bias"]).shape
    n_zw = int(np.prod(zw_shape))
    n_zb = int(np.prod(zb_shape))
    n_aw = int(np.prod(aw_shape))
    n_ab = int(np.prod(ab_shape))
    v = np.asarray(vec, dtype=np.float64).ravel()
    if v.size != n_zw + n_zb + n_aw + n_ab:
        raise ValueError(f"Expected {n_zw + n_zb + n_aw + n_ab} params, got {v.size}")
    i = 0
    art["zone_actor"]["weight"] = v[i : i + n_zw].reshape(zw_shape).astype(np.float32).tolist()
    i += n_zw
    art["zone_actor"]["bias"] = v[i : i + n_zb].reshape(zb_shape).astype(np.float32).tolist()
    i += n_zb
    art["ahu_actor"]["weight"] = v[i : i + n_aw].reshape(aw_shape).astype(np.float32).tolist()
    i += n_aw
    art["ahu_actor"]["bias"] = v[i : i + n_ab].reshape(ab_shape).astype(np.float32).tolist()
    if meta_extra:
        art.setdefault("meta", {}).update(meta_extra)
    return art


@dataclass(frozen=True)
class ESV3Config:
    es_iters: int = 18
    es_pairs: int = 3
    es_steps: int = 1728
    report_steps: int = 2880
    es_sigma_start: float = 0.032
    es_sigma_end: float = 0.012
    es_lr: float = 0.014
    es_l2_anchor: float = 0.0025
    es_eval_every: int = 3
    max_wall_hours: float = 8.8
    workers: int = 5
    seed: int = 2026


def _eval_v3_worker(conn: Any, scenarios: list[str]) -> None:
    os.environ.setdefault("NUMBA_CACHE_DIR", str(ROOT / ".numba-cache"))
    os.chdir(SK)
    from final_solution.rl.hierarchical_wrapper import HierarchicalRLPhysicsV10
    from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment

    folders = {sc: SK / "smart_buildings/training_scenarios" / sc for sc in scenarios}
    conn.send(("ready", list(folders.keys())))
    try:
        while True:
            msg = conn.recv()
            if msg[0] == "close":
                break
            if msg[0] == "eval":
                _, artifact, steps, seed = msg
                actor = NumpyContextAHUActor(artifact) if artifact is not None else None
                res_map = {}
                for sc, folder in folders.items():
                    env = load_hybrid_environment(folder / "config.gin")
                    try:
                        env.metrics_path = None
                        env._occupancy_normalization_constant = 125.0
                        meta = create_building_meta_data(env, folder)
                        spec = env.action_spec()
                        if actor is not None:
                            ctrl_cfg = dict(actor.controller_cfg)
                            ctrl_cfg["mode"] = actor.mode
                            ctrl = HierarchicalRLPhysicsV10(meta, spec, **ctrl_cfg)
                        else:
                            ctrl = HierarchicalRLPhysicsV10(meta, spec, mode="hierarchical")
                        obs, _ = env.reset(seed=seed)
                        tot_r = 0.0
                        occ_sum = 0
                        max_dev = 0.0
                        fp = tp = mpc_c = mpc_o = 0
                        for _ in range(steps):
                            act = ctrl.get_action(obs, actor=actor)
                            d = ctrl.last_step_diagnostics
                            mpc_c += int(d.get("mpc_wait_calls", 0))
                            mpc_o += int(d.get("mpc_wait_offs", 0))
                            obs, rew, term, trunc, _ = env.step(act)
                            tot_r += float(rew)
                            rinfo = env.building.reward_info
                            z_tot = 0
                            if rinfo is not None and rinfo.zone_reward_infos:
                                for _, zri in rinfo.zone_reward_infos.items():
                                    oz = int(round(zri.average_occupancy))
                                    z_tot += oz
                                    if oz > 0:
                                        dv = max(
                                            0.0,
                                            zri.heating_setpoint_temperature - zri.zone_air_temperature,
                                            zri.zone_air_temperature - zri.cooling_setpoint_temperature,
                                        )
                                        if dv > max_dev:
                                            max_dev = dv
                                if ctrl._occ_leaving and z_tot > 0:
                                    for pos, tidx in enumerate(ctrl.all_zone_t_idxs):
                                        zri = rinfo.zone_reward_infos.get(ctrl._room_by_tidx[tidx])
                                        if zri is None:
                                            continue
                                        is_emp = int(round(zri.average_occupancy)) == 0
                                        if bool(ctrl._occ_released[pos]):
                                            if is_emp:
                                                tp += 1
                                            else:
                                                fp += 1
                            occ_sum += z_tot
                            if term or trunc:
                                break
                        res_map[sc] = {
                            "score": abs(tot_r) / steps,
                            "total_reward": tot_r,
                            "max_dev_k": max_dev,
                            "fp": fp,
                            "tp": tp,
                            "occ_checksum": occ_sum,
                            "mpc_wait_calls": mpc_c,
                            "mpc_wait_offs": mpc_o,
                        }
                    finally:
                        try:
                            env.close()
                        except Exception:
                            pass
                conn.send(("eval", res_map))
    finally:
        conn.close()


class V3EvalPool:
    def __init__(self, scenarios: tuple[str, ...], workers: int):
        n_w = min(workers, len(scenarios))
        buckets: list[list[str]] = [[] for _ in range(n_w)]
        for i, sc in enumerate(scenarios):
            buckets[i % n_w].append(sc)
        ctx = mp.get_context("spawn")
        self.procs, self.conns = [], []
        for sc_list in buckets:
            pc, cc = ctx.Pipe()
            p = ctx.Process(target=_eval_v3_worker, args=(cc, sc_list))
            p.start()
            cc.close()
            self.procs.append(p)
            self.conns.append(pc)
        for pc in self.conns:
            assert pc.recv()[0] == "ready"

    def evaluate(self, artifact: dict[str, Any] | None, steps: int, seed: int = 42) -> dict[str, dict[str, Any]]:
        for pc in self.conns:
            pc.send(("eval", artifact, steps, seed))
        merged: dict[str, dict[str, Any]] = {}
        for pc in self.conns:
            tag, part = pc.recv()
            assert tag == "eval"
            merged.update(part)
        return {k: merged[k] for k in sorted(merged)}

    def close(self) -> None:
        for pc in self.conns:
            try:
                pc.send(("close",))
            except Exception:
                pass
            pc.close()
        for p in self.procs:
            p.join(timeout=15)


def _direct_obj(res: dict[str, dict[str, Any]], base: dict[str, dict[str, Any]]) -> tuple[float, float, int]:
    for sc in base:
        if res[sc]["occ_checksum"] != base[sc]["occ_checksum"]:
            raise ValueError(f"RNG checksum mismatch on {sc}")
    ml = mean(r["score"] for r in res.values())
    bm = mean(r["score"] for r in base.values())
    core = (ml / bm) if bm > 1e-12 else (1.0 + ml)
    fp_tot = sum(r["fp"] for r in res.values())
    fp_base = sum(r["fp"] for r in base.values())
    dev_ex = 0.0
    for sc in ("building_train_1/fairbanks_1", "building_train_2/fairbanks_2"):
        if sc in res and sc in base:
            dev_ex += max(0.0, res[sc]["max_dev_k"] - base[sc]["max_dev_k"] - 0.25)
    # Also softly guard against regressing hot cooling climates (>+0.8%)
    hot_ex = 0.0
    for sc in ("building_train_1/phoenix_5", "building_train_2/singapore_1"):
        if sc in res and sc in base and base[sc]["score"] > 1e-9:
            hot_ex += max(0.0, (res[sc]["score"] / base[sc]["score"]) - 1.008)
    penalty = 0.008 * max(0, fp_tot - fp_base) + 0.015 * dev_ex + 0.25 * hot_ex
    return core + penalty, ml, fp_tot


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--init-actor", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--es-iters", type=int, default=18)
    p.add_argument("--es-pairs", type=int, default=3)
    p.add_argument("--es-steps", type=int, default=1728)
    p.add_argument("--report-steps", type=int, default=2880)
    p.add_argument("--max-wall-hours", type=float, default=8.8)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()

    wall_start = time.monotonic()
    cfg = ESV3Config(
        es_iters=args.es_iters,
        es_pairs=args.es_pairs,
        es_steps=args.es_steps,
        report_steps=args.report_steps,
        max_wall_hours=args.max_wall_hours,
        workers=args.workers,
        seed=args.seed,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2) + "\n", encoding="utf-8")

    init_art = json.loads(args.init_actor.read_text(encoding="utf-8"))
    init_copy = args.out_dir / "ppo18_init.json"
    init_copy.write_text(json.dumps(init_art, allow_nan=False) + "\n", encoding="utf-8")

    theta0 = get_v3_head_vector(init_art)
    theta = theta0.copy()
    n_dim = theta.size
    print(f"[ES-v3] Init actor={args.init_actor.name}, head_dim={n_dim}, DEV4={DEV4_MULTI_BLDG}", flush=True)

    best_any_path = args.out_dir / "ppo18_es_best.json"
    best_center_path = args.out_dir / "ppo18_es_best_center.json"
    best_any_path.write_bytes(init_copy.read_bytes())
    best_center_path.write_bytes(init_copy.read_bytes())

    pool = V3EvalPool(DEV4_MULTI_BLDG, workers=min(cfg.workers, len(DEV4_MULTI_BLDG)))
    try:
        t0 = time.monotonic()
        base4 = pool.evaluate(None, cfg.es_steps, seed=42)
        bm4 = mean(r["score"] for r in base4.values())
        print(f"[ES-v3] v10_base DEV4 ({cfg.es_steps}): mean={bm4:.6f} fp={sum(r['fp'] for r in base4.values())} ({time.monotonic()-t0:.1f}s)", flush=True)

        r_init = pool.evaluate(init_art, cfg.es_steps, seed=42)
        obj_init, ml_init, fp_init = _direct_obj(r_init, base4)
        dp_init = (ml_init / bm4 - 1.0) * 100.0
        print(f"[ES-v3] ppo18_init DEV4 ({cfg.es_steps}): mean={ml_init:.6f} ({dp_init:+.3f}%) obj={obj_init:.5f} fp={fp_init}", flush=True)

        best_any_obj = obj_init
        best_center_obj = obj_init

        m_adam = np.zeros(n_dim, dtype=np.float64)
        v_adam = np.zeros(n_dim, dtype=np.float64)
        beta1, beta2, eps_adam = 0.9, 0.999, 1e-8
        rng = np.random.default_rng(cfg.seed)
        hist = args.out_dir / "es_v3_history.jsonl"
        hist.write_text("", encoding="utf-8")
        t_es = time.monotonic()

        for it in range(1, cfg.es_iters + 1):
            if (time.monotonic() - wall_start) > cfg.max_wall_hours * 3600.0:
                print(f"[ES-v3] Soft wall-clock limit ({cfg.max_wall_hours:.1f}h) reached before iter {it}.", flush=True)
                break
            frac = (it - 1) / max(cfg.es_iters - 1, 1)
            sigma = cfg.es_sigma_start + frac * (cfg.es_sigma_end - cfg.es_sigma_start)
            lr_it = cfg.es_lr * (1.0 - 0.6 * frac)

            grad = np.zeros(n_dim, dtype=np.float64)
            pair_logs = []
            for p_i in range(cfg.es_pairs):
                eps = rng.standard_normal(n_dim)
                art_p = with_v3_head_vector(init_art, theta + sigma * eps)
                art_m = with_v3_head_vector(init_art, theta - sigma * eps)
                res_p = pool.evaluate(art_p, cfg.es_steps, seed=42)
                res_m = pool.evaluate(art_m, cfg.es_steps, seed=42)
                obj_p, ml_p, fp_p = _direct_obj(res_p, base4)
                obj_m, ml_m, fp_m = _direct_obj(res_m, base4)
                diff = obj_m - obj_p
                grad += diff * eps
                pair_logs.append({"p": p_i, "obj_p": obj_p, "obj_m": obj_m, "diff": diff, "fp_p": fp_p, "fp_m": fp_m})

                for cand_obj, cand_art in ((obj_p, art_p), (obj_m, art_m)):
                    if cand_obj < best_any_obj:
                        best_any_obj = cand_obj
                        saved = deepcopy(cand_art)
                        saved.setdefault("meta", {}).update({"es_iter": it, "source": "perturbation", "obj": cand_obj})
                        best_any_path.write_text(json.dumps(saved, allow_nan=False) + "\n", encoding="utf-8")

            scale_d = max(mean(abs(x["diff"]) for x in pair_logs), 1e-6)
            grad = (grad / (2.0 * cfg.es_pairs * scale_d)) - cfg.es_l2_anchor * (theta - theta0)
            g_norm = float(np.linalg.norm(grad))
            if g_norm > 5.0:
                grad *= 5.0 / g_norm

            m_adam = beta1 * m_adam + (1.0 - beta1) * grad
            v_adam = beta2 * v_adam + (1.0 - beta2) * (grad * grad)
            m_hat = m_adam / (1.0 - beta1 ** it)
            v_hat = v_adam / (1.0 - beta2 ** it)
            theta = theta + lr_it * m_hat / (np.sqrt(v_hat) + eps_adam)

            row: dict[str, Any] = {
                "iter": it,
                "sigma": sigma,
                "lr": lr_it,
                "grad_norm": g_norm,
                "delta_from_init_norm": float(np.linalg.norm(theta - theta0)),
                "best_any_obj": best_any_obj,
                "best_center_obj": best_center_obj,
                "pairs": pair_logs,
                "elapsed_s": round(time.monotonic() - t_es, 1),
            }

            if it % cfg.es_eval_every == 0 or it == cfg.es_iters:
                center_art = with_v3_head_vector(init_art, theta, meta_extra={"es_iter": it, "source": "center"})
                (args.out_dir / f"ppo18_es_{it:04d}.json").write_text(json.dumps(center_art, allow_nan=False) + "\n", encoding="utf-8")
                rc = pool.evaluate(center_art, cfg.es_steps, seed=42)
                objc, mlc, fpc = _direct_obj(rc, base4)
                dpc = (mlc / bm4 - 1.0) * 100.0
                row.update({"center_obj": objc, "center_mean": mlc, "center_delta_pct": dpc, "center_fp": fpc})
                if objc < best_center_obj:
                    best_center_obj = objc
                    center_art["meta"]["obj"] = objc
                    best_center_path.write_text(json.dumps(center_art, allow_nan=False) + "\n", encoding="utf-8")
                if objc < best_any_obj:
                    best_any_obj = objc
                    best_any_path.write_text(json.dumps(center_art, allow_nan=False) + "\n", encoding="utf-8")
                print(
                    f"[ES-v3 it={it:02d}/{cfg.es_iters:02d} | {row['elapsed_s']:6.1f}s] "
                    f"center={mlc:.6f} ({dpc:+.3f}%) obj={objc:.5f} best_c={best_center_obj:.5f} best={best_any_obj:.5f} fp={fpc}",
                    flush=True,
                )
            else:
                print(
                    f"[ES-v3 it={it:02d}/{cfg.es_iters:02d} | {row['elapsed_s']:6.1f}s] "
                    f"best={best_any_obj:.5f} gnorm={g_norm:.3f} dtheta={row['delta_from_init_norm']:.3f}",
                    flush=True,
                )
            with hist.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, allow_nan=False) + "\n")
    finally:
        pool.close()

    # Stage 3 Report-only on full DEV-10 & Unseen Val-10 (2,880 steps)
    summary: dict[str, Any] = {"report_steps": cfg.report_steps, "splits": {}}
    cands = [
        ("v10_base", None),
        ("ppo18_init", init_art),
        ("ppo18_es_best_center", json.loads(best_center_path.read_text(encoding="utf-8"))),
        ("ppo18_es_best", json.loads(best_any_path.read_text(encoding="utf-8"))),
    ]
    for split_name, scs in (("dev10", DEV10_SCENARIOS), ("val10_unseen", VAL10_SCENARIOS)):
        rpool = V3EvalPool(scs, workers=cfg.workers)
        try:
            sres: dict[str, Any] = {}
            base_map = None
            for label, art in cands:
                rmap = rpool.evaluate(art, cfg.report_steps, seed=42)
                ms = mean(r["score"] for r in rmap.values())
                fp = sum(r["fp"] for r in rmap.values())
                md = max(r["max_dev_k"] for r in rmap.values())
                mo = sum(r["mpc_wait_offs"] for r in rmap.values())
                mc = sum(r["mpc_wait_calls"] for r in rmap.values())
                entry: dict[str, Any] = {"mean_score": ms, "fp": fp, "max_dev_k": md, "mpc_offs": mo, "mpc_calls": mc, "scenarios": rmap}
                if base_map is None:
                    base_map = rmap
                    base_ms = ms
                else:
                    for k in base_map:
                        if rmap[k]["occ_checksum"] != base_map[k]["occ_checksum"]:
                            raise ValueError(f"RNG checksum mismatch in {split_name}/{k}")
                    entry["change_pct"] = (ms / base_ms - 1.0) * 100.0
                    entry["wins"] = sum(rmap[k]["score"] < base_map[k]["score"] for k in base_map)
                sres[label] = entry
                dp_s = f" ({entry['change_pct']:+.3f}%, wins={entry['wins']}/{len(scs)})" if "change_pct" in entry else ""
                print(f"[Stage 3 {split_name:12s}] {label:22s}: {ms:.6f}{dp_s} fp={fp} maxDev={md:.2f}K mpc={mo}/{mc}", flush=True)
            summary["splits"][split_name] = sres
        finally:
            rpool.close()
    (args.out_dir / "kaggle_es_v3_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Total pipeline wall time: {(time.monotonic() - wall_start) / 60.0:.1f} min", flush=True)


if __name__ == "__main__":
    main()
