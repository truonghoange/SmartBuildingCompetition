"""Physics controller parameter tuning on frozen 59570854 RL actor."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from datetime import datetime
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import sys
import time

for _key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"

import nbformat
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
FINAL_WEATHER_DIR = ROOT / "temp/rl_v10_pro/final_weather_20261209"
sys.path.insert(0, str(FINAL_WEATHER_DIR))
sys.path.insert(0, str(ROOT / "temp"))

from audit_weather import SK, load_namespace, save, sha  # noqa: E402
from joint_es_weather import DEV, TRAIN, VAL, metrics  # noqa: E402

ANCHOR_PATH = FINAL_WEATHER_DIR / "frozen_59570854/actor.json"
FROZEN_NB_PATH = FINAL_WEATHER_DIR / "frozen_59570854/submission.ipynb"
DEV_BASELINE_REF_PATH = FINAL_WEATHER_DIR / "cloud_download/final_weather_joint_es/dev_selection.json"
ANCHOR = json.loads(ANCHOR_PATH.read_text(encoding="utf-8"))

CANDIDATE_GRID: list[tuple[str, float, tuple[float, float]]] = [
    ("v10_nv_min_k", 0.018, (0.010, 0.030)),
    ("v10_nv_base_lo", 0.010, (0.005, 0.020)),
    ("v10_nv_k_sigma", 1.10, (0.80, 1.40)),
    ("slab_max_precond_hr", 8.5, (6.0, 10.0)),
    ("slab_preheat_eff", 0.44, (0.36, 0.52)),
    ("slab_preheat_lead_pad_hr", 0.18, (0.08, 0.30)),
    ("bang_preheat_lead_pad_hr", 0.08, (0.02, 0.16)),
    ("bang_precool_lead_pad_hr", 0.06, (0.00, 0.12)),
    ("eod_off_bias", 1.02, (0.98, 1.06)),
    ("opt_boiler_target_dp_bar", 2.2, (1.8, 2.6)),
]

_NS = None


def namespace():
    global _NS
    if _NS is None:
        _NS = load_namespace()
    return _NS


def make_artifact(overrides: dict) -> dict:
    if not overrides:
        return deepcopy(ANCHOR)
    art = deepcopy(ANCHOR)
    art["controller_cfg"].update(overrides)
    art.setdefault("meta", {})["physics_overrides"] = dict(overrides)
    return art


def fingerprint_of(artifact: dict) -> str:
    return hashlib.sha256(
        json.dumps(artifact, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def evaluate_one(task):
    artifact, scenario, steps, cache_root = task
    fingerprint = fingerprint_of(artifact)
    directory = Path(cache_root) / fingerprint[:20] / scenario
    cached = directory / f"{steps}.json"
    if cached.exists():
        return scenario, json.loads(cached.read_text(encoding="utf-8"))

    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ.setdefault("NUMBA_CACHE_DIR", str(ROOT / ".numba-cache"))
    os.chdir(SK)
    if str(SK) not in sys.path:
        sys.path.insert(0, str(SK))

    from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment

    folder = SK / "smart_buildings/training_scenarios" / scenario
    env = load_hybrid_environment(folder / "config.gin")
    started = time.monotonic()
    try:
        env.metrics_path = None
        env._occupancy_normalization_constant = 125.0
        meta = create_building_meta_data(env, folder)
        spec = env.action_spec()
        ns = namespace()
        policy = ns["LockedRLV10Policy"](meta, spec)
        policy.actor = ns["NumpyContextAHUActor"](artifact)
        cfg = dict(artifact["controller_cfg"])
        cfg["mode"] = artifact["mode"]
        policy.controller = ns["RLHookedPhysicsV10"](meta, spec, **cfg)

        obs, _ = env.reset(seed=42)
        total = 0.0
        checksum = 0
        fp = 0
        maxdev = 0.0
        for step in range(steps):
            action = policy.get_action(obs)
            obs, reward, end, truncated, _ = env.step(action)
            if not math.isfinite(reward) or ((end or truncated) and step + 1 < steps):
                raise ValueError(f"Invalid or incomplete episode on {scenario} at step {step}")
            total += float(reward)
            ri = env.building.reward_info
            occupied = sum(float(z.average_occupancy) for z in ri.zone_reward_infos.values())
            checksum += int(round(occupied))
            c = policy.controller
            released = {c._room_by_tidx[idx]: bool(c._occ_released[pos]) for pos, idx in enumerate(c.all_zone_t_idxs)}
            for zid, z in ri.zone_reward_infos.items():
                if z.average_occupancy > 0:
                    dev = max(
                        0.0,
                        z.heating_setpoint_temperature - z.zone_air_temperature,
                        z.zone_air_temperature - z.cooling_setpoint_temperature,
                    )
                    maxdev = max(maxdev, dev)
                    fp += int(occupied > 0 and c._occ_leaving and released.get(zid, False))

        row = {
            "score": abs(total) / steps,
            "total_reward": total,
            "total_steps": steps,
            "fp": fp,
            "max_dev_k": maxdev,
            "occ_checksum": checksum,
            "seconds": time.monotonic() - started,
            "actor_fingerprint": fingerprint,
        }
        save(cached, row)
        return scenario, row
    finally:
        env.close()


def evaluate(pool: ProcessPoolExecutor, artifact: dict, scenarios: tuple[str, ...], steps: int) -> dict:
    cache_root = str(HERE / "eval_cache")
    futures = [pool.submit(evaluate_one, (artifact, sc, steps, cache_root)) for sc in scenarios]
    return dict(f.result() for f in as_completed(futures))


def cmd_sanity():
    ref = json.loads(DEV_BASELINE_REF_PATH.read_text(encoding="utf-8"))
    ref_row = ref["reports"]["baseline"]["scenarios"]["building_train_1/denver_7"]
    ref_score = float(ref_row["score"])
    baseline = make_artifact({})
    assert baseline == ANCHOR
    _, row = evaluate_one((baseline, "building_train_1/denver_7", 2880, str(HERE / "eval_cache")))
    rel_diff = abs(row["score"] - ref_score) / max(ref_score, 1e-12)
    out = {
        "scenario": "building_train_1/denver_7",
        "steps": 2880,
        "local_score": row["score"],
        "cloud_ref_score": ref_score,
        "rel_diff": rel_diff,
        "occ_checksum_match": row["occ_checksum"] == ref_row["occ_checksum"],
        "fp_match": row["fp"] == ref_row["fp"],
        "seconds": row["seconds"],
        "passed_1e6": rel_diff < 1e-6,
        "passed_1e4": rel_diff < 1e-4,
    }
    save(HERE / "sanity.json", out)
    print(json.dumps(out, indent=2), flush=True)
    if not out["passed_1e4"]:
        raise RuntimeError(f"Sanity rel_diff={rel_diff} >= 1e-4")


def _rollout_actions_384(artifact: dict, scenario: str) -> list[tuple[np.ndarray, np.ndarray]]:
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ.setdefault("NUMBA_CACHE_DIR", str(ROOT / ".numba-cache"))
    os.chdir(SK)
    if str(SK) not in sys.path:
        sys.path.insert(0, str(SK))

    from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment

    ns = namespace()
    folder = SK / "smart_buildings/training_scenarios" / scenario
    env = load_hybrid_environment(folder / "config.gin")
    try:
        env.metrics_path = None
        env._occupancy_normalization_constant = 125.0
        meta = create_building_meta_data(env, folder)
        spec = env.action_spec()

        policy = ns["LockedRLV10Policy"](meta, spec)
        policy.actor = ns["NumpyContextAHUActor"](artifact)
        cfg = dict(artifact["controller_cfg"])
        cfg["mode"] = artifact["mode"]
        policy.controller = ns["RLHookedPhysicsV10"](meta, spec, **cfg)

        obs, _ = env.reset(seed=42)
        actions = []
        for _ in range(384):
            a = policy.get_action(obs)
            actions.append((a["continuous_action"].copy(), a["discrete_action"].copy()))
            obs, _, end, tr, _ = env.step(a)
            if end or tr:
                break
        return actions
    finally:
        env.close()


def _compare_actions_384(task):
    name, val, base_actions = task
    cand_art = make_artifact({name: val})
    changed_any = False
    details = {}
    for scenario in ("building_train_1/fairbanks_1", "building_train_1/phoenix_5"):
        cand_actions = _rollout_actions_384(cand_art, scenario)
        ref_actions = base_actions[scenario]
        max_cont_diff = 0.0
        disc_diff_steps = 0
        cont_diff_steps = 0
        for (cb, db), (cc, dc) in zip(ref_actions, cand_actions):
            cd = float(np.max(np.abs(cb - cc)))
            dd = not np.array_equal(db, dc)
            if cd > 0.0:
                cont_diff_steps += 1
                max_cont_diff = max(max_cont_diff, cd)
            if dd:
                disc_diff_steps += 1
        changed = (cont_diff_steps > 0) or (disc_diff_steps > 0)
        changed_any = changed_any or changed
        details[scenario] = {
            "changed": changed,
            "cont_diff_steps": cont_diff_steps,
            "disc_diff_steps": disc_diff_steps,
            "max_cont_diff": max_cont_diff,
        }
    return f"{name}={val}", {"param": name, "value": val, "is_noop": not changed_any, "scenarios": details}


def cmd_noop():
    ns = namespace()
    sig = inspect.signature(ns["PhysicsOptimalPolicyV10"].__init__)
    missing = [name for name, _, _ in CANDIDATE_GRID if name not in sig.parameters]

    base_art = make_artifact({})
    with ProcessPoolExecutor(max_workers=2) as pool:
        f_base = {
            sc: pool.submit(_rollout_actions_384, base_art, sc)
            for sc in ("building_train_1/fairbanks_1", "building_train_1/phoenix_5")
        }
        base_actions = {sc: f.result() for sc, f in f_base.items()}

    tasks = []
    for name, default_val, (lo, hi) in CANDIDATE_GRID:
        if name not in sig.parameters:
            continue
        tasks.append((name, lo, base_actions))
        tasks.append((name, hi, base_actions))

    results = {}
    with ProcessPoolExecutor(max_workers=6) as pool:
        futs = [pool.submit(_compare_actions_384, t) for t in tasks]
        for f in as_completed(futs):
            k, res = f.result()
            results[k] = res
            print(f"[noop] {k}: is_noop={res['is_noop']}", flush=True)

    active = []
    noop = []
    for name, default_val, (lo, hi) in CANDIDATE_GRID:
        if name in missing:
            continue
        for val in (lo, hi):
            k = f"{name}={val}"
            if results[k]["is_noop"]:
                noop.append(k)
            else:
                active.append({"key": k, "param": name, "default": default_val, "value": val})

    out = {"missing": missing, "active": active, "noop": noop, "details": results}
    save(HERE / "noop.json", out)
    print(f"Noop check complete: {len(active)} active, {len(noop)} noop, {len(missing)} missing", flush=True)


def _format_candidate(key: str, overrides: dict, report: dict, elapsed_s: float) -> dict:
    return {
        "key": key,
        "overrides": overrides,
        "metrics": report,
        "elapsed_seconds": elapsed_s,
    }


def cmd_screen():
    noop_path = HERE / "noop.json"
    if not noop_path.exists():
        raise FileNotFoundError("Run noop first")
    noop_data = json.loads(noop_path.read_text(encoding="utf-8"))
    active = noop_data["active"]
    if not active:
        raise RuntimeError("All candidates are noop")

    screen_path = HERE / "screen.json"
    existing = {}
    if screen_path.exists():
        existing_data = json.loads(screen_path.read_text(encoding="utf-8"))
        existing = {c["key"]: c for c in existing_data.get("candidates", [])}

    with ProcessPoolExecutor(max_workers=6) as pool:
        t0 = time.monotonic()
        base_rows = evaluate(pool, make_artifact({}), TRAIN, 2880)
        base_metrics = metrics(base_rows, base_rows)
        base_sec = time.monotonic() - t0
        print(f"[screen] baseline TRAIN mean={base_metrics['mean_score']:.8f} ({base_sec:.1f}s)", flush=True)

        candidates = []
        for idx, item in enumerate(active, 1):
            key = item["key"]
            if key in existing:
                candidates.append(existing[key])
                m = existing[key]["metrics"]
                print(
                    f"[screen {idx}/{len(active)}] {key} (resumed): change={m['change_pct']:+.4f}% extra_fp={m['extra_fp']} worst={m['worst_regression_pct']:+.4f}% maxdev_ex={m['maxdev_excess']:.4f}",
                    flush=True,
                )
                continue
            ts = time.monotonic()
            ov = {item["param"]: item["value"]}
            rows = evaluate(pool, make_artifact(ov), TRAIN, 2880)
            m = metrics(rows, base_rows)
            el = time.monotonic() - ts
            rec = _format_candidate(key, ov, m, el)
            candidates.append(rec)
            print(
                f"[screen {idx}/{len(active)}] {key}: change={m['change_pct']:+.4f}% extra_fp={m['extra_fp']} worst={m['worst_regression_pct']:+.4f}% maxdev_ex={m['maxdev_excess']:.4f} ({el:.1f}s)",
                flush=True,
            )
            save(
                screen_path,
                {
                    "baseline": {"metrics": base_metrics, "scenarios": base_rows},
                    "candidates": candidates,
                },
            )

    candidates_sorted = sorted(candidates, key=lambda c: c["metrics"]["change_pct"])
    save(
        screen_path,
        {
            "baseline": {"metrics": base_metrics, "scenarios": base_rows},
            "candidates": candidates_sorted,
        },
    )
    print("[screen] done.", flush=True)


def cmd_line():
    screen_path = HERE / "screen.json"
    screen_data = json.loads(screen_path.read_text(encoding="utf-8"))
    base_rows = screen_data["baseline"]["scenarios"]
    base_mean = float(screen_data["baseline"]["metrics"]["mean_score"])
    if abs(base_mean - 0.013407926941707067) > 1e-12:
        raise RuntimeError(f"Unexpected baseline TRAIN mean_score: {base_mean}")

    candidates = list(screen_data["candidates"])
    by_key = {c["key"]: c for c in candidates}
    if "slab_preheat_eff=0.36" not in by_key:
        raise RuntimeError("Missing slab_preheat_eff=0.36 in screen.json")
    prev_change = float(by_key["slab_preheat_eff=0.36"]["metrics"]["change_pct"])
    print(f"[line] starting from slab_preheat_eff=0.36 change={prev_change:+.4f}%", flush=True)

    with ProcessPoolExecutor(max_workers=6) as pool:
        for val in (0.32, 0.28, 0.24):
            key = f"slab_preheat_eff={val}"
            if key in by_key:
                rec = by_key[key]
                m = rec["metrics"]
                print(
                    f"[line] {key} (resumed): change={m['change_pct']:+.4f}% extra_fp={m['extra_fp']} worst={m['worst_regression_pct']:+.4f}% maxdev_ex={m['maxdev_excess']:.4f}",
                    flush=True,
                )
            else:
                ts = time.monotonic()
                ov = {"slab_preheat_eff": val}
                rows = evaluate(pool, make_artifact(ov), TRAIN, 2880)
                m = metrics(rows, base_rows)
                el = time.monotonic() - ts
                rec = _format_candidate(key, ov, m, el)
                candidates.append(rec)
                by_key[key] = rec
                screen_data["candidates"] = sorted(candidates, key=lambda c: c["metrics"]["change_pct"])
                save(screen_path, screen_data)
                print(
                    f"[line] {key}: change={m['change_pct']:+.4f}% extra_fp={m['extra_fp']} worst={m['worst_regression_pct']:+.4f}% maxdev_ex={m['maxdev_excess']:.4f} ({el:.1f}s)",
                    flush=True,
                )

            if m["change_pct"] >= prev_change or m["extra_fp"] > 0 or m["maxdev_excess"] > 0:
                print(
                    f"[line] stopping at {key}: change={m['change_pct']:+.4f}% vs prev={prev_change:+.4f}%, extra_fp={m['extra_fp']}, maxdev_ex={m['maxdev_excess']:.4f}",
                    flush=True,
                )
                break
            prev_change = float(m["change_pct"])
    print("[line] done.", flush=True)


def cmd_combine():
    screen_data = json.loads((HERE / "screen.json").read_text(encoding="utf-8"))
    base_rows = screen_data["baseline"]["scenarios"]
    candidates = screen_data["candidates"]
    qualifying = [
        c
        for c in candidates
        if c["metrics"]["change_pct"] <= -0.03
        and c["metrics"]["extra_fp"] == 0
        and c["metrics"]["maxdev_excess"] == 0
    ]
    qualifying.sort(key=lambda c: c["metrics"]["change_pct"])

    if not qualifying:
        out = {
            "status": "no_improvement",
            "best_overrides": {},
            "best_metrics": screen_data["baseline"]["metrics"],
            "steps": [],
            "message": "Khong co huong nao dat change_pct <= -0.03% voi extra_fp=0, maxdev_excess=0. Giu 59570854.",
        }
        save(HERE / "combine.json", out)
        print(json.dumps(out, indent=2), flush=True)
        return

    # Deduplicate by param name keeping best direction for that param
    dedup = []
    seen_params = set()
    for c in qualifying:
        param = next(iter(c["overrides"].keys()))
        if param in seen_params:
            continue
        seen_params.add(param)
        dedup.append(c)

    best_overrides = dict(dedup[0]["overrides"])
    best_metrics = dedup[0]["metrics"]
    steps_log = [
        {
            "step": 0,
            "added": dedup[0]["key"],
            "overrides": dict(best_overrides),
            "accepted": True,
            "metrics": best_metrics,
        }
    ]
    eval_count = 0
    with ProcessPoolExecutor(max_workers=6) as pool:
        for cand in dedup[1:]:
            if eval_count >= 4:
                break
            trial_ov = dict(best_overrides)
            trial_ov.update(cand["overrides"])
            eval_count += 1
            t0 = time.monotonic()
            rows = evaluate(pool, make_artifact(trial_ov), TRAIN, 2880)
            m = metrics(rows, base_rows)
            accepted = (
                m["change_pct"] < best_metrics["change_pct"]
                and m["extra_fp"] == 0
                and m["maxdev_excess"] == 0
            )
            steps_log.append(
                {
                    "step": eval_count,
                    "added": cand["key"],
                    "overrides": trial_ov,
                    "accepted": accepted,
                    "metrics": m,
                    "elapsed_seconds": time.monotonic() - t0,
                }
            )
            print(
                f"[combine eval {eval_count}] +{cand['key']}: change={m['change_pct']:+.4f}% extra_fp={m['extra_fp']} maxdev_ex={m['maxdev_excess']:.4f} accepted={accepted}",
                flush=True,
            )
            if accepted:
                best_overrides = trial_ov
                best_metrics = m

    out = {
        "status": "candidate_ready",
        "best_overrides": best_overrides,
        "best_metrics": best_metrics,
        "eval_count": eval_count,
        "steps": steps_log,
    }
    save(HERE / "combine.json", out)
    print(json.dumps({"status": out["status"], "best_overrides": best_overrides, "best_metrics": best_metrics}, indent=2), flush=True)


def _passes_gate(m: dict) -> bool:
    return (
        m["change_pct"] <= -0.10
        and m["extra_fp"] == 0
        and m["worst_regression_pct"] <= 0.5
        and m["maxdev_excess"] == 0
    )


def cmd_dev():
    combine_data = json.loads((HERE / "combine.json").read_text(encoding="utf-8"))
    if combine_data["status"] != "candidate_ready" or not combine_data["best_overrides"]:
        raise RuntimeError("No candidate ready from combine step")
    ov = combine_data["best_overrides"]
    with ProcessPoolExecutor(max_workers=6) as pool:
        t0 = time.monotonic()
        base_rows = evaluate(pool, make_artifact({}), DEV, 2880)
        cand_rows = evaluate(pool, make_artifact(ov), DEV, 2880)
        m = metrics(cand_rows, base_rows)
        passed = _passes_gate(m)
        out = {
            "overrides": ov,
            "passed_gate": passed,
            "gate": {"change_pct_max": -0.10, "extra_fp": 0, "worst_regression_pct_max": 0.5, "maxdev_excess": 0},
            "metrics": m,
            "baseline": base_rows,
            "candidate": cand_rows,
            "elapsed_seconds": time.monotonic() - t0,
        }
        save(HERE / "dev.json", out)
        print(json.dumps({"passed_gate": passed, "overrides": ov, "metrics": m}, indent=2), flush=True)


def cmd_val():
    dev_data = json.loads((HERE / "dev.json").read_text(encoding="utf-8"))
    if not dev_data["passed_gate"]:
        raise RuntimeError("DEV gate did not pass; stopping without running VAL")
    ov = dev_data["overrides"]
    with ProcessPoolExecutor(max_workers=6) as pool:
        t0 = time.monotonic()
        base_rows = evaluate(pool, make_artifact({}), VAL, 8640)
        cand_rows = evaluate(pool, make_artifact(ov), VAL, 8640)
        m = metrics(cand_rows, base_rows)
        passed = _passes_gate(m)
        out = {
            "overrides": ov,
            "passed_gate": passed,
            "gate": {"change_pct_max": -0.10, "extra_fp": 0, "worst_regression_pct_max": 0.5, "maxdev_excess": 0},
            "metrics": m,
            "baseline": base_rows,
            "candidate": cand_rows,
            "elapsed_seconds": time.monotonic() - t0,
        }
        save(HERE / "val.json", out)
        print(json.dumps({"passed_gate": passed, "overrides": ov, "metrics": m}, indent=2), flush=True)


def cmd_package():
    dev_data = json.loads((HERE / "dev.json").read_text(encoding="utf-8"))
    val_data = json.loads((HERE / "val.json").read_text(encoding="utf-8"))
    assert dev_data["passed_gate"] and val_data["passed_gate"], "Both DEV and VAL gates must pass before packaging"
    ov = val_data["overrides"]
    assert ov == dev_data["overrides"]
    art = make_artifact(ov)
    fp = fingerprint_of(art)

    orig_nb = nbformat.read(FROZEN_NB_PATH, as_version=4)
    nb = nbformat.read(FROZEN_NB_PATH, as_version=4)
    src3 = nb.cells[3].source
    suffix = src3[src3.index("TRAINED_ACTOR_ARTIFACT ="):]
    nb.cells[3].source = f"TRAINED_ACTOR_JSON = {json.dumps(art)!r}\n" + suffix
    nb.cells[0].source = (
        "# V10 Physics Tune on Frozen 59570854 RL Actor\n\n"
        f"Physics overrides: {json.dumps(ov, sort_keys=True)}. "
        "Cells 1, 2, 4 preserved byte-for-byte from submission 59570854."
    )
    for cell in nb.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None
            compile(cell.source, "<physics_tune_nb>", "exec")
    nbformat.validate(nb)

    assert nb.cells[1].source == orig_nb.cells[1].source
    assert nb.cells[2].source == orig_nb.cells[2].source
    assert nb.cells[4].source == orig_nb.cells[4].source

    # Parity check: exec cells 1-3 of new notebook vs evaluator policy
    nb_ns = {"__name__": "physics_tune_nb_verify"}
    for cell in nb.cells[1:4]:
        exec(compile(cell.source, "<physics_tune_nb_verify>", "exec"), nb_ns)
    assert nb_ns["TRAINED_ACTOR_ARTIFACT"] == art

    os.chdir(SK)
    if str(SK) not in sys.path:
        sys.path.insert(0, str(SK))
    from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment

    ref_ns = namespace()
    smoke = []
    for scenario in ("building_train_1/fairbanks_1", "building_train_1/phoenix_5"):
        folder = SK / "smart_buildings/training_scenarios" / scenario
        env = load_hybrid_environment(folder / "config.gin")
        try:
            env.metrics_path = None
            env._occupancy_normalization_constant = 125.0
            meta = create_building_meta_data(env, folder)
            spec = env.action_spec()
            exported = nb_ns["LockedRLV10Policy"](meta, spec)
            reference = ref_ns["LockedRLV10Policy"](meta, spec)
            reference.actor = ref_ns["NumpyContextAHUActor"](art)
            cfg = dict(art["controller_cfg"])
            cfg["mode"] = art["mode"]
            reference.controller = ref_ns["RLHookedPhysicsV10"](meta, spec, **cfg)
            obs, _ = env.reset(seed=42)
            for step in range(384):
                actual = exported.get_action(obs)
                expected = reference.get_action(obs)
                for k in actual:
                    np.testing.assert_array_equal(actual[k], expected[k])
                    assert spec[k].contains(actual[k]) and np.isfinite(actual[k]).all()
                obs, reward, end, truncated, _ = env.step(actual)
                assert math.isfinite(reward) and not end and not truncated
            smoke.append({"scenario": scenario, "steps": 384, "exact_action_parity": True})
        finally:
            env.close()

    target = HERE / "kaggle_submission"
    target.mkdir(parents=True, exist_ok=True)
    nb_path = target / "submission_v10_physics_tune.ipynb"
    nbformat.write(nb, nb_path)
    save(target / "actor.json", art)
    metadata = {
        "id": "truonghoangeee/smart-buildings-v10-physics-tune",
        "title": "Smart Buildings V10 Physics Tune",
        "code_file": nb_path.name,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": False,
        "enable_internet": False,
        "dataset_sources": [],
        "competition_sources": ["neurips-2026-smart-buildings"],
        "kernel_sources": [],
    }
    save(target / "kernel-metadata.json", metadata)
    verification = {
        "status": "passed",
        "created_at": datetime.now().astimezone().isoformat(),
        "cells_1_2_4_byte_identical": True,
        "overrides": ov,
        "actor_fingerprint": fp,
        "actor_sha256": sha(target / "actor.json"),
        "notebook_sha256": sha(nb_path),
        "dev_metrics": dev_data["metrics"],
        "val_metrics": val_data["metrics"],
        "smoke": smoke,
        "competition_submission_performed": False,
    }
    save(target / "verification.json", verification)
    print(json.dumps(verification, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cmd", choices=("sanity", "noop", "screen", "line", "combine", "dev", "val", "package"))
    args = p.parse_args()
    {
        "sanity": cmd_sanity,
        "noop": cmd_noop,
        "screen": cmd_screen,
        "line": cmd_line,
        "combine": cmd_combine,
        "dev": cmd_dev,
        "val": cmd_val,
        "package": cmd_package,
    }[args.cmd]()


if __name__ == "__main__":
    main()
