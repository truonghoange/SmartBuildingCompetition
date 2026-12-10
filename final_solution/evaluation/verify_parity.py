"""Script kiểm chứng tương đương tuyệt đối (`diff = 0.0`) của `final_solution` (PHẦN 3 — CHÂU).

Kiểm tra 6 hạng mục:
  1. SHA-256 trọng số chính thức `ppo18_es_weather.json` (0.00916).
  2. SHA-256 file gốc `temp/physics_controller_v10.py` còn nguyên vẹn không bị chỉnh sửa.
  3. Toàn bộ các bản tiến hóa `evolution/v01..v10` import thành công không lỗi cú pháp.
  4. Khớp từng bit (`0.0`) giữa `final_solution.physics.PhysicsOptimalPolicyV10` và bản gốc `temp/physics_controller_v10.py`
     trên cả kịch bản Lạnh (`fairbanks_1`) & Nóng (`phoenix_4`) trong 288 bước (1 ngày đầy đủ).
  5. Khớp từng bit (`0.0`) giữa `final_solution` (`0.00916`) và code gốc trong `temp/rl_v10_pro/`
     trên cả Lạnh & Nóng trong 288 bước.
  6. Kiểm tra an toàn RL: zero residual == v10, bất biến hoán vị DeepSets (< 1e-6),
     cổng `mild_weather_margin` (0°C -> 1.0x, 7°C -> trung gian, 15°C -> 0.14/0.22x), hành động hữu hạn trong [-1, 1].

Lưu ý kỹ thuật: Mỗi lần mô phỏng được chạy trong một tiến trình Python con độc lập vì
`StochasticConvectionSimulator` (Numba) & `RandomizedArrivalDepartureOccupancy` dùng trạng thái
RNG toàn cục ở cấp tiến trình — tách tiến trình giúp `env_orig` và `env_clean` nhận chuỗi ngẫu nhiên
giống hệt nhau từ bước 0 đến bước 287.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SK = ROOT / "starter-kit"
TEMP = ROOT / "temp"
for p in (str(ROOT), str(TEMP), str(SK)):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("NUMBA_CACHE_DIR", str(ROOT / ".numba-cache"))

EXPECTED_WEIGHTS_SHA256 = "de64bced63353ec1bca6375fdc15956bee51429221fad30feda43b94c477ced6"
EXPECTED_V10_SHA256 = "6fd20f2f74ccbfe718a253ecaa0f00458f6e19b6775668b691f46a62283ec1d9"

_WORKER_SNIPPET = r'''
import json, os, sys
from pathlib import Path
import numpy as np

root = Path(sys.argv[1])
sk = root / "starter-kit"
temp = root / "temp"
for p in (str(root), str(temp), str(sk)):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ.setdefault("NUMBA_CACHE_DIR", str(root / ".numba-cache"))

scen_dir = Path(sys.argv[2])
variant = sys.argv[3]
steps = int(sys.argv[4])
out_npz = sys.argv[5]
weights_path = root / "final_solution" / "weights" / "ppo18_es_weather.json"

os.chdir(sk)
from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment

env = load_hybrid_environment(scen_dir / "config.gin")
try:
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    spec = env.action_spec()
    meta = create_building_meta_data(env, scen_dir)

    actor = None
    if variant == "orig_v10":
        from physics_controller_v10 import LOCKED_V10_PARAMS, PhysicsOptimalPolicyV10
        ctrl = PhysicsOptimalPolicyV10(meta, spec, **LOCKED_V10_PARAMS)
    elif variant == "clean_v10":
        from final_solution.physics import LOCKED_V10_PARAMS, PhysicsOptimalPolicyV10
        ctrl = PhysicsOptimalPolicyV10(meta, spec, **LOCKED_V10_PARAMS)
    elif variant == "orig_final":
        from rl_v10.hierarchical_v10 import RLHookedPhysicsV10
        from rl_v10_pro.eval_and_package_es_weather import NumpyContextAHUActorWeather
        actor = NumpyContextAHUActorWeather(json.loads(weights_path.read_text(encoding="utf-8")))
        cfg = dict(actor.controller_cfg); cfg["mode"] = actor.mode
        ctrl = RLHookedPhysicsV10(meta, spec, **cfg)
    elif variant == "clean_final":
        from final_solution.rl import HierarchicalRLPhysicsV10, load_final_actor
        actor = load_final_actor(weights_path)
        cfg = dict(actor.controller_cfg); cfg["mode"] = actor.mode
        ctrl = HierarchicalRLPhysicsV10(meta, spec, **cfg)
    elif variant == "clean_zero":
        from final_solution.rl import HierarchicalRLPhysicsV10, load_final_actor
        tmp_actor = load_final_actor(weights_path)
        cfg = dict(tmp_actor.controller_cfg); cfg["mode"] = tmp_actor.mode
        ctrl = HierarchicalRLPhysicsV10(meta, spec, **cfg)
    else:
        raise ValueError(variant)

    obs, _ = env.reset(seed=42)
    cont_list, disc_list = [], []
    total_reward = 0.0
    for _ in range(steps):
        if variant in ("orig_final", "clean_final"):
            act = ctrl.get_action(obs, actor=actor)
        elif variant == "clean_zero":
            act = ctrl.get_action(obs, actor=None)
        else:
            act = ctrl.get_action(obs)
        c = np.asarray(act["continuous_action"], dtype=np.float32)
        d = np.asarray(act["discrete_action"], dtype=np.int32)
        assert np.isfinite(c).all(), "Non-finite continuous_action"
        assert float(np.min(c)) >= -1.0 - 1e-6 and float(np.max(c)) <= 1.0 + 1e-6
        cont_list.append(c)
        disc_list.append(d)
        obs, rew, term, trunc, _ = env.step(act)
        total_reward += float(rew)
        if term or trunc:
            break

    np.savez(
        out_npz,
        cont=np.stack(cont_list),
        disc=np.stack(disc_list),
        total_reward=np.array([total_reward], dtype=np.float64),
    )
finally:
    env.close()
'''


def _check_sha256() -> None:
    w_path = ROOT / "final_solution" / "weights" / "ppo18_es_weather.json"
    v10_path = TEMP / "physics_controller_v10.py"
    w_hash = sha256(w_path.read_bytes()).hexdigest()
    v10_hash = sha256(v10_path.read_bytes()).hexdigest()
    assert w_hash == EXPECTED_WEIGHTS_SHA256, f"Weights SHA mismatch: {w_hash}"
    assert v10_hash == EXPECTED_V10_SHA256, f"Base v10 SHA mismatch: {v10_hash}"
    print(f"[PASS] SHA-256 verified: weights={w_hash[:12]}..., temp/v10={v10_hash[:12]}...")


def _check_evolution_imports() -> None:
    evo_dir = ROOT / "final_solution" / "evolution"
    files = sorted(evo_dir.glob("v*/*.py"))
    assert len(files) >= 12, f"Expected >= 12 evolution python files, found {len(files)}"
    for py_file in files:
        spec = importlib.util.spec_from_file_location(f"evo_{py_file.stem}", py_file)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    print(f"[PASS] Evolution imports OK ({len(files)} modules across v01..v10)")


def _run_worker(scen_dir: Path, variant: str, steps: int, out_npz: Path) -> dict[str, Any]:
    proc = subprocess.run(
        [sys.executable, "-c", _WORKER_SNIPPET, str(ROOT), str(scen_dir), variant, str(steps), str(out_npz)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Worker {variant} failed:\n{proc.stderr}\n{proc.stdout}")
    data = np.load(out_npz)
    return {
        "cont": data["cont"],
        "disc": data["disc"],
        "total_reward": float(data["total_reward"][0]),
    }


def _run_pair(scen_root: Path, building: str, scenario: str, steps: int = 288) -> None:
    scen_dir = scen_root / building / scenario
    variants = ["orig_v10", "clean_v10", "orig_final", "clean_final", "clean_zero"]
    with TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        with ThreadPoolExecutor(max_workers=3) as pool:
            futs = {v: pool.submit(_run_worker, scen_dir, v, steps, tmp / f"{v}.npz") for v in variants}
            res = {v: fut.result() for v, fut in futs.items()}

    # 1) Physics v10 bit-exact parity
    max_c_phys = float(np.max(np.abs(res["orig_v10"]["cont"] - res["clean_v10"]["cont"])))
    max_d_phys = int(np.max(np.abs(res["orig_v10"]["disc"] - res["clean_v10"]["disc"])))
    rew_diff_phys = abs(res["orig_v10"]["total_reward"] - res["clean_v10"]["total_reward"])
    assert max_c_phys == 0.0 and max_d_phys == 0 and rew_diff_phys == 0.0, (
        f"Physics parity diff on {building}/{scenario}: cont={max_c_phys}, disc={max_d_phys}, rew={rew_diff_phys}"
    )
    print(f"[PASS] Physics v10 bit-exact parity ({building}/{scenario}, {steps} steps): cont=0.0, disc=0, rew=0.0")

    # 2) Final 0.00916 RL+Weather bit-exact parity
    max_c_fin = float(np.max(np.abs(res["orig_final"]["cont"] - res["clean_final"]["cont"])))
    max_d_fin = int(np.max(np.abs(res["orig_final"]["disc"] - res["clean_final"]["disc"])))
    rew_diff_fin = abs(res["orig_final"]["total_reward"] - res["clean_final"]["total_reward"])
    assert max_c_fin == 0.0 and max_d_fin == 0 and rew_diff_fin == 0.0, (
        f"Final RL parity diff on {building}/{scenario}: cont={max_c_fin}, disc={max_d_fin}, rew={rew_diff_fin}"
    )

    # 3) Zero-residual hierarchical == clean v10 bit-exact parity
    max_c_z = float(np.max(np.abs(res["clean_zero"]["cont"] - res["clean_v10"]["cont"])))
    max_d_z = int(np.max(np.abs(res["clean_zero"]["disc"] - res["clean_v10"]["disc"])))
    rew_diff_z = abs(res["clean_zero"]["total_reward"] - res["clean_v10"]["total_reward"])
    assert max_c_z == 0.0 and max_d_z == 0 and rew_diff_z == 0.0, (
        f"Zero-residual diff on {building}/{scenario}: cont={max_c_z}, disc={max_d_z}, rew={rew_diff_z}"
    )
    print(f"[PASS] Final 0.00916 & zero-res parity ({building}/{scenario}, {steps} steps): cont=0.0, disc=0, rew=0.0")


def _check_rl_equivariance_and_weather() -> None:
    from final_solution.rl import NumpyContextAHUActor, load_final_actor

    actor = load_final_actor()
    rng = np.random.default_rng(7)
    n_z, n_a = 12, 3
    feats = np.zeros((n_z + n_a, 14), dtype=np.float32)
    feats[:n_z, :12] = rng.normal(0.0, 0.5, size=(n_z, 12)).astype(np.float32)
    feats[:n_z, 5] = (273.15 - 295.0) / 20.0
    feats[:n_z, 12] = np.arange(n_z) % n_a
    feats[n_z:, 12] = np.arange(n_a)
    feats[n_z:, 13] = 1.0

    # Permutation equivariance over zone rows
    out1 = actor(feats)
    perm_z = rng.permutation(n_z)
    feats_perm = feats.copy()
    feats_perm[:n_z] = feats[perm_z]
    out2 = actor(feats_perm)
    eq_diff = max(
        float(np.max(np.abs(out2[:n_z] - out1[perm_z]))),
        float(np.max(np.abs(out2[n_z:] - out1[n_z:]))),
    )
    assert eq_diff < 1e-6, f"Permutation equivariance failed: {eq_diff}"

    # Mild weather margin scaling checks: compare WeatherActor vs base Actor on identical features
    base_art = dict(actor.artifact)
    base_art.pop("mild_weather_margin", None)
    base_actor = NumpyContextAHUActor(base_art)

    f_cold = feats.copy()
    f_cold[:n_z, 5] = (273.15 - 295.0) / 20.0
    f_mid = feats.copy()
    f_mid[:n_z, 5] = (280.15 - 295.0) / 20.0
    f_warm = feats.copy()
    f_warm[:n_z, 5] = (288.15 - 295.0) / 20.0

    expected_warm_ratio = 0.14 / 0.22
    expected_mid_ratio = 0.5 * (1.0 + expected_warm_ratio)
    cold_err = mid_err = warm_err = ahu_err = 0.0
    for f_in, exp_r in [(f_cold, 1.0), (f_mid, expected_mid_ratio), (f_warm, expected_warm_ratio)]:
        o_w = actor(f_in)
        o_b = base_actor(f_in)
        nz = np.abs(o_b[:n_z]) > 1e-4
        err = float(np.max(np.abs((o_w[:n_z][nz] / o_b[:n_z][nz]) - exp_r)))
        if exp_r == 1.0:
            cold_err = err
        elif exp_r == expected_warm_ratio:
            warm_err = err
        else:
            mid_err = err
        ahu_err = max(ahu_err, float(np.max(np.abs(o_w[n_z:] - o_b[n_z:]))))
    assert cold_err < 1e-6 and mid_err < 1e-5 and warm_err < 1e-6 and ahu_err == 0.0, (
        f"Weather scaling mismatch: cold={cold_err}, mid={mid_err}, warm={warm_err}, ahu={ahu_err}"
    )
    print(f"[PASS] DeepSets equivariance (<1e-6: {eq_diff:.2e}) & mild_weather_margin (err={warm_err:.2e})")


def main() -> None:
    from final_solution.evaluation.splits import ORIG_SCEN

    _check_sha256()
    _check_evolution_imports()
    _check_rl_equivariance_and_weather()
    _run_pair(ORIG_SCEN, "building_train_1", "fairbanks_1", steps=288)
    _run_pair(ORIG_SCEN, "building_train_8", "phoenix_4", steps=288)
    print("\nALL PARITY & SAFETY CHECKS PASSED (0.0 BIT-EXACT DIFF).")


if __name__ == "__main__":
    main()
