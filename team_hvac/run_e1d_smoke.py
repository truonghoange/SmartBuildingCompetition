from pathlib import Path

import optuna

from smart_buildings.baselines.pid_plus import PIDWaterResetPolicy
from smart_buildings.evaluate import (
    SimulationTracker,
    create_building_meta_data,
    load_hybrid_environment,
    run_policy,
)

CASES = (
    "building_train_1/fairbanks_1",
    "building_train_2/phoenix_6",
    "building_train_1/singapore_8",
    "building_train_2/denver_8",
    "building_train_1/atlanta_2",
)
STEPS = 288


def evaluate_case(case, reheat_full_k):
    folder = Path("smart_buildings/training_scenarios") / case
    env = load_hybrid_environment(folder / "config.gin")
    try:
        env.metrics_path = None
        env._occupancy_normalization_constant = 125.0
        metadata = create_building_meta_data(env, folder)
        policy = PIDWaterResetPolicy(metadata, env.action_spec())
        policy.REHEAT_FULL_K = reheat_full_k

        tracker = SimulationTracker(
            env, vmin=280, vmax=310, capture_snapshots=False
        )
        result = run_policy(env, tracker, policy, STEPS)

        if result["num_steps"] != STEPS:
            raise RuntimeError(f"{case}: chỉ chạy được {result['num_steps']} bước")

        return -float(result["mean_reward"])
    finally:
        env.close()


def objective(trial):
    # Thử một tham số để kiểm tra Optuna đưa giá trị vào PID.
    reheat_full_k = trial.suggest_float("REHEAT_FULL_K", 1.0, 3.0)

    scores = {}
    for case in CASES:
        print(f"Đang chạy {case}...", flush=True)
        scores[case] = evaluate_case(case, reheat_full_k)
        print(f"{case} | {STEPS} bước | điểm: {scores[case]:.6f}")

    trial.set_user_attr("scores_by_scenario", scores)
    return sum(scores.values()) / len(scores)


study = optuna.create_study(direction="minimize")
study.optimize(objective, n_trials=1)
print(f"Điểm trung bình 5 kịch bản: {study.best_value:.6f}")
print("Tham số thử:", study.best_params)