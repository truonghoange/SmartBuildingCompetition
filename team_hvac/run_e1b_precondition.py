from pathlib import Path

from controllers.rule_pid import Precondition60PID
from smart_buildings.baselines.pid_plus import PIDWaterResetPolicy
from smart_buildings.evaluate import evaluate_policy_for_config

scenario = Path("building_train_1/fairbanks_1")

for key, policy in (
    ("pid_water", PIDWaterResetPolicy),
    ("pid_precondition_60", Precondition60PID),
):
    print(f"Đang chạy {key}...", flush=True)
    summary = evaluate_policy_for_config(
        scenario_results_dir=Path("../results/e1b_precondition") / scenario,
        input_dir=Path("smart_buildings/training_scenarios") / scenario,
        policy_key=key,
        policy_class=policy,
        num_steps=4032,
    )
    print(f"{key} | {summary['total_steps']} bước | reward: {summary['total_reward']:.6f}")