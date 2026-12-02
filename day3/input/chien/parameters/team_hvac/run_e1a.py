from pathlib import Path

from controllers.rule_pid import NoSetbackPID, NoSetbackWorstZonePID, WorstZonePID
from smart_buildings.baselines.pid_plus import PIDWaterResetPolicy
from smart_buildings.evaluate import evaluate_policy_for_config

scenario = Path("building_train_2/singapore_1")

for policy_key, policy_class in (
    ("pid_water", PIDWaterResetPolicy),
    ("pid_worst_zone", WorstZonePID),
    ("pid_no_setback", NoSetbackPID),
    ("pid_no_setback_worst_zone", NoSetbackWorstZonePID),
):
    print(f"Đang chạy {policy_key}...", flush=True)
    summary = evaluate_policy_for_config(
        scenario_results_dir=Path("../results/e1a_sensor_band") / scenario,
        input_dir=Path("smart_buildings/training_scenarios") / scenario,
        policy_key=policy_key,
        policy_class=policy_class,
        num_steps=2016,
    )
    print(f"{policy_key} | reward: {summary['total_reward']:.6f}")