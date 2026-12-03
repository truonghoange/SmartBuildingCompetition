from pathlib import Path

from controllers.rule_pid import InnerMarginPID, NoSetbackPID
from smart_buildings.evaluate import evaluate_policy_for_config

scenario = Path("building_train_1/singapore_8")

for key, policy in (
    ("pid_no_setback", NoSetbackPID),
    ("pid_no_setback_margin_03", InnerMarginPID),
):
    print(f"Đang chạy {key}...", flush=True)
    summary = evaluate_policy_for_config(
        scenario_results_dir=Path("../results/e1b_inner_margin") / scenario,
        input_dir=Path("smart_buildings/training_scenarios") / scenario,
        policy_key=key,
        policy_class=policy,
        num_steps=4032,
    )
    print(f"{key} | {summary['total_steps']} bước | reward: {summary['total_reward']:.6f}")