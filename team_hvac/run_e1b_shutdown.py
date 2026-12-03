from functools import partial
from pathlib import Path

from controllers.rule_pid import Precondition60PID
from smart_buildings.baselines.all_off import AllOffPolicy
from smart_buildings.evaluate import (
    evaluate_policy_for_config,
    load_hybrid_environment,
)


class ShutdownWhenEmptyPID(Precondition60PID):
    def __init__(self, building_meta_data, action_spec, occupancy_constant):
        super().__init__(building_meta_data, action_spec)
        self.occupancy_idx = self.field_names.index("num_occupants")
        self.occupancy_constant = occupancy_constant
        self.off_policy = AllOffPolicy(building_meta_data, action_spec)

    @property
    def name(self):
        return "pid_precondition_60_shutdown_empty"

    def get_action(self, obs):
        action = super().get_action(obs)

        # Đổi số người từ giá trị chuẩn hóa về đơn vị gốc.
        c = self.occupancy_constant
        occupants = float(obs[self.occupancy_idx]) * (c + 1) + c

        outside_hours = obs[self.now_idx] < 0.5
        outside_next_hour = obs[self.soon_idx] < 0.5

        if abs(occupants) < 0.5 and outside_hours and outside_next_hour:
            return self.off_policy.get_action(obs)

        return action


scenario = Path("building_train_1/fairbanks_1")
input_dir = Path("smart_buildings/training_scenarios") / scenario

env = load_hybrid_environment(input_dir / "config.gin")
try:
    occupancy_constant = env.occupancy_normalization_constant
finally:
    env.close()

policy = partial(
    ShutdownWhenEmptyPID,
    occupancy_constant=occupancy_constant,
)

summary = evaluate_policy_for_config(
    scenario_results_dir=Path("../results/e1b_precondition") / scenario,
    input_dir=input_dir,
    policy_key="pid_precondition_60_shutdown_empty",
    policy_class=policy,
    num_steps=4032,
)

print("Số bước:", summary["total_steps"])
print("Tổng reward:", summary["total_reward"])