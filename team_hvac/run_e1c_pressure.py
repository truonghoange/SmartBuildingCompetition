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

class ShutdownWithHeatingCapPID(ShutdownWhenEmptyPID):
    capped_ahu_commands = 0

    @property
    def name(self):
        return "pid_shutdown_heating_cap"

    def get_action(self, obs):
        action = super().get_action(obs)

        hour, day = self._get_hour_and_day(obs)
        work_hours = (
            day < 5
            and self.morning_start_hour <= hour < self.evening_start_hour
        )
        preconditioning = obs[self.now_idx] < 0.5 and obs[self.soon_idx] > 0.5
        low, high = (
            self.comfort_temp_window
            if work_hours or preconditioning
            else self.eco_temp_window
        )

        for ctrl in self.ahu_controllers:
            idx = ctrl["pressure_idx"]
            if idx is None or action["discrete_action"][ctrl["run_discrete_idx"]] != 1:
                continue

            if self._ahu_error(obs, ctrl, low, high) > 0 and action["continuous_action"][idx] > 0:
                action["continuous_action"][idx] = 0.0  # 1.000 Pa ở Fairbanks
                type(self).capped_ahu_commands += 1

        return action

scenario = Path("building_train_1/fairbanks_1")
input_dir = Path("smart_buildings/training_scenarios") / scenario

env = load_hybrid_environment(input_dir / "config.gin")
try:
    occupancy_constant = env.occupancy_normalization_constant
finally:
    env.close()

policy = partial(
    ShutdownWithHeatingCapPID,
    occupancy_constant=occupancy_constant,
)

summary = evaluate_policy_for_config(
    scenario_results_dir=Path("../results/e1c_pressure_cap") / scenario,
    input_dir=input_dir,
    policy_key="pid_shutdown_heating_cap",
    policy_class=policy,
    num_steps=4032,
)

print("Policy:", summary["policy"])
print("Số bước:", summary["total_steps"])
print("Tổng reward:", summary["total_reward"])
print("Số lệnh áp suất đã giới hạn:", ShutdownWithHeatingCapPID.capped_ahu_commands)