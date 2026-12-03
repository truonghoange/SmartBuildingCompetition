from pathlib import Path

from smart_buildings.baselines.pid_plus import PIDWaterResetPolicy
from smart_buildings.evaluate import evaluate_policy_for_config


class HeatingPressureCapPID(PIDWaterResetPolicy):
    @property
    def name(self):
        return "pid_heating_pressure_cap"

    def get_action(self, obs):
        action = super().get_action(obs)

        hour, day = self._get_hour_and_day(obs)
        in_work_hours = (
            day < 5
            and self.morning_start_hour <= hour < self.evening_start_hour
        )
        low, high = (
            self.comfort_temp_window if in_work_hours else self.eco_temp_window
        )

        for ctrl in self.ahu_controllers:
            pressure_idx = ctrl["pressure_idx"]
            is_running = action["discrete_action"][ctrl["run_discrete_idx"]] == 1

            if pressure_idx is None or not is_running:
                continue

            if self._ahu_error(obs, ctrl, low, high) > 0:
                action["continuous_action"][pressure_idx] = min(
                    action["continuous_action"][pressure_idx], 0.0
                )

        return action


scenario = Path("building_train_1/fairbanks_1")

summary = evaluate_policy_for_config(
    scenario_results_dir=Path("../results/e1a_fairbanks_pressure") / scenario,
    input_dir=Path("smart_buildings/training_scenarios") / scenario,
    policy_key="pid_heating_pressure_cap",
    policy_class=HeatingPressureCapPID,
    num_steps=2016,
)

print("Số bước:", summary["total_steps"])
print("Tổng reward:", summary["total_reward"])