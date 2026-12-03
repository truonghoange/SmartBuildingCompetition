from pathlib import Path

from smart_buildings.baselines.pid_plus import PIDWaterResetPolicy
from smart_buildings.evaluate import evaluate_policy_for_config


class NoReheatOnCoolingPID(PIDWaterResetPolicy):
    blocked_reheat_commands = 0

    @property
    def name(self):
        return "pid_no_reheat_on_cooling"

    def get_action(self, obs):
        action = super().get_action(obs)

        hour, day = self._get_hour_and_day(obs)
        work_hours = (
            day < 5
            and self.morning_start_hour <= hour < self.evening_start_hour
        )
        low, high = self.comfort_temp_window if work_hours else self.eco_temp_window

        for ctrl in self.ahu_controllers:
            if action["discrete_action"][ctrl["run_discrete_idx"]] != 1:
                continue
            if self._ahu_error(obs, ctrl, low, high) >= 0:
                continue

            for _, _, indices in ctrl["zones"]:
                reheat_idx = indices.get("reheat_valve_percentage_command")
                if reheat_idx is not None and action["continuous_action"][reheat_idx] > -1.0:
                    action["continuous_action"][reheat_idx] = -1.0
                    type(self).blocked_reheat_commands += 1

        return action


scenario = Path("building_train_2/phoenix_6")

for key, policy in (
    ("pid_water", PIDWaterResetPolicy),
    ("pid_no_reheat_on_cooling", NoReheatOnCoolingPID),
):
    print(f"Đang chạy {key}...", flush=True)
    summary = evaluate_policy_for_config(
        scenario_results_dir=Path("../results/e1c_reheat") / scenario,
        input_dir=Path("smart_buildings/training_scenarios") / scenario,
        policy_key=key,
        policy_class=policy,
        num_steps=4032,
    )
    print(f"{key} | {summary['total_steps']} bước | reward: {summary['total_reward']:.6f}")

print("Số lệnh mở van đã chặn:", NoReheatOnCoolingPID.blocked_reheat_commands)