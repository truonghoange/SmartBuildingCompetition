"""Replay Val-Fast to measure actuator bounds and inspect E2a's largest VAV changes."""

from concurrent.futures import ProcessPoolExecutor
from functools import partial
from unittest.mock import patch

import numpy as np

from team_hvac.rl.numpy_actor import NumpyInferenceActor
from team_hvac.rl.ppo_trainer import open_scenarios
from team_hvac.rl.run_day5 import write_json
from team_hvac.rl.run_day7 import DAY7, E2A, RESULTS, read_json
from team_hvac.rl.run_e2 import build_pid


CHANNELS = ("damper", "reheat")
NEAR_LIMIT = 0.99


def actuator_summary(history, mask):
    values = np.asarray(history)[mask]
    return {
        name: {"samples": int(column.size), "low_pct": float(100 * (column <= -NEAR_LIMIT).mean()),
               "high_pct": float(100 * (column >= NEAR_LIMIT).mean()),
               "near_limit_pct": float(100 * (np.abs(column) >= NEAR_LIMIT).mean())}
        for name, column in zip(CHANNELS, values.T, strict=True)
    }


def replay(scenario, reference, actor_path):
    steps = reference["steps_per_scenario"]
    seed = reference["seed"]
    factory = partial(build_pid, policy=reference["pid_policy"], params=reference["pid_params"])
    actor = NumpyInferenceActor.load(actor_path)
    results = {}
    for name, scale in (("pid_only", 0.0), ("75", reference["delta_scale"])):
        with open_scenarios((scenario,), scale, factory) as envs:
            wrapper = envs[scenario]
            pid = wrapper.base_controller
            features, _ = wrapper.reset(seed=seed)
            zone_to_ahu = {zone: (ahu["ahu_id"], ahu["run_discrete_idx"])
                           for ahu in pid.ahu_controllers for zone, _, _ in ahu["zones"]}
            mapped = sum(len(ahu["zones"]) for ahu in pid.ahu_controllers)
            zones = [pid.field_names[i].removesuffix("_zone_air_temperature_sensor")
                     for i in wrapper._features.zone_indices]
            if len(set(zones)) != len(zones) or set(zones) != zone_to_ahu.keys() or mapped != len(zones):
                raise ValueError(f"{scenario}: room-to-AHU mapping is not one-to-one")
            available = wrapper.available_actions
            positions = np.argwhere(available)
            indices = wrapper._action_indices
            zero = np.zeros_like(available, dtype=np.float32)
            low, high = pid.comfort_temp_window
            mode_index = pid.field_names.index("comfort_mode_now")
            original_pid, original_step = pid.get_action, wrapper.env.step
            base, action = None, None

            def capture_pid(obs):
                nonlocal base
                command = original_pid(obs)
                base = command["continuous_action"][indices]
                return command

            def capture_step(command):
                nonlocal action
                action = command
                return original_step(command)

            history, comfort_modes, examples = [], [], []
            reward_sum = 0.0
            with patch.object(pid, "get_action", capture_pid), patch.object(wrapper.env, "step", capture_step):
                for step in range(1, steps + 1):
                    comfort = bool(wrapper._raw_obs[mode_index] > 0.5)
                    when = str(wrapper.unwrapped.building.current_timestamp)
                    old_features = features
                    residual = actor(features) if scale else zero
                    features, reward, terminated, truncated, _ = wrapper.step(residual)
                    reward_sum += float(reward)
                    if not np.isfinite(reward) or ((terminated or truncated) and step < steps):
                        raise ValueError(f"{scenario}/{name}: invalid rollout at step {step}")
                    if not scale:
                        history.append(base)
                        comfort_modes.append(comfort)
                    elif comfort:
                        final = action["continuous_action"][indices]
                        differences = final - base
                        for channel, valve in enumerate(CHANNELS):
                            matching = np.flatnonzero(positions[:, 1] == channel)
                            if not matching.size:
                                continue
                            pos = matching[int(np.argmax(np.abs(differences[matching])))]
                            change = float(differences[pos])
                            if change == 0.0:
                                continue
                            zone = positions[pos, 0]
                            ahu, run_index = zone_to_ahu[zones[zone]]
                            temp = float(old_features[zone, 0])
                            hint = "needs_airside_context" if valve == "damper" else "within_comfort_band"
                            if valve == "reheat" and not action["discrete_action"][run_index]:
                                hint = "ahu_off"
                            elif valve == "reheat" and (temp < low or temp > high):
                                hint = "toward_band" if ((temp < low) == (change > 0)) else "away_from_band"
                            examples.append({"step": step, "time": when, "zone": zones[zone], "ahu": ahu,
                                             "actuator": valve, "zone_temp_k": temp, "base": float(base[pos]),
                                             "final": float(final[pos]), "change": change, "direction_hint": hint})
            score = abs(reward_sum / steps)
            if not np.isclose(score, reference["scores_by_scenario"][scenario][name], atol=1e-10, rtol=0):
                raise ValueError(f"{scenario}/{name}: replay score does not match Val-Fast")
            if name == "pid_only":
                # Each benchmark zone has both controllable VAV channels.
                if not available.all() or not any(comfort_modes):
                    raise ValueError(f"{scenario}: expected both VAV channels and scheduled comfort steps")
                results[name] = {
                    "score": score, "all_steps": actuator_summary(np.asarray(history).reshape(steps, -1, 2), slice(None)),
                    "comfort_steps": actuator_summary(np.asarray(history).reshape(steps, -1, 2), np.asarray(comfort_modes)),
                }
                results["ahu_by_zone"] = {zone: zone_to_ahu[zone][0] for zone in zones}
            else:
                results["e2a_75"] = {"score": score, "comfort_band_k": [low, high], "largest_edits": {
                    valve: sorted((row for row in examples if row["actuator"] == valve),
                                  key=lambda row: abs(row["change"]), reverse=True)[:5] for valve in CHANNELS
                }}
    return scenario, results


def main():
    reference = read_json(RESULTS / "day6/e2a_val_fast/scores.json")
    worker = partial(replay, reference=reference, actor_path=E2A / "actor_0075.json")
    with ProcessPoolExecutor(max_workers=4) as pool:
        scenarios = dict(pool.map(worker, reference["scores_by_scenario"]))
    write_json(DAY7 / "vav_probe.json", {"split": "val_fast", "steps_per_scenario": reference["steps_per_scenario"],
               "pid_near_limit": NEAR_LIMIT, "residual_checkpoint": 75, "scenarios": scenarios})
    print("Saved PID bounds, validated room-to-AHU mappings and E2a update-75 edits.", flush=True)


if __name__ == "__main__":
    main()
