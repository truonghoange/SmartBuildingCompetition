import argparse
import json
from math import isclose
from statistics import mean

import optuna
from optuna.trial import TrialState

from controllers.day4_pid import ShutdownWithHeatingCapPID
from run_e1d_baselines import CASES, OUTPUT, STEPS, evaluate_case


POLICY_KEY = "pid_shutdown_heating_cap"

# Mỗi dòng gồm tên tham số, cận dưới, cận trên và giá trị mặc định.
PARAMETERS = (
    ("HEATING_PRESSURE_CAP", -0.25, 0.35, 0.0),
    ("REHEAT_FULL_K", 1.0, 3.5, 2.0),
    ("RESET_FULL_K", 3.0, 6.0, 4.0),
    ("RESET_EFFORT_WEIGHT", 0.7, 1.3, 1.0),
    ("RESET_EFFORT_QUANTILE", 0.15, 0.45, 0.25),
    ("zone_damper_full_k", 1.5, 3.0, 2.0),
)


def main():
    """Resume the saved E1d study up to the requested trial count."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=3)
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials tu 1 tro len")

    baseline = json.loads(OUTPUT.read_text(encoding="utf-8"))
    reference = baseline["policies"][POLICY_KEY]["scores_by_scenario"]
    if baseline["steps_per_scenario"] != STEPS or set(reference) != set(CASES):
        raise RuntimeError("File baseline khong khop so buoc hoac dinh danh kich ban.")

    def objective(trial):
        """Return the mean score across the five E1d Dev scenarios."""
        params = {
            name: trial.suggest_float(name, low, high)
            for name, low, high, _ in PARAMETERS
        }
        scores = {}
        for case in CASES:
            score = evaluate_case(case, ShutdownWithHeatingCapPID, params)
            scores[case] = score
            print(f"Trial {trial.number} | {case} | {score:.6f}", flush=True)

            if trial.user_attrs.get("is_baseline") and not isclose(
                score, reference[case], rel_tol=0, abs_tol=1e-6
            ):
                raise RuntimeError(
                    f"{case}: mặc định ra {score:.8f}, "
                    f"mốc đã lưu là {reference[case]:.8f}."
                )

        trial.set_user_attr("scores_by_scenario", scores)
        return mean(scores.values())

    database = OUTPUT.with_name("optuna_heating_cap_2016.db").resolve()
    study = optuna.create_study(
        study_name="e1d_heating_cap_dev_2016",
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=42, n_startup_trials=3),
        storage=f"sqlite:///{database.as_posix()}",
        load_if_exists=True,
    )

    completed = study.get_trials(states=(TrialState.COMPLETE,))
    ready = study.get_trials(states=(TrialState.COMPLETE, TrialState.WAITING))
    if not any(trial.user_attrs.get("is_baseline") for trial in ready):
        defaults = {name: default for name, _, _, default in PARAMETERS}
        study.enqueue_trial(defaults, user_attrs={"is_baseline": True})

    remaining = args.trials - len(completed)
    if remaining > 0:
        study.optimize(objective, n_trials=remaining)

    print(f"Mốc mặc định Dev: {mean(reference.values()):.6f}")
    print(f"Trial tốt nhất: {study.best_trial.number} | điểm: {study.best_value:.6f}")
    print("Điểm từng kịch bản:", study.best_trial.user_attrs["scores_by_scenario"])
    print("Tham số tốt nhất:", study.best_params)
    print("Đã lưu lịch sử:", database)


if __name__ == "__main__":
    main()