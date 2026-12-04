"""Train the Day 8 AHU + VAV candidate, select on Val-Fast, score on Val-Full."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import partial
import hashlib
from pathlib import Path
from time import perf_counter

import torch

from .ahu_ppo import AHUActorCritic, AHUResidualEnvWrapper
from .ppo_trainer import PPOConfig, open_scenarios, train
from .run_day5 import write_json
from .run_day7 import E2A, RESULTS, read_json
from .run_e2 import ROOT, SPLITS, build_pid
from .score_candidates import score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RESULTS / "day8/e2c")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    source = E2A / "checkpoint_0075.pt"
    day7 = read_json(RESULTS / "day7/comparison.json")
    assert day7["winner"] == "E2a .sum/0.2" and day7["runs"][day7["winner"]]["best_update"] == 75
    splits = read_json(SPLITS)
    lock = read_json(ROOT / "team_hvac/controllers/pid_best_locked.json")
    for path, digest in lock["controller_sha256_lf"].items():
        assert hashlib.sha256((ROOT / path).read_bytes().replace(b"\r\n", b"\n")).hexdigest() == digest, path
    scenarios = splits["dev_fast"][:2] if args.smoke else splits["dev_fast"]
    config = PPOConfig(updates=1, rollout_steps=16) if args.smoke else PPOConfig(updates=150, rollout_steps=64)
    ahu_scale = 0.15
    output.mkdir(parents=True)
    write_json(output / "run.json", {"config": asdict(config), "ahu_scale": ahu_scale, "scenarios": scenarios,
               "warm_start": source.relative_to(ROOT).as_posix(), "warm_start_sha256": hashlib.sha256(source.read_bytes()).hexdigest()})
    torch.set_num_threads(1)
    factory = partial(build_pid, policy=lock["pid_policy"], params=lock["pid_params"])
    wrapper = partial(AHUResidualEnvWrapper, ahu_scale=ahu_scale)
    state = torch.load(source, map_location="cpu", weights_only=True)["model_state_dict"]
    baseline = day7["pid_only"]
    validation = {}
    decisions = []
    started = perf_counter()

    def make_model():
        model = AHUActorCritic()
        missing, unexpected = model.load_state_dict(state, strict=False)
        assert set(missing) == {"ahu_actor.weight", "ahu_actor.bias", "ahu_log_std"} and not unexpected
        return model

    with ProcessPoolExecutor(max_workers=5) as pool:
        def on_update(update, model):
            checkpoint = update % 25 == 0 or update == config.updates
            if checkpoint or update in (80, 120):
                path = output / f"actor_{update:04d}.json"
                write_json(path, model.artifact())
                torch.save({"update": update, "model_state_dict": model.state_dict(), "config": asdict(config)},
                           output / f"checkpoint_{update:04d}.pt")
            if checkpoint or update == 120:
                if update == 0 and not args.smoke:
                    validation["0"] = {"mean_score": day7["runs"][day7["winner"]]["best_score"],
                                       "reused": "E2a update 75; zero AHU inference head at initialization"}
                else:
                    selected = splits["val_fast"][:1] if args.smoke else splits["val_fast"]
                    steps = 32 if args.smoke else splits["steps"]["val_fast"]
                    validation[str(update)] = score(selected, steps, pool=pool, kind="e2c", actor_path=path,
                                                    vav_scale=config.delta_scale, ahu_scale=ahu_scale)
                write_json(output / "val_fast.json", validation)
                print(f"Val-Fast update {update}: {validation[str(update)]['mean_score']:.8f}", flush=True)
            if update == 80:
                a, b, c = [validation[str(i)]["mean_score"] for i in (25, 50, 75)]
                if a < b < c and c > baseline * 1.05:
                    decisions.append("G3: Val-Fast worsened on updates 25, 50 and 75, ending >5% above PID_best.")
                    return False
            if update == 120:
                latest = validation["120"]["mean_score"]
                previous_best = min(row["mean_score"] for key, row in validation.items() if key != "120")
                if latest > 0.99 * previous_best:
                    decisions.append("No extension: update 120 did not improve at least 1% over the prior best.")
                    return False
                decisions.append("Extended to 150 updates: update 120 improved at least 1% over the prior best.")
            return None

        with open_scenarios(scenarios, config.delta_scale, factory, wrapper_factory=wrapper) as envs:
            _, history = train(envs, config, on_update=on_update, model_factory=make_model)
        write_json(output / "training.json", history)
        chosen = min((key for key in validation if key != "0"), key=lambda key: validation[key]["mean_score"])
        path = output / f"actor_{int(chosen):04d}.json"
        chosen_path = path.relative_to(ROOT).as_posix()
        write_json(output / "selection.json", {"update": int(chosen), "actor_path": chosen_path,
                   "val_fast": validation[chosen]["mean_score"], "completed_updates": len(history),
                   "decisions": decisions, "elapsed_seconds_before_full": perf_counter() - started})
        if not args.smoke:
            full = score(splits["val_full"], splits["steps"]["val_full"], pool=pool, kind="e2c", actor_path=path,
                         vav_scale=config.delta_scale, ahu_scale=ahu_scale)
            full["candidate"]["actor_path"] = chosen_path
            write_json(output / "val_full.json", full)
            print(f"E2c Val-Full: {full['mean_score']:.8f}", flush=True)


if __name__ == "__main__":
    main()
