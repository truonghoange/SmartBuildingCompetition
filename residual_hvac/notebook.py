"""Build a self-contained, offline Kaggle inference notebook from trained weights."""

import argparse
import json
from pathlib import Path

import nbformat


ROOT = Path(__file__).resolve().parents[1]
STARTER = ROOT / "starter-kit"
SLUG = "neurips-2026-smart-buildings"
GATEWAY_CELL = f"""from pathlib import Path
import sys

input_dir = Path("/kaggle/input")
competition = "{SLUG}"
data_root = None
for root in (input_dir / "competitions" / competition, input_dir / competition):
    if (root / "kaggle_evaluation" / "smart_buildings_inference_server.py").is_file():
        sys.path.insert(0, str(root))
        data_root = root
        break

from kaggle_evaluation import smart_buildings_inference_server


class Policy(smart_buildings_inference_server.Policy):
    def __init__(self, building_meta_data, action_spec):
        super().__init__(building_meta_data, action_spec)
        self.controller = ResidualPolicy(
            building_meta_data, action_spec, MODEL["params"], MODEL["delta_scale"],
            NumpyActor(MODEL["layers"]),
        )

    def get_action(self, obs):
        return self.controller.get_action(obs)


server = smart_buildings_inference_server.SmartBuildingsInferenceServer(Policy)
server.run(competition_data_folder=data_root)
"""


def build(actor_path, output):
    actor = json.loads(actor_path.read_text(encoding="utf-8"))
    if actor.get("mode", "residual") != "residual":
        raise ValueError("The submission notebook requires a residual PPO actor.")
    baselines = STARTER / "smart_buildings" / "baselines"
    pid = (baselines / "pid.py").read_text(encoding="utf-8")
    pid_plus = (baselines / "pid_plus.py").read_text(encoding="utf-8").replace(
        "from smart_buildings.baselines.pid import PIDPolicy\n", ""
    )
    policy = (ROOT / "residual_hvac" / "policy.py").read_text(encoding="utf-8").replace(
        "from smart_buildings.baselines.pid_plus import PIDWaterResetPolicy\n", ""
    )
    license_text = (STARTER / "LICENSE").read_text(encoding="utf-8")
    notice = (STARTER / "NOTICE").read_text(encoding="utf-8")
    notebook = nbformat.v4.new_notebook(cells=[
        nbformat.v4.new_markdown_cell(
            "# Optuna + Per-Zone Residual PPO\n\n"
            "Attach the Smart Buildings Competition input and run with internet disabled. "
            "The official gateway instantiates the policy once per environment.\n\n"
            f"Training seed: {actor['seed']}. Simulator steps: {actor['steps']}. "
            f"Residual scale: {actor['delta_scale']}.\n\n"
            "The PID controllers below come from the competition starter kit "
            "and are redistributed under the Apache 2.0 license."
        ),
        nbformat.v4.new_code_cell(pid),
        nbformat.v4.new_code_cell(pid_plus),
        nbformat.v4.new_code_cell(policy),
        nbformat.v4.new_code_cell("MODEL = " + repr(actor)),
        nbformat.v4.new_code_cell(GATEWAY_CELL),
        nbformat.v4.new_markdown_cell(f"<details><summary>Starter kit license and notice</summary>\n\n"
                                      f"```text\n{license_text}\n{notice}\n```\n\n</details>"),
    ], metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    })
    nbformat.validate(notebook)
    output.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(notebook, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actor", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.actor, args.output)
