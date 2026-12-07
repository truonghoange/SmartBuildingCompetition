"""Package and check the Day 6 Precondition60PID Kaggle candidate."""

import ast
from pathlib import Path
import sys

import nbformat

ROOT = Path(__file__).resolve().parents[2]
STARTER = ROOT / "starter-kit"
SLUG = "neurips-2026-smart-buildings"
OUTPUT = ROOT / "team_hvac/results/day6/Submission_2_Precondition60.ipynb"


def build(output):
    baselines = STARTER / "smart_buildings/baselines"
    pid = (baselines / "pid.py").read_text(encoding="utf-8")
    pid_plus = (baselines / "pid_plus.py").read_text(encoding="utf-8").replace(
        "from smart_buildings.baselines.pid import PIDPolicy\n", ""
    )
    source = (ROOT / "team_hvac/controllers/rule_pid.py").read_text(encoding="utf-8")
    controller = next(node for node in ast.parse(source).body
                      if isinstance(node, ast.ClassDef) and node.name == "Precondition60PID")
    controller_code = ast.get_source_segment(source, controller)
    gateway = f"""from pathlib import Path
import sys

input_root = Path("/kaggle/input")
competition = {SLUG!r}
data_root = None
for root in (input_root / "competitions" / competition, input_root / competition):
    if (root / "kaggle_evaluation" / "smart_buildings_inference_server.py").is_file():
        sys.path[:0] = [str(root), str(root / "kaggle_evaluation")]
        data_root = root
        break

from kaggle_evaluation import smart_buildings_inference_server


class Policy(Precondition60PID, smart_buildings_inference_server.Policy):
    pass


server = smart_buildings_inference_server.SmartBuildingsInferenceServer(Policy)
server.run(competition_data_folder=data_root)
"""
    license_text = (STARTER / "LICENSE").read_text(encoding="utf-8")
    notice = (STARTER / "NOTICE").read_text(encoding="utf-8")
    notebook = nbformat.v4.new_notebook(cells=[
        nbformat.v4.new_markdown_cell(
            "# Day 6 — Precondition60PID\n\n"
            "Candidate for Submission #2. Attach the Smart Buildings Competition data "
            "and run with internet disabled. The PID base classes are from the competition starter kit."
        ),
        *(nbformat.v4.new_code_cell(code) for code in (pid, pid_plus, controller_code, gateway)),
        nbformat.v4.new_markdown_cell(f"```text\n{license_text}\n{notice}\n```"),
    ], metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}})
    nbformat.validate(notebook)
    for cell in notebook.cells:
        if cell.cell_type == "code":
            compile(cell.source, str(output), "exec")
    output.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(notebook, output)


def verify(output):
    from unittest.mock import patch

    import numpy as np

    from team_hvac.rl.ppo_trainer import open_scenarios

    sys.path.insert(0, str(STARTER))
    from team_hvac.controllers.rule_pid import Precondition60PID

    notebook = nbformat.read(output, as_version=4)
    namespace = {"__name__": "embedded_day6_policy"}
    for cell in notebook.cells[1:4]:
        exec(compile(cell.source, str(output), "exec"), namespace)
    notebook_policy = namespace["Precondition60PID"]

    scenario = "building_train_7/denver_5"
    steps = 384
    reference = None

    def build_pair(metadata, action_spec):
        nonlocal reference
        reference = Precondition60PID(metadata, action_spec)
        return notebook_policy(metadata, action_spec)

    with open_scenarios((scenario,), 0.0, build_pair) as envs:
        wrapper = envs[scenario]
        wrapper.reset(seed=42)
        residual = np.ones(wrapper.action_space.shape, dtype=np.float32)
        precondition_steps = 0
        raw_step = wrapper.env.step

        def check_step(action):
            expected = reference.get_action(wrapper._raw_obs)
            for name in ("continuous_action", "discrete_action"):
                np.testing.assert_array_equal(action[name], expected[name])
            return raw_step(action)

        with patch.object(wrapper.env, "step", check_step):
            for _ in range(steps):
                obs = wrapper._raw_obs
                precondition_steps += int(obs[reference.now_idx] < 0.5 < obs[reference.soon_idx])
                _, reward, terminated, truncated, _ = wrapper.step(residual)
                if not np.isfinite(reward) or terminated or truncated:
                    raise RuntimeError(f"Unexpected simulator outcome on {scenario}")
    if not precondition_steps:
        raise RuntimeError("Verification did not reach the preconditioning window")
    print(f"{scenario}: {steps} exact action matches at delta_scale=0, "
          f"including {precondition_steps} steps in the preconditioning window.", flush=True)


if __name__ == "__main__":
    build(OUTPUT)
    verify(OUTPUT)
