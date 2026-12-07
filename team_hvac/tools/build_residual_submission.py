"""Build and verify a standalone NumPy submission for an E2a or E2c actor."""

from functools import partial
from time import perf_counter
from unittest.mock import patch

import nbformat
import numpy as np

from team_hvac.rl.ahu_inference import NumpyAHUActor
from team_hvac.rl.ahu_ppo import AHUResidualEnvWrapper
from team_hvac.rl.numpy_actor import NumpyInferenceActor
from team_hvac.rl.ppo_trainer import open_scenarios
from team_hvac.rl.run_day7 import read_json
from team_hvac.rl.run_e2 import ROOT, build_pid
from team_hvac.rl.wrapper import ResidualEnvWrapper
from team_hvac.tools.build_day6_notebook import OUTPUT as PID_NOTEBOOK


POLICY = """class NotebookResidualPolicy:
    def __init__(self, building_meta_data, action_spec):
        self.pid = Precondition60PID(building_meta_data, action_spec)
        self.layout = AHULayout(building_meta_data, self.pid)
        self.use_ahu = ARTIFACT['version'] == 2
        self.actor = NumpyAHUActor(ARTIFACT) if self.use_ahu else NumpyInferenceActor(ARTIFACT)

    def get_action(self, obs):
        features = self.layout.extract(obs) if self.use_ahu else self.layout.extractor.extract(obs)
        residual = self.actor(features.astype(np.float32, copy=False))
        return self.layout.apply(self.pid.get_action(obs), residual, VAV_SCALE, AHU_SCALE)
"""


def build(actor_path, output, *, vav_scale=0.2, ahu_scale=0.15):
    actor = read_json(actor_path)
    base = nbformat.read(PID_NOTEBOOK, as_version=4)
    notebook = nbformat.v4.new_notebook(metadata=base.metadata)
    notebook.cells = [nbformat.v4.new_markdown_cell(
        "# Smart Buildings — PID + Residual PPO\n\n"
        "Attach the competition data. Run using CPU with internet disabled."
    ), *base.cells[1:4]]
    for module in ("features", "numpy_actor", "ahu_inference"):
        code = (ROOT / f"team_hvac/rl/{module}.py").read_text(encoding="utf-8")
        code = "\n".join(line for line in code.splitlines() if not line.startswith("from ."))
        notebook.cells.append(nbformat.v4.new_code_cell(code))
    notebook.cells.append(nbformat.v4.new_code_cell(
        f"ARTIFACT = {actor!r}\nVAV_SCALE = {vav_scale!r}\nAHU_SCALE = {ahu_scale!r}\n\n{POLICY}"
    ))
    bootstrap = base.cells[4].source.replace("class Policy(Precondition60PID,", "class Policy(NotebookResidualPolicy,")
    notebook.cells.extend((nbformat.v4.new_code_cell(bootstrap), base.cells[-1]))
    nbformat.validate(notebook)
    for cell in notebook.cells:
        if cell.cell_type == "code":
            compile(cell.source, str(output), "exec")
    output.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(notebook, output)


def verify(output, actor_path, scenarios, *, steps=384, vav_scale=0.2, ahu_scale=0.15):
    notebook = nbformat.read(output, as_version=4)
    namespace = {"__name__": "local_submission"}
    for cell in notebook.cells[:-2]:
        if cell.cell_type == "code":
            exec(compile(cell.source, str(output), "exec"), namespace)
    ahu = read_json(actor_path)["version"] == 2
    actor_class = NumpyAHUActor if ahu else NumpyInferenceActor
    actor = actor_class.load(actor_path)
    wrapper = partial(AHUResidualEnvWrapper, ahu_scale=ahu_scale) if ahu else ResidualEnvWrapper
    result = {}
    for scenario in scenarios:
        packaged = None

        def factory(metadata, spec):
            nonlocal packaged
            packaged = namespace["NotebookResidualPolicy"](metadata, spec)
            return build_pid(metadata, spec, policy="precondition60", params={})

        with open_scenarios((scenario,), vav_scale, factory, wrapper_factory=wrapper) as envs:
            env = envs[scenario]
            features, _ = env.reset(seed=42)
            original_step = env.env.step
            timings, largest = [], 0.0

            def verify_action(expected):
                nonlocal largest
                started = perf_counter()
                actual = packaged.get_action(env._raw_obs)
                timings.append(1000 * (perf_counter() - started))
                continuous = actual["continuous_action"]
                if not np.isfinite(continuous).all():
                    raise ValueError("Notebook generated a non-finite command")
                largest = max(largest, float(np.max(np.abs(continuous - expected["continuous_action"]))))
                np.testing.assert_allclose(continuous, expected["continuous_action"], atol=1e-6, rtol=0)
                np.testing.assert_array_equal(actual["discrete_action"], expected["discrete_action"])
                if np.any((continuous < -1.0) | (continuous > 1.0)):
                    raise ValueError("Notebook generated an out-of-range command")
                return original_step(expected)

            with patch.object(env.env, "step", verify_action):
                for _ in range(steps):
                    features, reward, terminated, truncated, _ = env.step(actor(features))
                    if not np.isfinite(reward) or terminated or truncated:
                        raise ValueError(f"{scenario}: invalid verification rollout")
            result[scenario] = {"steps": steps, "max_action_error": largest,
                                "mean_policy_ms": float(np.mean(timings)), "p95_policy_ms": float(np.percentile(timings, 95))}
    return result
