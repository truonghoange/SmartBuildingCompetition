"""User-requested public-LB trial of center 3, explicitly not a gate promotion."""
from copy import deepcopy
from datetime import datetime
import hashlib
import json
import os
import sys

import nbformat
import numpy as np

from audit_weather import HERE, ROOT, SK, save, sha
from joint_es_weather import DEV, WeatherActor, namespace
from package_final import notebook, verify


def main():
    source=HERE/"cloud_download/final_weather_joint_es"
    artifact=json.loads((source/"best_center.json").read_text())
    assert artifact==json.loads((source/"center_003.json").read_text())
    baseline=json.loads((source/"baseline.json").read_text())
    assert baseline==json.loads((HERE/"frozen_59570854/actor.json").read_text())
    assert artifact["encoder"]==baseline["encoder"]
    assert artifact["controller_cfg"]==baseline["controller_cfg"]
    review=json.loads((HERE/"cloud_notebook_review.json").read_text())
    provenance=json.loads((source/"provenance.json").read_text())
    assert provenance["file_hashes"]==review["file_hashes"]
    dev=json.loads((source/"dev_selection.json").read_text())
    rows=dev["reports"]["best_center"]["scenarios"]
    fingerprint=hashlib.sha256(json.dumps(artifact,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    assert set(rows)==set(DEV)
    assert all(r["actor_fingerprint"]==fingerprint and r["total_steps"]==2880 for r in rows.values())
    target=HERE/"kaggle_submission_trial";target.mkdir(exist_ok=True)
    nb=notebook(artifact)
    nb.cells[0].source=("# Experimental trial: final joint weather ES center 3\n\n"
        "User-requested leaderboard trial. This candidate FAILED the predeclared DEV promotion gate: "
        "mean loss +0.0126628%, extra false-release room-steps +6; Val-Full was not run. "
        "Not a validated upgrade over submission 59570854 (0.00916). "
        "Frozen physics/encoder; jointly learned heads and weather thresholds.")
    checked=verify(nb,artifact)
    ns={"__name__":"trial_inference_verification"}
    for cell in nb.cells[1:4]:exec(compile(cell.source,"<trial notebook>","exec"),ns)
    os.chdir(SK);sys.path.insert(0,str(SK))
    from smart_buildings.evaluate import create_building_meta_data,load_hybrid_environment
    smoke=[]
    for scenario in ("building_train_1/fairbanks_1","building_train_1/phoenix_5"):
        folder=SK/"smart_buildings/training_scenarios"/scenario
        env=load_hybrid_environment(folder/"config.gin")
        try:
            env.metrics_path=None;env._occupancy_normalization_constant=125.0
            meta=create_building_meta_data(env,folder);spec=env.action_spec()
            exported=ns["LockedRLV10Policy"](meta,spec)
            reference=namespace()["LockedRLV10Policy"](meta,spec)
            reference.actor=WeatherActor(artifact)
            obs,_=env.reset(seed=42)
            for step in range(384):
                actual=exported.get_action(obs);expected=reference.get_action(obs)
                for key in actual:
                    np.testing.assert_array_equal(actual[key],expected[key])
                    assert spec[key].contains(actual[key]) and np.isfinite(actual[key]).all()
                obs,reward,end,truncated,_=env.step(actual)
                assert np.isfinite(reward) and not end and not truncated
            smoke.append({"scenario":scenario,"steps":384,"exact_action_parity":True})
            print(json.dumps(smoke[-1]),flush=True)
        finally:env.close()
    path=target/"submission_joint_weather_es_trial.ipynb"
    nbformat.write(nb,path)
    save(target/"actor.json",artifact)
    metadata={"id":"truonghoangeee/smart-buildings-v10-joint-weather-es-trial",
              "title":"Smart Buildings V10 Joint Weather ES Trial","code_file":path.name,
              "language":"python","kernel_type":"notebook","is_private":True,
              "enable_gpu":False,"enable_internet":False,"dataset_sources":[],
              "competition_sources":["neurips-2026-smart-buildings"],"kernel_sources":[]}
    save(target/"kernel-metadata.json",metadata)
    save(target/"trial_verification.json",checked|{"created_at":datetime.now().astimezone().isoformat(),
         "trial_authorized_by_user":True,"promotion_gate_passed":False,"val_full_run":False,
         "source_training_kernel":"truonghoangeee/smart-buildings-final-weather-joint-es/1",
         "source_center":3,"actor_fingerprint":fingerprint,"actor_sha256":sha(target/"actor.json"),
         "notebook_sha256":sha(path),"dev_metrics":dev["reports"]["best_center"]["metrics"],
         "weather":artifact["mild_weather_margin"],"smoke":smoke,
         "competition_submission_performed":False})
    print(str(path),flush=True)


if __name__=="__main__":main()
