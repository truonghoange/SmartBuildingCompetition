"""Exercise cloud worker/cache/CRN metrics on DEV before a paid-time cloud run."""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json

from audit_weather import HERE, save
from joint_es_weather import evaluate, metrics, payload, vector


def main():
    anchor=json.loads((HERE/"frozen_59570854/actor.json").read_text())
    theta=vector(anchor);theta[-1]=-.15
    changed=payload(anchor,theta)
    with ProcessPoolExecutor(max_workers=1) as pool:
        reference=evaluate(pool,anchor,("building_train_1/phoenix_5",),384,HERE/"pool_check")
        repeated=evaluate(pool,anchor,("building_train_1/phoenix_5",),384,HERE/"pool_check")
        assert reference==repeated
        replay=deepcopy(anchor)
        replay.setdefault("meta",{})["crn_fresh_simulator_probe"]=1
        fresh=evaluate(pool,replay,("building_train_1/phoenix_5",),384,HERE/"fresh_crn_check")
        for scenario in reference:
            for key in ("score","total_reward","total_steps","fp","max_dev_k","occ_checksum"):
                assert fresh[scenario][key]==reference[scenario][key],(scenario,key,fresh[scenario][key],reference[scenario][key])
        candidate=evaluate(pool,changed,("building_train_1/phoenix_5",),384,HERE/"pool_check")
        result=metrics(candidate,reference)
    save(HERE/"pool_smoke.json",{"status":"passed","cache_replay_exact":True,"crn_checksum_equal":True,
        "fresh_simulator_replay_exact":True,"fresh_simulator_reference":fresh,
        "reference":reference,"candidate":candidate,"metrics":result})
    print(json.dumps(result),flush=True)


if __name__=="__main__":main()
