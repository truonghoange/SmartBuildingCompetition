"""Export a cloud candidate only after its recorded DEV and Val-Full gates pass.

No Kaggle push or competition submission. The frozen physics/hook/server cells
are preserved; only learned weights and weather thresholds are replaced.
"""
import argparse
import hashlib
import json
from pathlib import Path

import nbformat
import numpy as np

from audit_weather import HERE, save
from joint_es_weather import DEV, VAL, WeatherActor, payload, vector


def notebook(artifact):
    nb=nbformat.read(HERE/"frozen_59570854/submission.ipynb",as_version=4)
    old="fraction = float(np.clip((oat_k - 278.15) / 4.0, 0.0, 1.0))"
    new='''weather = self.artifact["mild_weather_margin"]
            lo_c = float(weather.get("t_lo_c", 5.0))
            hi_c = float(weather.get("t_hi_c", 9.0))
            if not lo_c < hi_c:
                raise ValueError("Weather thresholds must be ordered")
            fraction = float(np.clip((oat_k - (273.15 + lo_c)) / (hi_c - lo_c), 0.0, 1.0))'''
    assert nb.cells[2].source.count(old)==1
    nb.cells[2].source=nb.cells[2].source.replace(old,new)
    source=nb.cells[3].source
    suffix=source[source.index("TRAINED_ACTOR_ARTIFACT ="):]
    nb.cells[3].source=f"TRAINED_ACTOR_JSON = {json.dumps(artifact)!r}\n"+suffix
    nb.cells[0].source=("# Final joint CRN ES: PPO18-ES + learned weather\n\n"
        "Frozen physics and PPO encoder. Jointly learned policy heads and t_lo/t_hi/factor. "
        "Exported only after DEV selection and Val-Full confirmation. "
        "Competition submission requires a separate decision.")
    for cell in nb.cells:
        if cell.cell_type=="code":
            cell.outputs=[];cell.execution_count=None
            compile(cell.source,"<final submission>","exec")
    nbformat.validate(nb)
    return nb


def verify(nb,artifact):
    ns={"__name__":"verified_final_submission"}
    for cell in nb.cells[1:4]:exec(compile(cell.source,"<final submission>","exec"),ns)
    assert ns["TRAINED_ACTOR_ARTIFACT"]==artifact
    exported=ns["NumpyContextAHUActor"](artifact)
    expected=WeatherActor(artifact)
    rng=np.random.default_rng(59570854)
    oats=sorted(set([-35,5,7,9,40,artifact["mild_weather_margin"].get("t_lo_c",5),
                      artifact["mild_weather_margin"].get("t_hi_c",9)]))
    for oat in oats:
        f=rng.normal(size=(35,14)).astype(np.float32)
        f[:,12]=np.arange(35)%3;f[:,13]=0;f[-3:,13]=1
        f[:,5]=(oat+273.15-295)/20
        np.testing.assert_array_equal(exported(f),expected(f))
    original=nbformat.read(HERE/"frozen_59570854/submission.ipynb",as_version=4)
    assert nb.cells[1].source==original.cells[1].source
    assert nb.cells[4].source==original.cells[4].source
    return {"status":"passed","exact_actor_parity_oat_cases":len(oats),
            "physics_source_unchanged":True,"server_source_unchanged":True}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=HERE/"cloud_results")
    p.add_argument("--self-check",action="store_true")
    args=p.parse_args()
    if args.self_check:
        anchor=json.loads((HERE/"frozen_59570854/actor.json").read_text())
        theta=vector(anchor);theta[-3:]=[.3,-.2,.4];theta[0]+=.002
        artificial=payload(anchor,theta)
        check=verify(notebook(artificial),artificial)
        check["test_only"]=True
        save(HERE/"packager_smoke.json",check)
        print(json.dumps(check));return
    root=args.results.resolve()
    summary=json.loads((root/"summary.json").read_text())
    val=json.loads((root/"val_full.json").read_text())
    dev=json.loads((root/"dev_selection.json").read_text())
    assert summary["val_confirmed"] and val["confirmed"]
    assert dev["selected"]==summary["selected_on_dev"]!="baseline"
    for metrics in (val["metrics"],dev["reports"][dev["selected"]]["metrics"]):
        assert metrics["change_pct"]<=-.05 and metrics["extra_fp"]==0
        assert metrics["worst_regression_pct"]<=.5 and metrics["maxdev_excess"]==0
    artifact=json.loads((root/"selected_actor.json").read_text())
    anchor=json.loads((HERE/"frozen_59570854/actor.json").read_text())
    assert artifact["encoder"]==anchor["encoder"] and artifact["controller_cfg"]==anchor["controller_cfg"]
    selected=dev["reports"][dev["selected"]]["scenarios"]
    assert set(selected)==set(DEV)
    assert set(val["candidate"])==set(val["baseline"])==set(VAL)
    fingerprint=hashlib.sha256(json.dumps(artifact,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    assert all(row["actor_fingerprint"]==fingerprint and row["total_steps"]==8640 for row in val["candidate"].values())
    assert all(row["actor_fingerprint"]==fingerprint for row in selected.values())
    nb=notebook(artifact);check=verify(nb,artifact)
    target=root/"verified_submission";target.mkdir(exist_ok=True)
    path=target/"submission_final_weather_joint_es.ipynb"
    nbformat.write(nb,path)
    save(target/"actor.json",artifact)
    save(target/"verification.json",check|{"actor_fingerprint":fingerprint,
         "notebook_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
         "competition_submission_performed":False})
    print(str(path))


if __name__=="__main__":main()
