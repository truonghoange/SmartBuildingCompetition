"""One final DEV-only CRN ES experiment: 388 policy-head weights + 3 weather parameters.

The PPO-trained encoder and physics controller remain frozen. Validation confirms
one DEV-selected candidate; Hold-out/Stress are never read by this trainer.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import mean
import sys
from tempfile import TemporaryDirectory
import time

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np

from audit_weather import HERE, ROOT, SK, load_namespace, save, sha

TRAIN = ("building_train_1/fairbanks_1", "building_train_2/fairbanks_2",
         "building_train_1/phoenix_5", "building_train_2/singapore_1",
         "building_train_1/denver_7", "building_train_2/atlanta_3")
DEV = tuple(f"building_train_{b}/{w}" for b,ws in ((1,("fairbanks_1","phoenix_5","singapore_8","denver_7","atlanta_2")),
                                                    (2,("fairbanks_2","phoenix_6","singapore_1","denver_8","atlanta_3"))) for w in ws)
VAL = tuple(f"building_train_{b}/{w}" for b,ws in ((7,("atlanta_8","denver_5","fairbanks_7","phoenix_3","singapore_6")),
                                                    (8,("atlanta_1","denver_6","fairbanks_8","phoenix_4","singapore_7"))) for w in ws)
_NS = None


def namespace():
    global _NS
    if _NS is None:
        _NS = load_namespace()
    return _NS


class WeatherActor:
    """NumPy actor matching the submission at the anchor; learnable C thresholds."""
    def __init__(self, artifact):
        self.artifact = artifact
        self.base = namespace()["NumpyContextAHUActor"](artifact)
        self.__dict__.update({k:getattr(self.base,k) for k in ("feature_dim","controller_cfg","mode","enc_layers","z_w","z_b","a_w","a_b")})
        weather = artifact["mild_weather_margin"]
        self.lo = float(weather.get("t_lo_c",5))
        self.hi = float(weather.get("t_hi_c",9))
        self.factor = float(weather["factor"])
        if not (-10 <= self.lo < self.hi <= 30 and .25 <= self.factor <= 1):
            raise ValueError("Invalid learned weather parameters")

    def __call__(self, features):
        f=np.asarray(features,dtype=np.float32)
        ahu=f[:,self.feature_dim+1]>.5
        zones=~ahu
        groups=f[:,self.feature_dim].astype(np.intp)
        x=f[zones,:self.feature_dim]
        for weight,bias in self.enc_layers:
            x=np.tanh(x@weight.T+bias)
        out=np.zeros((len(f),2),dtype=np.float32)
        out[zones]=np.tanh(x@self.z_w.T+self.z_b)
        if zones.any():
            oat_k=float(f[zones][0,5])*20+295
            fraction=float(np.clip((oat_k-(273.15+self.lo))/(self.hi-self.lo),0,1))
            out[zones]*=1+fraction*(self.factor-1)
        for row in np.flatnonzero(ahu):
            rooms=x[groups[zones]==groups[row]]
            if rooms.size:
                out[row]=np.tanh(self.a_w@np.concatenate((rooms.mean(axis=0),rooms.max(axis=0)))+self.a_b)
        return out


def vector(artifact):
    return np.concatenate([np.asarray(artifact[head][part],dtype=np.float64).ravel()
                           for head in ("zone_actor","ahu_actor") for part in ("weight","bias")]+[np.zeros(3)])


def payload(anchor, theta):
    result=deepcopy(anchor)
    offset=0
    for head in ("zone_actor","ahu_actor"):
        for part in ("weight","bias"):
            shape=np.asarray(anchor[head][part]).shape
            count=int(np.prod(shape))
            result[head][part]=theta[offset:offset+count].reshape(shape).astype(np.float32).tolist()
            offset+=count
    if len(theta)!=offset+3:
        raise ValueError("Wrong joint parameter dimension")
    lo=float(np.clip(5+4*theta[-3],-5,12))
    width=float(np.clip(4*np.exp(.5*np.clip(theta[-2],-3,3)),1,12))
    initial=float(anchor["mild_weather_margin"]["factor"])
    logit=math.log((initial-.25)/(1-initial))
    factor=float(.25+.75/(1+np.exp(-np.clip(logit+.6*theta[-1],-12,12))))
    result["mild_weather_margin"]={"t_lo_c":lo,"t_hi_c":lo+width,"factor":factor}
    result.setdefault("meta",{}).update({"experiment":"Final joint CRN ES on weather-enabled PPO18-ES", "frozen_encoder":True})
    return result


def evaluate_one(task):
    artifact,scenario,steps,cache_root=task
    fingerprint=hashlib.sha256(json.dumps(artifact,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    directory=Path(cache_root)/fingerprint[:20]/scenario
    cached=directory/f"{steps}.json"
    if cached.exists():
        return scenario,json.loads(cached.read_text())
    os.chdir(SK)
    os.environ.setdefault("NUMBA_CACHE_DIR",str(ROOT/".numba-cache"))
    sys.path.insert(0,str(SK))
    from smart_buildings.evaluate import create_building_meta_data,load_hybrid_environment
    folder=SK/"smart_buildings/training_scenarios"/scenario
    env=load_hybrid_environment(folder/"config.gin")
    started=time.monotonic()
    try:
        env.metrics_path=None
        env._occupancy_normalization_constant=125.0
        meta=create_building_meta_data(env,folder)
        policy=namespace()["LockedRLV10Policy"](meta,env.action_spec())
        policy.actor=WeatherActor(artifact)
        obs,_=env.reset(seed=42)
        total=0.0
        checksum=fp=0
        maxdev=0.0
        for step in range(steps):
            action=policy.get_action(obs)
            obs,reward,end,truncated,_=env.step(action)
            if not math.isfinite(reward) or ((end or truncated) and step+1<steps):
                raise ValueError("Invalid or incomplete episode")
            total+=float(reward)
            ri=env.building.reward_info
            occupied=sum(float(z.average_occupancy) for z in ri.zone_reward_infos.values())
            checksum+=int(round(occupied))
            c=policy.controller
            released={c._room_by_tidx[idx]:bool(c._occ_released[pos]) for pos,idx in enumerate(c.all_zone_t_idxs)}
            for zid,z in ri.zone_reward_infos.items():
                if z.average_occupancy>0:
                    dev=max(0.0,z.heating_setpoint_temperature-z.zone_air_temperature,z.zone_air_temperature-z.cooling_setpoint_temperature)
                    maxdev=max(maxdev,dev)
                    fp+=int(occupied>0 and c._occ_leaving and released.get(zid,False))
        row={"score":abs(total)/steps,"total_reward":total,"total_steps":steps,"fp":fp,"max_dev_k":maxdev,
             "occ_checksum":checksum,"seconds":time.monotonic()-started,"actor_fingerprint":fingerprint}
        save(cached,row)
        return scenario,row
    finally:
        env.close()


def evaluate(pool,artifact,scenarios,steps,out):
    futures=[pool.submit(evaluate_one,(artifact,sc,steps,str(out/"eval_cache"))) for sc in scenarios]
    return dict(f.result() for f in as_completed(futures))


def metrics(rows,baseline):
    if set(rows)!=set(baseline) or any(rows[s]["occ_checksum"]!=baseline[s]["occ_checksum"] for s in rows):
        raise ValueError("CRN occupancy checksums differ")
    value=mean(r["score"] for r in rows.values())
    reference=mean(r["score"] for r in baseline.values())
    extra_fp=sum(max(0,r["fp"]-baseline[s]["fp"]) for s,r in rows.items())
    maxdev_penalty=sum(max(0,r["max_dev_k"]-baseline[s]["max_dev_k"]-.25) for s,r in rows.items())
    regression=sum(max(0,r["score"]/max(baseline[s]["score"],1e-9)-1.005) for s,r in rows.items())
    objective=value/max(reference,1e-9)+.01*extra_fp+.02*maxdev_penalty+.1*regression
    return {"objective":objective,"mean_score":value,"change_pct":100*(value/max(reference,1e-9)-1),
            "extra_fp":extra_fp,"maxdev_excess":maxdev_penalty,
            "worst_regression_pct":max(100*(r["score"]/max(baseline[s]["score"],1e-9)-1) for s,r in rows.items())}


def smoke():
    from tempfile import TemporaryDirectory
    anchor=json.loads((HERE/"frozen_59570854/actor.json").read_text())
    theta=vector(anchor)
    candidate=payload(anchor,theta)
    assert len(theta)==391
    rng=np.random.default_rng(19)
    for oat in (-30,5,7,9,30):
        features=rng.normal(size=(10,14)).astype(np.float32)
        features[:,12]=np.array([0,0,0,0,1,1,1,1,0,1])
        features[:,13]=0;features[-2:,13]=1
        features[:,5]=(oat+273.15-295)/20
        np.testing.assert_array_equal(namespace()["NumpyContextAHUActor"](anchor)(features),WeatherActor(candidate)(features))
    modified=theta.copy();modified[-3:]=[.3,-.2,.4]
    assert payload(anchor,modified)["mild_weather_margin"]!=candidate["mild_weather_margin"]
    os.chdir(SK)
    sys.path.insert(0,str(SK))
    from smart_buildings.evaluate import create_building_meta_data,load_hybrid_environment
    rows=[]
    for scenario in ("building_train_1/fairbanks_1","building_train_1/phoenix_5"):
        folder=SK/"smart_buildings/training_scenarios"/scenario
        env=load_hybrid_environment(folder/"config.gin")
        try:
            env.metrics_path=None;env._occupancy_normalization_constant=125.0
            meta=create_building_meta_data(env,folder);spec=env.action_spec()
            old=namespace()["LockedRLV10Policy"](meta,spec)
            new=namespace()["LockedRLV10Policy"](meta,spec);new.actor=WeatherActor(candidate)
            obs,_=env.reset(seed=42)
            for _ in range(384):
                actual=new.get_action(obs);expected=old.get_action(obs)
                for k in actual:np.testing.assert_array_equal(actual[k],expected[k])
                obs,reward,end,truncated,_=env.step(actual)
                assert math.isfinite(reward) and not end and not truncated
            rows.append({"scenario":scenario,"steps":384,"exact_action_parity":True})
        finally:env.close()
    save(HERE/"joint_smoke.json",{"status":"passed","joint_dimensions":391,"synthetic_oat_cases":5,"simulators":rows})
    print("Joint weather implementation: exact anchor parity, 391 parameters, 768 simulator steps passed.",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--out",type=Path,default=HERE/"cloud_results")
    p.add_argument("--iterations",type=int,default=8)
    p.add_argument("--pairs",type=int,default=2)
    p.add_argument("--steps",type=int,default=1728)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--train-hours",type=float,default=6.4)
    p.add_argument("--total-hours",type=float,default=10.8)
    args=p.parse_args()
    if args.smoke:return smoke()
    start=time.monotonic();out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
    anchor=json.loads((HERE/"frozen_59570854/actor.json").read_text())
    theta0=vector(anchor);theta=theta0.copy();scale=np.ones(len(theta));scale[-3:]=12
    rng=np.random.default_rng(59570854)
    m=np.zeros_like(theta);v=np.zeros_like(theta)
    contract={"single_experiment":True,"joint_dimensions":391,"encoder_frozen":True,
              "initial_submission":59570854,"initial_actor_sha256":sha(HERE/"frozen_59570854/actor.json"),
              "train_scenarios":TRAIN,"selection_scenarios":DEV,"confirmation_scenarios":VAL,
              "selection":"DEV-10 2880 only; baseline retained unless DEV mean improves >=0.05%, extra FP=0, worst scenario regression<=0.5%, maxDev increase<=0.25K per scenario.",
              "confirmation":"One DEV-selected candidate versus baseline on Val-Full 8640. No Hold-out/Stress read.",
              "bounds":{"t_lo_c":[-5,12],"transition_width_c":[1,12],"factor":[.25,1]},
              "settings":vars(args)|{"out":str(out)},"created_at":time.time()}
    save(out/"contract.json",contract)
    candidates={"baseline":deepcopy(anchor)}
    save(out/"baseline.json",anchor)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        base=evaluate(pool,anchor,TRAIN,args.steps,out)
        initial=metrics(base,base)
        best=initial["objective"]
        batch_seconds=time.monotonic()-start
        print(f"BASELINE calibrated: {batch_seconds:.1f}s per {len(TRAIN)} scenarios; mean={initial['mean_score']:.8f}",flush=True)
        for iteration in range(1,args.iterations+1):
            # Reserve enough time for DEV selection and Val confirmation, instead of overrunning Kaggle's 12h cap.
            expected=(args.pairs*2+1)*batch_seconds
            if time.monotonic()-start+expected>args.train_hours*3600:break
            f=(iteration-1)/max(args.iterations-1,1)
            sigma=.018*(1-f)+.007*f
            gradient=np.zeros_like(theta);logs=[]
            itstart=time.monotonic()
            for pair in range(args.pairs):
                epsilon=rng.standard_normal(len(theta))
                plus=payload(anchor,theta+sigma*scale*epsilon)
                minus=payload(anchor,theta-sigma*scale*epsilon)
                rp=evaluate(pool,plus,TRAIN,args.steps,out)
                rm=evaluate(pool,minus,TRAIN,args.steps,out)
                mp=metrics(rp,base);mm=metrics(rm,base)
                difference=mm["objective"]-mp["objective"]
                gradient+=difference*epsilon
                logs.append({"pair":pair,"plus":mp,"minus":mm,"difference":difference})
            normalization=max(mean(abs(r["difference"]) for r in logs),1e-7)
            gradient=gradient/(2*args.pairs*normalization)-.003*(theta-theta0)/scale
            gradient*=min(1,5/max(float(np.linalg.norm(gradient)),1e-9))
            m=.9*m+.1*gradient;v=.999*v+.001*gradient**2
            theta+=.005*(1-.5*f)*scale*(m/(1-.9**iteration))/(np.sqrt(v/(1-.999**iteration))+1e-8)
            # Keep search local to the proven actor; weather coefficients have their own bounded transform.
            theta[:-3]=np.clip(theta[:-3],theta0[:-3]-.10,theta0[:-3]+.10)
            theta[-3:]=np.clip(theta[-3:],-2,2)
            center=payload(anchor,theta)
            rc=evaluate(pool,center,TRAIN,args.steps,out)
            mc=metrics(rc,base)
            save(out/f"center_{iteration:03d}.json",center)
            if mc["objective"]<best:
                best=mc["objective"];candidates["best_center"]=deepcopy(center)
                save(out/"best_center.json",center)
            # At most the last and the best training center enter DEV-10 selection.
            candidates["last_center"]=center
            row={"iteration":iteration,"sigma":sigma,"center":mc,"weather":center["mild_weather_margin"],
                 "pairs":logs,"elapsed_seconds":time.monotonic()-start}
            with (out/"history.jsonl").open("a",encoding="utf-8") as stream:stream.write(json.dumps(row)+"\n")
            batch_seconds=(time.monotonic()-itstart)/(2*args.pairs+1)
            print(json.dumps({"iteration":iteration,"metrics":mc,"weather":center["mild_weather_margin"],"elapsed_h":(time.monotonic()-start)/3600}),flush=True)
        dev_reference=evaluate(pool,anchor,DEV,2880,out)
        reports={"baseline":{"metrics":metrics(dev_reference,dev_reference),"scenarios":dev_reference}}
        selected="baseline";selected_score=reports["baseline"]["metrics"]["mean_score"]
        for name,artifact in candidates.items():
            if name=="baseline":continue
            if time.monotonic()-start>args.total_hours*3600-2*3600:break
            result=evaluate(pool,artifact,DEV,2880,out);report=metrics(result,dev_reference)
            reports[name]={"metrics":report,"scenarios":result}
            save(out/f"{name}.json",artifact)
            if report["change_pct"]<=-.05 and report["extra_fp"]==0 and report["worst_regression_pct"]<=.5 and report["maxdev_excess"]==0 and report["mean_score"]<selected_score:
                selected=name;selected_score=report["mean_score"]
        save(out/"dev_selection.json",{"selected":selected,"reports":reports})
        final=candidates[selected]
        save(out/"selected_actor.json",final)
        validation=None
        if selected!="baseline" and time.monotonic()-start<args.total_hours*3600-1.5*3600:
            vb=evaluate(pool,anchor,VAL,8640,out)
            vc=evaluate(pool,final,VAL,8640,out)
            vm=metrics(vc,vb)
            validation={"baseline":vb,"candidate":vc,"metrics":vm,
                        "confirmed":vm["change_pct"]<=-.05 and vm["extra_fp"]==0 and vm["worst_regression_pct"]<=.5 and vm["maxdev_excess"]==0}
            save(out/"val_full.json",validation)
        summary={"selected_on_dev":selected,"weather":final.get("mild_weather_margin"),
                 "val_confirmed":bool(validation and validation["confirmed"]),
                 "elapsed_hours":(time.monotonic()-start)/3600,
                 "next_action":"Package and verify only if validation confirmed; otherwise retain submission 59570854.",
                 "competition_submission_performed":False}
        save(out/"summary.json",summary);print(json.dumps(summary,indent=2),flush=True)


if __name__=="__main__":main()
