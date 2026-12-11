"""Aggregate custom splits without requiring shipped reference-baseline files.

The starter scorer needs four reference returns even though none enter its
metric. Those returns do not exist for our custom building-4/5 or Stress split.
Independently re-sum the recorded step rewards and apply its stated metric.
Stress uses its declared 2880-step horizon and is not a 30-day LB estimate.
"""
import csv
import gzip
import json
import math
from pathlib import Path
from statistics import mean

from audit_weather import HERE, SK, save, sha, splits


def main():
    aggregate={};verification=[]
    for split in ("holdout","stress"):
        cases,steps=splits(split)
        records={kind:{} for kind in ("weather","es_only")}
        for root,building,weather in cases:
            scenario=f"{building}/{weather}"
            for kind in records:
                folder=HERE/"audit"/split/building/weather/kind
                summary=json.loads((folder/"summary.json").read_text())
                assert summary["total_steps"]==steps
                fp=summary["fingerprint"]
                assert fp["actor_sha256"]==sha(HERE/"frozen_59570854/actor.json")
                assert fp["notebook_sha256"]==sha(HERE/"frozen_59570854/submission.ipynb")
                assert fp["evaluator_sha256"]==sha(HERE/"audit_weather.py")
                assert fp["config_sha256"]==sha(Path(root)/building/weather/"config.gin")
                rewards=[];comfort=[];energy=[];carbon=[];checksum=0
                with gzip.open(folder/"steps.csv.gz","rt",encoding="utf-8") as stream:
                    for row in csv.DictReader(stream):
                        assert int(row["step"])==len(rewards)+1
                        rewards.append(float(row["reward"]))
                        comfort.append(float(row["comfort"]))
                        energy.append(float(row["energy"]))
                        carbon.append(float(row["carbon"]))
                        checksum+=int(round(float(row["occupancy"])))
                assert len(rewards)==steps
                assert checksum==summary["occ_checksum"]
                total=math.fsum(rewards)
                assert math.isclose(total,summary["total_reward"],rel_tol=1e-11,abs_tol=1e-9)
                direct=abs(total)/steps
                assert math.isclose(direct,summary["score"],rel_tol=1e-11,abs_tol=1e-12)
                decomposition=(math.fsum(comfort)+math.fsum(energy)+math.fsum(carbon))/steps
                assert abs(direct-decomposition)<2e-6
                records[kind][scenario]=summary
                verification.append({"split":split,"kind":kind,"scenario":scenario,"steps":steps,
                    "csv_score":direct,"summary_score":summary["score"],
                    "decomposition_error":abs(direct-decomposition),"checksum":checksum})
            assert records["weather"][scenario]["occ_checksum"]==records["es_only"][scenario]["occ_checksum"]
        aggregate[split]={}
        for kind,rows in records.items():
            aggregate[split][kind]={"mean_score":mean(r["score"] for r in rows.values()),
                "n":len(rows),"steps":steps,"fp":sum(r["fp"] for r in rows.values()),
                "max_dev_k":max(r["max_dev_k"] for r in rows.values()),
                "components":{key:mean(r["components_per_step"][key] for r in rows.values())
                              for key in next(iter(rows.values()))["components_per_step"]},
                "scores":{scenario:r["score"] for scenario,r in rows.items()}}
        weather=aggregate[split]["weather"];base=aggregate[split]["es_only"]
        weather["change_vs_es_only_pct"]=100*(weather["mean_score"]/base["mean_score"]-1)
        weather["wins_vs_es_only"]=sum(records["weather"][s]["score"]<r["score"] for s,r in records["es_only"].items())
    save(HERE/"audit_score_verification.json",{"status":"passed",
        "scorer_source_sha256":sha(SK/"score_leaderboard.py"),
        "metric":"mean_scenario(abs(sum_step_reward)/declared_steps)",
        "holdout_lb_horizon":8640,"stress_proxy_horizon":2880,
        "csv_rollouts_verified":len(verification),"records":verification})
    save(HERE/"audit_both.json",aggregate)
    print(json.dumps(aggregate,indent=2))


if __name__=="__main__":main()
