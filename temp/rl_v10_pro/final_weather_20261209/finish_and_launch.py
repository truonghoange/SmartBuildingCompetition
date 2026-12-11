"""Complete audit reporting, then launch at most one hash-reviewed cloud job.

Only runs once completed audit data exists. No competition submission/selection.
"""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--launch",action="store_true")
    args=p.parse_args()
    assert json.loads((HERE/"audit_score_verification.json").read_text())["status"]=="passed"
    aggregate=json.loads((HERE/"audit_both.json").read_text())
    assert aggregate["holdout"]["weather"]["n"]==10 and aggregate["holdout"]["weather"]["steps"]==8640
    assert aggregate["stress"]["weather"]["n"]==7 and aggregate["stress"]["weather"]["steps"]==2880
    subprocess.run([sys.executable,str(HERE/"summarize_audit.py")],check=True,cwd=ROOT)
    critical=json.loads((HERE/"critical_loss.json").read_text())
    assert json.loads((HERE/"joint_smoke.json").read_text())["status"]=="passed"
    assert json.loads((HERE/"pool_smoke.json").read_text())["status"]=="passed"
    assert json.loads((HERE/"pool_smoke.json").read_text())["fresh_simulator_replay_exact"]
    # A mechanism-based opportunity gate, not a claim that remaining energy is all avoidable.
    energy_share=max(r["energy_carbon_share"] for r in critical.values())
    active_weather=sum(row.get("occupied_ec",0) for r in critical.values() for key,row in r["bins"].items()
                       if key.startswith("weather/") and key!="weather/below_5C")
    late_cycle=[]
    for split in ("holdout","stress"):
        for path in (HERE/"audit"/split).glob("*/*/weather/summary.json"):
            row=json.loads(path.read_text())
            late_cycle.extend(dict(event,split=split,scenario=f"{row['building']}/{row['scenario']}")
                              for event in row["worst_steps"] if event["step"]>1728
                              and event["phase"]=="occupied_morning" and event["max_dev_k"]>.5)
    late_cycle.sort(key=lambda event:event["comfort"],reverse=True)
    prior_config=HERE.parent/"kaggle_out_runC/ppo18_es_boost/config.json"
    assert json.loads(prior_config.read_text())["es_steps"]==1728
    decision={"created_at":datetime.now().astimezone().isoformat(),"initial_submission":59570854,
              "headroom_supported":energy_share>.5 and active_weather>0 and bool(late_cycle),
              "energy_carbon_share_max":energy_share,"occupied_ec_in_weather_active_bins":active_weather,
              "late_cycle_morning_events":late_cycle[:5],
              "prior_es_config_sha256":hashlib.sha256(prior_config.read_bytes()).hexdigest(),
              "rationale":"Prior Run C used 1728 ES steps and weather was added afterward. Audit shows remaining E+C, active weather exposure, and morning comfort failures beyond that training horizon. Joint weather/heads coadaptation on 2880-step DEV episodes is a concrete hypothesis. DEV pool/parity checks passed.",
              "experiment":"Joint CRN ES: frozen encoder/physics, 388 heads + 3 weather coefficients; DEV-only selection.",
              "not_claimed":"Remaining energy/comfort loss is not all proven reducible; capacity limits may remain. No assertion of improved public LB.",
              "launch_requested":args.launch}
    (HERE/"cloud_gate.json").write_text(json.dumps(decision,indent=2),encoding="utf-8")
    print(json.dumps(decision,indent=2),flush=True)
    if not args.launch or not decision["headroom_supported"]:return
    receipt=HERE/"cloud_launch.json"
    if receipt.exists():
        print("Existing cloud receipt; refusing a second push.",flush=True);return
    review=json.loads((HERE/"cloud_notebook_review.json").read_text())
    notebook=ROOT/review["notebook"]
    actual=hashlib.sha256(notebook.read_bytes()).hexdigest()
    assert actual==review["notebook_sha256"]
    metadata_path=notebook.parent/"kernel-metadata.json"
    metadata=json.loads(metadata_path.read_text())
    assert metadata["id"]==review["kernel"] and metadata["code_file"]==notebook.name
    assert metadata["is_private"] is True and metadata["enable_gpu"] is False
    body={"created_at":datetime.now().astimezone().isoformat(),"kernel":review["kernel"],
          "notebook_sha256":actual,"metadata_sha256":hashlib.sha256(metadata_path.read_bytes()).hexdigest(),
          "status":"push_attempt_started","push_attempts":1,
          "competition_submission_performed":False}
    receipt.write_text(json.dumps(body,indent=2),encoding="utf-8")
    result=subprocess.run([sys.executable,"-m","kaggle.cli","kernels","push","-p",str(notebook.parent)],
                          capture_output=True,text=True,encoding="utf-8",cwd=ROOT)
    (HERE/"kaggle_push.log").write_text(result.stdout+result.stderr,encoding="utf-8")
    match=re.search(r"Kernel version (\d+) successfully pushed",result.stdout)
    body.update(status="uploaded" if result.returncode==0 and match else "push_failed",returncode=result.returncode,
                version=int(match.group(1)) if match else None)
    receipt.write_text(json.dumps(body,indent=2),encoding="utf-8")
    if body["status"]!="uploaded":raise RuntimeError("Cloud push failed; inspect receipt before any retry")
    status=subprocess.run([sys.executable,"-m","kaggle.cli","kernels","status",f"{review['kernel']}/{body['version']}"],
                          capture_output=True,text=True,encoding="utf-8")
    body["verified_kernel_status"]=status.stdout.strip()
    receipt.write_text(json.dumps(body,indent=2),encoding="utf-8")
    print(json.dumps(body,indent=2),flush=True)


if __name__=="__main__":main()
