"""Publish one inference trial and submit once; no training or promotion."""
import argparse
from datetime import datetime
import hashlib
import json
import re
import subprocess
import sys

from audit_weather import HERE, save, sha

TARGET=HERE/"kaggle_submission_trial"
RECEIPT=TARGET/"submission_record.json"
MESSAGE="Trial: joint weather ES center3; DEV +0.0127%, +6 FP; Val-Full not run; baseline 59570854"


def now():return datetime.now().astimezone().isoformat()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("push","submit","status"))
    args=p.parse_args()
    verification=json.loads((TARGET/"trial_verification.json").read_text())
    metadata=json.loads((TARGET/"kernel-metadata.json").read_text())
    path=TARGET/metadata["code_file"]
    assert verification["status"]=="passed" and verification["trial_authorized_by_user"]
    assert sha(path)==verification["notebook_sha256"]
    assert metadata["is_private"] is True and metadata["enable_internet"] is False
    assert metadata["id"]=="truonghoangeee/smart-buildings-v10-joint-weather-es-trial"
    if args.action=="push":
        if RECEIPT.exists():raise RuntimeError("Receipt exists: inspect it instead of pushing twice")
        receipt={"created_at":now(),"competition":"neurips-2026-smart-buildings",
            "kernel_ref":metadata["id"],"notebook_sha256":sha(path),
            "actor_sha256":verification["actor_sha256"],"actor_fingerprint":verification["actor_fingerprint"],
            "experimental_trial":True,"promotion_gate_passed":False,"val_full_run":False,
            "dev_metrics":verification["dev_metrics"],"weather":verification["weather"],
            "push_attempts":1,"status":"push_attempt_started","description":MESSAGE,
            "competition_submission_performed":False}
        save(RECEIPT,receipt)
        result=subprocess.run([sys.executable,"-m","kaggle.cli","kernels","push","-p",str(TARGET)],capture_output=True,text=True,encoding="utf-8")
        (TARGET/"kaggle_push.log").write_text(result.stdout+result.stderr,encoding="utf-8")
        match=re.search(r"Kernel version (\d+) successfully pushed",result.stdout)
        receipt.update(status="uploaded" if result.returncode==0 and match else "push_failed",
                       kernel_version=int(match.group(1)) if match else None)
        save(RECEIPT,receipt)
        assert receipt["status"]=="uploaded",result.stdout+result.stderr
        print(json.dumps(receipt,indent=2));return
    receipt=json.loads(RECEIPT.read_text())
    from kaggle import api
    if args.action=="submit":
        if receipt.get("submission_attempt_started"):
            raise RuntimeError("Submission already attempted: read status; do not submit twice")
        kernel=receipt["kernel_ref"]+"/"+str(receipt["kernel_version"])
        status=subprocess.check_output([sys.executable,"-m","kaggle.cli","kernels","status",kernel],text=True,encoding="utf-8")
        assert "KernelWorkerStatus.COMPLETE" in status,status
        receipt.update(submission_attempt_started=now(),submission_attempts=1,kernel_status=status.strip())
        save(RECEIPT,receipt)
        response=api.competition_submit_code(file_name="submission.parquet",message=MESSAGE,
                 competition=receipt["competition"],kernel=receipt["kernel_ref"],
                 kernel_version=receipt["kernel_version"],quiet=True)
        assert response.ref>0,response.message
        receipt.update(submission_ref=response.ref,submit_message=response.message,
                       competition_submission_performed=True,submitted_at=now(),status="submitted")
        save(RECEIPT,receipt)
    if receipt.get("submission_ref"):
        result=api.get_submission(receipt["submission_ref"])
        receipt.update(status=result.status.name,public_score=result.public_score,
                       error_description=result.error_description,status_checked_at=now())
        if receipt["status"]=="COMPLETE" and result.public_score is not None and str(result.public_score).strip():
            try:receipt["change_vs_00916_pct"]=100*(float(result.public_score)/.00916-1)
            except ValueError:pass
    else:
        receipt["kernel_status"]=subprocess.check_output([sys.executable,"-m","kaggle.cli","kernels","status",
             receipt["kernel_ref"]+"/"+str(receipt["kernel_version"])],text=True,encoding="utf-8").strip()
    save(RECEIPT,receipt)
    print(json.dumps(receipt,indent=2))


if __name__=="__main__":main()
