"""Resume immutable audit jobs, then verify custom-split scores independently."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import subprocess
import sys

from audit_weather import HERE, ROOT, freeze, run_job, splits


def main():
    freeze()
    jobs=[]
    for split in ("holdout","stress"):
        cases,steps=splits(split)
        jobs.extend((split,root,b,w,steps,kind) for root,b,w in cases for kind in ("weather","es_only"))
    with ProcessPoolExecutor(max_workers=8) as pool:
        pending=[pool.submit(run_job,job) for job in jobs]
        for n,future in enumerate(as_completed(pending),1):
            split,kind,scenario,result=future.result()
            print(f"Verified/completed {n}/{len(jobs)}: {split} {kind} {scenario} {result['score']:.9f}",flush=True)
    subprocess.run([sys.executable,str(HERE/"complete_audit.py")],cwd=ROOT,check=True)
    subprocess.run([sys.executable,str(HERE/"summarize_audit.py")],cwd=ROOT,check=True)


if __name__=="__main__":main()
