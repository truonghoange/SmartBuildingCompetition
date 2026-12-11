"""Prepare one reviewable private Kaggle training notebook; does not push it."""
import base64
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import zlib

import nbformat

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]


BOOTSTRAP='''import base64, hashlib, importlib.util, json, os, shutil
from importlib.metadata import version as package_version
from pathlib import Path
import subprocess, sys, zlib

workspace=Path('/tmp/smart-buildings-final-weather-joint')
workspace.mkdir(parents=True,exist_ok=True)
kit=workspace/'starter-kit'
if not kit.exists():
    subprocess.run(['git','init','-q',str(kit)],check=True)
    subprocess.run(['git','-C',str(kit),'fetch','--depth','1',starter_url,starter_commit],check=True)
    subprocess.run(['git','-C',str(kit),'checkout','-q','FETCH_HEAD'],check=True)
assert subprocess.check_output(['git','-C',str(kit),'rev-parse','HEAD'],text=True).strip()==starter_commit
dependencies={'gin':'gin-config==0.5.0','gymnasium':'gymnasium==1.2.0','holidays':'holidays==0.95','importlib_resources':'importlib_resources'}
missing=[package for module,package in dependencies.items() if importlib.util.find_spec(module) is None]
if missing:subprocess.run([sys.executable,'-m','pip','install','-q',*missing],check=True)
files=json.loads(zlib.decompress(base64.b64decode(bundle_b64)))
for name,encoded in files.items():
    content=base64.b64decode(encoded)
    assert hashlib.sha256(content).hexdigest()==file_hashes[name]
    target=workspace/name
    target.parent.mkdir(parents=True,exist_ok=True)
    target.write_bytes(content)
run_dir=Path('/kaggle/working/final_weather_joint_es')
run_dir.mkdir(exist_ok=True)
env=os.environ.copy()
env['PYTHONIOENCODING']='utf-8'
env['PYTHONUNBUFFERED']='1'
env['NUMBA_CACHE_DIR']=str(workspace/'.numba-cache')
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):env[key]='1'
script=workspace/'temp/rl_v10_pro/final_weather_20261209/joint_es_weather.py'
(run_dir/'provenance.json').write_text(json.dumps({'starter_commit':starter_commit,'file_hashes':file_hashes,'initial_submission':59570854,
    'python':sys.version,'packages':{name:package_version(name) for name in ('numpy','numba','scipy','pandas','gymnasium','gin-config')}},indent=2))
print('Verified pinned source bundle; CPUs:',os.cpu_count(),flush=True)
'''

RUN='''# This notebook is the single authorized final cloud experiment. It does not submit to the competition.
subprocess.run([sys.executable,'-u',str(script),'--smoke'],cwd=workspace,env=env,check=True)
shutil.copy2(script.parent/'joint_smoke.json',run_dir/'joint_smoke.json')
command=[sys.executable,'-u',str(script),'--out',str(run_dir),'--iterations','6','--pairs','2',
         '--steps','2880','--workers','4','--train-hours','6.0','--total-hours','10.8']
print('Training:',command,flush=True)
subprocess.run(command,cwd=workspace,env=env,check=True,timeout=int(11.4*3600))
summary=json.loads((run_dir/'summary.json').read_text())
if summary['val_confirmed']:
    packager=script.with_name('package_final.py')
    subprocess.run([sys.executable,str(packager),'--results',str(run_dir)],cwd=workspace,env=env,check=True)
'''

REPORT='''summary_path=run_dir/'summary.json'
if summary_path.exists():print(summary_path.read_text())
print('Artifacts:',sorted(p.name for p in run_dir.iterdir()))
print('The original 0.00916 submission remains selected unless a verified improvement is confirmed.')
'''


def main():
    passed=json.loads((HERE/'joint_smoke.json').read_text())
    assert passed['status']=='passed'
    names=['audit_weather.py','joint_es_weather.py','package_final.py','frozen_59570854/submission.ipynb','frozen_59570854/actor.json','frozen_59570854/submission_record.json']
    bundle={};hashes={}
    for name in names:
        path=HERE/name
        key=path.relative_to(ROOT).as_posix()
        bundle[key]=base64.b64encode(path.read_bytes()).decode()
        hashes[key]=hashlib.sha256(path.read_bytes()).hexdigest()
    encoded=base64.b64encode(zlib.compress(json.dumps(bundle).encode(),9)).decode()
    commit=subprocess.check_output(['git','-C',str(ROOT/'starter-kit'),'rev-parse','HEAD'],text=True).strip()
    pinned=f"starter_url={'https://github.com/smart-buildings-2026/starter-kit.git'!r}\nstarter_commit={commit!r}\nfile_hashes={hashes!r}\nbundle_b64={encoded!r}\n"
    nb=nbformat.v4.new_notebook(cells=[nbformat.v4.new_markdown_cell(
        '# Final Cloud RL: joint CRN ES on weather-enabled PPO18-ES\n\n'
        'One experiment initialized from submission **59570854 (0.00916)**. Frozen encoder and physics; '
        'optimize **388 head weights + 3 weather parameters**. Six DEV training scenarios span both buildings and all five climates. '
        'Select on DEV-10 only, confirm once on Val-Full. Hold-out/Stress are excluded. '
        'No automatic competition submission; retain the anchor unless the recorded gates pass.'),
        nbformat.v4.new_code_cell(pinned+BOOTSTRAP),nbformat.v4.new_code_cell(RUN),nbformat.v4.new_code_cell(REPORT)],
        metadata={'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'}})
    nbformat.validate(nb)
    for c in nb.cells:
        if c.cell_type=='code':compile(c.source,'<Final Cloud RL>','exec')
    upload=HERE/'kaggle_upload';upload.mkdir(exist_ok=True)
    path=upload/'train_final_weather_joint_es.ipynb';nbformat.write(nb,path)
    metadata={'id':'truonghoangeee/smart-buildings-final-weather-joint-es','title':'Smart Buildings Final Weather Joint ES',
              'code_file':path.name,'language':'python','kernel_type':'notebook','is_private':True,
              'enable_gpu':False,'enable_internet':True,'dataset_sources':[],'competition_sources':[],'kernel_sources':[]}
    (upload/'kernel-metadata.json').write_text(json.dumps(metadata,indent=2))
    review={'notebook':str(path.relative_to(ROOT)),'notebook_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
            'kernel':metadata['id'],'starter_commit':commit,'file_hashes':hashes,'push_performed':False}
    (HERE/'cloud_notebook_review.json').write_text(json.dumps(review,indent=2))
    print(json.dumps({k:v for k,v in review.items() if k!='file_hashes'},indent=2))


if __name__=='__main__':main()
