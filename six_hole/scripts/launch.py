#!/usr/bin/env python3
"""Standalone six-hole HR source-pruned candidate. No training or historical dependencies."""
import argparse, fcntl, hashlib, json, os, pathlib, random, subprocess, sys, time
from datetime import datetime, timezone
from pathlib import Path
from audit import audit_case, P

R=Path(__file__).resolve().parents[1]
C=json.loads((R/'configs/inference.json').read_text())
M=json.loads((R/'environment/host_image_metadata.json').read_text())
IMAGE_ID=json.JSONDecoder().raw_decode(M['image_inspect']['stdout'])[0]
DGX_LOCK=Path('/home/dgx/projects/FR3_V2_Phase1A_ActivePerception_20261122/runs/FR3_V2_FreshStage1_20261201/longtrain/.formal.lock')
def require(ok,msg):
    if not ok:raise RuntimeError(msg)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def verify():
    require(not sys.flags.optimize,'ASSERTIONS_REQUIRED')
    rows=[l.split('  ',1) for l in (R/'SHA256SUMS').read_text().splitlines()]
    for h,n in rows:require((R/n).is_file() and sha(R/n)==h,'SOURCE_DRIFT '+n)
    require(sha(R/'checkpoints/E_100734.pt')==P['parent']['sha256'],'CHECKPOINT_DRIFT')
    print(f'SIX_STATIC_HASH_CHECK {len(rows)}/{len(rows)}; not a runtime test',flush=True)
def idle():
    s=subprocess.check_output(['docker','ps','--format','{{.Image}} {{.Names}}'],text=True)
    require(not any('isaac-lab' in x.lower() or 'fr3formal' in x.lower() for x in s.splitlines()),'OTHER_ISAAC_RUNNING '+s)
def check():
    require(sys.version_info>=(3,11),'PYTHON_3_11_REQUIRED')
    image=subprocess.check_output(['docker','image','inspect','--format','{{.Id}}',C['image']],text=True).strip()
    require(image==IMAGE_ID,'IMAGE_DRIFT '+image)
    print('SIX_HOST_CHECK_PASS; NumPy comes from the pinned container; GPU container/assets/physics not tested',flush=True)
def expected_scene(seed,target):
    # Run the unchanged randomization function in the pinned image's Python.
    # This CPU-only audit subprocess has no simulation, GPU, or network access.
    geometry=R/'fr3_insert/robotics/src/fr3_sim/geometry.py'
    script='''set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
for candidate in /workspace/isaaclab/_isaac_sim/python.sh /workspace/IsaacLab/_isaac_sim/python.sh /isaac-sim/python.sh; do
    if [[ -f "$candidate" ]]; then PY="$candidate"; break; fi
done
: "${PY:?Isaac Sim Python not found}"
"$PY" - "$1" <<'PYCODE'
import json, runpy, sys
g=runpy.run_path('/fr3_audit/geometry.py')['sample_episode'](int(sys.argv[1]))
print('SIX_EXPECTED_JSON '+json.dumps(g,allow_nan=False))
PYCODE
'''
    args=['docker','run','--rm','--network','none','--entrypoint','bash',
          '-e','NVIDIA_VISIBLE_DEVICES=void',
          '-v',f'{geometry}:/fr3_audit/geometry.py:ro',
          IMAGE_ID,'-lc',script,'fr3-audit',str(seed)]
    p=subprocess.run(args,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    require(p.returncode==0,'SIX_RANDOMIZATION_AUDIT_HELPER_FAILED '+p.stdout[-4000:])
    rows=[x[len('SIX_EXPECTED_JSON '):] for x in p.stdout.splitlines() if x.startswith('SIX_EXPECTED_JSON ')]
    require(len(rows)==1,'SIX_RANDOMIZATION_AUDIT_OUTPUT_INVALID '+p.stdout[-4000:])
    g=json.loads(rows[0])
    require(g['seed']==seed,'SIX_RANDOMIZATION_AUDIT_SEED_DRIFT')
    print('SIX_RANDOMIZATION_AUDIT_READY seed='+str(seed),flush=True)
    return dict(seed=seed,target_id=target,array_center_world_m=g['hole_center_world_m'],mount_xy_in_link8_m=g['mount_xy_in_link8_m'],mount_roll_pitch_deg=g['mount_roll_pitch_deg'])
def command(seed,target,dest,cache):
    env=dict(FR3_MODE='eval',FR3_COURSE='fixed_home',FR3_ABLATION_VARIANT='E',FR3_SIX_TARGET_ID=str(target),FR3_SCENE_SEED=str(seed),FR3_CHECKPOINT='/eno/train/weights/E_100734.pt',FR3_OUTPUT='/eno/train/output/run/report.json')
    cmd=['docker','run','--rm','--name','fr3formal_six_hr_'+str(os.getpid()),'--gpus','all','--ipc=host','--network','host','--entrypoint','bash','-e','ACCEPT_EULA=Y','-e','PRIVACY_CONSENT=Y']
    for k,v in env.items():cmd+=['-e',f'{k}={v}']
    mounts=[(R/'fr3_insert/control','/eno/train/src','ro'),(R/'fr3_insert/simulation','/eno/formal','ro'),(R/'fr3_insert/robotics','/eno/project','ro'),(R/'fr3_insert/array','/eno/train/hr','ro'),(R/'checkpoints','/eno/train/weights','ro'),(dest,'/eno/train/output/run','rw')]
    for a,b in [('root_ov','/root/.cache/ov'),('root_kit_data','/root/.local/share/ov/data'),('isaacsim_cache','/isaac-sim/.cache'),('isaacsim_data','/isaac-sim/.local/share/ov/data')]:mounts.append((cache/a,b,'rw'))
    for a,b,mode in mounts:cmd+=['-v',f'{a}:{b}:{mode}']
    script='set -euo pipefail; export PYTHONDONTWRITEBYTECODE=1; export PYTHONPATH=/eno/train/hr:/eno/train/src:/eno/formal/src:/eno/project/src; if [[ -f /workspace/isaaclab/isaaclab.sh ]];then LAB=/workspace/isaaclab/isaaclab.sh;elif [[ -f /workspace/IsaacLab/isaaclab.sh ]];then LAB=/workspace/IsaacLab/isaaclab.sh;else exit 4;fi; "$LAB" -p /eno/formal/generated/env.py --headless --enable_cameras --mode formal-phase1a --wrist-view-preset compact_up20 --gravity-ff off --seed "$FR3_SCENE_SEED" --steps 4300 --output "$FR3_OUTPUT"'
    return cmd+[IMAGE_ID,'-lc',script]
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('mode',nargs='?',default='smoke',choices=['verify','check','smoke','infer'])
    ap.add_argument('--seed',type=int);ap.add_argument('--target',type=int,choices=range(1,7))
    ap.add_argument('--dry-run',action='store_true')
    ap.add_argument('--lock',type=Path);ap.add_argument('--cache-root',type=Path,default=R/'.isaacsim_cache')
    a=ap.parse_args();verify()
    if a.mode=='verify':return
    if a.mode=='check':check();return
    if a.mode=='smoke':
        require(a.seed is None and a.target is None,'SMOKE_FIXED_REPLAY; use infer to specify seed/target')
        seed=C['smoke_seed'];target=C['smoke_target_id']
    else:
        seed=a.seed if a.seed is not None else random.SystemRandom().randrange(1,2**31)
        target=a.target if a.target is not None else random.SystemRandom().randrange(1,7)
    require(0<=seed<2**31,'SEED_RANGE')
    dest=R/'outputs'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    cache=a.cache_root.resolve();cmd=command(seed,target,dest,cache)
    if a.dry_run:
        print(json.dumps(dict(seed=seed,target_id=target,command=cmd),indent=2));return
    on_dgx=DGX_LOCK.parent.is_dir()
    lock=(a.lock or (DGX_LOCK if on_dgx else R.parent/'.formal.lock')).resolve()
    if on_dgx:require(lock==DGX_LOCK.resolve() and lock.is_file(),'DGX_SHARED_LOCK_REQUIRED')
    with lock.open('r+b' if on_dgx else 'a+b') as fd:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB);idle();check()
        case=expected_scene(seed,target)
        dest.mkdir(parents=True,exist_ok=False)
        for n in ('root_ov','root_kit_data','isaacsim_cache','isaacsim_data'):(cache/n).mkdir(parents=True,exist_ok=True)
        (dest/'command.json').write_text(json.dumps(cmd,indent=2))
        print('SIX_RUN_DIR',dest,flush=True)
        try:
            with (dest/'console.log').open('x') as f:
                with subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace') as proc:
                    for line in proc.stdout:
                        f.write(line);f.flush()
                        if any(k in line for k in ('[FR3_','Traceback','Error','Exception')):print(line.rstrip(),flush=True)
                    rc=proc.wait()
            if rc:require(json.loads((dest/'report.json').read_text()).get('error')=="RuntimeError('NO_LEGAL_TARGET_AT_HOME')",'RUNTIME_ERROR')
            row=audit_case(dest,case)
            verify()
            (dest/'summary.json').write_text(json.dumps(dict(status='SINGLE_SCENE_COMPLETE',release_kind='HR_SOURCE_PRUNED_CANDIDATE',historical_replay=a.mode=='smoke',independent_test=False,training_updates=0,physical_success_certified=False,**row),indent=2))
            print('SIX_CASE_COMPLETE',json.dumps(row),flush=True)
        except BaseException as e:
            (dest/'launcher_error.json').write_text(json.dumps({'error':repr(e),'status':'INCOMPLETE_NO_RATE_DECISION'},indent=2))
            raise
if __name__=='__main__':main()
