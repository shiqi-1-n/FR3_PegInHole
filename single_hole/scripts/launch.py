#!/usr/bin/env python3
"""Standalone frozen E evaluation launcher; never calls training scheduler."""
import argparse
import fcntl
import hashlib
import json
import os
import random
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from eval_checks import audit_trace, verify_randomization, wilson

ROOT = Path(__file__).resolve().parents[1]
PLAN = json.loads((ROOT/'configs/inference.json').read_text())
ENV = json.loads((ROOT/'environment/host_image_metadata.json').read_text())
IMAGE_ID = json.JSONDecoder().raw_decode(ENV['image_inspect']['stdout'])[0]
IMAGE = ENV['image_requested_now']
DGX_LOCK = Path('/home/dgx/projects/FR3_V2_Phase1A_ActivePerception_20261122/runs/FR3_V2_FreshStage1_20261201/longtrain/.formal.lock')
HOME = [0.,-0.16696197186014136,0.,-2.17090978948831,0.,2.003939680915107,0.]
LAB = 'if [[ -f /workspace/isaaclab/isaaclab.sh ]];then LAB=/workspace/isaaclab/isaaclab.sh;elif [[ -f /workspace/IsaacLab/isaaclab.sh ]];then LAB=/workspace/IsaacLab/isaaclab.sh;else exit 4;fi; '

def require(ok, message):
    if not ok: raise RuntimeError(message)

def read(path): return json.loads(path.read_text())
def sha(path):
    with path.open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()
def write(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)

def verify():
    subprocess.run([sys.executable, str(ROOT/'scripts/verify.py'), '--core'], check=True)

def cases_for(args):
    if args.mode=='smoke':
        require(args.seed is None, 'smoke uses one historical success seed')
        return [PLAN['smoke_case']]
    seed=args.seed
    if seed is None:
        excluded=set(PLAN['known_seed_exclusions'])
        rng=random.SystemRandom()
        seed=rng.randrange(1,2**31)
        while seed in excluded: seed=rng.randrange(1,2**31)
    require(0<=seed<=2**31-1,'seed out of range')
    return [dict(case='case_00000',seed=seed)]

def docker_command(case, dest, cache, image):
    seed = case['seed']
    env = dict(FR3_ABLATION_VARIANT='E', FR3_MODE='eval', FR3_START=100734, FR3_COUNT=0,
               FR3_COURSE='fixed_home', FR3_RESET_OFFSET=0, FR3_FIXED_LEVEL=0,
               FR3_CHECKPOINT='/fr3/single_hole/checkpoints/E_100734.pt', FR3_SCENE_SEED=seed,
               FR3_SAMPLE_SEED=seed+101000000, FR3_EVAL_EPISODES=1,
               FR3_OUTPUT='/fr3/output/report.json')
    cmd = ['docker','run','--rm','--name',f'fr3formal_final_e_{os.getpid()}', '--gpus','all','--ipc=host','--network','host','--entrypoint','bash','-e','ACCEPT_EULA=Y','-e','PRIVACY_CONSENT=Y']
    for k,v in env.items(): cmd += ['-e',f'{k}={v}']
    # Do not mount the host seed plan, expected reset truth, experiments or output history.
    mounts = [(ROOT/'fr3_insert','/fr3/single_hole/fr3_insert','ro'),
              (ROOT/'assets','/fr3/single_hole/assets','ro'),
              (ROOT/'checkpoints','/fr3/single_hole/checkpoints','ro'),
              (ROOT/'configs/preflight_attestations.json','/fr3/single_hole/configs/preflight_attestations.json','ro'),
              (dest,'/fr3/output','rw')]
    mounts += [(cache/a,b,'rw') for a,b in [('root_ov','/root/.cache/ov'),('root_kit_data','/root/.local/share/ov/data'),('isaacsim_cache','/isaac-sim/.cache'),('isaacsim_data','/isaac-sim/.local/share/ov/data')]]
    for p,dst,mode in mounts: cmd += ['-v',f'{p}:{dst}:{mode}']
    script = ('set -euo pipefail; export PYTHONDONTWRITEBYTECODE=1; export PYTHONPATH=/fr3/single_hole; '+LAB+
              '"$LAB" -p /fr3/single_hole/fr3_insert/env.py --headless --enable_cameras --seed "$FR3_SCENE_SEED" --steps 4300 --output "$FR3_OUTPUT"')
    return cmd+[image,'-lc',script]

def idle():
    running = subprocess.check_output(['docker','ps','--format','{{.Image}} {{.Names}}'],text=True)
    require(not any('isaac-lab' in x.lower() or 'fr3formal' in x.lower() for x in running.splitlines()), 'OTHER_ISAAC_RUNNING: '+running)

def validate_reset_records(records, seed):
    # Isaac Lab can auto-reset on the terminal step, without a second rollout.
    # Historical E evaluator checked one completed episode, not one reset record.
    require(1 <= len(records) <= 2,'RESET_COUNT_DRIFT')
    for rr in records:
        m=rr['course_reset']
        require(rr['seed']==seed and m['level']==0 and m['source']=='STATIC_FIXED_HOME_Q7' and m['reset_q7']==HOME and m['truth_used_by_reset'] is False,'RESET_DRIFT')
    rec=records[0]
    require(rec['policy_rollout_started'] is True and rec['reset_status']=='FIXED_HOME_ENCODER_HOLD_PASS','RESET_ROLLOUT_DRIFT')
    if len(records)==2:
        tail=records[1]
        require(tail['episode']==rec['episode']+1 and tail['course_reset']['episode_index']==tail['episode'] and tail['policy_rollout_started'] is False and tail['reset_status']=='COURSE_SETTLE_PENDING' and 'legal_reset_audit' not in tail and 'final_private_step' not in tail,'EXTRA_ROLLOUT_OR_RESET_DRIFT')
    return rec

def validate(dest, case):
    r=read(dest/'report.json'); seed=case['seed']
    fixed = dict(task='FR3_V2_FRESH_STAGE1_20261201',observation_schema='FR3_FRESH_NEARHOLE30_V1',mode='eval',seed=seed,
                 fixed_level=0,global_start=100734,loaded_checkpoint_sha256=PLAN['checkpoint_sha256'],updates=[],parent_import=False,
                 stage2_mixed_course=True,truth_used_by_reset=False,horizon=4096,course='fixed_home',ablation_variant='E',
                 status='FROZEN_EVAL_COMPLETE',completed_steps=0,physical_success_certified=False,refactored_candidate=True)
    for k,v in fixed.items(): require(r.get(k)==v, 'REPORT_DRIFT '+k)
    # New candidate identity, never compared to or substituted for old E hashes.
    expected={p.name:sha(p) for p in sorted((ROOT/'fr3_insert').glob('*.py'))}
    require(r['refactored_module_sha256']==expected,'REFACTORED_SOURCE_DRIFT')
    mods=read(dest/'loaded_modules.json')
    require({k:v['sha256'] for k,v in mods.items()}==expected,'MODULE_DRIFT')
    require(all(v['path']=='/fr3/single_hole/fr3_insert/'+k for k,v in mods.items()),'MODULE_PATH_DRIFT')
    require(len(r['episodes'])==1,'EPISODE_COUNT_DRIFT')
    rec=validate_reset_records(r['reset_records'],seed); m=rec['course_reset']; ep=r['episodes'][0]
    require(rec['seed']==seed and m['level']==0 and m['source']=='STATIC_FIXED_HOME_Q7' and m['reset_q7']==HOME and m['truth_used_by_reset'] is False,'RESET_DRIFT')
    require(rec['legal_reset_audit']['status']=='FIXED_HOME_ENCODER_HOLD_PASS','RESET_HOLD_DRIFT')
    rows=[json.loads(x) for x in (dest/'transition_private.jsonl').open()]
    require(len(rows)==ep['steps'] and 1<=len(rows)<=4096,'TRACE_LENGTH_DRIFT')
    require(all(x['policy_step']==i+1 and x['episode']==rec['episode'] for i,x in enumerate(rows)),'TRACE_CONTINUITY_DRIFT')
    require(all(not x['terminated'] and not x['truncated'] for x in rows[:-1]) and (rows[-1]['terminated'] or rows[-1]['truncated']),'TRACE_TERMINATION_DRIFT')
    require(max(abs(a-b) for a,b in zip(rows[0]['actor_obs30'][:7],HOME))<=.0081,'HOME_OBS_DRIFT')
    if 'expected_private_reset' in case: verify_randomization(rec['private_reset_params_for_audit_only'],case['expected_private_reset'])
    trace=audit_trace(dest,'E')
    return dict(case=case['case'],seed=seed,success=bool(ep['candidate_success']),unsafe=bool(ep['unsafe']),reason=ep['reason'],steps=ep['steps'],max_depth_mm=ep['max_depth_m']*1000,physical_success_certified=False,**trace)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['verify','smoke','eval'],default='verify')
    p.add_argument('--seed',type=int)
    p.add_argument('--lock',type=Path,help='existing shared lock on DGX; other hosts may use a local lock')
    p.add_argument('--cache-root',type=Path,default=ROOT/'.isaacsim_cache')
    p.add_argument('--dry-run',action='store_true',help='show command without Docker or simulation')
    a=p.parse_args(); verify()
    if a.mode=='verify': return
    cases=cases_for(a); cache=a.cache_root.resolve()
    out=ROOT/'outputs'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    if a.dry_run:
        print(json.dumps(dict(cases=cases,command=docker_command(cases[0],out/cases[0]['case'],cache,IMAGE_ID)),indent=2)); return
    require(sys.flags.optimize==0,'do not disable assertions')
    # On original DGX require the existing shared lock, never create or replace it.
    on_dgx=DGX_LOCK.parent.is_dir()
    lock=(a.lock or (DGX_LOCK if on_dgx else ROOT/'.formal.lock')).resolve()
    if on_dgx:
        require(lock==DGX_LOCK.resolve() and lock.is_file(),'DGX_SHARED_LOCK_REQUIRED')
    with lock.open('r+b' if on_dgx else 'a+b') as handle:
        try: fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: raise RuntimeError('ANOTHER_RUN_ACTIVE; no simulation launched')
        idle(); actual=subprocess.check_output(['docker','image','inspect','--format','{{.Id}}',IMAGE],text=True).strip()
        require(actual==IMAGE_ID,'LOCAL_IMAGE_ID_DRIFT; do not pull or substitute automatically')
        out.mkdir(parents=True,exist_ok=False)
        for name in ('root_ov','root_kit_data','isaacsim_cache','isaacsim_data'): (cache/name).mkdir(parents=True,exist_ok=True)
        write(out/'run_plan.json',dict(mode=a.mode,protocol='refactored_single_episode',cases=cases,image_id=actual,training_updates=0,refactored_candidate=True,physical_success_certified=False))
        rows=[]; current=None
        def summary(status,error=None):
            n=len(rows); k=sum(x['success'] for x in rows)
            write(out/'summary.json',dict(status=status,planned=len(cases),completed=n,successes=k,unsafe=sum(x['unsafe'] for x in rows),failures=n-k,success_rate=k/n if n else None,wilson95=wilson(k,n),training_updates=0,refactored_candidate=True,physical_success_certified=False,collision_response_audited=False,error=error,episodes=rows))
        print('RUN_DIR',out,flush=True)
        try:
            for case in cases:
                current=case['case']; idle(); dest=out/current; dest.mkdir()
                cmd=docker_command(case,dest,cache,IMAGE_ID); write(dest/'command.json',cmd)
                with (dest/'console.log').open('x') as log:
                    with subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace') as proc:
                        for line in proc.stdout:
                            log.write(line); log.flush()
                            if any(x in line for x in ('[FR3_','Traceback','Error','Exception')): print(line.rstrip(),flush=True)
                        require(proc.wait()==0,'DOCKER_PROCESS_FAILED')
                row=validate(dest,case); verify()
                write(dest/'done.json',{n:sha(dest/n) for n in ('report.json','transition_private.jsonl','loaded_modules.json')})
                rows.append(row); summary('IN_PROGRESS')
                print('[FR3_FINAL_CASE_COMPLETE]',json.dumps(row),flush=True)
            summary('COMPLETE'); print('[FR3_FINAL_COMPLETE]',out/'summary.json',flush=True)
        except Exception as exc:
            summary('INCOMPLETE_RUNTIME_REVIEW',dict(case=current,error=repr(exc))); raise

if __name__=='__main__':
    try: main()
    except Exception as exc:
        print('[FR3_FINAL_STOP]',repr(exc),file=sys.stderr,flush=True); sys.exit(2)
