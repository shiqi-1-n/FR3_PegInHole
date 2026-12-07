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

ROOT = Path(__file__).resolve().parent
PLAN = json.loads((ROOT/'configs/frozen_plan.json').read_text())
ENV = json.loads((ROOT/'environment/host_image_metadata.json').read_text())
IMAGE_ID = json.JSONDecoder().raw_decode(ENV['image_inspect']['stdout'])[0]
IMAGE = ENV['image_requested_now']
DEMO_SHA256 = 'e25ea25ec3c5e008f216e971354c817f7617dfdd983c19277b20a3d6e62791d8'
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
    subprocess.run([sys.executable, str(ROOT/'verify_package.py'), '--core'], check=True)

def cases_for(args):
    if args.protocol == 'independent100':
        require(args.seed is None and args.num_scenes is None, 'protocol fixes all 100 seeds')
        return PLAN['cases']
    if args.mode == 'smoke':
        require(args.seed is None and args.num_scenes is None, 'smoke uses one historical success seed')
        return [PLAN['cases'][0]]
    n = 1 if args.num_scenes is None else args.num_scenes
    require(1 <= n <= 10000, 'num-scenes must be 1..10000')
    if args.seed is not None:
        require(0 <= args.seed and args.seed+n-1 <= 2**31-1, 'seed out of range')
        seeds = list(range(args.seed, args.seed+n))
    else:
        excluded = set(PLAN['historical_accessible_seeds']) | {c['seed'] for c in PLAN['cases']}
        seeds = []
        rng = random.SystemRandom()
        while len(seeds)<n:
            seed = rng.randrange(1, 2**31)
            if seed not in excluded: seeds.append(seed); excluded.add(seed)
    return [dict(case=f'case_{i:05d}', seed=seed) for i,seed in enumerate(seeds)]

def docker_command(case, dest, cache, image, demo=False):
    seed = case['seed']
    env = dict(FR3_ABLATION_VARIANT='E', FR3_MODE='eval', FR3_START=100734, FR3_COUNT=0,
               FR3_COURSE='fixed_home', FR3_RESET_OFFSET=0, FR3_FIXED_LEVEL=0,
               FR3_CHECKPOINT='/eno/train/weights/E_100734.pt', FR3_SCENE_SEED=seed,
               FR3_SAMPLE_SEED=seed+101000000, FR3_EVAL_EPISODES=1,
               FR3_OUTPUT='/eno/train/output/run/report.json')
    cmd = ['docker','run','--rm','--name',f'fr3formal_final_e_{os.getpid()}', '--gpus','all','--ipc=host','--network','host','--entrypoint','bash','-e','ACCEPT_EULA=Y','-e','PRIVACY_CONSENT=Y']
    for k,v in env.items(): cmd += ['-e',f'{k}={v}']
    mounts = [(ROOT/'src/train','/eno/train/src','ro'), (ROOT/'src/formal','/eno/formal','ro'),
              (ROOT/'src/formal','/eno/base','ro'), (ROOT/'src/project','/eno/project','ro'),
              (ROOT/'weights','/eno/train/weights','ro'), (dest,'/eno/train/output/run','rw')]
    if demo: mounts.append((ROOT/'demo/capture_entrypoint.py','/eno/train/src/phase1a_entrypoint.py','ro'))
    mounts += [(ROOT/'configs'/name, f'/eno/train/output/{name}', 'ro') for name in ('preflight_positive','preflight_negative')]
    mounts += [(cache/a,b,'rw') for a,b in [('root_ov','/root/.cache/ov'),('root_kit_data','/root/.local/share/ov/data'),('isaacsim_cache','/isaac-sim/.cache'),('isaacsim_data','/isaac-sim/.local/share/ov/data')]]
    for p,dst,mode in mounts: cmd += ['-v',f'{p}:{dst}:{mode}']
    script = ('set -euo pipefail; export PYTHONDONTWRITEBYTECODE=1; export PYTHONPATH=/eno/train/src:/eno/formal/src:/eno/project/src; '+LAB+
              '"$LAB" -p /eno/formal/generated/flange_phase1a.py --headless --enable_cameras --mode formal-phase1a --wrist-view-preset compact_up20 --gravity-ff off --seed "$FR3_SCENE_SEED" --steps 4300 --output "$FR3_OUTPUT"')
    return cmd+[image,'-lc',script]

def verify_demo():
    meta=read(ROOT/'demo/capture_manifest.json')
    require(meta['base_sha256']==PLAN['E_overlays']['phase1a_entrypoint.py'] and sha(ROOT/'src/train/phase1a_entrypoint.py')==meta['base_sha256'],'DEMO_BASE_DRIFT')
    require(meta['capture_sha256']==DEMO_SHA256 and sha(ROOT/'demo/capture_entrypoint.py')==DEMO_SHA256,'DEMO_CAPTURE_SOURCE_DRIFT')
    return DEMO_SHA256


def finish_demo(dest, row):
    import shutil
    import math
    report=read(dest/'report.json'); meta=read(dest/'video_meta.json'); cap=report['demo_capture']
    expected=(row['steps']+2)//3
    frames=sorted((dest/'frames').glob('frame_*.png'))
    require(cap['error'] is None and cap['frames']==expected==len(frames),'DEMO_CAPTURE_INCOMPLETE')
    require(meta['stride']==3 and math.isclose(meta['policy_dt_s'],0.05,rel_tol=1e-6) and math.isclose(meta['fps'],1/(3*meta['policy_dt_s']),rel_tol=1e-6),'DEMO_TIMING_DRIFT')
    import struct
    for i,p in enumerate(frames):
        require(p.name==f'frame_{i:06d}.png','DEMO_FRAME_INDEX_DRIFT')
        with p.open('rb') as f: header=f.read(24)
        require(header[:16]==b'\x89PNG\r\n\x1a\n\x00\x00\x00\x0dIHDR' and struct.unpack('>II',header[16:24])==(960,480),'DEMO_FRAME_FORMAT_DRIFT')
    video=dest/'demo.mp4'; ff=shutil.which('ffmpeg'); err=None
    if ff:
        cmd=[ff,'-nostdin','-n','-loglevel','error','-framerate',str(meta['fps']),'-i',str(dest/'frames/frame_%06d.png'),'-vf','fps=30','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(video)]
        try: subprocess.run(cmd,check=True)
        except (OSError,subprocess.CalledProcessError) as exc: err=repr(exc)
    else: err='host ffmpeg unavailable'
    result=dict(case_result=row,frames=len(frames),capture_stride=3,capture_error=None,video_status='MP4_CREATED' if err is None and video.is_file() and video.stat().st_size>0 else 'FRAMES_ONLY',encoding_error=err,counts_toward_independent100=False,training_updates=0,physical_success_certified=False,collision_response_audited=False,capture_entrypoint_sha256=verify_demo())
    if result['video_status']=='MP4_CREATED': result['video_sha256']=sha(video)
    write(dest/'demo_result.json',result)
    print('[FR3_FINAL_DEMO_COMPLETE]',json.dumps(result),flush=True)
    return result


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

def validate(dest, case, demo=False):
    r=read(dest/'report.json'); seed=case['seed']
    fixed = dict(task='FR3_V2_FRESH_STAGE1_20261201',observation_schema='FR3_FRESH_NEARHOLE30_V1',mode='eval',seed=seed,
                 fixed_level=0,global_start=100734,loaded_checkpoint_sha256=PLAN['parent']['sha256'],updates=[],parent_import=False,
                 stage2_mixed_course=True,truth_used_by_reset=False,horizon=4096,course='fixed_home',ablation_variant='E',
                 status='FROZEN_EVAL_COMPLETE',completed_steps=0,physical_success_certified=False)
    for k,v in fixed.items(): require(r.get(k)==v, 'REPORT_DRIFT '+k)
    expected_overlays=dict(PLAN['E_overlays'])
    if demo: expected_overlays['phase1a_entrypoint.py']=verify_demo()
    require(r['stage2_overlay_sha256']==expected_overlays,'OVERLAY_DRIFT')
    mods=read(dest/'loaded_modules.json'); require({k:v['sha256'] for k,v in mods.items()}==PLAN['E_loaded_modules'],'MODULE_DRIFT')
    for k,v in mods.items(): require(v['path'].startswith('/eno/formal/src/' if k=='nominal_wrist_axis_prior' else '/eno/train/src/'),'MODULE_PATH_DRIFT '+k)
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
    p.add_argument('--mode',choices=['verify','smoke','eval','review','demo'],default='verify')
    p.add_argument('--protocol',choices=['independent100'])
    p.add_argument('--review-dir',type=Path,help='read-only review of an existing smoke run directory')
    p.add_argument('--seed',type=int); p.add_argument('--num-scenes',type=int)
    p.add_argument('--lock',type=Path,help='existing shared lock on DGX; other hosts may use a local lock')
    p.add_argument('--cache-root',type=Path,default=ROOT/'.isaacsim_cache')
    p.add_argument('--dry-run',action='store_true',help='show command without Docker or simulation')
    a=p.parse_args(); verify()
    if a.mode=='review':
        require(sys.flags.optimize==0,'do not disable assertions')
        require(a.review_dir is not None and a.protocol is None and a.seed is None and a.num_scenes is None and not a.dry_run,'REVIEW_REQUIRES_ONLY_RUN_DIR')
        run=a.review_dir.resolve(); case=PLAN['cases'][0]; plan=read(run/'run_plan.json')
        require(plan['mode']=='smoke' and plan['protocol'] is None and plan['cases']==[case] and plan['image_id']==IMAGE_ID and plan['training_updates']==0 and plan['physical_success_certified'] is False,'REVIEW_PLAN_DRIFT')
        dest=run/case['case']; row=validate(dest,case)
        evidence={n:sha(dest/n) for n in ('report.json','transition_private.jsonl','loaded_modules.json')}
        print('[FR3_FINAL_REVIEW_COMPLETE]',json.dumps(dict(case_result=row,evidence_sha256=evidence,simulation_started=False,training_updates=0,physical_success_certified=False,collision_response_audited=False)),flush=True)
        return
    require(a.review_dir is None,'REVIEW_DIR_REQUIRES_REVIEW_MODE')
    if a.mode=='verify': return
    require(not (a.mode=='smoke' and a.protocol), 'smoke cannot run a full protocol')
    is_demo=a.mode=='demo'
    if is_demo:
        require(a.protocol is None and a.seed is None and a.num_scenes is None,'DEMO_USES_ONE_HISTORICAL_SUCCESS_SEED')
        verify_demo()
    cases=[PLAN['cases'][0]] if is_demo else cases_for(a); cache=a.cache_root.resolve()
    out=ROOT/'outputs'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    if a.dry_run:
        print(json.dumps(dict(cases=cases,command=docker_command(cases[0],out/cases[0]['case'],cache,IMAGE_ID,demo=is_demo)),indent=2)); return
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
        write(out/'run_plan.json',dict(mode=a.mode,protocol=a.protocol,cases=cases,image_id=actual,training_updates=0,physical_success_certified=False))
        rows=[]; current=None
        def summary(status,error=None):
            n=len(rows); k=sum(x['success'] for x in rows)
            write(out/'summary.json',dict(status=status,planned=len(cases),completed=n,successes=k,unsafe=sum(x['unsafe'] for x in rows),failures=n-k,success_rate=k/n if n else None,wilson95=wilson(k,n),training_updates=0,physical_success_certified=False,collision_response_audited=False,error=error,episodes=rows))
        print('RUN_DIR',out,flush=True)
        try:
            for case in cases:
                current=case['case']; idle(); dest=out/current; dest.mkdir()
                cmd=docker_command(case,dest,cache,IMAGE_ID,demo=is_demo); write(dest/'command.json',cmd)
                with (dest/'console.log').open('x') as log:
                    with subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace') as proc:
                        for line in proc.stdout:
                            log.write(line); log.flush()
                            if any(x in line for x in ('[FR3_','Traceback','Error','Exception')): print(line.rstrip(),flush=True)
                        require(proc.wait()==0,'DOCKER_PROCESS_FAILED')
                row=validate(dest,case,demo=is_demo); verify()
                if is_demo: finish_demo(dest,row)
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
