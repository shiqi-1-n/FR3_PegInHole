#!/usr/bin/env python3
"""Sequential physical collectors, one immutable policy per round. Host stdlib only."""
import csv, hashlib, json, math, os, random, shutil, subprocess, sys, tarfile, time
from pathlib import Path
ROOT=Path(__file__).resolve().parent; OLD=ROOT.parent
BASE=Path('/home/dgx/projects/FR3_V2_Phase1A_ActivePerception_20261122'); MAIN=Path('/home/dgx/projects/FR3_PegInHole_clean')
CACHE=Path('/home/dgx/projects/FR3_V2_Phase1A_GlobalVision_20261122/.isaacsim_cache')
IMG=os.environ.get('ISAACLAB_IMAGE','nvcr.io/nvidia/isaac-lab:2.3.1')
OUT=ROOT/'output'; STATE=OUT/'state.json'; TASK='FR3_V2_FRESH_STAGE1_20261201'; SCHEMA='FR3_FRESH_NEARHOLE30_V1'
MILESTONES=[(8192,2),(32768,4),(65536,8),(131072,8),(262144,8)]; BUDGET=MILESTONES[-1][0]
PINS={'checkpoints/step_000001200.pt':'0c4d79a6a2bf67d274bf721e531f3cc8f64b0901b2cf26641fbaf61827df6e57','preflight_positive/report.json':'3f246dc8a20448feb86f1bbb4b8f3bcbd781868407508f2482b77321af8cc0e4','preflight_negative/report.json':'d75b8defab377252287c58b875c35a1ccc9962271de1517e64c42dc6d44feb2f','pilot_fresh/report.json':'d9b4d1676806690400d7d9f6dcfb8531f0aea2dbaadff8c6030672d56ffba770'}
BASE_PINS={'generated/flange_phase1a.py':'f22729d12fce409c95784f447c4855567ed09cbedf522935f90e19b7d1fe6e8e','src/action_contract.py':'0456011429c915b7e71c4cab8037be7cf8d4667b572cae58d37f2a37683d0425','src/nominal_ik_bridge.py':'0a3d9f1ceaa33781eb4c79ae4c56847a80051decabad3e0fd659d05a61acabdf','src/verified_nominal_chain.json':'c72ca816d558caa2645c8fdd62aea06ff01d590be298ec91b6c3637676884593'}
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp')
    with tmp.open('w') as f:json.dump(obj,f,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
    os.replace(tmp,p);fd=os.open(p.parent,os.O_RDONLY)
    try:os.fsync(fd)
    finally:os.close(fd)
def rel(p):return str(Path(p).relative_to(ROOT))
def inside(p):return '/eno/train/'+rel(p)
def log(event,**kw):print('[FR3_'+event+'] '+json.dumps(kw,ensure_ascii=False),flush=True)
def ensure_idle():
    running=subprocess.check_output(['docker','ps','--format','{{.Image}} {{.Names}}'],text=True)
    if any('isaac-lab' in line.lower() or 'fr3formal' in line.lower() for line in running.splitlines()):raise RuntimeError('OTHER_ISAAC_RUNNING: '+running)
def audit():
    ensure_idle();subprocess.run(['docker','image','inspect',IMG],stdout=subprocess.DEVNULL,check=True)
    for r,h in BASE_PINS.items():assert sha(BASE/r)==h,'BASE_PIN_DRIFT '+r
    man=read(BASE/'train_manifest.json');assert sha(MAIN/'scripts/scene_preview.py')==man['main_sha256']
    for r,h in man['source_sha256'].items():assert sha(BASE/r)==h,'BASE_SOURCE_DRIFT '+r
    for r,h in PINS.items():
        original=OLD/'output'/r;dest=OUT/r
        assert sha(original)==h,'PILOT_PIN_DRIFT '+r
        if not dest.exists():dest.parent.mkdir(parents=True,exist_ok=True);tmp=dest.with_suffix('.copytmp');shutil.copy2(original,tmp);assert sha(tmp)==h;os.replace(tmp,dest)
        assert sha(dest)==h,'COPIED_PILOT_PIN_DRIFT '+r
    log('BASELINE_PIN_PASS',pilot=PINS['checkpoints/step_000001200.pt'])
def level_for(index):
    # Across each 20-scene block, exact requested 40/25/15/20 reset proportions.
    levels=[0]*8+[1]*5+[2]*3+[3]*4;random.Random(2026120300+index//20).shuffle(levels);return levels[index%20]
def train_seed(index):return 2026121000+index
def eval_seed(level,index):return 2026220000+level*100+index
LAB='if [[ -f /workspace/isaaclab/isaaclab.sh ]];then LAB=/workspace/isaaclab/isaaclab.sh;elif [[ -f /workspace/IsaacLab/isaaclab.sh ]];then LAB=/workspace/IsaacLab/isaaclab.sh;else exit 4;fi; '
def docker_command(env,script,physical=True):
    args=['docker','run','--rm','--name','fr3formal_'+str(os.getpid()),'--gpus','all','--ipc=host','--network','host','--entrypoint','bash','-e','ACCEPT_EULA=Y','-e','PRIVACY_CONSENT=Y']
    for k,v in env.items():args+=['-e',f'{k}={v}']
    for path,dst,opt in [(ROOT,'/eno/train','rw'),(BASE,'/eno/base','ro'),(BASE,'/eno/formal','ro'),(MAIN,'/eno/project','ro')]:args+=['-v',f'{path}:{dst}:{opt}']
    if physical:
        for a,b in [('root_ov','/root/.cache/ov'),('root_kit_data','/root/.local/share/ov/data'),('isaacsim_cache','/isaac-sim/.cache'),('isaacsim_data','/isaac-sim/.local/share/ov/data')]:args+=['-v',f'{CACHE/a}:{b}:rw']
    return args+[IMG,'-lc','set -euo pipefail; export PYTHONDONTWRITEBYTECODE=1; export PYTHONPATH=/eno/train/src:/eno/formal/src:/eno/project/src; '+LAB+script]
def execute(cmd,dest):
    ensure_idle()
    with (dest/'console.log').open('x',encoding='utf8') as f:
        with subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace',bufsize=1) as p:
            for line in p.stdout:
                f.write(line)
                if any(k in line for k in ('[FR3_','Traceback','Error','Exception')):print(line.rstrip(),flush=True);f.flush()
            rc=p.wait()
    if rc:raise RuntimeError(f'PROCESS_FAILED {rc}: {dest}')
def prepare(dest):
    if dest.exists():
        failed=dest.with_name(dest.name+'_incomplete_'+str(time.time_ns()));dest.rename(failed);log('PRESERVED_INCOMPLETE',path=rel(failed))
    dest.mkdir(parents=True)
def collect_check(dest,mode,seed,level,st):
    r=read(dest/'report.json');assert r['task']==TASK and r['observation_schema']==SCHEMA and r['mode']==mode and r['seed']==seed and r['fixed_level']==level and r['global_start']==st['steps'] and r['loaded_checkpoint_sha256']==st['sha256'] and not r['updates'] and r['parent_import'] is False
    if mode=='collect':
        assert r['status']=='FROZEN_COLLECT_COMPLETE' and 1<=r['completed_steps']<=1200 and r['sample_seed']==seed+101000000 and sha(dest/'rollout.npz')==r['rollout_sha256']
    else:assert r['status']=='FROZEN_EVAL_COMPLETE' and len(r['episodes'])==1 and r['completed_steps']==0
    assert (dest/'transition_private.jsonl').is_file()
    resets=r['reset_records'];assert resets and resets[0]['course_reset']['level']==level and resets[0]['seed']==seed
    return r
def physical(dest,mode,seed,level,st):
    if (dest/'done.json').exists():
        assert read(dest/'done.json')['report_sha256']==sha(dest/'report.json');return collect_check(dest,mode,seed,level,st)
    prepare(dest); log('RUN_START',mode=mode,seed=seed,level=level,parent_steps=st['steps'],path=rel(dest))
    env=dict(FR3_MODE=mode,FR3_START=st['steps'],FR3_COUNT=0,FR3_COURSE='mixed58',FR3_RESET_OFFSET=0,FR3_FIXED_LEVEL=level,FR3_CHECKPOINT=inside(ROOT/st['checkpoint']),FR3_SCENE_SEED=seed,FR3_SAMPLE_SEED=seed+101000000,FR3_EVAL_EPISODES=1,FR3_OUTPUT=inside(dest/'report.json'))
    execute(docker_command(env,'"$LAB" -p /eno/formal/generated/flange_phase1a.py --headless --enable_cameras --mode formal-phase1a --wrist-view-preset compact_up20 --gravity-ff off --seed "$FR3_SCENE_SEED" --steps 1400 --output "$FR3_OUTPUT"'),dest)
    r=collect_check(dest,mode,seed,level,st);write(dest/'done.json',{'report_sha256':sha(dest/'report.json')});return r
def metrics(dest,r):
    with (dest/'transition_private.jsonl').open() as f:rows=[json.loads(line) for line in f]
    ep=r['episodes'][0]; assert len(rows)==ep['steps']
    g0=ep['initial_private_geometry'];init=g0['entry_radial_m'];pre=[];contact=False;first_align=None;after=[];z=[];rot=[];vis=mem=0
    for i,row in enumerate(rows):
        g=row['private_joint_geometry'];f=row['contact_sensor_training_terminal_only'];contact|=f['wall_force_N']>.2 or f['bottom_force_N']>.5
        if not contact and g['depth_m']<0:pre.append(g['entry_radial_m'])
        if first_align is None and g['clearance_m']>=.0003:first_align=g['entry_radial_m']
        if first_align is not None:after.append(g['entry_radial_m'])
        x=row['actor_obs30'];vis+=x[23]>.5;mem+=x[28]>.5;a=row['ppo_raw_action5'];z.append(a[2]);rot.append(a[3:5])
    n=len(rows);return dict(seed=r['seed'],level=r['fixed_level'],steps=n,success=ep['candidate_success'],unsafe=ep['unsafe'],reason=ep['reason'],initial_radial_mm=init*1000,precontact_min_radial_mm=min([init]+pre)*1000,precontact_reduction_mm=(init-min([init]+pre))*1000,post_align_max_radial_increase_mm=None if first_align is None else max(0,max(after)-first_align)*1000,max_depth_mm=ep['max_depth_m']*1000,max_wall_force_N=ep['max_wall_force_N'],initial_tilt_deg=math.degrees(g0['tilt_rad']),final_tilt_deg=math.degrees(ep['last_private_geometry']['tilt_rad']),wrist_valid_fraction=vis/n,memory_valid_fraction=mem/n,z_mean=sum(z)/n,rx_mean=sum(a[0] for a in rot)/n,ry_mean=sum(a[1] for a in rot)/n)
def evaluate(target,per_level,st):
    dest=OUT/'evaluation'/f'target_{target:09d}_actual_{st["steps"]:09d}';dest.mkdir(parents=True,exist_ok=True); rows=[]
    for level in range(4):
        for i in range(per_level):
            seed=eval_seed(level,i);scene=dest/f'L{level}_{i:02d}';r=physical(scene,'eval',seed,level,st);rows.append(metrics(scene,r))
    summary=dict(target_steps=target,actual_steps=st['steps'],checkpoint=st['checkpoint'],checkpoint_sha256=st['sha256'],scenes=len(rows),successes=sum(x['success'] for x in rows),unsafe=sum(x['unsafe'] for x in rows),by_level=[dict(level=l,n=per_level,successes=sum(x['success'] for x in rows if x['level']==l),unsafe=sum(x['unsafe'] for x in rows if x['level']==l)) for l in range(4)],episodes=rows,development_only=True,training_steps_exclude_eval=True)
    write(dest/'summary.json',summary)
    with (dest/'metrics.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    archive=OUT/'evidence'/f'eval_{target:09d}_actual_{st["steps"]:09d}.tar.gz';archive.parent.mkdir(exist_ok=True)
    if not archive.exists():
        tmp=archive.with_suffix('.tmp')
        with tarfile.open(tmp,'w:gz',compresslevel=3) as t:
            t.add(dest,arcname=rel(dest));t.add(ROOT/st['checkpoint'],arcname=st['checkpoint'])
            t.add(ROOT/'PACKAGE_SHA256.txt',arcname='PACKAGE_SHA256.txt')
            for p in sorted((OUT/'rounds').glob('round_*/summary.json')):t.add(p,arcname=rel(p))
        os.replace(tmp,archive)
    # Atomic latest link and learning-curve snapshot. All older evidence remains intact.
    latest=archive.parent/'latest_eval.tar.gz';link=archive.parent/'.latest_eval.tmp'
    if link.is_symlink():link.unlink()
    link.symlink_to(archive.name);os.replace(link,latest)
    all_summaries=[read(p) for p in sorted((OUT/'evaluation').glob('target_*/summary.json'))]
    curve=OUT/'learning_curve.csv';tmp=curve.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['target_steps','actual_steps','scenes','successes','unsafe']+['L'+str(i)+'_successes' for i in range(4)]+['L'+str(i)+'_n' for i in range(4)])
        for r in all_summaries:w.writerow([r['target_steps'],r['actual_steps'],r['scenes'],r['successes'],r['unsafe']]+[v['successes'] for v in r['by_level']]+[v['n'] for v in r['by_level']])
    os.replace(tmp,curve)
    log('EVAL_COMPLETE',target=target,actual=st['steps'],successes=summary['successes'],scenes=len(rows),unsafe=summary['unsafe'],evidence=str(archive));return summary

def update_round(st):
    dest=OUT/'rounds'/f'round_{st["round"]:06d}';dest.mkdir(parents=True,exist_ok=True);buffers=[];reports=[];n=0;i=0
    while i<4 or n<1024:
        if i>=64:raise RuntimeError('INSUFFICIENT_COMPLETE_TRANSITIONS_64_SCENES')
        index=st['next_scene']+i;seed=train_seed(index);level=level_for(index);scene=dest/f'scene_{i:02d}'
        r=physical(scene,'collect',seed,level,st);reports.append(r);n+=r['completed_steps'];buffers.append({'path':inside(scene/'rollout.npz'),'sha256':r['rollout_sha256'],'steps':r['completed_steps']});i+=1
    plan=dict(start=st['steps'],parent=inside(ROOT/st['checkpoint']),parent_sha256=st['sha256'],update_seed=2026320000+st['round'],buffers=buffers)
    pp=dest/'update_plan.json'
    if pp.exists():assert read(pp)==plan,'ROUND_PLAN_DRIFT'
    else:write(pp,plan)
    upd=dest/'update'
    if not (upd/'done.json').exists():
        prepare(upd);execute(docker_command({},'"$LAB" -p /eno/train/src/longrun_update.py '+inside(pp)+' '+inside(upd),False),upd)
        r=read(upd/'report.json');assert r['status']=='AGGREGATE_UPDATE_COMPLETE' and r['start']==st['steps'] and r['global_steps']==st['steps']+n and r['parent_sha256']==st['sha256'] and r['child_sha256']==sha(upd/'child.pt') and r['scenes']==i;write(upd/'done.json',{'report_sha256':sha(upd/'report.json')})
    assert read(upd/'done.json')['report_sha256']==sha(upd/'report.json');r=read(upd/'report.json');assert r['status']=='AGGREGATE_UPDATE_COMPLETE' and r['start']==st['steps'] and r['global_steps']==st['steps']+n and r['parent_sha256']==st['sha256'] and r['child_sha256']==sha(upd/'child.pt') and r['scenes']==i
    summary=dict(start=st['steps'],actual_steps=r['global_steps'],scenes=i,successes=sum(x['candidate_success'] for x in reports),unsafe=sum(x['unsafe'] for x in reports),max_depth_mm=max(x['max_depth_mm'] for x in reports),memory_valid_fraction=sum(x['memory_valid_steps'] for x in reports)/n,mean_z_action=sum(x['mean_z_action']*x['completed_steps'] for x in reports)/n,update=r['update'])
    write(dest/'summary.json',summary)
    # Commit checkpoint state atomically. Completed collectors/updates reused after interrupted host process.
    new=dict(st,steps=r['global_steps'],round=st['round']+1,next_scene=st['next_scene']+i,checkpoint=rel(upd/'child.pt'),sha256=r['child_sha256']);write(STATE,new);log('ROUND_COMMIT',steps=new['steps'],scenes=i,checkpoint=new['checkpoint'],training_summary=summary);return new

def main():
    OUT.mkdir(exist_ok=True);audit();package_sha=sha(ROOT/'PACKAGE_SHA256.txt');
    if STATE.exists():st=read(STATE);assert st['package_sha256']==package_sha and sha(ROOT/st['checkpoint'])==st['sha256'],'RESUME_PIN_DRIFT'
    else:
        st=dict(package_sha256=package_sha,steps=1200,round=1,next_scene=0,checkpoint='output/checkpoints/step_000001200.pt',sha256=PINS['checkpoints/step_000001200.pt'],evaluated=[]);write(STATE,st)
    while True:
        if (ROOT/'STOP_AFTER_ROUND').exists():log('PAUSED',steps=st['steps'],resume='remove STOP_AFTER_ROUND and rerun');return
        for target,k in MILESTONES:
            if st['steps']>=target and target not in st['evaluated']:
                evaluate(target,k,st);st=dict(st,evaluated=st['evaluated']+[target]);write(STATE,st)
        if st['steps']>=BUDGET:log('FORMAL_BUDGET_COMPLETE',actual_steps=st['steps'],target=BUDGET);return
        if (ROOT/'STOP_AFTER_ROUND').exists():log('PAUSED',steps=st['steps'],resume='remove STOP_AFTER_ROUND and rerun');return
        st=update_round(st)
if __name__=='__main__':
    try:main()
    except Exception as e:log('FORMAL_STOP',error=repr(e));raise
