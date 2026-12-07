#!/usr/bin/env python3
"""Frozen E new independent 100-case evaluation; evaluation only."""
import json,math,os,sys,tarfile
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import scheduler as s
ROOT=s.ROOT; OLD_STATE=s.STATE; OUT=s.OUT/'stage2_E_independent_100_20261206'
HOME=[0.,-0.16696197186014136,0.,-2.17090978948831,0.,2.003939680915107,0.]
OVERLAYS=('phase1a_entrypoint.py','phase1a_runtime.py','legal_training_reward.py','robust_geometry.py')
ORIGINAL_DOCKER=s.docker_command



def overlay_hashes():return {n:s.sha(HERE/'overlay'/n) for n in OVERLAYS}

def docker_command(env,script,physical=True):
    cmd=ORIGINAL_DOCKER(env,script,physical);assert cmd[-3]==s.IMG
    mounts=[]
    for name in OVERLAYS:
        mounts+=['-v',f'{HERE/"overlay"/name}:/eno/train/src/{name}:ro']
    return cmd[:-3]+mounts+cmd[-3:]

def pin(dest,mode):
    names=['report.json','transition_private.jsonl','loaded_modules.json']+(['rollout.npz'] if mode=='collect' else [])
    return {n:s.sha(dest/n) for n in names}

def check(dest,mode,seed,level,st,expected=None,variant=None):
    expected=overlay_hashes() if expected is None else expected
    r=s.read(dest/'report.json');fixed=level==4; actual_level=0 if fixed else level;h=4096 if fixed else 1200
    assert r['task']==s.TASK and r['observation_schema']==s.SCHEMA and r['mode']==mode and r['seed']==seed and r['fixed_level']==actual_level and r['global_start']==st['steps'] and r['loaded_checkpoint_sha256']==st['sha256'] and not r['updates'] and r['parent_import'] is False
    assert r['stage2_mixed_course'] and r['truth_used_by_reset']==(not fixed) and r['horizon']==h
    assert r['stage2_overlay_sha256']==expected
    assert r['course']==('fixed_home' if fixed else 'mixed58')
    if variant is not None:assert r['ablation_variant']==variant
    rec=r['reset_records'][0]; m=rec['course_reset'];assert m['level']==actual_level and rec['seed']==seed
    if fixed:
        assert m['source']=='STATIC_FIXED_HOME_Q7' and m['reset_q7']==HOME and m['truth_used_by_reset'] is False
        assert rec['legal_reset_audit']['status']=='FIXED_HOME_ENCODER_HOLD_PASS'
    else:
        assert m['truth_used_only_by_reset'] and rec['legal_reset_audit']['status']=='NEARHOLE_COURSE_ENCODER_HOLD_PASS'
    mods=s.read(dest/'loaded_modules.json')
    assert set(mods)=={'nominal_wrist_axis_prior','phase1a_runtime','formal_core','phase1a_gae','nominal_ik_bridge','action_contract','fresh_observation','fresh_reward','ppo_core','nominal_fr3_kinematics'},'MODULE_SET_DRIFT'
    for name,v in mods.items():
        expected_module=(expected['phase1a_runtime.py'] if name=='phase1a_runtime' else '678cc4dffd360197519273b2df414d84555fdce1d3e1065049ef3241249ea06f' if name=='nominal_wrist_axis_prior' else s.sha(ROOT/'src'/f'{name}.py'))
        assert v['sha256']==expected_module,'MODULE_DRIFT '+name
    if mode=='collect':
        assert r['status']=='FROZEN_COLLECT_COMPLETE' and 1<=r['completed_steps']<=h and r['sample_seed']==seed+101000000 and s.sha(dest/'rollout.npz')==r['rollout_sha256'];n=r['completed_steps']
    else:
        assert r['status']=='FROZEN_EVAL_COMPLETE' and len(r['episodes'])==1 and r['completed_steps']==0;n=r['episodes'][0]['steps'];assert 1<=n<=h
    with (dest/'transition_private.jsonl').open() as f:rows=[json.loads(x) for x in f]
    assert len(rows)==n and all(x['policy_step']==i+1 and x['episode']==rec['episode'] for i,x in enumerate(rows)),'EPISODE_CONTINUITY'
    assert all(not x['terminated'] and not x['truncated'] for x in rows[:-1]) and (rows[-1]['terminated'] or rows[-1]['truncated'])
    if fixed:
        assert max(abs(a-b) for a,b in zip(rows[0]['actor_obs30'][:7],HOME))<=.0081
        assert all(rr['course_reset']['reset_q7']==HOME and rr['course_reset']['truth_used_by_reset'] is False for rr in r['reset_records'])
    return r

def physical(dest,mode,seed,level,st,variant):
    assert mode=='eval'
    if (dest/'done.json').exists():
        assert s.read(dest/'done.json')==pin(dest,mode),'EVIDENCE_DRIFT';return check(dest,mode,seed,level,st,variant=variant)
    s.prepare(dest);fixed=level==4;course='fixed_home' if fixed else 'mixed58';h=4096 if fixed else 1200
    s.log('ABLATION_RUN_START',mode=mode,seed=seed,course=course,level=level,parent_steps=st['steps'],path=s.rel(dest))
    env=dict(FR3_ABLATION_VARIANT=variant,FR3_MODE=mode,FR3_START=st['steps'],FR3_COUNT=0,FR3_COURSE=course,FR3_RESET_OFFSET=0,FR3_FIXED_LEVEL=0 if fixed else level,FR3_CHECKPOINT=s.inside(ROOT/st['checkpoint']),FR3_SCENE_SEED=seed,FR3_SAMPLE_SEED=seed+101000000,FR3_EVAL_EPISODES=1,FR3_OUTPUT=s.inside(dest/'report.json'))
    s.execute(docker_command(env,'"$LAB" -p /eno/formal/generated/flange_phase1a.py --headless --enable_cameras --mode formal-phase1a --wrist-view-preset compact_up20 --gravity-ff off --seed "$FR3_SCENE_SEED" --steps '+str(h+204)+' --output "$FR3_OUTPUT"'),dest)
    r=check(dest,mode,seed,level,st,variant=variant);s.write(dest/'done.json',pin(dest,mode));return r


REF=json.loads((HERE/'frozen_plan.json').read_text())
P=REF['parent']; DEV=ROOT/'output/stage2_approach_combined_20261205'; SCREEN=ROOT/'output/stage2_random_screen_20261205'

def log(event,**kw):print('[FR3_EI100_'+event+'] '+json.dumps(kw,ensure_ascii=False),flush=True)

def mapping(x,fresh,variant):
    radius=math.hypot(x[14],x[15])*100
    eligible=bool(fresh and x[17]>.5 and x[23]<=.5 and x[28]<=.5)
    t=max(0.,min(1.,(radius-10.)/20.)) if eligible else 0.; w=t*t*(3-2*t)
    se=bool(fresh and x[17]>.5) if variant=='E' else eligible
    st=max(0.,min(1.,(radius-10.)/20.)) if se else 0.; sw=st*st*(3-2*st)
    gain=1+3*w;scale=.09+.09*sw
    expected=[max(-2.,min(2.,v*gain)) if w>0 and i in (14,15) else v for i,v in enumerate(x)]
    return expected,eligible,w,se,sw,gain,scale

def audit_trace(dest,variant):
    active=0; extra=0; n=0; max_scale=0.; max_gain=0.
    with (dest/'transition_private.jsonl').open() as f:
        for line in f:
            row=json.loads(line); spec=row['approach_ablation'];x=row['base_actor_obs30'];a=row['actor_obs30'];assert spec['variant']==variant
            expected,eligible,w,se,sw,gain,scale=mapping(x,spec['coarse_fresh'],variant)
            assert bool(spec['eligible'])==eligible and abs(spec['weight']-w)<1e-5 and abs(spec['input_gain']-gain)<1e-5 and abs(spec['xy_scale_mm']-scale)<1e-5
            if variant=='E':assert bool(spec['scale_eligible'])==se and abs(spec['scale_weight']-sw)<1e-5
            assert max(abs(v-z) for v,z in zip(a,expected))<1e-5
            ik=row['ik_decision']
            if ik['status']!='TRACKING_LAG_HOLD':assert abs(ik['ablation_xy_scale_mm']-scale)<1e-5
            assert row['actor_action5']==row['ppo_raw_action5']
            active+=sw>0;extra+=sw>w+1e-8;n+=1;max_scale=max(max_scale,scale);max_gain=max(max_gain,gain)
    assert n>0
    return dict(policy_steps=n,scale_active_steps=active,new_coverage_steps=extra,max_xy_scale_mm=max_scale,max_input_gain=max_gain)

def approach_metrics(dest):
    # Private geometry is read here on the host AFTER the closed-loop episode, for scoring only.
    rows=[json.loads(x) for x in (dest/'transition_private.jsonl').open()]
    end=next((i+1 for i,r in enumerate(rows) if r['private_joint_geometry']['depth_m']>=0),len(rows))
    pre=rows[:end];pos=[r['tip_world_private_m'] for r in pre]
    path=sum(math.hypot(b[0]-a[0],b[1]-a[1])*1000 for a,b in zip(pos,pos[1:]))
    proj=[];zs=[]
    for r in pre:
        x=r.get('base_actor_obs30',r['actor_obs30']);a=r['ppo_raw_action5'];radius=math.hypot(x[14],x[15])
        if x[17]>.5 and x[23]<=.5 and x[28]<=.5 and radius>1e-9:
            proj.append((x[14]*a[0]+x[15]*a[1])/radius);zs.append(a[2])
    return dict(pre_entry_steps=end,reached_plane=pre[-1]['private_joint_geometry']['depth_m']>=0,
        pre_entry_xy_path_mm=path,pre_entry_z_net_down_mm=(pos[0][2]-pos[-1][2])*1000,
        coarse_only_steps=len(proj),coarse_only_mean_xy_projection=sum(proj)/len(proj) if proj else None,
        coarse_only_mean_z=sum(zs)/len(zs) if zs else None)


# Only host-side audit/scoring uses the precomputed private randomization values.
# They are never sent to the container or policy; physical() passes only the seed.
def verify_randomization(actual,expected):
    assert set(actual)==set(expected),'RANDOMIZATION_KEYS_DRIFT'
    for k,v in expected.items():
        a=actual[k]
        assert len(a)==len(v) and all(math.isfinite(float(x)) and abs(float(x)-y)<=1e-8 for x,y in zip(a,v)), 'RANDOMIZATION_DRIFT '+k

def wilson(k,n):
    if not n:return None
    z=1.959963984540054;p=k/n;den=1+z*z/n
    center=(p+z*z/(2*n))/den;half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [max(0.,center-half),min(1.,center+half)]

ER=ROOT/'output/stage2_E_failure_review_20261206'
ER_SOURCE=ROOT/'stage2_E_failure_review_20261206/frozen_plan.json'

def summarize(rows,decision,error=None):
    n=len(rows);k=sum(bool(r['success']) for r in rows);u=sum(bool(r['unsafe']) for r in rows)
    complete=n==100 and error is None and decision in ('EI100_TARGET_MET_REVIEW','EI100_BELOW_TARGET_REVIEW')
    return dict(protocol=REF['protocol'],decision=decision,planned=100,completed=n,remaining=100-n,successes=k,unsafe=u,failures=n-k,completed_case_fraction=k/n if n else None,independent_success_rate=k/100 if complete else None,sample_target_met=(k>=90) if complete else None,wilson95_completed=wilson(k,n),physical_success_certified=False,training_updates=0,certification_pending=True,error=error,episodes=rows)

def decision_for(rows):
    assert len(rows)==100
    return 'EI100_TARGET_MET_REVIEW' if sum(bool(r['success']) for r in rows)>=90 else 'EI100_BELOW_TARGET_REVIEW'

def main():
    assert (ROOT/'STOP_AFTER_ROUND').is_file(),'KEEP_STAGE1_PAUSED'
    bal=ROOT/'output/stage2_balanced_20261202/state.json';app=ROOT/'output/stage2_approach_20261203/state.json'
    assert s.read(bal).get('decision')=='RETENTION_REGRESSION_REVIEW','BALANCED_NOT_PAUSED'
    assert s.read(app).get('decision')=='FULL_TASK_REGRESSION_REVIEW','APPROACH_NOT_PAUSED'
    states={str(p):s.sha(p) for p in (OLD_STATE,bal,app)};assert states==REF['states'],'TRAINING_STATE_DRIFT'
    plan_hash=s.sha(HERE/'frozen_plan.json')
    def immutable():
        assert all(s.sha(Path(p))==h for p,h in states.items()) and s.sha(ROOT/P['checkpoint'])==P['sha256'] and (ROOT/'STOP_AFTER_ROUND').is_file(),'FROZEN_STATE_DRIFT'
        assert overlay_hashes()==REF['E_overlays'],'E_OVERLAY_DRIFT'
        assert s.sha(ER/'plan.json')==REF['er_plan_sha256'] and s.sha(ER/'summary.json')==REF['er_summary_sha256'] and s.sha(ER_SOURCE)==REF['er_source_plan_sha256'],'E_REVIEW_DRIFT'
        assert s.sha(HERE/'frozen_plan.json')==plan_hash,'FROZEN_PLAN_DRIFT'
    immutable();s.audit()
    baseline=REF['baseline'];assert len(baseline)==26 and len({c['case'] for c in baseline})==26
    assert s.read(ER/'summary.json')['decision']=='E_NEW_INDEPENDENT_TEST_REVIEW'
    assert sum(c['success'] for c in baseline if c['group']=='dev')==12 and sum(c['success'] for c in baseline if c['group']=='i100')==11
    assert sum(c['unsafe'] for c in baseline)==3
    for c in baseline:
        dest=ER/'E'/c['case'];assert pin(dest,'eval')==c['pin']==s.read(dest/'done.json'),'E_REVIEW_EVIDENCE_DRIFT '+c['case']
        r=check(dest,'eval',c['seed'],c['level'],P,variant='E');ep=r['episodes'][0]
        assert bool(ep['candidate_success'])==c['success'] and bool(ep['unsafe'])==c['unsafe']
        assert {k:v['sha256'] for k,v in s.read(dest/'loaded_modules.json').items()}==REF['E_loaded_modules'],'E_MODULE_DRIFT'
        verify_randomization(r['reset_records'][0]['private_reset_params_for_audit_only'],c['expected_private_reset']);audit_trace(dest,'E')
    cases=REF['cases'];seeds=[c['seed'] for c in cases]
    assert len(cases)==len(set(seeds))==len({c['case'] for c in cases})==100
    assert not set(seeds)&set(REF['historical_accessible_seeds']),'LOCAL_SEED_COLLISION'
    known=set();reports=0
    for p in s.OUT.rglob('report.json'):
        if OUT in p.parents:continue
        r=s.read(p);reports+=1
        if isinstance(r.get('seed'),int):known.add(r['seed'])
        for rr in r.get('reset_records',[]):
            if isinstance(rr.get('seed'),int):known.add(rr['seed'])
    assert not set(seeds)&known,'HISTORICAL_SEED_COLLISION'
    OUT.mkdir(parents=True,exist_ok=True)
    plan=dict(frozen_plan_sha256=plan_hash,states=states,protocol=REF['protocol'],training_updates=0)
    pp=OUT/'plan.json'
    if pp.exists():assert s.read(pp)==plan,'PLAN_DRIFT'
    else:s.write(pp,plan)
    s.write(OUT/'historical_seed_audit.json',dict(report_count=reports,known_seeds=sorted(known),overlap=[]))
    rows=[];current=None
    def save(decision,error=None):
        immutable();summary=summarize(rows,decision,error);s.write(OUT/'summary.json',summary)
        archive=ROOT/'output/evidence/stage2_E_independent_100_20261206.tar.gz';archive.parent.mkdir(exist_ok=True);tmp=archive.with_suffix('.tmp')
        def filt(x):return None if any('_incomplete_' in v or v in ('__pycache__','STOP_AFTER_CASE') for v in Path(x.name).parts) else x
        with tarfile.open(tmp,'w:gz',compresslevel=3) as t:
            t.add(OUT,arcname=s.rel(OUT),filter=filt);t.add(HERE,arcname=s.rel(HERE),filter=filt)
        os.replace(tmp,archive);immutable();log('PAUSED' if decision=='PAUSED' else 'INCOMPLETE' if error else 'COMPLETE',decision=decision,completed=len(rows),successes=summary['successes'],unsafe=summary['unsafe'],evidence=str(archive),error=error)
    log('BASELINE_VERIFIED',dev='8/8 + 4/4',failure_replay='11/14',planned=100,historical_reports=reports,training_updates=0)
    try:
        for c in cases:
            current=c['case'];immutable()
            if (HERE/'STOP_AFTER_CASE').exists():save('PAUSED');return
            dest=OUT/'E'/current;r=physical(dest,'eval',c['seed'],4,P,'E')
            assert {k:v['sha256'] for k,v in s.read(dest/'loaded_modules.json').items()}==REF['E_loaded_modules'],'E_MODULE_DRIFT'
            rec=r['reset_records'][0];verify_randomization(rec['private_reset_params_for_audit_only'],c['expected_private_reset'])
            m=s.metrics(dest,r);ep=r['episodes'][0];assert bool(m['success'])==bool(ep['candidate_success']) and bool(m['unsafe'])==bool(ep['unsafe'])
            m.update(variant='E',case=current,course='fixed_home',actual_course=r['course'],private_reset_params_for_audit_only=rec['private_reset_params_for_audit_only']);m.update(approach_metrics(dest));m.update(audit_trace(dest,'E'));m['final_private_geometry']=ep['last_private_geometry'];m['physical_success_certified']=r['physical_success_certified'];rows.append(m)
            s.write(OUT/'summary.json',summarize(rows,'IN_PROGRESS'))
            log('CASE_COMPLETE',case=current,seed=c['seed'],success=m['success'],unsafe=m['unsafe'],reason=m['reason'],completed=len(rows),successes=sum(bool(x['success']) for x in rows),unsafe_total=sum(bool(x['unsafe']) for x in rows),new_coverage_steps=m['new_coverage_steps'])
        save(decision_for(rows))
    except Exception as e:
        save('INCOMPLETE_RUNTIME_REVIEW',dict(case=current,error=repr(e)));raise
if __name__=='__main__':
    try:main()
    except Exception as e:log('STOP',error=repr(e));raise
