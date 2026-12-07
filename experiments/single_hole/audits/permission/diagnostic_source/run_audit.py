#!/usr/bin/env python3
"""Host-only runner for three paired diagnostic scenes, not a success-rate test."""
import json,math,sys,tarfile,time,traceback
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import scheduler as s
ROOT=s.ROOT; E=ROOT/'stage2_E_independent_100_20261206'; PLAN=s.read(E/'frozen_plan.json'); SEED=2026120701
CASES=('base','A_hole','B_mount')
EXPECTED={'base':([.5,0,.4],[0,0],[0,0]),'A_hole':([.47,.03,.4],[0,0],[0,0]),'B_mount':([.5,0,.4],[.004,-.004],[.8,-.8])}

def log(event,**kw):print('[FR3_SINGLE_PERMISSION_'+event+'] '+json.dumps(kw,ensure_ascii=False),flush=True)
def diff(a,b):return max(abs(x-y) for x,y in zip(a,b))
def pose_delta(a,b):
    p=math.sqrt(sum((x-y)**2 for x,y in zip(a['p'],b['p'])))*1000
    # tr(Ra^T Rb), stable to float32 conversion noise.
    c=(sum(a['R'][i][j]*b['R'][i][j] for i in range(3) for j in range(3))-1)/2
    return {'translation_mm':p,'rotation_deg':math.degrees(math.acos(max(-1,min(1,c))))}
def pose_ok(d,p,r):return d['translation_mm']<=p and d['rotation_deg']<=r

def validate_case(report,case):
    if report.get('status')!='PERMISSION_PROBE_COMPLETE':
        raise RuntimeError(f"{case}: PROBE_REPORT_{report.get('status')}: {report.get('error')}\n{report.get('traceback','')}")
    assert report['seed']==SEED and report['diagnostic_only'] and report['updates']==[] and report['completed_steps']==0, f'{case}: DIAGNOSTIC_CONTRACT_MISMATCH'
    assert report['loaded_checkpoint_sha256']==PLAN['parent']['sha256']
    for n,h in PLAN['E_overlays'].items():
        if n!='phase1a_entrypoint.py':assert report['stage2_overlay_sha256'][n]==h,n
    p=report['permission_probe'];assert p['case']==case and p['training_updates']==p['policy_rollout_steps']==0
    truth=p['private_scene']; h,m,t=EXPECTED[case]
    assert diff(truth['hole_center_world_m'],h)<1e-9 and diff(truth['mount_xy_in_link8_m'],m)<1e-9 and diff(truth['mount_roll_pitch_deg'],t)<1e-9
    assert p['counterfactual']['exact_match'] and p['counterfactual']['no_physics_step']
    c=p['counterfactual'];assert c['original']==c['changed_private']==c['blocked_private'] and c['original']['decision']['status']=='JOINT_TARGET_READY'
    assert len(p['observation_checks'])>=2 and set(p['cameras'])=={'top','oblique','wrist'}
    return p

def compare(base,other):
    out={'home_target_max_delta_rad':diff(base['home_target'],other['home_target']),'q_max_delta_rad':diff(base['q7'],other['q7']),'link8':pose_delta(base['link8'],other['link8']), 'cameras':{}}
    for n in ('top','oblique','wrist'):
        out['cameras'][n]={k:pose_delta(base['cameras'][n][k],other['cameras'][n][k]) for k in ('fabric','ros')}
    out['wrist_relative']=pose_delta(base['cameras']['wrist']['relative_to_link8'],other['cameras']['wrist']['relative_to_link8'])
    out['fixed_mount_metadata_same']=base['wrist_config']==other['wrist_config']
    # Tolerances set prospectively; settled encoder pose is not bit-identical.
    out['pass']=out['home_target_max_delta_rad']<=1e-8 and out['q_max_delta_rad']<=.002 and pose_ok(out['link8'],.8,.2) and all(pose_ok(out['cameras'][n][k],.05,.05) for n in ('top','oblique') for k in ('fabric','ros')) and all(pose_ok(out['cameras']['wrist'][k],1.,.25) for k in ('fabric','ros')) and pose_ok(out['wrist_relative'],.1,.1) and out['fixed_mount_metadata_same']
    return out

def pins():
    for path,h in s.read(HERE/'pins.json').items():assert s.sha(path)==h,'PIN_DRIFT '+path

def main():
    out=ROOT/'output'/'single_E_permission_20261207_r2'/str(time.time_ns());out.mkdir(parents=True)
    result={'status':'INCOMPLETE_REVIEW','diagnostic_revision':'r2_live_fabric_ros_conversion','diagnostic_only':True,'physical_success_certified':False,'training_updates':0,'policy_rollout_steps':0,'seed':SEED,'completed':[],'thresholds':{'q_rad':.002,'link8_mm_deg':[.8,.2],'fixed_camera_mm_deg':[.05,.05],'wrist_world_mm_deg':[1.,.25],'wrist_relative_mm_deg':[.1,.1]},'error':None}
    rc=0
    try:
        pins();s.ensure_idle();log('BASELINE_MATCH',pins=len(s.read(HERE/'pins.json')),cases=list(CASES))
        probes={}
        for case in CASES:
            d=out/case;d.mkdir()
            env=dict(FR3_PERMISSION_CASE=case,FR3_ABLATION_VARIANT='E',FR3_MODE='eval',FR3_START=100734,FR3_COUNT=0,FR3_COURSE='fixed_home',FR3_RESET_OFFSET=0,FR3_FIXED_LEVEL=0,FR3_CHECKPOINT=s.inside(ROOT/PLAN['parent']['checkpoint']),FR3_SCENE_SEED=SEED,FR3_SAMPLE_SEED=SEED+101000000,FR3_EVAL_EPISODES=1,FR3_OUTPUT=s.inside(d/'report.json'))
            cmd=s.docker_command(env,'"$LAB" -p /eno/formal/generated/flange_phase1a.py --headless --enable_cameras --mode formal-phase1a --wrist-view-preset compact_up20 --gravity-ff off --seed "$FR3_SCENE_SEED" --steps 4300 --output "$FR3_OUTPUT"')
            assert cmd[-3]==s.IMG
            mounts=[]
            for name in PLAN['E_overlays']:
                src=HERE/name if name=='phase1a_entrypoint.py' else E/'overlay'/name
                mounts+=['-v',f'{src}:/eno/train/src/{name}:ro']
            mounts+=['-v',f'{HERE/"single_permission_probe.py"}:/eno/train/src/single_permission_probe.py:ro']
            s.execute(cmd[:-3]+mounts+cmd[-3:],d)
            report=s.read(d/'report.json');assert report['stage2_overlay_sha256']['phase1a_entrypoint.py']==s.sha(HERE/'phase1a_entrypoint.py')
            mods=s.read(d/'loaded_modules.json');assert {k:v['sha256'] for k,v in mods.items()}==PLAN['E_loaded_modules']
            probes[case]=validate_case(report,case);result['completed'].append(case);s.write(out/'summary.json',result);log('CASE_COMPLETE',case=case,observe_checks=len(probes[case]['observation_checks']),C=True)
        result['A']=compare(probes['base'],probes['A_hole']);result['B']=compare(probes['base'],probes['B_mount']);result['C_all_three']=True
        pins();result['status']='ABC_DIAGNOSTIC_PASS_REVIEW' if result['A']['pass'] and result['B']['pass'] else 'ABC_POSE_REVIEW_REQUIRED'
    except Exception as exc:
        result.update(error=repr(exc),traceback=traceback.format_exc());rc=1
    finally:
        s.write(out/'summary.json',result)
        dest=ROOT/'output/evidence'/('single_E_permission_20261207_r2_'+out.name+'.tar.gz');dest.parent.mkdir(parents=True,exist_ok=True)
        with tarfile.open(dest,'x:gz') as tar:
            tar.add(out,arcname='results');tar.add(HERE,arcname='diagnostic_source',filter=lambda t:None if '__pycache__' in t.name else t)
        log('COMPLETE',status=result['status'],completed=result['completed'],A=result.get('A',{}).get('pass'),B=result.get('B',{}).get('pass'),C=result.get('C_all_three'),error=result['error'],evidence=str(dest))
    return rc
if __name__=='__main__':raise SystemExit(main())
