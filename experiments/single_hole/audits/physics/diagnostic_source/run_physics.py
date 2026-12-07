#!/usr/bin/env python3
"""Host-only serial runner. No policy eval or training; archive every attempt."""
import json,math,sys,tarfile,time,traceback
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import scheduler as s
ROOT=s.ROOT; E=ROOT/'stage2_E_independent_100_20261206'; SEED=2026120702
CASES=('bottom','rim')
def log(event,**kw):print('[FR3_SINGLE_PHYSICS_'+event+'] '+json.dumps(kw,ensure_ascii=False),flush=True)
def pins():
    for path,h in s.read(HERE/'pins.json').items():assert s.sha(path)==h,'PIN_DRIFT '+path

def validate(d,case,plan):
    r=s.read(d/'report.json')
    if r.get('status')!='PHYSICS_PROBE_COMPLETE':raise RuntimeError(f"{case}: {r.get('error')}\n{r.get('traceback','')}")
    assert r['seed']==SEED and r['diagnostic_only'] and r['updates']==[] and r['completed_steps']==0 and r['policy_rollout_steps']==r['training_updates']==0
    for n,h in plan['E_overlays'].items():
        assert r['stage2_overlay_sha256'][n]==(s.sha(HERE/n) if n=='phase1a_entrypoint.py' else h),n
    mods=s.read(d/'loaded_modules.json');assert {k:v['sha256'] for k,v in mods.items()}==plan['E_loaded_modules']
    p=r['physics_probe'];assert p['case']==case and p['diagnostic_only'] and p['policy_rollout_steps']==p['training_updates']==0
    path=d/'physics_substeps.jsonl'
    rows=[json.loads(line) for line in path.open()];assert len(rows)==p['samples']+1 and rows[0]==p['initial'] and rows[-1]==p['last']
    for i,row in enumerate(rows[1:]):
        assert row['control']==i//12 and row['substep']==i%12,'SUBSTEP_GAP'
        for k in ('wall','bottom','net'):assert math.isfinite(row['forces_N'][k]) and row['forces_N'][k]>=0
    for k in ('wall','bottom','net'):
        assert abs(max((r['forces_N'][k] for r in rows[1:]),default=0.)-p['max_'+k+'_N'])<1e-8
    for k in ('bottom_overlap_bound_mm','bore_radial_excess_bound_mm','rim_vertical_overlap_bound_mm','deepest_cap_depth_mm','reference_depth_mm'):
        expected=max((r[k] for r in rows[1:]),default=0. if 'bound' in k else -100.)
        assert abs(expected-p['max_'+k])<1e-8,k
    expected='bottom' if case=='bottom' else 'wall'
    first=next((r for r in rows[1:] if r['forces_N'][expected]>=.5),None);assert first==p['first_expected_contact']
    ok=bool(first and abs(first['deepest_cap_depth_mm']-(30 if case=='bottom' else 0))<=1.0 and p['max_bottom_overlap_bound_mm']<=.5 and p['max_bore_radial_excess_bound_mm' if case=='bottom' else 'max_rim_vertical_overlap_bound_mm']<=.5 and p['max_reference_depth_mm']>=(30 if case=='bottom' else 0) and max(p['max_wall_N'],p['max_bottom_N'],p['max_net_N'])<=10 and p['stop_reason']=='BOUNDED_CONTACT_PROBE_COMPLETE')
    assert ok==p['contact_response_candidate']
    return {k:p[k] for k in ('case','samples','stop_reason','contact_response_candidate','expected_contact_near_surface','geometric_bounds_within_limit','reference_reached_surface','force_within_limit','max_wall_N','max_bottom_N','max_net_N','max_bottom_overlap_bound_mm','max_bore_radial_excess_bound_mm','max_rim_vertical_overlap_bound_mm','max_deepest_cap_depth_mm','max_reference_depth_mm')}

def main():
    out=ROOT/'output'/'single_E_physics_20261207'/str(time.time_ns());out.mkdir(parents=True)
    result={'status':'INCOMPLETE_REVIEW','diagnostic_only':True,'physical_success_certified':False,'collision_response_audited':False,'training_updates':0,'policy_rollout_steps':0,'seed':SEED,'completed':[],'cases':{},'error':None};rc=0
    try:
        pins();s.ensure_idle();plan=s.read(E/'frozen_plan.json');log('BASELINE_MATCH',pins=len(s.read(HERE/'pins.json')),cases=list(CASES))
        for case in CASES:
            d=out/case;d.mkdir()
            env=dict(FR3_PHYSICS_CASE=case,FR3_ABLATION_VARIANT='E',FR3_MODE='eval',FR3_START=100734,FR3_COUNT=0,FR3_COURSE='fixed_home',FR3_RESET_OFFSET=0,FR3_FIXED_LEVEL=0,FR3_SCENE_SEED=SEED,FR3_SAMPLE_SEED=SEED+101000000,FR3_EVAL_EPISODES=1,FR3_OUTPUT=s.inside(d/'report.json'))
            cmd=s.docker_command(env,'"$LAB" -p /eno/formal/generated/flange_phase1a.py --headless --enable_cameras --mode formal-phase1a --wrist-view-preset compact_up20 --gravity-ff off --seed "$FR3_SCENE_SEED" --steps 4300 --output "$FR3_OUTPUT"')
            assert cmd[-3]==s.IMG
            mounts=[]
            for name in plan['E_overlays']:
                src=HERE/name if name=='phase1a_entrypoint.py' else E/'overlay'/name
                mounts+=['-v',f'{src}:/eno/train/src/{name}:ro']
            mounts+=['-v',f'{HERE/"single_physics_probe.py"}:/eno/train/src/single_physics_probe.py:ro']
            try:s.execute(cmd[:-3]+mounts+cmd[-3:],d)
            except Exception as exc:
                if (d/'report.json').exists():
                    r=s.read(d/'report.json');raise RuntimeError(f"{case}: {exc}; {r.get('error')}\n{r.get('traceback','')}") from exc
                raise
            p=validate(d,case,plan);result['cases'][case]=p;result['completed'].append(case);s.write(out/'summary.json',result);log('CASE_COMPLETE',**p)
        pins();result['status']='CONTACT_DIAGNOSTIC_PASS_REVIEW' if all(p['contact_response_candidate'] for p in result['cases'].values()) else 'CONTACT_EVIDENCE_REVIEW_REQUIRED'
    except Exception as exc:result.update(error=repr(exc),traceback=traceback.format_exc());rc=1
    finally:
        s.write(out/'summary.json',result)
        dest=ROOT/'output/evidence'/('single_E_physics_20261207_'+out.name+'.tar.gz');dest.parent.mkdir(parents=True,exist_ok=True)
        with tarfile.open(dest,'x:gz') as tar:
            tar.add(out,arcname='results');tar.add(HERE,arcname='diagnostic_source',filter=lambda t:None if '__pycache__' in t.name else t)
        log('COMPLETE',status=result['status'],completed=result['completed'],cases=result['cases'],error=result['error'],evidence=str(dest))
    return rc
if __name__=='__main__':raise SystemExit(main())
