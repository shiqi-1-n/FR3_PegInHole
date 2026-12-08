# Original HR audit functions, extracted without scheduler or training dependencies.
import json,math
from pathlib import Path
from types import SimpleNamespace
P=json.loads((Path(__file__).resolve().parents[1]/'fr3_insert/array/plan.json').read_text())
s=SimpleNamespace(read=lambda p:json.loads(Path(p).read_text()))
def audit(dest,c):
    r=s.read(dest/'report.json');assert r['status']=='SIXHOLE_E_EVAL_COMPLETE' and r['seed']==c['seed'] and r['target_id']==c['target_id'] and r['policy_loaded'] and r['training_updates']==0 and not r['truth_used_by_reset'] and not r['physical_success_certified'] and r['loaded_checkpoint_sha256']==P['parent']['sha256']
    for key in ('array_center_world_m','mount_xy_in_link8_m','mount_roll_pitch_deg'):
        assert all(abs(x-y)<1e-8 for x,y in zip(r['private_scene'][key],c[key])),'RANDOMIZATION_DRIFT '+key
    mods=s.read(dest/'loaded_modules.json');assert all(mods[k]['sha256']==h for k,h in P['E_loaded_modules'].items()) and all(mods[k[:-3]]['sha256']==h for k,h in P['E_overlays'].items())
    with (dest/'transition_private.jsonl').open() as f:rows=[json.loads(x) for x in f]
    assert len(rows)==r['steps'] and 1<=len(rows)<=P['horizon']
    for i,row in enumerate(rows):
        assert row['policy_step']==i+1 and row['terminated']==(i==len(rows)-1) and not row['truncated'] and row['actor_action5']==row['ppo_raw_action5']
        x=row['base_actor_obs30'];spec=row['approach_ablation'];
        assert spec['coarse_fresh']==row['pre_legal_global']['coarse_fresh']
        if row['pre_legal_global']['source']=='history':assert not spec['coarse_fresh'] and x[17]>.5 and row['pre_legal_global']['independent_fixed'] is False,'HISTORY_MARKED_FRESH'
        if i>0:assert max(abs(a-b) for a,b in zip(x,rows[i-1]['post_obs30']))<1e-6,'OBS_ALIGNMENT_DRIFT'
        radius=math.hypot(x[14],x[15])*100;fresh=spec['coarse_fresh'];eligible=fresh and x[17]>.5 and x[23]<=.5 and x[28]<=.5;scale_eligible=fresh and x[17]>.5
        t=max(0.,min(1.,(radius-10)/20)) if eligible else 0.;w=t*t*(3-2*t);t=max(0.,min(1.,(radius-10)/10)) if scale_eligible else 0.;sw=t*t*(3-2*t);gain=1+3*w;ft=max(0.,min(1.,(radius-30)/40)) if scale_eligible else 0.;fw=ft*ft*(3-2*ft);scale=.09+.09*sw+.36*fw
        assert abs(spec['far_scale_weight']-fw)<1e-5 and abs(spec['xy_scale_mm']-scale)<1e-5 and abs(spec['input_gain']-gain)<1e-5 and spec['variant']=='E'
        expected=[max(-2.,min(2.,v*gain)) if i in (14,15) else v for i,v in enumerate(x)];assert max(abs(a-b) for a,b in zip(row['actor_obs30'],expected))<1e-5
        if row['ik_decision']['status']!='TRACKING_LAG_HOLD':assert abs(row['ik_decision']['ablation_xy_scale_mm']-scale)<1e-5
    assert r['candidate_success']==rows[-1]['success'] and r['unsafe']==bool(rows[-1]['safety'])
    assert r['coarse_valid_steps']==sum(x['base_actor_obs30'][17]>.5 for x in rows)
    assert r['coarse_fresh_steps']==sum(x['approach_ablation']['coarse_fresh'] for x in rows)
    assert r['history_coarse_steps']==sum(x['pre_legal_global']['source']=='history' for x in rows)
    files=list((dest/'sensor_samples').glob('*.npz'));assert 1<=len(files)<=24,'SENSOR_EVIDENCE_MISSING_OR_OVER_BUDGET'
    if r['candidate_success']:assert r['hold_steps']>=4 and r['last_private_geometry']['depth_m']>=.020 and not r['wrong_hole_ids'] and not r['unsafe']
    return {k:r[k] for k in ('seed','target_id','steps','candidate_success','unsafe','reason','max_depth_m','min_entry_radial_m','plate_peak_N','pedestal_peak_N','coarse_valid_steps','coarse_fresh_steps','history_coarse_steps','legal_target_abort','wrist_valid_steps','memory_valid_steps','perception_ms_p50','perception_ms_p95')}

def audit_home_failure(dest,c):
    r=s.read(dest/'report.json')
    assert r['status']=='ERROR' and r.get('error')=="RuntimeError('NO_LEGAL_TARGET_AT_HOME')",'UNCLASSIFIED_RUNTIME_FAILURE'
    assert r['seed']==c['seed'] and r['target_id']==c['target_id'] and not r['policy_loaded'] and r['training_updates']==0 and not r['truth_used_by_reset'] and not r['physical_success_certified']
    assert not (dest/'transition_private.jsonl').exists(),'UNEXPECTED_ROLLOUT'
    for key in ('array_center_world_m','mount_xy_in_link8_m','mount_roll_pitch_deg'):
        assert len(r['private_scene'][key])==len(c[key]) and all(abs(x-y)<1e-8 for x,y in zip(r['private_scene'][key],c[key])),'RANDOMIZATION_DRIFT '+key
    mods=s.read(dest/'loaded_modules.json');assert all(mods[k]['sha256']==h for k,h in P['E_loaded_modules'].items()) and all(mods[k[:-3]]['sha256']==h for k,h in P['E_overlays'].items())
    assert 1<=len(list((dest/'sensor_samples').glob('*.npz')))<=24,'MISSING_HOME_SENSOR_EVIDENCE'
    return dict(seed=c['seed'],target_id=c['target_id'],steps=0,candidate_success=False,unsafe=False,reason='NO_LEGAL_TARGET_AT_HOME',max_depth_m=None,min_entry_radial_m=None,plate_peak_N=None,pedestal_peak_N=None,coarse_valid_steps=0,coarse_fresh_steps=0,history_coarse_steps=0,legal_target_abort=True,wrist_valid_steps=0,memory_valid_steps=0,perception_ms_p50=None,perception_ms_p95=None,preaction_failure=True,contact_not_verified=True)

def audit_case(dest,c):
    if s.read(dest/'report.json').get('error')=="RuntimeError('NO_LEGAL_TARGET_AT_HOME')":return audit_home_failure(dest,c)
    return dict(audit(dest,c),preaction_failure=False,contact_not_verified=False)
