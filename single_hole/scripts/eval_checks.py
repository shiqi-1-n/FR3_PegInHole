"""Host-only scoring checks extracted unchanged from historical E evaluator.
No simulator or policy imports.
"""
import math, json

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
