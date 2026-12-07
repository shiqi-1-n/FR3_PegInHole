import ast,hashlib,json,math,random
from pathlib import Path
p=Path(__file__).resolve().parent
ref=json.loads((p/'frozen_plan.json').read_text());ns={'REF':ref,'math':math}
tree=ast.parse((p/'run_eval.py').read_text());wanted={'mapping','audit_trace','wilson','summarize','decision_for','verify_randomization'}
exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in wanted],type_ignores=[]),'test','exec'),ns)
for name,h in ref['E_overlays'].items():assert hashlib.sha256((p/'overlay'/name).read_bytes()).hexdigest()==h
seeds=[c['seed'] for c in ref['cases']];assert seeds==random.Random(202612060100).sample(range(1800000000,1900000000),100) and len(set(seeds))==100 and not set(seeds)&set(ref['historical_accessible_seeds'])
for c in ref['cases']:
 r=c['expected_private_reset'];assert .45<=r['hole_w'][0]<=.55 and -.05<=r['hole_w'][1]<=.05 and r['hole_w'][2]==.4 and all(abs(x)<=.005 for x in r['mount_xy_link8']) and all(abs(x)<=1 for x in r['mount_tilt_deg'])
for k in range(101):
 rows=[dict(success=j<k,unsafe=j>=k) for j in range(100)];dec=ns['decision_for'](rows);assert dec==('EI100_TARGET_MET_REVIEW' if k>=90 else 'EI100_BELOW_TARGET_REVIEW')
 s=ns['summarize'](rows,dec);assert s['sample_target_met']==(k>=90) and s['independent_success_rate']==k/100 and s['unsafe']==100-k
 assert ns['summarize'](rows[:99],'PAUSED')['independent_success_rate'] is None
 assert ns['summarize'](rows,'INCOMPLETE_RUNTIME_REVIEW',{'error':'test'})['sample_target_met'] is None
for fresh in (False,True):
 for coarse in (0,1):
  for wrist in (0,1):
   for memory in (0,1):
    for r in (0,5,10,15,20,25,30,40,60):
     x=[0.]*30;x[14]=r/100;x[17]=coarse;x[23]=wrist;x[28]=memory
     e=ns['mapping'](x,fresh,'E');d=ns['mapping'](x,fresh,'D');assert e[0]==d[0] and e[5]==d[5] and e[6]>=d[6] and .09<=e[6]<=.18
     if r<=10 or not fresh or not coarse:assert e[6]==.09
print('4 overlay hashes; 100 new seed/parameter checks; 101 score boundaries plus partial/error checks; 144 E/D mapping cases: PASS')
