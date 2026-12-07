"""Pure PPO aggregation. Reads only legal rollout arrays and scalar reward/done."""
import argparse, hashlib, json, os, random
from pathlib import Path
import numpy as np
import torch
from ppo_core import ActorCritic, PPOTrainer
from phase1a_gae import compute_gae
from fresh_observation import OBS_DIM, SCHEMA
TASK='FR3_V2_FRESH_STAGE1_20261201'
KEYS={'obs','z','old_logp','value','next_value','reward','terminated','truncated'}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def atomic_json(p,obj):
    p=Path(p);t=p.with_suffix('.tmp');t.write_text(json.dumps(obj,indent=2,allow_nan=False));os.replace(t,p)
def run(plan_path,dest):
    plan=json.loads(Path(plan_path).read_text());dest=Path(dest);dest.mkdir(parents=True,exist_ok=True)
    if (dest/'report.json').exists() or (dest/'child.pt').exists():raise RuntimeError('UPDATE_OUTPUT_EXISTS')
    ck=Path(plan['parent']); assert sha(ck)==plan['parent_sha256']
    parent=torch.load(ck,map_location='cpu',weights_only=True)
    assert parent['task']==TASK and parent['observation_schema']==SCHEMA and parent['global_steps']==plan['start']
    torch.set_num_threads(2); seed=int(plan['update_seed']);torch.manual_seed(seed);np.random.seed(seed%(2**32));random.seed(seed)
    actor=ActorCritic(obs_dim=OBS_DIM);actor.load_state_dict(parent['policy_state_dict'],strict=True)
    trainer=PPOTrainer(actor);trainer.optimizer.load_state_dict(parent['optimizer_state_dict'])
    assert all(g['lr']==trainer.cfg.learning_rate for g in trainer.optimizer.param_groups)
    batches=[]; seen=set(); max_lp_error=0.;max_value_error=0.
    for item in plan['buffers']:
        p=Path(item['path']);assert str(p) not in seen;seen.add(str(p));assert sha(p)==item['sha256']
        with np.load(p,allow_pickle=False) as z:
            assert set(z.files)==KEYS; d={k:z[k] for k in KEYS}
        n=len(d['reward']);assert 1<=n<=1200 and n==item['steps']
        assert d['obs'].shape==(n,OBS_DIM) and d['z'].shape==(n,5)
        assert all(d[k].shape==(n,) for k in KEYS-{'obs','z'}) and all(np.isfinite(v).all() for v in d.values())
        t=d['terminated'];tr=d['truncated'];assert t.dtype==tr.dtype==np.bool_ and not (t&tr).any() and (t|tr)[-1] and not (t|tr)[:-1].any()
        with torch.no_grad():
            lp,val,_=actor.evaluate(torch.from_numpy(d['obs']),torch.from_numpy(d['z']))
            lp_err=float(np.max(np.abs(lp.numpy()-d['old_logp'])));v_err=float(np.max(np.abs(val.numpy()-d['value'])))
        # GPU sampling vs CPU recompute: permit small floating point differences only.
        if lp_err>0.002 or v_err>0.002:raise RuntimeError(f'PARENT_POLICY_MISMATCH {lp_err} {v_err}')
        if n>1 and np.max(np.abs(d['next_value'][:-1]-d['value'][1:]))>0.002:raise RuntimeError('VALUE_CHAIN_MISMATCH')
        max_lp_error=max(max_lp_error,lp_err);max_value_error=max(max_value_error,v_err)
        adv,ret=compute_gae(d['reward'],d['value'],d['next_value'],t,tr,gamma=trainer.cfg.gamma,gae_lambda=trainer.cfg.gae_lambda)
        batches.append((d['obs'],d['z'],d['old_logp'],np.asarray(ret),np.asarray(adv)))
    assert len(batches)>=4
    args=[np.concatenate([b[i] for b in batches]) for i in range(5)];n=len(args[0]);assert n>=1024
    update=trainer.update(*args)
    assert all(torch.isfinite(v).all().item() for v in actor.parameters())
    npr=np.random.get_state(); rng={'torch':torch.get_rng_state(),'cuda':[],'python':random.getstate(),'numpy':(npr[0],npr[1].tolist(),npr[2],npr[3],npr[4])}
    progress=plan['start']+n; tmp=dest/'child.tmp';out=dest/'child.pt'
    torch.save({'task':TASK,'observation_schema':SCHEMA,'global_steps':progress,'scene_seed':None,'policy_state_dict':actor.state_dict(),'optimizer_state_dict':trainer.optimizer.state_dict(),'rng':rng,'physical_insertion_success_certified':False,'parent_sha256':plan['parent_sha256'],'update_seed':seed},tmp)
    with tmp.open('rb') as f:os.fsync(f.fileno())
    os.replace(tmp,out)
    result=dict(status='AGGREGATE_UPDATE_COMPLETE',parent_sha256=plan['parent_sha256'],child_sha256=sha(out),start=plan['start'],global_steps=progress,steps=n,scenes=len(batches),max_logp_recompute_error=max_lp_error,max_value_recompute_error=max_value_error,update=update)
    atomic_json(dest/'report.json',result);print('[FR3_AGGREGATE_UPDATE_COMPLETE]',json.dumps(result),flush=True);return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('plan');p.add_argument('dest');a=p.parse_args();run(a.plan,a.dest)
