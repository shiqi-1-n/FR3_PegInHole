"""Small, auditable pure PPO.  No simulator truth, IK or scene imports.

Observations are fixed-length legal ActorFeatures. A privileged reward scalar is
used only by the rollout trainer; it cannot enter actor input or action guard.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import torch
from torch import nn

class ActorCritic(nn.Module):
    def __init__(self,obs_dim=54,act_dim=5,hidden=128):
        super().__init__()
        def mlp(out):return nn.Sequential(nn.Linear(obs_dim,hidden),nn.Tanh(),nn.Linear(hidden,hidden),nn.Tanh(),nn.Linear(hidden,out))
        self.actor=mlp(act_dim)
        self.critic=mlp(1)
        self.logstd=nn.Parameter(torch.full((act_dim,),-0.7))
    def distribution(self,obs):
        return torch.distributions.Normal(self.actor(obs),self.logstd.clamp(-5.,1.).exp())
    @staticmethod
    def corrected_logp(dist,z):
        a=torch.tanh(z)
        # stable tanh Jacobian; clamp is for numerical protection only
        return (dist.log_prob(z)-torch.log(1.-a.square()+1e-6)).sum(-1)
    def act(self,obs):
        with torch.no_grad():
            d=self.distribution(obs)
            z=d.sample()
            return torch.tanh(z),z,self.corrected_logp(d,z),self.critic(obs).squeeze(-1)
    def evaluate(self,obs,z):
        d=self.distribution(obs)
        return self.corrected_logp(d,z),self.critic(obs).squeeze(-1),d.entropy().sum(-1)

@dataclass(frozen=True)
class PPOConfig:
    gamma:float=.99
    gae_lambda:float=.95
    clip_ratio:float=.2
    learning_rate:float=3e-4
    update_epochs:int=4
    minibatch:int=32
    value_coeff:float=.5
    entropy_coeff:float=.001
    max_grad_norm:float=.5

class PPOTrainer:
    def __init__(self,policy:ActorCritic,cfg:PPOConfig=PPOConfig()):
        self.policy=policy;self.cfg=cfg
        self.optimizer=torch.optim.Adam(policy.parameters(),lr=cfg.learning_rate)
    @staticmethod
    def gae(reward,value,terminal,last_value,gamma=.99,lam=.95):
        # terminal=True means genuine MDP terminal; time-limit bootstrap is
        # handled by the caller supplying next-state value when not terminal.
        r=np.asarray(reward,np.float64);v=np.asarray(value,np.float64)
        d=np.asarray(terminal,dtype=bool)
        if r.shape!=v.shape or r.shape!=d.shape or r.ndim!=1:raise ValueError('GAE_SHAPE_INVALID')
        adv=np.zeros_like(r);nxt=float(last_value);acc=0.
        for t in reversed(range(len(r))):
            nonterminal=1.-float(d[t])
            delta=r[t]+gamma*nxt*nonterminal-v[t]
            acc=delta+gamma*lam*nonterminal*acc
            adv[t]=acc;nxt=v[t]
        return adv,adv+v
    def update(self,obs,z,old_logp,returns,advantages):
        pol=self.policy;device=next(pol.parameters()).device
        x=torch.as_tensor(np.asarray(obs),dtype=torch.float32,device=device)
        z=torch.as_tensor(np.asarray(z),dtype=torch.float32,device=device)
        lp=torch.as_tensor(np.asarray(old_logp),dtype=torch.float32,device=device)
        ret=torch.as_tensor(np.asarray(returns),dtype=torch.float32,device=device)
        adv=torch.as_tensor(np.asarray(advantages),dtype=torch.float32,device=device)
        if x.ndim!=2 or x.shape[1]!=54 or z.shape!=(len(x),5) or any(t.shape!=(len(x),) for t in (lp,ret,adv)):
            raise ValueError('PPO_ROLLOUT_SHAPE_INVALID')
        if len(x)<4 or not all(torch.isfinite(t).all().item() for t in (x,z,lp,ret,adv)):
            raise ValueError('PPO_ROLLOUT_FINITE_OR_SIZE_INVALID')
        adv=(adv-adv.mean())/(adv.std(unbiased=False)+1e-8)
        before=torch.cat([p.detach().flatten() for p in pol.parameters()]).clone()
        losses=[]
        for _ in range(self.cfg.update_epochs):
            for idx in torch.randperm(len(x),device=device).split(self.cfg.minibatch):
                new_lp,val,entropy=pol.evaluate(x[idx],z[idx])
                ratio=(new_lp-lp[idx]).clamp(-20,20).exp()
                s1=ratio*adv[idx];s2=ratio.clamp(1-self.cfg.clip_ratio,1+self.cfg.clip_ratio)*adv[idx]
                loss=-torch.minimum(s1,s2).mean()+self.cfg.value_coeff*(val-ret[idx]).square().mean()-self.cfg.entropy_coeff*entropy.mean()
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(pol.parameters(),self.cfg.max_grad_norm)
                self.optimizer.step()
                losses.append(float(loss.detach().cpu()))
        after=torch.cat([p.detach().flatten() for p in pol.parameters()])
        delta=float(torch.linalg.vector_norm(after-before))
        if not np.isfinite(delta) or delta<=0:raise RuntimeError('PPO_PARAMETERS_NOT_UPDATED')
        return {'num_transitions':len(x),'parameter_delta_l2':delta,
                'mean_loss':float(np.mean(losses)),'ppo_update_performed':True}
