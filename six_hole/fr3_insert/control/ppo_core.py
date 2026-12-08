"""Small, auditable pure PPO.  No simulator truth, IK or scene imports.

Observations are fixed-length legal ActorFeatures. A privileged reward scalar is
used only by the rollout trainer; it cannot enter actor input or action guard.
"""
from __future__ import annotations
import torch
from torch import nn
from fresh_observation import OBS_DIM, SCHEMA

TASK = "FR3_V2_FRESH_STAGE1_20261201"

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

def deterministic_action(actor,x):
    from unittest.mock import patch
    from torch.distributions import Normal
    def at_mean(dist,sample_shape=torch.Size()):return dist.loc.expand(torch.Size(sample_shape)+dist.loc.shape)
    with torch.no_grad():
        inp=x.reshape(1,OBS_DIM); mu=actor.actor(inp)
        with patch.object(Normal,'sample',at_mean),patch.object(Normal,'rsample',at_mean):a,z,*_=actor.act(inp)
        if tuple(a.shape)!=(1,5) or not torch.allclose(z,mu,atol=1e-5,rtol=1e-5) or not torch.isfinite(a).all() or torch.any(torch.abs(a)>1.00001):raise RuntimeError('EVAL_DETERMINISTIC_ACTION_INVALID')
        return a

