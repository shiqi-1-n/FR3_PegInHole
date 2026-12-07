"""Stage0-only evidence gate: static USD collision authored + legal RGB-D.

This is NOT a PhysX contact/collision-response certificate. It allows only
precontact PPO rollouts. Contact descent remains separately blocked by the
existing Action/Reward safety guards. No private world poses enter actor/IK.
"""
from __future__ import annotations
import numpy as np
from physical_episode_reset import EpisodeSpec, EpisodeSampler

class StaticPrecontactGate:
    def __init__(self, nominal_hole_world_m):
        self.sampler=EpisodeSampler(nominal_hole_world_m)
        self.private_spec=None
        self.status='NOT_RESET'
        self.used_episode_seeds=set()
    def begin_preauthored(self, episode, seed, spec):
        if not isinstance(spec,EpisodeSpec) or spec.episode!=episode or spec.seed!=seed:
            raise RuntimeError('STATIC_SCENE_PREAUTHORED_SPEC_INVALID')
        if episode!=0 or seed in self.used_episode_seeds or self.private_spec is not None:
            raise RuntimeError('STATIC_STAGE0_REQUIRES_ONE_FRESH_SCENE_PER_PROCESS')
        b=self.sampler.bounds
        n=self.sampler.nominal_hole
        p=np.asarray(spec.hole_center_w_m,float)
        m=np.asarray(spec.mount_offset_link8_xy_m,float)
        t=np.asarray(spec.mount_roll_pitch_deg,float)
        if (p.shape!=(3,) or m.shape!=(2,) or t.shape!=(2,) or
            not np.isfinite(p).all() or not np.isfinite(m).all() or not np.isfinite(t).all() or
            np.any(np.abs(p[:2]-n[:2])>b.hole_halfwidth_m+1e-7) or
            abs(p[2]-n[2])>1e-6 or
            np.any(np.abs(m)>b.mount_halfwidth_m+1e-7) or
            np.any(np.abs(t)>b.mount_tilt_max_deg+1e-7)):
            raise RuntimeError('STATIC_RANDOM_SCENE_OUTSIDE_CONFIGURED_RANGE')
        self.private_spec=spec
        self.used_episode_seeds.add(seed)
        self.status='PRECONTACT_USD_VISUAL_AUDIT_PENDING'
        return self.status
    def confirm_precontact(self, usd_ok, visual_ok):
        if self.status!='PRECONTACT_USD_VISUAL_AUDIT_PENDING':
            raise RuntimeError('PRECONTACT_AUDIT_WRONG_ORDER')
        if not bool(usd_ok) or not bool(visual_ok):
            raise RuntimeError('PRECONTACT_STATIC_SCENE_OR_RGBD_AUDIT_FAILED')
        self.status='PRECONTACT_STATIC_USD_RGBD_CONFIRMED_CONTACT_UNTESTED'
        return self.status
    def allow_ppo_step(self):
        if self.status!='PRECONTACT_STATIC_USD_RGBD_CONFIRMED_CONTACT_UNTESTED':
            raise RuntimeError('STAGE0_PRECONTACT_PPO_BLOCKED_'+self.status)
        return True
