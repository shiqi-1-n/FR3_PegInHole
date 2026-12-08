"""Second-generation FR3 single-hole *formal task core* (no Isaac Sim imports).

This module is an integration building block; it is NOT a runnable Physics env.
Online interfaces receive only q/dq, frozen nominal FK, fixed camera calibration
and the already-audited image-derived UnifiedObservationV01 structure.
Private reset/physics are handled by distinct classes. No policy input may see
sampled hole pose, mount truth or physics scoring state.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Mapping, Any
import math
import numpy as np

ACTOR_DIM = 42
OBS_WHITELIST = frozenset({'format','step','qdq14','oblique','wrist',
                         'wrist_scheduled','precision_geometry_fresh',
                         'descent_authorized_by_this_module','not_actor_training_ready',
                         'information_boundary'})


def _vector(v, n: int, name: str):
    a = np.asarray(v, dtype=np.float64)
    if a.shape != (n,) or not np.isfinite(a).all():
        raise ValueError(f'{name}_INVALID')
    return a


def _rotation(v, name):
    a = np.asarray(v, dtype=np.float64)
    if (a.shape != (3,3) or not np.isfinite(a).all()
        or not np.allclose(a.T @ a, np.eye(3), atol=1e-5)
        or not np.isclose(np.linalg.det(a), 1.0, atol=1e-5)):
        raise ValueError(f'{name}_INVALID')
    return a


def _mask_value(value, valid, n, name):
    if not valid:
        return np.zeros(n, dtype=np.float64)
    return _vector(value,n,name)


@dataclass(frozen=True)
class StaticCalibration:
    """B<-W is a declared static robot-base mounting calibration, NOT body-state truth."""
    base_from_world_rot: tuple
    base_from_world_origin_m: tuple
    link8_from_wrist_cv_rot: tuple
    max_wrist_age_s: float = 0.10
    max_oblique_age_s: float = 0.30

    def __post_init__(self):
        _rotation(self.base_from_world_rot, 'STATIC_R_BW')
        _vector(self.base_from_world_origin_m, 3, 'STATIC_B_WORLD_ORIGIN')
        _rotation(self.link8_from_wrist_cv_rot, 'STATIC_R_L8_CV')
        if not (0 < self.max_wrist_age_s <= 1 and 0 < self.max_oblique_age_s <= 1):
            raise ValueError('MAX_OBSERVATION_AGE_INVALID')


@dataclass(frozen=True)
class ActorFeatures:
    values: np.ndarray  # float32, (42,) exact, no private truth
    wrist_relative_fresh: bool
    wrist_relative_valid: bool
    wrist_radial_m: float
    wrist_tilt_rad: float
    oblique_valid: bool
    masks: tuple[bool,bool,bool,bool]


class LegalActorBuilder:
    """Only accepts UnifiedObservationV01 fields + nominal q-only model.

    Actor packing:
    q/dq (14), Oblique hole_B (3), Wrist relative_C (3), peg_tip_C (3),
    peg_axis_C (3), hole_center_C (3), nominal hole_axis_C (3),
    masks (4), ages (4), freshness (2) -> 42.
    Every unavailable measured position is zeroed; masks must be checked.
    Optical coordinates are NOT silently interpreted as base coordinates.
    """
    def __init__(self, calib: StaticCalibration, nominal_model):
        self.calib = calib
        self.model = nominal_model
        self.R_BW = _rotation(calib.base_from_world_rot,'R_BW')
        self.p_BW = _vector(calib.base_from_world_origin_m,3,'P_BW')
        self.R_L8_C = _rotation(calib.link8_from_wrist_cv_rot,'R_L8_C')

    def build(self, raw: Mapping[str,Any]) -> ActorFeatures:
        if not isinstance(raw,Mapping) or set(raw)-OBS_WHITELIST:
            raise ValueError('UNEXPECTED_OBSERVATION_FIELD_STOP')
        if raw.get('information_boundary') != 'RGBD_STATIC_CALIB_ENCODERS_ONLY_NO_ORACLE':
            raise ValueError('OBSERVATION_PROVENANCE_NOT_VERIFIED')
        qdq = _vector(raw['qdq14'],14,'QDQ14')
        q = qdq[:7]
        # Link8 rotation from offline-validated nominal model based ONLY on q.
        _, R_B_L8 = self.model.fk_link8_B(q.copy())
        R_B_L8 = _rotation(R_B_L8, 'Q_ONLY_NOMINAL_FK')
        R_B_C = R_B_L8 @ self.R_L8_C
        world_down_B = self.R_BW @ np.array([0.,0.,-1.])
        hole_axis_C = R_B_C.T @ world_down_B
        hole_axis_C /= np.linalg.norm(hole_axis_C)
        ob, wr = raw['oblique'], raw['wrist']
        if not isinstance(ob,Mapping) or not isinstance(wr,Mapping):
            raise ValueError('CAMERA_OBSERVATION_INVALID')
        def valid_age(mapping, mask, age_name, max_age):
            age=float(mapping.get(age_name,-1.))
            return bool(mask) and math.isfinite(age) and 0. <= age <= max_age
        ob_valid = valid_age(ob, ob.get('valid',False),'age_s',self.calib.max_oblique_age_s)
        peg_valid = valid_age(wr,wr.get('peg_valid',False),'peg_age_s',self.calib.max_wrist_age_s)
        hole_valid = valid_age(wr,wr.get('hole_valid',False),'hole_age_s',self.calib.max_wrist_age_s)
        rel_valid = valid_age(wr,wr.get('relative_valid',False),'relative_age_s',self.calib.max_wrist_age_s)
        if rel_valid and not (peg_valid and hole_valid):
            raise ValueError('RELATIVE_REQUIRES_VALID_PEG_AND_HOLE')
        if ob_valid:
            ob_world=_vector(ob['center_world_m'],3,'OBLIQUE_WORLD_CENTER')
            ob_base=self.R_BW @ ob_world+self.p_BW
        else:
            ob_base=np.zeros(3)
        rel=_mask_value(wr.get('hole_minus_peg_cw_m'),rel_valid,3,'WRIST_RELATIVE')
        tip=_mask_value(wr.get('peg_tip_proxy_cw_m'),peg_valid,3,'WRIST_TIP')
        axis=_mask_value(wr.get('peg_axis_toward_hole_cw'),peg_valid,3,'WRIST_AXIS')
        if peg_valid:
            a=np.linalg.norm(axis)
            if not (0.9<a<1.1): raise ValueError('PEG_AXIS_NOT_UNIT')
            axis/=a
        hole=_mask_value(wr.get('hole_center_cw_m'),hole_valid,3,'WRIST_HOLE')
        masks=(ob_valid,peg_valid,hole_valid,rel_valid)
        radial=tilt=float('nan')
        if rel_valid:
            axial=float(np.dot(rel,hole_axis_C))
            radial=float(np.linalg.norm(rel-axial*hole_axis_C))
            tilt=float(np.arccos(np.clip(np.dot(axis,hole_axis_C),-1.,1.)))
        def age(mapping,key,valid):
            a=float(mapping.get(key,-1.))
            if not math.isfinite(a): raise ValueError('OBSERVATION_AGE_NONFINITE')
            return min(max(a,0.),1.) if valid else 1.
        ages=np.array([
            age(ob,'age_s',ob_valid),
            age(wr,'peg_age_s',peg_valid),
            age(wr,'hole_age_s',hole_valid),
            age(wr,'relative_age_s',rel_valid)
        ])
        fresh=np.array([float(bool(ob.get('fresh',False)) and ob_valid),
                        float(bool(wr.get('fresh',False)) and rel_valid)])
        # B and wrist optical are NEVER algebraically mixed.
        x=np.concatenate((qdq, ob_base/0.1, rel/0.04,tip/0.2,axis,
                          hole/0.2,hole_axis_C,np.asarray(masks,dtype=float),ages,fresh))
        if x.shape!=(ACTOR_DIM,) or not np.isfinite(x).all():
            raise ValueError('ACTOR_DIM_OR_FINITE_FAILURE')
        return ActorFeatures(x.astype(np.float32),
                             bool(fresh[1]),rel_valid,radial,tilt,ob_valid,masks)


class AcceptedTargetLatch:
    """Safe joint reference latch; never chase measured q on a zero/rejected step."""
    def __init__(self):
        self.target=None
    def reset(self, safe_q7):
        self.target=_vector(safe_q7,7,'RESET_SAFE_Q').copy()
    def accept(self, *, decision_status, q_target7=None):
        if self.target is None: raise RuntimeError('LATCH_NOT_RESET')
        if decision_status == 'JOINT_TARGET_READY':
            self.target = _vector(q_target7,7,'ACCEPTED_Q_TARGET').copy()
            return self.target.copy(),'ACCEPTED'
        return self.target.copy(),'HELD_LAST_ACCEPTED_TARGET'


@dataclass(frozen=True)
class PhysicsResetProof:
    """PRIVATE scorer-side proof, never part of ActorFeatures.

    Merely writing USD Xform or a JSON seed is INSUFFICIENT proof.  The source
    must be an independent runtime collider+render consistency audit.
    """
    requested_episode_seed: int
    measured_hole_center_W_m: tuple
    measured_mount_xy_link8_m: tuple
    measured_mount_roll_pitch_deg: tuple
    physx_collider_synced: bool
    rgbd_render_synced: bool
    measured_from: str


class RandomResetGate:
    """Requires independent physical update proof before the episode becomes trainable."""
    def __init__(self, *, configured_hole_center_W_m):
        # This comes from the existing second-gen scene's declared configuration,
        # NOT a per-episode true hole pose. No hard-coded base XY assumption.
        self.nominal_hole = _vector(configured_hole_center_W_m,3,'DECLARED_HOLE_CENTER')
        self.episode_id=-1
        self.private_spec=None
        self.ready=False
    def begin(self, *, episode_id:int, seed:int, private_spec:Mapping[str,Any]):
        if episode_id!=self.episode_id+1:
            raise ValueError('EPISODE_ORDER_INVALID')
        if not isinstance(seed,int): raise ValueError('RESET_SEED_INVALID')
        p=_vector(private_spec['hole_center_world_m'],3,'RANDOM_HOLE_WORLD')
        m=_vector(private_spec['mount_xy_in_link8_m'],2,'RANDOM_MOUNT_XY')
        t=_vector(private_spec['mount_roll_pitch_deg'],2,'RANDOM_MOUNT_TILT')
        if not (np.all(np.abs(p[:2]-self.nominal_hole[:2])<=0.0500001)
                and abs(p[2]-self.nominal_hole[2])<1e-6 and np.all(np.abs(m)<=0.0050001)
                and np.all(np.abs(t)<=1.00001)):
            raise ValueError('RANDOMIZATION_OUTSIDE_CONFIGURED_CANDIDATE_RANGE')
        self.episode_id=episode_id
        self.private_spec=(seed,p,m,t)
        self.ready=False
    def confirm(self, proof:PhysicsResetProof):
        if self.private_spec is None:raise RuntimeError('RESET_NOT_BEGUN')
        seed,p,m,t=self.private_spec
        if proof.requested_episode_seed!=seed:
            raise RuntimeError('RESET_PROOF_SEED_MISMATCH')
        if proof.measured_from != 'independent_physx_collider_and_rgbd_auditor':
            raise RuntimeError('RESET_PROVENANCE_UNVERIFIED')
        if not (proof.physx_collider_synced and proof.rgbd_render_synced):
            raise RuntimeError('PHYSICAL_RANDOM_RESET_NOT_VERIFIED')
        if (np.linalg.norm(_vector(proof.measured_hole_center_W_m,3,'PHYSICS_HOLE')-p)>2e-4
                or np.linalg.norm(_vector(proof.measured_mount_xy_link8_m,2,'PHYSICS_MOUNT')-m)>2e-4
                or np.linalg.norm(_vector(proof.measured_mount_roll_pitch_deg,2,'PHYSICS_MOUNT_TILT')-t)>0.02):
            raise RuntimeError('PHYSICAL_RESET_TRANSFORM_MISMATCH')
        self.ready=True
    def assert_trainable(self):
        if not self.ready:raise RuntimeError('EPISODE_NOT_PHYSICALLY_RANDOMIZED')


class EpisodeActionEvidence:
    """Trace policy action/guard/command/outcome without private truth in actor."""
    def __init__(self):self.reset()
    def reset(self):self.rows=[]
    def append(self,*,step,actor_action5,decision_status,guard_reason,requested_q7,executed_q7,triggered_checks=()):
        raw=_vector(actor_action5,5,'ACTOR_ACTION5')
        req=_vector(requested_q7,7,'REQUESTED_Q7')
        exe=_vector(executed_q7,7,'EXECUTED_Q7')
        if not isinstance(step,int) or step<=0 or (self.rows and step<=self.rows[-1]['step']):
            raise ValueError('STEP_ORDER_INVALID')
        row={'step':step,'actor_action5':raw.tolist(),
             'decision_status':str(decision_status),'guard_reason':str(guard_reason),
             'requested_q7':req.tolist(),'executed_q7':exe.tolist(),
             'triggered_checks':list(triggered_checks)}
        self.rows.append(row)
        return row
