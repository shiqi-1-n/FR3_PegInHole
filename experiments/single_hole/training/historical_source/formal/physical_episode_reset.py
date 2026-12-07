"""Second-generation FR3 random-episode physical reset integration.

OFFLINE-TESTABLE contract, not a claim that Isaac Sim/PhysX accepted it.
The helper writes an actual kinematic Hole body via the Isaac Lab rigid-object
pose API; the Peg mounted shape is authored by USD because no reliable runtime
PhysX shape-local-pose API has been established yet. The mounted shape MUST
pass an independent PhysX collider audit for each random reset. Otherwise the
transaction remains BLOCKED and policy rollouts / PPO optimizer must not run.

The sampled hole/mount values stay in the PRIVATE environment domain. Do not
import this file into actor, observation, IK or fallback control code.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable
import math
import numpy as np


@dataclass(frozen=True)
class ResetBounds:
    # The 5 mm / 1 deg values are project V0.7 working assumptions; not teacher-certified.
    hole_halfwidth_m: float = 0.05
    mount_halfwidth_m: float = 0.005
    mount_tilt_max_deg: float = 1.0

    def __post_init__(self):
        if not (self.hole_halfwidth_m > 0 and self.mount_halfwidth_m > 0 and
                self.mount_tilt_max_deg >= 0):
            raise ValueError('RESET_BOUNDS_INVALID')


@dataclass(frozen=True)
class EpisodeSpec:
    episode: int
    seed: int
    hole_center_w_m: tuple[float, float, float]
    mount_offset_link8_xy_m: tuple[float, float]
    mount_roll_pitch_deg: tuple[float, float]


class EpisodeSampler:
    def __init__(self, nominal_hole_w_m, bounds: ResetBounds = ResetBounds()):
        p = np.asarray(nominal_hole_w_m, dtype=np.float64)
        if p.shape != (3,) or not np.isfinite(p).all():
            raise ValueError('NOMINAL_HOLE_INVALID')
        self.nominal_hole = p.copy()
        self.bounds = bounds

    def sample(self, episode: int, seed: int) -> EpisodeSpec:
        if not (isinstance(episode, int) and episode >= 0 and
                isinstance(seed, int) and seed >= 0):
            raise ValueError('EPISODE_OR_SEED_INVALID')
        rng = np.random.default_rng(seed)
        dx, dy = rng.uniform(-self.bounds.hole_halfwidth_m,
                             self.bounds.hole_halfwidth_m, size=2)
        mx, my = rng.uniform(-self.bounds.mount_halfwidth_m,
                             self.bounds.mount_halfwidth_m, size=2)
        rx, ry = rng.uniform(-self.bounds.mount_tilt_max_deg,
                             self.bounds.mount_tilt_max_deg, size=2)
        hole = self.nominal_hole.copy()
        hole[:2] += [dx, dy]
        return EpisodeSpec(episode, seed, tuple(hole.tolist()), (float(mx),float(my)),
                           (float(rx),float(ry)))


def author_kinematic_hole(stage, hole_path: str, wall_path: str):
    """Call ONCE during _setup_scene, BEFORE PhysX creation; never inside _reset_idx.

    The original 128-section annular triangle mesh and BottomPlate/Pedestal stay
    children of the same Hole rigid body; no convex hull substitution is allowed.
    This is a CHANGE from static to kinematic collision semantics and MUST be
    validated for physical insertion/contact before declaring training ready.
    """
    from pxr import UsdPhysics
    hole = stage.GetPrimAtPath(hole_path)
    wall = stage.GetPrimAtPath(wall_path)
    if not hole.IsValid() or not wall.IsValid():
        raise RuntimeError('HOLE_OR_WALL_USD_MISSING')
    if hole.HasAPI(UsdPhysics.RigidBodyAPI):
        raise RuntimeError('HOLE_RIGID_BODY_ALREADY_AUTHORED')
    if not wall.HasAPI(UsdPhysics.MeshCollisionAPI):
        raise RuntimeError('HOLE_MESH_COLLISION_API_MISSING')
    approx = UsdPhysics.MeshCollisionAPI(wall).GetApproximationAttr().Get()
    if str(approx) != 'none':
        raise RuntimeError('NONTRIANGLE_HOLE_COLLIDER_REJECTED')
    body = UsdPhysics.RigidBodyAPI.Apply(hole)
    body.CreateRigidBodyEnabledAttr(True)
    body.CreateKinematicEnabledAttr(True)
    # NOTE: This is authored only once before the physics stage is attached.
    return {'path': hole_path, 'kinematic': True, 'mesh_approximation': 'none'}


class KinematicHolePhysXPort:
    """Pass an IsaacLab RigidObject for the kinematic Hole parent.

    Its root pose must be written via the PhysX-backed asset API, NOT by
    changing a static USD Xform. This API is defined in Isaac Lab 2.3.x.
    """
    def __init__(self, hole_rigid_object, device: str, env_id: int = 0):
        if env_id != 0:
            raise ValueError('CURRENT_SINGLE_ENV_ONLY')
        self.hole = hole_rigid_object
        self.device = device

    def move(self, spec: EpisodeSpec):
        import torch
        p = spec.hole_center_w_m
        root_pose = torch.tensor([[p[0], p[1], p[2], 1.0, 0., 0., 0.]],
                                 dtype=torch.float32, device=self.device)
        # API writes ACTUAL rigid-body root pose to PhysX.  Does not certify
        # that collision response and rendering were synchronized.
        self.hole.write_root_pose_to_sim(root_pose)
        self.hole.write_root_velocity_to_sim(torch.zeros((1,6), device=self.device))
        return 'KINEMATIC_HOLE_PHYSX_ROOT_POSE_WRITE_REQUESTED'


class MountedPegUSDPort:
    """Writes the existing ToolMount under link8; PHYSX shape propagation UNKNOWN.

    The caller must provide the *true fixed NOMINAL* local orientation (Gf.Quatf),
    obtained during initial scene assembly from link8 static USD, not inferred
    from an unknown random peg mount or read from an oracle online controller.
    """
    def __init__(self, stage, tool_mount_path: str, nominal_quat):
        from pxr import UsdGeom
        prim = stage.GetPrimAtPath(tool_mount_path)
        if not prim.IsValid():
            raise RuntimeError('TOOL_MOUNT_MISSING')
        self.mount = UsdGeom.Xform(prim)
        self.nominal_quat = nominal_quat
        ops = self.mount.GetOrderedXformOps()
        trans = [op for op in ops if 'translate' in op.GetOpName()]
        rot = [op for op in ops if 'orient' in op.GetOpName()]
        if len(trans) != 1 or len(rot) != 1:
            raise RuntimeError('TOOL_MOUNT_OP_STACK_UNSUPPORTED')
        self.translation_op = trans[0]
        self.rotation_op = rot[0]

    def move(self, spec: EpisodeSpec):
        from pxr import Gf
        x,y = spec.mount_offset_link8_xy_m
        rx,ry = spec.mount_roll_pitch_deg
        self.translation_op.Set(Gf.Vec3d(x, y, 0.))
        base = Gf.Rotation(self.nominal_quat)
        delta = Gf.Rotation(Gf.Vec3d(1.,0.,0.),rx)*Gf.Rotation(Gf.Vec3d(0.,1.,0.),ry)
        q = (base*delta).GetQuat()
        self.rotation_op.Set(Gf.Quatf(q.GetReal(),Gf.Vec3f(*q.GetImaginary())))
        # Critical: USD transform and rendered peg may change without a PhysX
        # collision-shape update. DO NOT mark the episode trainable here.
        return 'PEG_MOUNT_USD_WRITE_UNVERIFIED_PHYSX_COLLIDER'


class PhysicalEpisodeReset:
    """One episode's physical randomization, using formal_core.RandomResetGate.

    This is the ONLY trainability gate; there is no duplicate reset validator.
    Independent PhysX proof is built in a private scorer after the first
    state/render synchronization, never by the writer, actor or IK.
    """
    def __init__(self, sampler:EpisodeSampler, hole_port, peg_port):
        from formal_core import RandomResetGate
        self.sampler=sampler
        self.hole_port=hole_port
        self.peg_port=peg_port
        self.gate=RandomResetGate(configured_hole_center_W_m=sampler.nominal_hole)
        self.private_spec=None
        self.status='NOT_RESET'
        self.used_episode_seeds=set()

    def begin(self, episode:int, seed:int):
        if seed in self.used_episode_seeds:
            raise RuntimeError('DUPLICATE_EPISODE_SEED_STOP')
        spec=self.sampler.sample(episode,seed)
        self.gate.begin(episode_id=episode, seed=seed, private_spec={
            'hole_center_world_m': spec.hole_center_w_m,
            'mount_xy_in_link8_m': spec.mount_offset_link8_xy_m,
            'mount_roll_pitch_deg': spec.mount_roll_pitch_deg})
        self.private_spec=spec
        self.used_episode_seeds.add(seed)
        self.status='PHYSICS_PROOF_PENDING'
        try:
            self.hole_port.move(spec)
            self.peg_port.move(spec)
        except Exception as exc:
            self.status=f'RESET_WRITE_FAILED:{type(exc).__name__}:{exc}'
            raise
        return self.status

    def begin_preauthored(self, episode: int, seed: int, spec: EpisodeSpec):
        """Register the geometries already authored before PhysX initialization.

        NEVER write a running articulation descendant's USD transform.
        Independent PhysX ray and visual proof is still mandatory before PPO.
        """
        if not isinstance(spec, EpisodeSpec) or spec.episode != episode or spec.seed != seed:
            raise RuntimeError('PREAUTHORED_SPEC_MISMATCH')
        if seed in self.used_episode_seeds:
            raise RuntimeError('DUPLICATE_EPISODE_SEED_STOP')
        self.gate.begin(episode_id=episode, seed=seed, private_spec={
            'hole_center_world_m': spec.hole_center_w_m,
            'mount_xy_in_link8_m': spec.mount_offset_link8_xy_m,
            'mount_roll_pitch_deg': spec.mount_roll_pitch_deg,
        })
        self.private_spec=spec
        self.used_episode_seeds.add(seed)
        self.status='PHYSICS_PROOF_PENDING'
        return self.status

    def confirm(self, proof):
        """Only accept formal_core.PhysicsResetProof from separate private scorer."""
        from formal_core import PhysicsResetProof
        if not isinstance(proof,PhysicsResetProof):
            raise TypeError('REQUIRES_INDEPENDENT_PHYSX_PROOF')
        if self.status!='PHYSICS_PROOF_PENDING':
            raise RuntimeError('PROOF_OUT_OF_ORDER')
        self.gate.confirm(proof)
        self.status='PHYSICAL_RESET_CONFIRMED'

    def allow_ppo_step(self):
        if self.status!='PHYSICAL_RESET_CONFIRMED':
            raise RuntimeError(f'PPO_BLOCKED_{self.status}')
        self.gate.assert_trainable()
        return True
