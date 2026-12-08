#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""FR3 second-generation: legal nominal tool-axis -> Wrist optical prior.

All priors come from a STATIC camera mount and nominal tool axis.  No camera
world-pose query, no physics pose, no peg mounting truth, no random hole pose.
The vertical HOLE axis in the moving wrist's optical frame additionally needs
an AUDITED joint-encoder-based nominal FK provider; without one, hole prior is
None (fail closed).  This standalone package DOES NOT implement real FR3 FK.
"""
from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
from typing import Any, Callable

import numpy as np

from wrist_memory_observation import WristMemoryObserver

_FIXED_MOUNT_SRC = Path(__file__).resolve().parent / 'reference' / 'wrist_mount.py'
_FIXED_MOUNT_SHA = '026180d52122950e143ae3ac9c5c0496afcdc38f601f87aa27f4414f24546a5e'
if hashlib.sha256(_FIXED_MOUNT_SRC.read_bytes()).hexdigest() != _FIXED_MOUNT_SHA:
    raise RuntimeError('SECOND_GEN_WRIST_MOUNT_SHA256_MISMATCH')
_spec = importlib.util.spec_from_file_location('_fr3_v2_fixed_mount', _FIXED_MOUNT_SRC)
assert _spec and _spec.loader
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

# Confirmed fixed robot model convention in V2 scene_preview + mount logs.
# Source is the pre-simulation *nominal* robot, NOT the randomized ToolMount.
NOMINAL_DOWN_LINK8 = np.array([0.0, 0.0, 1.0], dtype=np.float64)
WRIST_PRESET = 'compact_up20'
HOLE_AXIS_INTO_WORLD = np.array([0.0, 0.0, -1.0], dtype=np.float64)


def _unit3(v: Any, name: str) -> np.ndarray:
    a = np.asarray(v, dtype=np.float64)
    if a.shape != (3,) or not np.isfinite(a).all():
        raise ValueError(name + '_INVALID_SHAPE_OR_NONFINITE')
    n = float(np.linalg.norm(a))
    if n < 1e-9:
        raise ValueError(name + '_ZERO')
    return a / n


def quat_to_rotation_wxyz(q: Any) -> np.ndarray:
    a = np.asarray(q, dtype=np.float64)
    if a.shape != (4,) or not np.isfinite(a).all():
        raise ValueError('CAMERA_MOUNT_QUAT_INVALID')
    norm = float(np.linalg.norm(a))
    if norm < 1e-9:
        raise ValueError('CAMERA_MOUNT_QUAT_ZERO')
    w, x, y, z = a / norm
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]
    ], dtype=np.float64)


def _validate_rotation(R: Any) -> np.ndarray:
    a = np.asarray(R, dtype=np.float64)
    if (a.shape != (3, 3) or not np.isfinite(a).all() or
            not np.allclose(a.T @ a, np.eye(3), atol=1e-5) or
            not np.isclose(np.linalg.det(a), 1, atol=1e-5)):
        raise ValueError('FK_LINK8_ROTATION_NOT_SO3')
    return a


class StaticWristMount:
    """Deterministic fixed V2 mount: no dynamic pose or episode inputs."""
    def __init__(self):
        self.cfg = _mod.side_wrist_mount(tuple(NOMINAL_DOWN_LINK8), WRIST_PRESET)
        if (self.cfg.get('source') != 'static_robot_usd_nominal_geometry_no_episode_truth' or
                self.cfg.get('preset') != WRIST_PRESET):
            raise RuntimeError('MOUNT_PROVENANCE_OR_PRESET_INVALID')
        # GL camera uses +x right, +y up, -z forward. CV camera uses +x right,
        # +y down, +z forward. R_L8_CV = R_L8_GL @ diag(1,-1,-1).
        R_l8_gl = quat_to_rotation_wxyz(self.cfg['local_rot_wxyz'])
        self.R_link8_cv = R_l8_gl @ np.diag([1.0, -1.0, -1.0])
        self.peg_prior_cv = _unit3(self.R_link8_cv.T @ NOMINAL_DOWN_LINK8,
                                   'PEG_NOMINAL_AXIS')

    def hole_prior_from_joint_fk(self, q_arm_rad: Any,
                                 nominal_link8_rotation_from_q: Callable[[np.ndarray], Any]
                                 ) -> np.ndarray:
        """World-down -> wrist-CV. FK callback MUST be audited and based on q only.

        NEVER pass an Articulation body pose, Physics state, camera pose or
        any real-time link8 world quaternion.  This method cannot validate the
        callback's internals: production integration MUST whitelist its source.
        """
        q = np.asarray(q_arm_rad, dtype=np.float64)
        if q.shape != (7,) or not np.isfinite(q).all():
            raise ValueError('ENCODER_ARM_Q_INVALID')
        if not callable(nominal_link8_rotation_from_q):
            raise ValueError('NOMINAL_FK_PROVIDER_MISSING')
        R_w_l8 = _validate_rotation(nominal_link8_rotation_from_q(q.copy()))
        R_w_cv = R_w_l8 @ self.R_link8_cv
        return _unit3(R_w_cv.T @ HOLE_AXIS_INTO_WORLD, 'FIXED_WORLD_HOLE_AXIS')


class WristNominalPriorObserver:
    """V0.2 observer with guaranteed legal static peg axis prior.

    Hole axis is unavailable unless an explicitly supplied, audited q-only FK
    provider exists.  It must be called with actual encoder q, NOT true body pose.
    """
    def __init__(self, *, nominal_link8_rotation_from_q=None,
                 audited_fk_provenance: str | None = None):
        self.mount = StaticWristMount()
        self.inner = WristMemoryObserver()
        self._fk = nominal_link8_rotation_from_q
        self._fk_provenance = audited_fk_provenance
        if self._fk is not None and self._fk_provenance != 'audited_nominal_fr3_fk_from_encoder_q':
            raise ValueError('UNVERIFIED_FK_PROVENANCE_STOP')

    def reset(self):
        self.inner.reset()

    def observe(self, *, rgb, depth_m, intrinsics_3x3_px, camera_healthy,
                frame_counter, step, q_arm_rad=None) -> dict:
        hole_prior = None
        hole_prior_reason = 'NOMINAL_FR3_FK_NOT_CONNECTED'
        if self._fk is not None:
            try:
                hole_prior = self.mount.hole_prior_from_joint_fk(q_arm_rad, self._fk)
                hole_prior_reason = None
            except (ValueError, TypeError, RuntimeError, np.linalg.LinAlgError) as exc:
                hole_prior_reason = type(exc).__name__ + ': ' + str(exc)
        out = self.inner.observe(
            rgb=rgb, depth_m=depth_m, intrinsics_3x3_px=intrinsics_3x3_px,
            camera_healthy=camera_healthy, frame_counter=frame_counter, step=step,
            peg_axis_into_hole_prior_cw=self.mount.peg_prior_cv,
            hole_axis_into_hole_prior_cw=hole_prior)
        out['nominal_prior_audit'] = {
            'peg_prior_cv': self.mount.peg_prior_cv.tolist(),
            'peg_source': 'fixed_v2_nominal_link8_down_and_rigid_camera_mount',
            'hole_prior_cv': hole_prior.tolist() if hole_prior is not None else None,
            'hole_source': ('audited_encoder_q_nominal_fr3_fk_world_down' if hole_prior is not None
                            else 'UNAVAILABLE'),
            'hole_prior_reason': hole_prior_reason,
            'no_physx_or_camera_world_pose_queries': True,
            'camera_gl_to_cv_applied': True,
        }
        return out
