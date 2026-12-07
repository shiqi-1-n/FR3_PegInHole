"""Offline-only, private scorer success *candidate* contract for FR3 Phase1-A.

NO Isaac imports, no online control, no actor/critic data interface, no training
reward activation. This intentionally NEVER returns 'certified_success'.
For any policy metric one needs a separate audited PhysX adapter, trusted
penetration/contact-distance evidence, per-episode randomization and evaluation.

All lengths SI meters, force N, angle radians, dt seconds.
"""
from __future__ import annotations
from dataclasses import dataclass
from math import isfinite, tan
from typing import Sequence


@dataclass(frozen=True)
class PrivatePhysicsSample:
    episode_id: int
    step: int
    dt_s: float
    depth_m: float   # positive INTO hole from true leading-cap/entrance plane
    radial_m: float  # radial displacement of peg leading cap
    tilt_rad: float
    wall_current_n: float
    bottom_current_n: float
    joint_speed_max_rad_s: float
    tracking_error_max_rad: float
    contact_sensor_valid: bool
    # Any maximum penetration/collision distance is NOT inferred from depth_m.


@dataclass(frozen=True)
class CandidateStatus:
    status: str
    candidate: bool
    certified_success: bool
    consecutive_hold_s: float
    hold_samples: int
    reasons: tuple[str, ...]


# Engineering diagnostic candidates from the existing fixed-seed insertion
# feasibility audit; NOT teacher success standards and NOT PPO reward parameters.
MIN_DEPTH_M = 0.0175
MAX_DEPTH_M = 0.0225
RADIAL_ENVELOPE_MAX_M = 0.00120
WALL_CURRENT_LIMIT_N = 5.0
BOTTOM_CURRENT_LIMIT_N = 0.5
JOINT_SPEED_LIMIT_RAD_S = 0.08
TRACKING_LIMIT_RAD = 0.02
MIN_HOLD_S = 0.20


def check_sample(s: PrivatePhysicsSample) -> tuple[str, ...]:
    if not isinstance(s.contact_sensor_valid, bool):
        return ('CONTACT_VALIDITY_TYPE',)
    fields = (s.dt_s,s.depth_m,s.radial_m,s.tilt_rad,s.wall_current_n,
              s.bottom_current_n,s.joint_speed_max_rad_s,s.tracking_error_max_rad)
    if not all(isfinite(float(x)) for x in fields):
        return ('NONFINITE_PHYSICS_SAMPLE',)
    if s.step < 0 or s.dt_s <= 0 or s.dt_s > 0.2 or s.episode_id < 0:
        return ('INVALID_EPISODE_STEP_OR_DT',)
    if min(s.depth_m,s.radial_m,s.tilt_rad,s.wall_current_n,s.bottom_current_n,
           s.joint_speed_max_rad_s,s.tracking_error_max_rad) < 0:
        return ('NEGATIVE_MEASUREMENT',)
    reasons = []
    if not s.contact_sensor_valid:
        reasons.append('CONTACT_SENSOR_UNAVAILABLE')
    if not (MIN_DEPTH_M <= s.depth_m <= MAX_DEPTH_M):
        reasons.append('DEPTH_OUTSIDE_DIAGNOSTIC_WINDOW')
    if s.tilt_rad >= 0.5:
        reasons.append('TILT_IMPLAUSIBLE')
    else:
        if s.radial_m + s.depth_m*tan(s.tilt_rad) > RADIAL_ENVELOPE_MAX_M:
            reasons.append('INSUFFICIENT_RADIAL_TILT_CLEARANCE')
    if s.wall_current_n > WALL_CURRENT_LIMIT_N or s.bottom_current_n > BOTTOM_CURRENT_LIMIT_N:
        reasons.append('EXCESSIVE_CURRENT_CONTACT_FORCE')
    if s.joint_speed_max_rad_s > JOINT_SPEED_LIMIT_RAD_S or s.tracking_error_max_rad > TRACKING_LIMIT_RAD:
        reasons.append('UNSTABLE_JOINT_CONTROL')
    return tuple(reasons)


def assess_contiguous_hold(samples: Sequence[PrivatePhysicsSample]) -> CandidateStatus:
    """Evaluate the FINAL contiguous within-episode hold. Fail closed.

    A sample sequence must cover a single episode and strictly consecutive
    physical CONTROL steps; missed/dropped steps are not silently bridged.
    All success claims remain disabled in this offline protocol.
    """
    if not samples:
        return CandidateStatus('NO_SAMPLES',False,False,0.,0,('NO_SAMPLES',))
    if len({s.episode_id for s in samples}) != 1:
        return CandidateStatus('EPISODE_BOUNDARY',False,False,0.,0,('EPISODE_BOUNDARY',))
    for prev,cur in zip(samples,samples[1:]):
        if cur.step != prev.step + 1:
            return CandidateStatus('DISCONTINUOUS_SAMPLING',False,False,0.,0,('DISCONTINUOUS_SAMPLING',))
    seconds=0.
    count=0
    failure=('NOT_ENOUGH_EVIDENCE',)
    for sample in reversed(samples):
        fail=check_sample(sample)
        if fail:
            failure=fail
            break
        seconds+=sample.dt_s
        count+=1
    candidate = seconds + 1e-9 >= MIN_HOLD_S
    if candidate:
        return CandidateStatus('PHYSICS_HOLD_CANDIDATE_UNCERTIFIED',True,False,
                               round(seconds,9),count,
                               ('NO_PENETRATION_OR_CLEARANCE_CERTIFICATION',
                                'NO_RANDOM_TASK_EVALUATION'))
    return CandidateStatus('HOLD_CANDIDATE_NOT_MET',False,False,
                           round(seconds,9),count,failure if count == 0 else ('HOLD_TOO_SHORT',))
