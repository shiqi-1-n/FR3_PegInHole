#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""只对两个 *未认证* 深度几何候选做相对关系计算，不产生控制量。"""
import numpy as np
from depth_hole_candidate import detect_hole
from depth_peg_candidate import detect_peg_depth


def estimate_relative_candidate(depth_m, intrinsics_3x3_px, *, healthy=True,fresh=True):
    peg=detect_peg_depth(depth_m,intrinsics_3x3_px,healthy=healthy,fresh=fresh)
    hole=detect_hole(depth_m,intrinsics_3x3_px,healthy=healthy,fresh=fresh)
    out={'schema':'FR3_DEPTH_ONLY_RELATIVE_DIAGNOSTIC_V01',
         'peg':peg,'hole':hole,'relative_candidate_available':False,
         'relative_valid_for_control':False,
         'status':'CANDIDATE_NOT_CERTIFIED_FOR_CONTROL',
         'reason':'PEG_OR_HOLE_INVALID'}
    if not peg.get('surface_valid') or not hole.get('valid'):
        return out
    tip=np.asarray(peg['visible_surface_near_end_proxy_xyz_m'])
    center=np.asarray(hole['center_xyz_m'])
    hole_n=np.asarray(hole['normal_camera_unit']);hole_n/=np.linalg.norm(hole_n)
    disp=center-tip
    gap=float(disp@hole_n)
    rad=float(np.linalg.norm(disp-gap*hole_n))
    axis=np.asarray(peg['axis_toward_hole_nominal_signed_cv'])
    tilt=float(np.arccos(np.clip(axis@hole_n,-1,1)))
    out.update({'relative_candidate_available':True, 'reason':None,
        'candidate_hole_minus_visible_surface_end_xyz_m':disp.tolist(),
        'candidate_radial_offset_m':rad,'candidate_axial_gap_m':gap,
        'candidate_axis_tilt_rad':tilt,
        'caveat':'hole_center_and_peg_visible_end_may_be_biased; neither tip nor relative pose is certified'})
    return out
