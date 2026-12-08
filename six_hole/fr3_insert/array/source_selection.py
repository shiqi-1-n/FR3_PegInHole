"""Development-only source selection. No scoring truth in this function."""
import numpy as np
from wrist_fusion import select_target

def _original_choose_target(arrays,target_id,gate_m=.005):
    if not 0<gate_m<.015: raise ValueError('CROSS_VIEW_GATE')
    credible=[(name,np.asarray(a['centers_candidate_m'],float)) for name,a in arrays.items() if a['array_valid']]
    for i,(n,a) in enumerate(credible):
        if a.shape!=(6,3) or not np.isfinite(a).all():raise ValueError('ARRAY_SHAPE')
        for m,b in credible[:i]:
            if np.max(np.linalg.norm(a-b,axis=1))>gate_m:
                return dict(valid=False,target_id=target_id,source=None,reason='CROSS_VIEW_CONFLICT',target_world_m=None)
    for name in ('fixed','fused','wrist_only'):
        if name in arrays:
            out=select_target(arrays[name],target_id)
            if out['valid']: return dict(out,source=name,reason='DIRECT_SUPPORT')
    return dict(valid=False,target_id=target_id,source=None,reason='NO_TARGET_SUPPORT',target_world_m=None)


def choose_target(arrays,target_id,gate_m=.005):
    """Keep the original path unless a complete independent fixed array
    resolves a partial-view lattice alias at initial acquisition.
    No seed, scoring geometry, or controller access. All other conflicts
    remain fail-closed; post-lock selection is unchanged.
    """
    original=_original_choose_target(arrays,target_id,gate_m)
    if original['reason']!='CROSS_VIEW_CONFLICT':return original
    fixed=arrays.get('fixed')
    if not fixed or not fixed['array_valid'] or len(fixed['direct_support'])!=6 or not all(fixed['direct_support']):return original
    a=np.asarray(fixed['centers_candidate_m'],float)
    rejected=[]
    for name,candidate in arrays.items():
        if name=='fixed' or not candidate['array_valid']:continue
        delta=np.asarray(candidate['centers_candidate_m'],float)-a
        if np.max(np.linalg.norm(delta,axis=1))<=gate_m:continue
        # Require a coherent one-pitch translation, and no complete competing
        # array. The template has known fixed orientation and 30 mm pitch.
        d=delta.mean(axis=0)
        lattice=min(np.linalg.norm(d-np.array([dx,dy,0.])) for dx,dy in ((.03,0.),(-.03,0.),(0.,.03),(0.,-.03)))
        if name not in ('wrist_only','fused') or len(candidate['direct_support'])!=6 or all(candidate['direct_support']) or lattice>gate_m or np.max(np.linalg.norm(delta-d,axis=1))>1e-6:return original
        rejected.append(name)
    if not rejected:return original
    out=select_target(fixed,target_id)
    if not out['valid']:return original
    return dict(out,source='fixed',reason='HOME_FIXED_FULL_ARRAY_RESOLVES_PARTIAL_LATTICE_ALIAS',rejected_alias_sources=rejected)
