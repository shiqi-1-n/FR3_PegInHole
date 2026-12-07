"""Validate static task dimensions before simulator rollout."""
from pathlib import Path
import json, hashlib, inspect
import numpy as np

def check_nominal_geometry(geom,root):
    # Pure nominal local mesh factory used by scene construction; no USD access.
    p=np.asarray(geom.smooth_annular_wall_mesh()['points'],float)
    radii=np.linalg.norm(p[:,:2],axis=1)
    info={'outer_radius_mm':float(radii.max()*1000),'inner_radius_mm':float(radii.min()*1000),
          'z_min_mm':float(p[:,2].min()*1000),'z_max_mm':float(p[:,2].max()*1000),
          'plane_z_m':float(geom.HOLE_BASE_WORLD[2]),'source':'nominal_local_mesh_factory',
          'geometry_source_sha256':hashlib.sha256(Path(inspect.getfile(geom)).read_bytes()).hexdigest()}
    (Path(root)/'nominal_geometry.json').write_text(json.dumps(info,indent=2))
    if not (np.isfinite(p).all() and abs(radii.max()-.035)<=.001 and abs(radii.min()-.0115)<=.0001 and abs(np.ptp(p[:,2])-.03)<=.0001 and abs(info['plane_z_m']-.4)<1e-5):
        raise RuntimeError('NOMINAL_GEOMETRY_MISMATCH:'+str(info))
    print('[DEPTH_NOMINAL_GEOMETRY_PASS]',json.dumps(info),flush=True)
