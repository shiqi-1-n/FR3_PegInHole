"""Six-hole scene construction and isolated contact readout."""
import os, json, math, hashlib, traceback
from pathlib import Path
import numpy as np
from build_plate import build,audit,CENTERS
HOME=(0.,-0.16696197186014136,0.,-2.17090978948831,0.,2.003939680915107,0.)
CHAIN_HASH='c72ca816d558caa2645c8fdd62aea06ff01d590be298ec91b6c3637676884593'

def sample_scene(geom,seed,target_id=None):
    e=geom.sample_episode(seed) # preserves original RNG ordering and mount distribution
    target=int(os.environ['FR3_SIX_TARGET_ID']) if target_id is None else int(target_id)
    if target not in range(1,7):raise ValueError('TARGET_ID_RANGE')
    center=np.asarray(e['hole_center_world_m'],float)
    holes=[(center+np.array([x,y,0.])).tolist() for x,y in CENTERS]
    e.update(array_center_world_m=center.tolist(),all_hole_centers_private_m=holes,target_id=target)
    # Retain legacy field only as a private array-center diagnostic; never use as selected hole.
    return e

def create_plate(stage,e,hole_path,wall_path,geom,make_box,apply_collision):
    from pxr import UsdGeom,UsdPhysics,Gf
    if stage.GetPrimAtPath(hole_path).IsValid():raise RuntimeError('HOLE_ALREADY_EXISTS')
    root=UsdGeom.Xform.Define(stage,hole_path);root.AddTranslateOp().Set(Gf.Vec3d(*e['array_center_world_m']))
    pts,faces=build();audit(pts,faces)
    mesh=UsdGeom.Mesh.Define(stage,wall_path)
    mesh.CreatePointsAttr([Gf.Vec3f(*v) for v in pts]);mesh.CreateFaceVertexCountsAttr([3]*len(faces));mesh.CreateFaceVertexIndicesAttr([i for f in faces for i in f]);mesh.CreateExtentAttr([Gf.Vec3f(-.045,-.03,-.035),Gf.Vec3f(.045,.03,0.)]);mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none);mesh.CreateDisplayColorAttr([Gf.Vec3f(.55,.55,.55)]);mesh.CreateDoubleSidedAttr(False)
    apply_collision(mesh.GetPrim());UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr('none')
    # Closed blind bores have their floor built into the mesh. The pedestal starts below the plate.
    height=float(geom.HOLE_BASE_WORLD[2])-.035
    if height<=0:raise RuntimeError('PEDESTAL_HEIGHT_INVALID')
    make_box(stage,hole_path+'/Pedestal',(0,0,-.035-height/2),(.09,.06,height),(.3,.32,.34))

def inspect_plate(stage,e,disabled,hole_path,wall_path,peg_path,geom):
    from pxr import Usd,UsdGeom,UsdPhysics,PhysxSchema,Gf
    def check(path):
        p=stage.GetPrimAtPath(path)
        if not p.IsValid() or not p.HasAPI(UsdPhysics.CollisionAPI) or UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get()!=True or p.HasAPI(UsdPhysics.RigidBodyAPI):raise RuntimeError('COLLIDER_INVALID '+path)
        off=PhysxSchema.PhysxCollisionAPI(p)
        if abs(float(off.GetContactOffsetAttr().Get())-geom.CONTACT_OFFSET_M)>1e-8 or abs(float(off.GetRestOffsetAttr().Get())-geom.REST_OFFSET_M)>1e-8:raise RuntimeError('CONTACT_OFFSET_DRIFT '+path)
        return p
    wall=check(wall_path);peg=check(peg_path);check(hole_path+'/Pedestal')
    if wall_path in disabled or peg_path in disabled or stage.GetPrimAtPath(hole_path+'/BottomPlate').IsValid():raise RuntimeError('SIXHOLE_GEOMETRY_CONFLICT')
    if not wall.IsA(UsdGeom.Mesh) or str(UsdPhysics.MeshCollisionAPI(wall).GetApproximationAttr().Get())!='none':raise RuntimeError('STATIC_MESH_REQUIRED')
    mesh=UsdGeom.Mesh(wall);vs,fs=build();counts=list(mesh.GetFaceVertexCountsAttr().Get());idx=list(mesh.GetFaceVertexIndicesAttr().Get())
    if counts!=[3]*len(fs) or idx!=[i for f in fs for i in f] or not np.allclose(np.asarray(mesh.GetPointsAttr().Get()),vs,rtol=0,atol=1e-8):raise RuntimeError('MESH_DATA_DRIFT')
    xc=UsdGeom.XformCache(Usd.TimeCode.Default());mat=xc.GetLocalToWorldTransform(wall)
    center=np.array(mat.Transform(Gf.Vec3d(0,0,0)),float);actual=[list(mat.Transform(Gf.Vec3d(x,y,0))) for x,y in CENTERS]
    if not np.allclose(center,e['array_center_world_m'],atol=1e-7,rtol=0) or not np.allclose(actual,e['all_hole_centers_private_m'],atol=1e-7,rtol=0):raise RuntimeError('ARRAY_POSE_DRIFT')
    if abs(float(UsdGeom.Cylinder(peg).GetRadiusAttr().Get())-geom.PEG_DIAMETER_M/2)>1e-7 or abs(float(UsdGeom.Cylinder(peg).GetHeightAttr().Get())-geom.PEG_LENGTH_M)>1e-7:raise RuntimeError('PEG_DIMENSION_DRIFT')
    return {'mesh':audit(vs,fs),'static_triangle_mesh':True,'private_array_center_world_m':center.tolist(),'private_hole_centers_world_m':actual,'contact_filters':[wall_path,hole_path+'/Pedestal'],'peg_radius_m':float(UsdGeom.Cylinder(peg).GetRadiusAttr().Get()),'peg_length_m':float(UsdGeom.Cylinder(peg).GetHeightAttr().Get())}

def plate_forces(u,dt):
    s=u.peg_contact_sensor;s.update(dt,force_recompute=True);data=s.data
    fm=data.force_matrix_w_history;net=data.net_forces_w_history;mat=data.force_matrix_w
    if mat is None or tuple(mat.shape)!=(1,1,2,3) or fm is None or fm.ndim!=5 or tuple(fm.shape[2:])!=(1,2,3) or net is None or net.ndim!=4 or tuple(net.shape[2:])!=(1,3):raise RuntimeError('PLATE_SENSOR_MATRIX_INVALID')
    a=fm[0,:,0].detach().cpu().numpy();b=net[0,:,0].detach().cpu().numpy();c=mat.detach().cpu().numpy()
    if not all(np.isfinite(z).all() for z in (a,b,c)):raise RuntimeError('PLATE_SENSOR_NONFINITE')
    return {'plate_peak_N':float(np.max(np.linalg.norm(a[:,0],axis=-1))),'pedestal_peak_N':float(np.max(np.linalg.norm(a[:,1],axis=-1))),'link8_net_peak_N':float(np.max(np.linalg.norm(b,axis=-1))), 'history_samples':int(a.shape[0]),'plate_peak_vector_world_N':a[int(np.argmax(np.linalg.norm(a[:,0],axis=-1))),0].tolist()}


