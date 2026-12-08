"""FR3 instantiated PhysX articulation effective mass/COM diagnostic only.

This module does not step simulation, send efforts, access task target truth, nor
train or instantiate a policy. Its only purpose is to inspect once the actual
loaded scene's PhysX articulation mass ownership by validated link names.
"""
from __future__ import annotations
import json
from pathlib import Path
import traceback
import numpy as np


def as_ndarray(obj):
    if hasattr(obj, 'detach'):
        obj=obj.detach()
    if hasattr(obj, 'cpu'):
        obj=obj.cpu()
    if hasattr(obj, 'numpy'):
        return np.asarray(obj.numpy())
    return np.asarray(obj)


def checked_mass_view(link_names, isaac_body_names, masses, coms):
    """Never guess PhysX link indices. Evidence uses matching ordered names."""
    if link_names is None:
        raise RuntimeError('MASS_AUDIT_PHYSX_LINK_NAMES_MISSING_NO_ORDER_GUESS')
    ln=list(map(str,link_names)); bn=list(map(str,isaac_body_names))
    if not ln or len(set(ln))!=len(ln) or ln!=bn:
        raise RuntimeError('MASS_AUDIT_LINK_NAME_ORDER_MISMATCH:'+str({'physx':ln,'isaac':bn}))
    ma=np.asarray(masses,dtype=float); co=np.asarray(coms,dtype=float)
    n=len(ln)
    if ma.shape!=(1,n):
        raise RuntimeError('MASS_AUDIT_MASSES_SHAPE_INVALID:'+str(ma.shape))
    if co.shape!=(1,n,7):
        raise RuntimeError('MASS_AUDIT_COMS_SHAPE_INVALID:'+str(co.shape))
    if not np.all(np.isfinite(ma)) or np.any(ma<0) or not np.all(np.isfinite(co)):
        raise RuntimeError('MASS_AUDIT_NONFINITE_OR_NEGATIVE_PHYSX_MASS_COM')
    # pose orientation format supplied by PhysX get_coms(); retain raw order,
    # do not silently reinterpret it as wxyz or as world-frame COM.
    return {
        'source': 'ROOT_PHYSX_VIEW_GET_MASSES_AND_GET_COMS_AFTER_SIM_INITIALIZATION',
        'physx_link_names_validated_in_order':ln,
        'each_body':[
            {'body':ln[i], 'physx_effective_mass_kg':float(ma[0,i]),
             'physx_com_pose_raw_7':co[0,i].tolist()}
            for i in range(n)],
        'total_physics_articulation_mass_kg':float(ma.sum()),
        'get_coms_pose_convention_not_inferred':True,
        'no_runtime_value_authorized_as_policy_or_controller_input':True,
    }


def collect(art):
    v=art.root_physx_view
    meta=getattr(v,'shared_metatype',None)
    names=getattr(meta,'link_names',None) if meta is not None else None
    mass_getter=getattr(v,'get_masses',None)
    com_getter=getattr(v,'get_coms',None)
    if not callable(mass_getter):
        raise RuntimeError('MASS_AUDIT_GET_MASSES_UNAVAILABLE')
    if not callable(com_getter):
        raise RuntimeError('MASS_AUDIT_GET_COMS_UNAVAILABLE')
    return checked_mass_view(names, art.body_names,
                as_ndarray(mass_getter()),as_ndarray(com_getter()))


def run_mass_audit(args,cfg_class,env_class,rgbd_rig,geom,mount_path,simulation_app):
    import gymnasium as gym
    out=Path(args.output)
    out.parent.mkdir(parents=True,exist_ok=True)
    report={'status':'ERROR_STATIC_PHYSX_MASS_INSPECTION_ONLY',
            'scope':'INSTANTIATED_PHASE1A_SCENE_ONE_ENV_NO_PHYSICS_STEPS',
            'seed':int(args.seed),'actor_actions':0,'ppo_updates':0,
            'physics_steps_executed_by_diagnostic':0,
            'physx_mass_values_enter_actor_critic_control_ik_reward':False,
            'successful_insertion_claim':False,'source_modified':False}
    env=None
    try:
        if args.mode!='formal-phase1a' or args.gravity_ff!='off':
            raise RuntimeError('MASS_AUDIT_FORMAL_SCENE_GRAVITY_FF_OFF_REQUIRED')
        cfg=cfg_class(); cfg.scene.num_envs=1;cfg.seed=int(args.seed)
        cfg.sim.device=args.device or 'cuda:0'
        cfg.sim.gravity=(0.,0.,-9.81)
        name='FR3-Phase1A-MassOwnership-ReadOnly-Diagnostic'
        gym.register(id=name,entry_point=f'__main__:{env_class.__name__}',disable_env_checker=True)
        env=gym.make(name,cfg=cfg)
        u=env.unwrapped
        report['physx_mass_inventory']=collect(u.robot)
        report['status']='PHYSX_MASS_OWNERSHIP_CAPTURED_NO_TRAINING'
        print('[PHASE1A_PHYSX_MASS_OWNERSHIP] '+json.dumps({
            'status':report['status'],
            'body_masses_kg':{x['body']:x['physx_effective_mass_kg']
                   for x in report['physx_mass_inventory']['each_body']},
            'articulation_mass_kg':report['physx_mass_inventory']['total_physics_articulation_mass_kg'],
            'no_physics_steps':True},ensure_ascii=False),flush=True)
        return 0
    except Exception as exc:
        report['error']=f'{type(exc).__name__}:{exc}'
        report['traceback']=traceback.format_exc()
        print('[PHASE1A_MASS_OWNERSHIP_STOP] '+report['error'],flush=True)
        return 2
    finally:
        try:
            out.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
            print('[PHASE1A_MASS_OWNERSHIP_REPORT] '+str(out),flush=True)
        finally:
            try:
                if env is not None:env.close()
            finally:
                simulation_app.close()
