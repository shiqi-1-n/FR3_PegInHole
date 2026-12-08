#!/usr/bin/env python3
"""Record six-hole candidate from existing RGB cameras; one separate rollout.
No image is fed into the controller by this script.
"""
import argparse, hashlib, json, os, shutil, subprocess, sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
REPO=HERE.parents[2]
R=REPO/'six_hole'
CAPTURE=HERE/'capture_entrypoint.py'
PIN='040953dcbaa9672ba3bdafd40fc4b5d2a77be0060b62c3d63dd2db4f30734c40'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
ap=argparse.ArgumentParser(description=__doc__)
ap.add_argument('--dry-run',action='store_true')
a=ap.parse_args()
if sha(CAPTURE)!=PIN:raise SystemExit('CAPTURE_SOURCE_DRIFT')
# The candidate is checked by its unchanged host verifier and shared simulation lock.
sys.dont_write_bytecode=True
sys.path.insert(0,str(R/'scripts'))
import launch
old_command=launch.command
out={}
def capture_command(seed,target,dest,cache):
    cmd=old_command(seed,target,dest,cache)
    out.update(dest=dest,seed=seed,target=target)
    # Additional readonly mount overlays only the episode entry for recording.
    # Original policy, sensors, motion and audited modules remain unchanged.
    index=cmd.index(launch.IMAGE_ID)
    cmd[index:index]=['-v',f'{CAPTURE}:/eno/train/hr/sixhole_eval_entry.py:ro']
    return cmd
launch.command=capture_command
if not a.dry_run and shutil.which('ffmpeg') is None:raise SystemExit('FFMPEG_REQUIRED')
sys.argv=[str(R/'scripts/launch.py'),'smoke']+(['--dry-run'] if a.dry_run else [])
launch.main()
if a.dry_run:return_code=0;sys.exit(return_code)
dest=out['dest']
s=json.loads((dest/'summary.json').read_text())
if not s['candidate_success'] or s['unsafe']:raise SystemExit('DEMO_NOT_SUCCESSFUL; frames retained without release video')
if sha(CAPTURE)!=PIN:raise SystemExit('CAPTURE_SOURCE_DRIFT_AFTER_RUN')
frames=sorted((dest/'video_frames').glob('frame_*.png'))
if not frames or len(frames)!=(s['steps']+2)//3:raise SystemExit('FRAME_COUNT_MISMATCH')
v=REPO/'videos';v.mkdir(exist_ok=True)
target=v/('six_hole_'+dest.name+'.mp4')
subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-n','-framerate','20','-i',str(dest/'video_frames/frame_%06d.png'),'-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(target)],check=True)
meta=dict(video=str(target.relative_to(REPO)),video_sha256=sha(target),source_run=str(dest.relative_to(REPO)),frames=len(frames),fps=20,frame_stride_policy_steps=3,capture_source_sha256=PIN,original_entry_sha256=sha(R/'fr3_insert/array/sixhole_eval_entry.py'),candidate_success=True,independent_test=False,physical_success_certified=False,**{k:s[k] for k in ('seed','target_id','steps','max_depth_m','unsafe')})
(target.with_suffix('.json')).write_text(json.dumps(meta,indent=2)+'\n')
print('SIX_DEMO_VIDEO_READY',target,flush=True)
