"""在线奖励专用的新鲜帧证明，不依赖 PhysX 真值、场景随机参数或模拟器 API。

调用者将相机原生帧计数、现有合法 RGB-D 检测结果和 42D Actor 字段传入。
状态仅在 Episode reset 时清空，不向 Actor/IK 反馈额外数据。
"""
from __future__ import annotations
import numpy as np

CAMERAS=('top','oblique','wrist')

class FrameAttestor:
    def __init__(self): self.reset()

    def reset(self):
        self.last={key:None for key in CAMERAS}
        self.last_step=None

    def observe(self, *, step, frames, raw, diagnostic, actor42):
        if not isinstance(step,int) or step<=0 or (self.last_step is not None and step<=self.last_step):
            raise ValueError('REWARD_FRAME_PROOF_NONINCREASING_STEP')
        x=np.asarray(actor42,dtype=float)
        if x.shape!=(42,) or not np.isfinite(x).all():
            raise ValueError('REWARD_FRAME_PROOF_ACTOR42_INVALID')
        advance={};indexes={}
        for name in CAMERAS:
            f=frames[name]
            if not isinstance(f,int) or f<0:
                raise ValueError('REWARD_FRAME_PROOF_INDEX_INVALID:'+name)
            old=self.last[name]
            # 0,1,... can be valid across reset, but a repeated or decreasing
            # counter in one Episode is not a new observation.
            advance[name]=(old is None or f>old)
            self.last[name]=f
            indexes[name]=f
        self.last_step=step
        ob=raw['oblique']; wr=raw['wrist']
        source=str(diagnostic.get('source','none'))
        ob_mask=bool(x[32]>.5 and x[40]>.5)
        wr_mask=bool(x[35]>.5 and x[41]>.5)
        ob_valid=bool(ob.get('valid',False) and ob.get('fresh',False) and ob_mask)
        wr_valid=bool(wr.get('relative_valid',False) and wr.get('fresh',False) and wr_mask)
        if source=='top_real_rgbd_fallback':
            coarse_camera='top'
            # Top fallback must come from the existing validated RGB-D estimator.
            ob_valid &= bool(diagnostic.get('top_valid',False))
        elif source=='oblique':
            coarse_camera='oblique'
        else:
            coarse_camera=None; ob_valid=False
        if wr_valid and advance['wrist']:
            mode='wrist'; camera='wrist'
        elif ob_valid and coarse_camera is not None and advance[coarse_camera]:
            mode='coarse:'+coarse_camera; camera=coarse_camera
        else:
            mode='blind'; camera=None
        return {'step':step,'mode':mode,'camera':camera,
                'fresh':mode!='blind',
                'frame':None if camera is None else indexes[camera],
                'frames':indexes,'frame_increased':advance,
                'raw_oblique_fresh':bool(ob.get('fresh',False)),
                'raw_wrist_fresh':bool(wr.get('fresh',False)),
                'coarse_source':source,
                'actor_coarse_fresh':ob_mask,'actor_wrist_fresh':wr_mask,
                'provenance':'CURRENT_RGBD_FRAME_COUNTER_AND_ACTOR_FRESH_MASK'}
