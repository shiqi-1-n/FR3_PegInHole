"""只按新的合法 RGB-D 观察给策略首次发现奖励；reset 已可见不得归因于 PPO。"""
import numpy as np

PROVENANCE = 'CURRENT_RGBD_FRAME_COUNTER_AND_ACTOR_FRESH_MASK'


def visible_masks(obs):
    x = np.asarray(obs, dtype=float)
    if x.ndim != 1 or x.shape[0] not in (42, 54) or not np.isfinite(x).all():
        raise ValueError('ACQUISITION_OBS_INVALID')
    # 与现有 V2.2 reward.step() 的合法可见性判定完全相同。
    coarse = bool(x[32] > .5 and x[40] > .5)
    wrist = bool(np.all(x[33:36] > .5) and x[41] > .5)
    return coarse, wrist


class FirstAcquisitionCredit:
    """回合内状态：从 PPO 第一次动作前的合法观测初始化一次。"""
    def __init__(self):
        self.registered = False
        self.seen_coarse = False
        self.seen_wrist = False

    def register_initial(self, obs42):
        if self.registered:
            raise RuntimeError('ACQUISITION_INITIAL_ALREADY_REGISTERED')
        self.seen_coarse, self.seen_wrist = visible_masks(obs42)
        self.registered = True
        return {'coarse_visible_before_policy': self.seen_coarse,
                'wrist_visible_before_policy': self.seen_wrist}

    def rewards(self, obs54, proof):
        if not self.registered:
            raise RuntimeError('ACQUISITION_INITIAL_NOT_REGISTERED')
        if not isinstance(proof, dict) or proof.get('provenance') != PROVENANCE:
            raise ValueError('ACQUISITION_PROOF_INVALID')
        frames = proof.get('frame_increased')
        if not isinstance(frames, dict) or not isinstance(proof.get('step'), int):
            raise ValueError('ACQUISITION_FRAME_PROOF_INVALID')
        coarse, wrist = visible_masks(obs54)
        source = proof.get('coarse_source')
        camera = ('oblique' if source == 'oblique' else
                  'top' if source == 'top_real_rgbd_fallback' else None)
        # 只给 FrameAttestor 已选定且证明为新帧的来源计分；
        # 腕部优先时不对未经独立证明的粗视觉源额外记奖。
        new_coarse = (coarse and camera is not None and
                      proof.get('mode') == 'coarse:' + camera and
                      bool(proof.get('fresh', False)) and
                      bool(proof.get('raw_oblique_fresh', False)) and
                      bool(frames.get(camera, False)))
        new_wrist = (wrist and proof.get('mode') == 'wrist' and
                     bool(proof.get('fresh', False)) and
                     bool(proof.get('raw_wrist_fresh', False)) and
                     bool(frames.get('wrist', False)))
        bonus_coarse = .12 if new_coarse and not self.seen_coarse else 0.
        bonus_wrist = .18 if new_wrist and not self.seen_wrist else 0.
        if new_coarse:
            self.seen_coarse = True
        if new_wrist:
            self.seen_wrist = True
        return {'first_coarse_acquisition': bonus_coarse,
                'first_wrist_acquisition': bonus_wrist}
