"""RGB-D 传感器健康检查与样本保存（无 Isaac Lab / PhysX / oracle 依赖）。

目标：将 RGB 与沿光轴的深度图真实读数保存为可审阅的图像与原始浮点文件。
不进行孔中心推理、不读取随机种子对应的真实几何位置，也不生成任何伪标签。

单位：深度为 m；图像宽高为像素。深度预览仅供人看，不可用来训练或测距，
训练时应当使用原始 float32 的 .npy 深度矩阵并明确记录相机内外参。
"""
from __future__ import annotations

import struct
import zlib
from pathlib import Path

import numpy as np


def _normalized_rgb(rgb: np.ndarray) -> np.ndarray:
    """接受 H×W×3/4 的渲染 RGB(A)，转为 uint8 RGB；拒绝非有限浮点帧。"""
    a = np.asarray(rgb)
    if a.ndim != 3 or a.shape[-1] not in (3, 4):
        raise ValueError(f"RGB_SHAPE_INVALID: {a.shape}")
    if a.dtype.kind == 'f':
        if not np.isfinite(a).all():
            raise ValueError('RGB_NONFINITE')
        if a.size > 0 and float(a.max()) <= 1.0:
            a = a * 255.0
    return np.clip(a[..., :3], 0.0, 255.0).astype(np.uint8)


def _depth_2d(depth_m: np.ndarray) -> np.ndarray:
    """接受 H×W 或 H×W×1；保存时统一为 float32 米。inf 是合法的未命中像素。"""
    a = np.asarray(depth_m)
    if a.ndim == 3 and a.shape[-1] == 1:
        a = a[..., 0]
    if a.ndim != 2:
        raise ValueError(f"DEPTH_SHAPE_INVALID: {a.shape}")
    return np.asarray(a, dtype=np.float32)


def inspect_rgbd_frame(rgb: np.ndarray, depth_m: np.ndarray) -> dict:
    """仅凭传感器数组判断黑帧、全空深度与明显的过度一致帧。

    这不是孔检测成功判定！像素方差和深度覆盖率仅说明图像链路有实际内容。
    初始阈值适用于当前静态工作空间冒烟，不应直接作为多 seed 摄像机标定指标。
    """
    color = _normalized_rgb(rgb)
    depth = _depth_2d(depth_m)
    if color.shape[:2] != depth.shape:
        raise ValueError(f'RGB_DEPTH_RESOLUTION_MISMATCH {color.shape} vs {depth.shape}')
    valid = np.isfinite(depth) & (depth > 0.05) & (depth < 2.0)
    fraction = float(np.mean(valid))
    r_std = float(np.std(color.astype(np.float32)))
    r_mean = float(np.mean(color.astype(np.float32)))
    if valid.any():
        depths = depth[valid]
        spread = float(np.percentile(depths, 95) - np.percentile(depths, 5))
        d_min, d_max = float(depths.min()), float(depths.max())
    else:
        spread, d_min, d_max = 0.0, None, None
    issues = []
    if r_mean <= 1.5 or r_std < 3.0:
        issues.append('RGB_BLACK_OR_NEAR_CONSTANT')
    if fraction < 0.10:
        issues.append('DEPTH_TOO_FEW_VALID_PIXELS')
    if spread < 0.005:
        issues.append('DEPTH_TOO_FLAT_OR_UNRENDERED')
    return {
        'healthy': not issues,
        'height_px': int(color.shape[0]), 'width_px': int(color.shape[1]),
        'rgb_mean': round(r_mean, 4), 'rgb_std': round(r_std, 4),
        'depth_valid_fraction': round(fraction, 6),
        'depth_valid_min_m': d_min, 'depth_valid_max_m': d_max,
        'depth_spread_m': round(spread, 6),
        'issues': issues,
        'health_only_not_hole_detection': True,
    }


def _png_chunk(kind: bytes, data: bytes) -> bytes:
    return (struct.pack('!I', len(data)) + kind + data
            + struct.pack('!I', zlib.crc32(kind + data) & 0xffffffff))


def _write_png(path: Path, image: np.ndarray) -> None:
    """不依赖 OpenCV/Pillow，存储 8-bit RGB 或单通道 PNG。"""
    a = np.asarray(image)
    if a.dtype != np.uint8 or a.ndim not in (2, 3):
        raise ValueError('PNG_IMAGE_FORMAT_INVALID')
    h, w = a.shape[:2]
    if h <= 0 or w <= 0:
        raise ValueError('PNG_EMPTY_IMAGE')
    if a.ndim == 2:
        ctype = 0
    elif a.shape[-1] == 3:
        ctype = 2
    else:
        raise ValueError('PNG_CHANNELS_INVALID')
    raw = b''.join(b'\x00' + a[y].tobytes() for y in range(h))
    content = (b'\x89PNG\r\n\x1a\n'
               + _png_chunk(b'IHDR', struct.pack('!IIBBBBB', w, h, 8, ctype, 0, 0, 0))
               + _png_chunk(b'IDAT', zlib.compress(raw, level=4))
               + _png_chunk(b'IEND', b''))
    path.write_bytes(content)


def save_rgbd_frame(output_dir: str | Path, camera_name: str,
                    rgb: np.ndarray, depth_m: np.ndarray) -> dict:
    """保存 rgb PNG、深度 float32 .npy 和深度可视化 PNG。

    深度预览固定按 0.05..1.5 m 映射到 0..255，仅供观察黑屏/遮挡；
    255=较远，0=较近或深度无效，不得用预览像素作为真实量测值。
    """
    if camera_name not in ('top', 'oblique', 'wrist'):
        raise ValueError('UNKNOWN_CAMERA_NAME')
    dst = Path(output_dir)
    dst.mkdir(parents=True, exist_ok=True)
    color = _normalized_rgb(rgb)
    depth = _depth_2d(depth_m)
    if color.shape[:2] != depth.shape:
        raise ValueError('RGB_DEPTH_RESOLUTION_MISMATCH')
    rgb_path = dst / f'{camera_name}_rgb.png'
    depth_path = dst / f'{camera_name}_depth_m.npy'
    preview_path = dst / f'{camera_name}_depth_preview.png'
    _write_png(rgb_path, color)
    np.save(depth_path, depth)
    valid = np.isfinite(depth) & (depth > 0)
    preview = np.zeros_like(depth, dtype=np.uint8)
    if valid.any():
        preview[valid] = np.clip((depth[valid] - 0.05) / (1.50 - 0.05) * 255,
                                 1, 255).astype(np.uint8)
    _write_png(preview_path, preview)
    return {'rgb_png': str(rgb_path), 'depth_m_npy': str(depth_path),
            'depth_preview_png': str(preview_path)}
