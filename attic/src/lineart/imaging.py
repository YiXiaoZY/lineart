# -*- coding: utf-8 -*-
"""尺寸桶与图像 IO。SDXL/SD1.5 都按桶训练过，硬拉伸会破坏结构，必须等比填充。"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

SDXL_BUCKETS: list[tuple[int, int]] = [
    (1024, 1024),
    (1152, 896),
    (896, 1152),
    (1216, 832),
    (832, 1216),
    (1344, 768),
    (768, 1344),
]

SD15_BUCKETS: list[tuple[int, int]] = [
    (512, 512),
    (576, 448),
    (448, 576),
    (640, 384),
    (384, 640),
    (768, 320),
    (320, 768),
]

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


def pick_bucket(width: int, height: int, buckets: list[tuple[int, int]] | None = None) -> tuple[int, int]:
    """在候选桶里挑长宽比最接近的，平局取面积更小的。"""
    buckets = buckets or SDXL_BUCKETS
    target = width / float(height)
    best = min(buckets, key=lambda b: (abs((b[0] / b[1]) - target), b[0] * b[1]))
    return best


def fit_to_bucket(img: Image.Image, bucket: tuple[int, int], pad_color: tuple[int, int, int] = (255, 255, 255)) -> Image.Image:
    """等比缩放后居中填充，绝不拉伸。"""
    img = img.convert("RGB")
    bw, bh = bucket
    scale = min(bw / img.width, bh / img.height)
    new_size = (max(1, int(round(img.width * scale))), max(1, int(round(img.height * scale))))
    resized = img.resize(new_size, Image.LANCZOS)
    canvas = Image.new("RGB", (bw, bh), pad_color)
    canvas.paste(resized, ((bw - new_size[0]) // 2, (bh - new_size[1]) // 2))
    return canvas


def to_gray_array(img: Image.Image | Path) -> np.ndarray:
    if isinstance(img, Path):
        with Image.open(img) as raw:
            img = raw.convert("L")
    return np.array(img.convert("L"), dtype=np.uint8)


def save_png(arr: np.ndarray | Image.Image, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = arr if isinstance(arr, Image.Image) else Image.fromarray(arr)
    img.save(path, format="PNG")
    return path


def crop_to_bbox(
    img: Image.Image,
    bbox: list[int] | tuple[int, ...],
    padding: float = 0.12,
    min_side: int = 64,
) -> Image.Image | None:
    """按 0-1000 归一化 bbox 裁出主体，四周留 padding。

    为什么要裁：原图背景（床单、地板、家具）会被线稿模型原样描成杂线，
    模型再把这些纹理放大成噪点。裁到主体后，控制图里只剩主体轮廓，线稿才干净。
    """
    if not bbox or len(bbox) != 4:
        return None
    try:
        x1, y1, x2, y2 = (float(v) for v in bbox)
    except (TypeError, ValueError):
        return None
    if x2 <= x1 or y2 <= y1:
        return None

    w, h = img.size
    x1, x2 = min(x1, x2) / 1000.0 * w, max(x1, x2) / 1000.0 * w
    y1, y2 = min(y1, y2) / 1000.0 * h, max(y1, y2) / 1000.0 * h

    # 夹到合法范围
    x1, x2 = max(0.0, x1), min(float(w), x2)
    y1, y2 = max(0.0, y1), min(float(h), y2)
    bw, bh = x2 - x1, y2 - y1
    if bw < min_side or bh < min_side:
        return None

    padx, pady = bw * padding, bh * padding
    box = (int(max(0, x1 - padx)), int(max(0, y1 - pady)),
           int(min(w, x2 + padx)), int(min(h, y2 + pady)))
    if box[2] - box[0] < min_side or box[3] - box[1] < min_side:
        return None
    return img.crop(box)


def saliency_box(
    img: Image.Image,
    threshold: float = 0.35,
    min_area: float = 0.02,
    max_area: float = 0.80,
) -> tuple[int, int, int, int] | None:
    """用表观显著性找主体框，返回像素坐标 (x1,y1,x2,y2)。

    为什么不用 VLM 的 bbox：Qwen2.5-VL-3B 在这张图上把高饱和的墙纸当成主体，
    框住的是墙角而不是猫。显著性用「频谱残差 + 中心先验」，不依赖模型能力，
    对「一张图里一个主体」这个场景稳定得多。
    """
    try:
        import cv2
    except Exception:  # noqa: BLE001
        return None

    rgb = np.asarray(img.convert("RGB"))
    h, w = rgb.shape[:2]
    if h < 32 or w < 32:
        return None
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)

    # 频谱残差：在 64x64 上算，再放大回原图，便宜且够用
    small = cv2.resize(gray, (64, 64))
    freq = np.fft.fft2(small)
    log_amp = np.log(np.abs(freq) + 1e-8)
    residual = log_amp - cv2.blur(log_amp, (3, 3))
    sal = np.abs(np.fft.ifft2(np.exp(residual + 1j * np.angle(freq)))) ** 2
    sal = cv2.GaussianBlur(sal, (9, 9), 2.5)
    sal = (sal - sal.min()) / (sal.max() - sal.min() + 1e-8)

    # 中心先验：越靠中间越可能是主体
    yy, xx = np.mgrid[0:64, 0:64]
    center = 1.0 - np.sqrt(((xx - 31.5) / 31.5) ** 2 + ((yy - 31.5) / 31.5) ** 2) / 1.41
    sal = sal * (0.45 + 0.55 * center)

    smap = cv2.resize(sal.astype(np.float32), (w, h))
    mask = (smap > threshold).astype(np.uint8) * 255
    kernel = np.ones((9, 9), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    x, y, bw, bh = cv2.boundingRect(max(contours, key=cv2.contourArea))
    ratio = (bw * bh) / float(w * h)
    if ratio < min_area or ratio > max_area:
        return None
    return int(x), int(y), int(x + bw), int(y + bh)


def crop_box(
    img: Image.Image,
    box: tuple[int, int, int, int],
    padding: float = 0.08,
    min_side: int = 64,
) -> Image.Image | None:
    """按像素坐标框裁剪并留一点边，越界自动夹取。"""
    w, h = img.size
    x1, y1, x2, y2 = (float(v) for v in box)
    bw, bh = x2 - x1, y2 - y1
    if bw < min_side or bh < min_side:
        return None
    padx, pady = bw * padding, bh * padding
    left = int(max(0, x1 - padx))
    top = int(max(0, y1 - pady))
    right = int(min(w, x2 + padx))
    bottom = int(min(h, y2 + pady))
    if right - left < min_side or bottom - top < min_side:
        return None
    return img.crop((left, top, right, bottom))


def list_images(directory: Path) -> list[Path]:
    if not directory.exists():
        return []
    return sorted(p for p in directory.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
