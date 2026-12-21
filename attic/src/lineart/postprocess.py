# -*- coding: utf-8 -*-
"""阶段 4：后处理。扩散产物是灰阶的，这一步才把它变成真正的线稿。

顺序固定：二值化 → 去噪点 → 调线宽 →（可选）闭合 →（可选）反相。
放大必须在二值化之后，否则插值灰边会被固化进线条。
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def to_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 3:
        return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    return image


def binarize(gray: np.ndarray, method: str = "otsu", threshold: int = 180) -> np.ndarray:
    if method == "otsu":
        _, out = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        _, out = cv2.threshold(gray, int(threshold), 255, cv2.THRESH_BINARY)
    return out


def despeckle(binary: np.ndarray, k: int = 3) -> np.ndarray:
    if k <= 1:
        return binary
    k = k if k % 2 == 1 else k + 1
    smoothed = cv2.medianBlur(binary, k)
    _, out = cv2.threshold(smoothed, 127, 255, cv2.THRESH_BINARY)
    return out


def remove_small_components(binary: np.ndarray, min_area: int = 0) -> np.ndarray:
    """删除孤立黑点，避免简笔画背景残留噪声。"""
    if min_area <= 0:
        return binary
    black = (binary < 128).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(black, 8)
    keep = np.zeros_like(black)
    for i in range(1, count):
        if stats[i, cv2.CC_STAT_AREA] >= int(min_area):
            keep[labels == i] = 1
    return np.where(keep, 0, 255).astype(np.uint8)


def adjust_line_width(binary: np.ndarray, delta: int) -> np.ndarray:
    """delta > 0 加粗，delta < 0 变细。黑线是前景，所以对反相图做形态学。"""
    if delta == 0:
        return binary
    kernel = np.ones((3, 3), np.uint8)
    inv = 255 - binary
    if delta > 0:
        inv = cv2.dilate(inv, kernel, iterations=int(delta))
    else:
        inv = cv2.erode(inv, kernel, iterations=int(-delta))
    return 255 - inv


def close_gaps(binary: np.ndarray, k: int = 0) -> np.ndarray:
    """给「可填色线稿」用：闭运算把断口接上，但会粘连细节，普通线稿别开。"""
    if k <= 0:
        return binary
    kernel = np.ones((int(k), int(k)), np.uint8)
    inv = 255 - binary
    inv = cv2.morphologyEx(inv, cv2.MORPH_CLOSE, kernel)
    return 255 - inv


def upscale(binary: np.ndarray, scale: int) -> np.ndarray:
    """线稿放大用最近邻+锐化，避免灰度插值重新引入灰边。"""
    if scale <= 1:
        return binary
    h, w = binary.shape[:2]
    enlarged = cv2.resize(binary, (w * scale, h * scale), interpolation=cv2.INTER_NEAREST)
    return cv2.filter2D(enlarged, -1, np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32))


def process_file(raw_path: Path, out_path: Path, cfg) -> dict:
    pp = cfg.section("postprocess")
    with Image.open(raw_path) as raw:
        arr = np.array(raw.convert("RGB"), dtype=np.uint8)

    gray = to_gray(arr)
    binary = binarize(gray, str(pp.get("binarize", "otsu")), int(pp.get("threshold", 180)))
    binary = despeckle(binary, int(pp.get("despeckle", 3)))
    binary = remove_small_components(binary, int(pp.get("min_component_area", 0)))
    binary = adjust_line_width(binary, int(pp.get("line_width", 0)))
    binary = close_gaps(binary, int(pp.get("close_gaps", 0)))
    if bool(pp.get("invert", False)):
        binary = 255 - binary
    binary = upscale(binary, int(pp.get("upscale", 1)))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(binary, mode="L").save(out_path, format="PNG")

    fg = int((binary < 128).sum())
    total = int(binary.size)
    return {
        "out": str(out_path),
        "white_ratio": round(1.0 - fg / max(total, 1), 4),
        "ink_pixels": fg,
        "size": f"{binary.shape[1]}x{binary.shape[0]}",
    }
