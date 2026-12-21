# -*- coding: utf-8 -*-
"""阶段 2：生成结构控制图（白底黑线）。

backend:
  opencv       零依赖兜底，XDoG / 自适应阈值 / 铅笔素描
  anime2sketch 调你已有的 conda 环境跑 Anime2Sketch（质量最好，动漫/插画首选）
  existing     复用 work/<id>/control.png
  none         不在本地出图，交给 ComfyUI 工作流里的预处理器节点
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .imaging import fit_to_bucket, pick_bucket, SD15_BUCKETS, SDXL_BUCKETS


def _remove_small_components(binary: np.ndarray, min_area: int) -> np.ndarray:
    """去掉扩散/纹理带来的孤立小黑点（白底黑线，黑是前景）。"""
    if min_area <= 0:
        return binary
    foreground = (binary < 128).astype(np.uint8)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(foreground, connectivity=8)
    out = binary.copy()
    for idx in range(1, num):
        if stats[idx, cv2.CC_STAT_AREA] < min_area:
            out[labels == idx] = 255
    return out


def _adjust_width(binary: np.ndarray, delta: int) -> np.ndarray:
    if delta == 0:
        return binary
    kernel = np.ones((3, 3), np.uint8)
    inv = 255 - binary
    if delta > 0:
        inv = cv2.dilate(inv, kernel, iterations=delta)
    else:
        inv = cv2.erode(inv, kernel, iterations=-delta)
    return 255 - inv


def xdog(
    gray: np.ndarray,
    sigma: float = 1.0,
    k: float = 1.6,
    ink_ratio: float = 0.04,
    threshold: float = 70.0,
) -> np.ndarray:
    """eXtended Difference of Gaussians + 百分位阈值。

    为什么不用固定阈值：不同图片的对比度差一个数量级，固定阈值会让某些图几乎没有线、
    另一些图全黑。这里改成「保留响应最强的 ink_ratio 比例像素」，线量稳定可预期。
    ink_ratio<=0 时退回固定阈值。
    """
    g1 = cv2.GaussianBlur(gray, (0, 0), sigma).astype(np.float32)
    g2 = cv2.GaussianBlur(gray, (0, 0), sigma * k).astype(np.float32)
    dog = np.abs(g1 - g2)

    if ink_ratio > 0:
        cutoff = float(np.percentile(dog, 100.0 * (1.0 - float(ink_ratio))))
        lines = dog >= cutoff
    else:
        lines = dog >= float(threshold)
    return np.where(lines, 0, 255).astype(np.uint8)


def adaptive(gray: np.ndarray, block: int = 21, c: int = 8) -> np.ndarray:
    block = block if block % 2 == 1 else block + 1
    return cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block, c
    )


def pencil(gray: np.ndarray, sigma_s: float = 60.0, sigma_r: float = 0.07, shade: float = 0.05) -> np.ndarray:
    bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    sketch, _ = cv2.pencilSketch(bgr, sigma_s=sigma_s, sigma_r=sigma_r, shade_factor=shade)
    _, binary = cv2.threshold(sketch, 200, 255, cv2.THRESH_BINARY)
    return binary


def opencv_lineart(src: Path, cfg) -> np.ndarray:
    with Image.open(src) as raw:
        img = raw.convert("RGB")
    mode = str(cfg.get("control.opencv.mode", "xdog")).lower()
    gray = np.array(img.convert("L"), dtype=np.uint8)

    # 轻降噪，避免噪点被当成线条
    if int(cfg.get("control.opencv.denoise", 1)) > 0:
        gray = cv2.bilateralFilter(gray, d=5, sigmaColor=35, sigmaSpace=35)

    if mode == "adaptive":
        binary = adaptive(
            gray,
            block=int(cfg.get("control.opencv.adaptive_block", 21)),
            c=int(cfg.get("control.opencv.adaptive_c", 8)),
        )
    elif mode == "pencil":
        binary = pencil(gray)
    else:
        binary = xdog(
            gray,
            sigma=float(cfg.get("control.opencv.xdog_sigma", 1.0)),
            k=float(cfg.get("control.opencv.xdog_k", 1.6)),
            ink_ratio=float(cfg.get("control.opencv.ink_ratio", 0.04) or 0.0),
            threshold=float(cfg.get("control.opencv.xdog_threshold", 70.0)),
        )

    binary = _remove_small_components(binary, int(cfg.get("control.opencv.min_area", 12)))
    binary = _adjust_width(binary, int(cfg.get("control.opencv.line_width", 0)))
    return binary


def anime2sketch_lineart(src: Path, cfg) -> np.ndarray:
    """调用外部 Anime2Sketch 仓库（独立 conda 环境），返回白底黑线。

    注意：Anime2Sketch 的 test.py 里 --model 是「变体名」（default / improved），
    权重路径是相对仓库的 weights/netG.pth，所以必须 cwd=repo 且不能把路径塞给 --model。
    （最初写错过一次：传了 --model <权重路径>，结果被当成变体名而失败。）
    """
    repo = Path(str(cfg.get("control.anime2sketch.repo", ""))).expanduser()
    python_exe = str(cfg.get("control.anime2sketch.python", "python"))
    variant = str(cfg.get("control.anime2sketch.variant", "default") or "default").strip()
    load_size = int(cfg.get("control.anime2sketch.load_size", 1024))
    gpu = str(cfg.get("control.anime2sketch.gpu", "0") or "").strip()

    if not (repo / "test.py").exists():
        raise FileNotFoundError(f"Anime2Sketch 仓库不存在或缺少 test.py: {repo}")
    weights = repo / "weights" / ("improved.bin" if variant == "improved" else "netG.pth")
    if not weights.exists():
        raise FileNotFoundError(f"Anime2Sketch 权重不存在: {weights}")

    with tempfile.TemporaryDirectory(prefix="a2s_in_") as tmp_in, tempfile.TemporaryDirectory(prefix="a2s_out_") as tmp_out:
        staged = Path(tmp_in) / src.name
        shutil.copy2(src, staged)
        cmd = [
            python_exe, "test.py",
            "--dataroot", tmp_in,
            "--load_size", str(load_size),
            "--output_dir", tmp_out,
            "--model", variant,
        ]
        if gpu:
            cmd += ["--gpu_ids", gpu]
        proc = subprocess.run(
            cmd, cwd=str(repo), capture_output=True, text=True,
            encoding="utf-8", errors="replace",
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Anime2Sketch 失败: {(proc.stderr or proc.stdout)[-800:]}")

        produced = sorted(Path(tmp_out).rglob("*"), key=lambda p: p.stat().st_mtime, reverse=True)
        produced = [p for p in produced if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}]
        if not produced:
            raise RuntimeError("Anime2Sketch 未产出图片，检查其 output_dir 参数")
        with Image.open(produced[0]) as raw:
            gray = np.array(raw.convert("L"), dtype=np.uint8)

    # Anime2Sketch 输出白底黑线；保险起见按中位数判断是否需要反相
    if float(np.median(gray)) < 128:
        gray = 255 - gray
    return _stretch_lines(gray)


def _stretch_lines(gray: np.ndarray, low_percentile: float = 0.5) -> np.ndarray:
    """把很淡的线拉黑：p(low_percentile) → 0，255 → 255。

    为什么需要：Anime2Sketch 实测输出 median=254、最暗 87，只有 0.03% 像素 <128。
    原样喂给 ControlNet 等于没有结构（线条权重形同虚设），肉眼也几乎看不见。
    """
    lo = float(np.percentile(gray, low_percentile))
    if lo >= 250 or lo <= 0:
        return gray
    scale = 255.0 / (255.0 - lo)
    stretched = (gray.astype(np.float32) - lo) * scale
    return np.clip(stretched, 0, 255).astype(np.uint8)


def make_control(src: Path, dest: Path, cfg, bucket: tuple[int, int] | None = None) -> Path | None:
    """生成控制图，尺寸对齐到生成用的桶。返回 None 表示交给 ComfyUI 处理。"""
    backend = str(cfg.get("control.backend", "opencv")).lower()

    if dest.exists() and not bool(cfg.get("control.force", False)) and backend != "existing":
        return dest

    if backend in {"none", "comfy", "comfyui"}:
        return None

    if backend == "existing":
        if not dest.exists():
            raise FileNotFoundError(f"control.backend=existing 但文件不存在: {dest}")
        return dest

    if backend == "anime2sketch":
        binary = anime2sketch_lineart(src, cfg)
    else:
        binary = opencv_lineart(src, cfg)

    from .workflows import bucket_for
    bucket = bucket or bucket_for(cfg, binary.shape[1], binary.shape[0])

    canvas = Image.new("L", bucket, 255)
    gray_img = Image.fromarray(binary, mode="L")
    scale = min(bucket[0] / gray_img.width, bucket[1] / gray_img.height)
    resized = gray_img.resize(
        (max(1, int(gray_img.width * scale)), max(1, int(gray_img.height * scale))), Image.LANCZOS
    )
    canvas.paste(resized, ((bucket[0] - resized.width) // 2, (bucket[1] - resized.height) // 2))
    dest.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(dest, format="PNG")
    return dest
