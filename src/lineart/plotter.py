#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把二值简笔画 PNG 转成 SVG 矢量图（纯 cv2 + numpy）。

三种模式：
  1) 默认（填充）：二值化 -> findContours 取轮廓 -> approxPolyDP 简化 ->
     Catmull-Rom 转三次贝塞尔，输出「黑底白孔」的填充路径（fill-rule=evenodd）。
  2) --centerline（中心线）：Zhang-Suen 细化出骨架 -> 骨架拆成图（像素图） ->
     交叉点按「走向最接近直线」配对合并成长路径 -> 简化/圆滑 ->
     输出「描边路径」（fill=none, stroke=估算线宽）。线条居中、线宽可改，适合再编辑。
  3) --plotter（走笔）：使用相同中心线，每笔输出一个独立 path，省去背景矩形。

用法：
    python scripts/png2svg.py 输入.png                        # 填充版 .svg
    python scripts/png2svg.py 输入.png --centerline            # 中心线版 _centerline.svg
    python scripts/png2svg.py 输入.png --centerline --stroke-width 2.5 --check
    python scripts/png2svg.py 输入.png --plotter              # 机器人走笔版 _plotter.svg
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import cv2
import numpy as np


# ---------------------------------------------------------------- 图像准备
def load_binary(path: Path, threshold: int, invert: bool) -> np.ndarray:
    """读图并二值化成 uint8 {0,255}，保证 255 = 墨线。"""
    raw = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise SystemExit(f"读不到图片: {path}")

    if raw.ndim == 3 and raw.shape[2] == 4:  # 带透明通道 -> 垫白底
        alpha = raw[:, :, 3:4].astype(np.float32) / 255.0
        bgr = raw[:, :, :3].astype(np.float32)
        raw = (bgr * alpha + 255.0 * (1.0 - alpha)).astype(np.uint8)
    if raw.ndim == 3:
        raw = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)

    _, binary = cv2.threshold(raw, threshold, 255, cv2.THRESH_BINARY_INV)
    if invert:
        binary = cv2.bitwise_not(binary)
    return binary


# ---------------------------------------------------------------- 填充模式
def trace_contours(binary: np.ndarray, simplify: float,
                   min_area: float) -> list[np.ndarray]:
    """返回简化后的闭合多边形列表，每个 shape=(N,2) float。"""
    contours, _ = cv2.findContours(binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    shapes: list[np.ndarray] = []
    for c in contours:
        if abs(cv2.contourArea(c)) < min_area:
            continue
        ap = cv2.approxPolyDP(c, max(simplify, 0.01), True)
        if len(ap) < 3:
            continue
        shapes.append(ap.reshape(-1, 2).astype(np.float64))
    return shapes


# ---------------------------------------------------------------- 细化（骨架）
def zhang_suen(binary: np.ndarray, max_iter: int = 200) -> np.ndarray:
    """Zhang-Suen 细化，返回 bool 骨架（纯 numpy 向量化，无额外依赖）。"""
    img = (binary > 0).astype(np.uint8)

    for _ in range(max_iter):
        changed = False
        for step in (0, 1):
            p = np.pad(img, 1)
            # 8 邻域，顺时针 P2..P9
            p2 = p[0:-2, 1:-1]
            p3 = p[0:-2, 2:]
            p4 = p[1:-1, 2:]
            p5 = p[2:, 2:]
            p6 = p[2:, 1:-1]
            p7 = p[2:, 0:-2]
            p8 = p[1:-1, 0:-2]
            p9 = p[0:-2, 0:-2]

            neighbors = (p2, p3, p4, p5, p6, p7, p8, p9)
            b = sum(n.astype(np.uint8) for n in neighbors)

            seq = neighbors + (p2,)          # 0->1 跳变次数
            a = sum(((seq[i] == 0) & (seq[i + 1] == 1)).astype(np.uint8)
                    for i in range(8))

            if step == 0:
                cond = ((p2 * p4 * p6) == 0) & ((p4 * p6 * p8) == 0)
            else:
                cond = ((p2 * p4 * p8) == 0) & ((p2 * p6 * p8) == 0)

            remove = (img == 1) & (b >= 2) & (b <= 6) & (a == 1) & cond
            if remove.any():
                img[remove] = 0
                changed = True
        if not changed:
            break
    return img.astype(bool)


def estimate_stroke_width(binary: np.ndarray, skeleton: np.ndarray) -> float:
    """用距离变换估计线宽：骨架处到最近背景距离 ×2，取中位数。"""
    dist = cv2.distanceTransform((binary > 0).astype(np.uint8), cv2.DIST_L2, 5)
    vals = dist[skeleton]
    vals = vals[vals > 0]
    if vals.size == 0:
        return 1.0
    return float(np.median(vals) * 2.0)


# ---------------------------------------------------------------- 骨架 -> 折线
def _nbrs_of(p: tuple[int, int], live: set) -> list[tuple[int, int]]:
    y, x = p
    return [(y + dy, x + dx)
            for dy in (-1, 0, 1) for dx in (-1, 0, 1)
            if (dy or dx) and (y + dy, x + dx) in live
            and not (dy and dx and ((y + dy, x) in live or (y, x + dx) in live))]


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n else np.zeros_like(v)


def trace_skeleton(skeleton: np.ndarray, simplify: float,
                   min_length: float) -> list[tuple[np.ndarray, bool]]:
    """按边遍历骨架，在交叉点分笔；保留共享节点与闭环，不添加跨白区连线。"""
    coords = np.argwhere(skeleton)
    live = {(int(r), int(c)) for r, c in coords}
    if not live:
        return []

    nbrs = {p: _nbrs_of(p, live) for p in live}
    degree = {p: len(v) for p, v in nbrs.items()}

    # Track edges, not pixels: junctions belong to every incident stroke.
    # Consuming the junction on the first visit used to cut all later branches.
    unused_edges = {tuple(sorted((p, q))) for p in live for q in nbrs[p]}
    raw: list[tuple[list[tuple[int, int]], bool]] = []

    def walk(start, nxt):
        path = [start]
        prev, cur = start, nxt
        unused_edges.discard(tuple(sorted((prev, cur))))
        while True:
            path.append(cur)
            if cur == start:
                return path[:-1], True
            if degree[cur] != 2:
                return path, False
            candidates = [q for q in nbrs[cur]
                          if tuple(sorted((cur, q))) in unused_edges]
            if not candidates:
                return path, False
            nxt = candidates[0]
            unused_edges.discard(tuple(sorted((cur, nxt))))
            prev, cur = cur, nxt

    for start in sorted(p for p in live if degree[p] != 2):
        for nxt in sorted(nbrs[start]):
            if tuple(sorted((start, nxt))) in unused_edges:
                raw.append(walk(start, nxt))
    while unused_edges:
        start, nxt = min(unused_edges)
        raw.append(walk(start, nxt))

    out: list[tuple[np.ndarray, bool]] = []
    for path, closed in raw:
        arr = np.array([(x, y) for y, x in path], dtype=np.float64)
        if not closed and np.array_equal(arr[0], arr[-1]):
            closed = True
        ap = cv2.approxPolyDP(arr.astype(np.float32).reshape(-1, 1, 2),
                              max(simplify, 0.01), closed)
        pts = ap.reshape(-1, 2).astype(np.float64)
        if len(pts) < 2 or (closed and len(pts) < 3):
            continue
        length = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
        if closed:
            length += float(np.linalg.norm(pts[0] - pts[-1]))
        if length < min_length:
            continue
        out.append((pts, closed))
    return out


# ---------------------------------------------------------------- 保住封闭的白色区域（眼睛等）
def keep_holes(binary: np.ndarray, paths: list[tuple[np.ndarray, bool]],
               *, min_area: float = 200.0, tol: int = 2,
               min_cover: float = 0.75, smooth: float = 0.0
               ) -> list[tuple[np.ndarray, bool]]:
    """把「被线条围住的白色小区域」（眼睛、鼻子、嘴）补成闭合路径。

    细线圆圈在细化 + 串线时很容易被走成两段开口的弧，导出 SVG 后眼睛就没了。
    这里兜底：凡面积够大、又没被已有路径盖住的洞，直接按洞的轮廓补一条闭合路径。
    """
    count, _, _, _ = cv2.connectedComponentsWithStats(binary, 8)
    if count <= 1:
        return []
    contours, hierarchy = cv2.findContours(binary, cv2.RETR_CCOMP,
                                           cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return []
    hierarchy = hierarchy[0]

    mask = np.zeros_like(binary)
    for pts, closed in paths:
        poly = sample_poly(pts, smooth, closed)
        cv2.polylines(mask, [np.round(poly).astype(np.int32)], closed, 1, 2 * tol + 1)

    img_area = float(binary.size)
    extra: list[tuple[np.ndarray, bool]] = []
    for idx, cnt in enumerate(contours):
        if hierarchy[idx][3] == -1:          # 只要子轮廓 = 洞
            continue
        area = cv2.contourArea(cnt)
        if area < min_area or area > 0.25 * img_area:
            continue
        pts = cnt.reshape(-1, 2).astype(np.float64)
        if len(pts) < 5:
            continue
        covered = float(mask[pts[:, 1].astype(int), pts[:, 0].astype(int)].mean())
        if covered >= min_cover:
            continue
        peri = cv2.arcLength(cnt, True)
        ap = cv2.approxPolyDP(cnt, max(1.0, 0.01 * peri), True)
        poly = ap.reshape(-1, 2).astype(np.float64)
        if len(poly) < 3:
            continue
        extra.append((poly, True))
    return extra


# ---------------------------------------------------------------- 断线缝合
def _tangent(pts: np.ndarray, at_end: bool) -> np.ndarray:
    """端点处的「朝外」方向（单位向量）。"""
    k = min(len(pts) - 1, 2)
    if at_end:
        return _unit(pts[-1] - pts[-1 - k])
    return _unit(pts[0] - pts[k])


def _join(a: tuple[np.ndarray, bool], b: tuple[np.ndarray, bool],
          max_gap: float, cos_lim: float) -> np.ndarray | None:
    """a 的某端和 b 的某端接得上就拼起来，否则返回 None。"""
    pa, ca = a
    pb, cb = b
    if ca or cb:                      # 闭合环不参与缝合
        return None
    if len(pa) < 2 or len(pb) < 2:
        return None
    tails = ((pa, _tangent(pa, True)), (pb, _tangent(pb, True)))
    for use_b_first in (True, False):          # b 正常接 / b 反向接
        first = pa
        first_dir = tails[0][1]
        second = pb if use_b_first else pb[::-1]
        second_dir = _tangent(second, False)
        gap_vec = second[0] - first[-1]
        gap = float(np.linalg.norm(gap_vec))
        if gap > max_gap:
            continue
        if gap > 0.5:
            travel = gap_vec / gap
            if float(np.dot(first_dir, travel)) < cos_lim:
                continue
            if float(np.dot(-second_dir, travel)) < cos_lim:
                continue
        merged = np.vstack([first, second if gap > 0.5 else second[1:]])
        return merged
    return None


def stitch_paths(paths: list[tuple[np.ndarray, bool]], max_gap: float = 6.0,
                 max_angle: float = 45.0) -> list[tuple[np.ndarray, bool]]:
    """把断开的短链按「端点够近 + 方向接得上」接成长线，减少走笔时的碎线。"""
    if max_gap <= 0:
        return paths
    cos_lim = math.cos(math.radians(max_angle))
    items = [(np.array(p, dtype=np.float64), bool(c)) for p, c in paths]
    # _join 只看 a 的尾端到 b 两端的距离，先用数组筛掉够不着的；配对顺序和逐对比较完全一致
    heads = np.array([p[0] for p, _ in items]).reshape(-1, 2)
    tails = np.array([p[-1] for p, _ in items]).reshape(-1, 2)
    merged = True
    while merged:
        merged = False
        for i in range(len(items)):
            near = np.minimum(np.hypot(*(heads[i + 1:] - tails[i]).T),
                              np.hypot(*(tails[i + 1:] - tails[i]).T))
            for j in np.flatnonzero(near <= max_gap + 1e-6) + i + 1:
                joined = _join(items[i], items[j], max_gap, cos_lim)
                if joined is not None:
                    items[i] = (joined, False)
                    items.pop(j)
                    heads[i], tails[i] = joined[0], joined[-1]
                    heads = np.delete(heads, j, axis=0)
                    tails = np.delete(tails, j, axis=0)
                    merged = True
                    break
            if merged:
                break
    return items


# ---------------------------------------------------------------- 粗线补笔
def fill_paths(binary: np.ndarray, paths: list[tuple[np.ndarray, bool]], pen: float,
               simplify: float = 0.8) -> list[tuple[np.ndarray, bool]]:
    """中心线只有一笔宽；比笔尖粗的地方（眼睑、眉毛、瞳孔）沿轮廓往里再补几圈，画出来才有粗细。

    pen = 笔尖宽度（像素）。另外把中心线整个漏掉的小墨点（高光圈、小瞳孔）补成一个小圈。
    """
    ink = (binary > 0).astype(np.uint8)

    def rings(mask: np.ndarray) -> list[tuple[np.ndarray, bool]]:
        found, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        out = []
        for c in found:
            pts = cv2.approxPolyDP(c, simplify, True).reshape(-1, 2).astype(np.float64)
            if len(pts) >= 3 and cv2.arcLength(c, True) >= pen:
                out.append((pts, True))
        return out

    extra: list[tuple[np.ndarray, bool]] = []
    # 开运算只留下比 1.5 个笔尖还粗的部分，普通线条不受影响
    d = max(3, int(round(pen * 1.5)) | 1)
    wide = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d)))
    depth = cv2.distanceTransform(np.pad(wide, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    inset = pen / 2
    while (depth > inset).any():
        extra += rings((depth > inset).astype(np.uint8))
        inset += pen * 0.8

    canvas = np.zeros(ink.shape, np.uint8)
    for pts, closed in [*paths, *extra]:
        cv2.polylines(canvas, [np.round(pts).astype(np.int32)], closed, 1, 3)
    count, lab, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    touched = set(np.unique(lab[canvas > 0]).tolist())
    for i in range(1, count):
        if i not in touched and stats[i, cv2.CC_STAT_AREA] >= pen * pen:
            extra += rings((lab == i).astype(np.uint8))
    return extra


# ---------------------------------------------------------------- 路径生成
def _fmt(v: float, precision: int = 2) -> str:
    s = f"{v:.{precision}f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def _catmull_rom_open(pts: list[tuple[float, float]], tension: float, f) -> str:
    n = len(pts)
    if n < 2:
        return ""
    if n == 2:
        return f"M {f(pts[0][0])} {f(pts[0][1])} L {f(pts[1][0])} {f(pts[1][1])}"
    k = tension / 6.0
    parts = [f"M {f(pts[0][0])} {f(pts[0][1])}"]
    for i in range(n - 1):
        p0 = pts[i - 1] if i > 0 else pts[0]
        p1, p2 = pts[i], pts[i + 1]
        p3 = pts[i + 2] if i + 2 < n else pts[n - 1]
        c1 = (p1[0] + (p2[0] - p0[0]) * k, p1[1] + (p2[1] - p0[1]) * k)
        c2 = (p2[0] - (p3[0] - p1[0]) * k, p2[1] - (p3[1] - p1[1]) * k)
        parts.append(f"C {f(c1[0])} {f(c1[1])} {f(c2[0])} {f(c2[1])} "
                     f"{f(p2[0])} {f(p2[1])}")
    return " ".join(parts)


def poly_to_path(points: np.ndarray, smooth: float, closed: bool,
                 precision: int = 2) -> str:
    pts = [tuple(map(float, p)) for p in points]
    n = len(pts)
    f = _fmt

    if closed:
        if smooth <= 0 or n < 3:
            body = " ".join(f"L {f(x)} {f(y)}" for x, y in pts[1:])
            return f"M {f(pts[0][0])} {f(pts[0][1])} {body} Z"
        k = float(smooth) / 6.0
        parts = [f"M {f(pts[0][0])} {f(pts[0][1])}"]
        for i in range(n):
            p0, p1 = pts[(i - 1) % n], pts[i]
            p2, p3 = pts[(i + 1) % n], pts[(i + 2) % n]
            c1 = (p1[0] + (p2[0] - p0[0]) * k, p1[1] + (p2[1] - p0[1]) * k)
            c2 = (p2[0] - (p3[0] - p1[0]) * k, p2[1] - (p3[1] - p1[1]) * k)
            parts.append(f"C {f(c1[0])} {f(c1[1])} {f(c2[0])} {f(c2[1])} "
                         f"{f(p2[0])} {f(p2[1])}")
        parts.append("Z")
        return " ".join(parts)

    if smooth <= 0 or n < 3:
        return " ".join([f"M {f(pts[0][0])} {f(pts[0][1])}"]
                        + [f"L {f(x)} {f(y)}" for x, y in pts[1:]])
    return _catmull_rom_open(pts, float(smooth), f)


def path_widths(binary: np.ndarray,
                paths: list[tuple[np.ndarray, bool]],
                *, lo: float = 1.5, hi: float = 16.0) -> list[float]:
    """每条笔画按它在原图里的粗细给线宽（2×中位距离），细环不会被画成一根细丝。"""
    dist = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    h, w = binary.shape
    widths: list[float] = []
    for pts, _ in paths:
        xs = np.clip(np.round(pts[:, 0]).astype(int), 0, w - 1)
        ys = np.clip(np.round(pts[:, 1]).astype(int), 0, h - 1)
        vals = dist[ys, xs]
        vals = vals[vals > 0]
        val = float(np.median(vals)) * 2.0 if len(vals) else lo
        widths.append(float(np.clip(val, lo, hi)))
    return widths


def build_svg(paths: list[tuple[np.ndarray, bool]], width: int, height: int, *,
              smooth: float, scale: float, stroke: bool,
              stroke_width: float = 2.0, precision: int = 2,
              plotter: bool = False, widths: list[float] | None = None) -> str:
    path_data = [poly_to_path(p, smooth, c, precision) for p, c in paths]

    def paint_for(i: int) -> str:
        w_ = widths[i] if widths is not None and i < len(widths) else stroke_width
        return (f'fill="none" stroke="#000" stroke-width="{_fmt(w_)}" '
                f'stroke-linejoin="round" stroke-linecap="round"')

    if stroke:
        paint = paint_for(0)
    else:
        paint = 'fill="#000" fill-rule="evenodd"'
    w = _fmt(width * scale)
    h = _fmt(height * scale)
    if plotter:
        content = "".join(
            f'  <path d="{d}" {paint_for(i) if widths is not None else paint}/>\n'
            for i, d in enumerate(path_data) if d)
    else:
        d = " ".join(path_data)
        content = (
            '  <rect width="100%" height="100%" fill="#fff"/>\n'
            f'  <path d="{d}" {paint}/>\n'
        )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'viewBox="0 0 {width} {height}">\n'
        f'{content}'
        "</svg>\n"
    )


# ---------------------------------------------------------------- 自检
def sample_poly(points: np.ndarray, smooth: float, closed: bool,
                steps: int = 12) -> np.ndarray:
    """把（可能带贝塞尔的）路径采样成折线，用于栅格化自检。"""
    pts = [tuple(map(float, p)) for p in points]
    n = len(pts)
    if smooth <= 0 or n < 3:
        return np.asarray(pts, dtype=np.float64)

    k = float(smooth) / 6.0
    out: list[tuple[float, float]] = []

    def seg(p0, p1, p2, p3, include_end):
        c1 = (p1[0] + (p2[0] - p0[0]) * k, p1[1] + (p2[1] - p0[1]) * k)
        c2 = (p2[0] - (p3[0] - p1[0]) * k, p2[1] - (p3[1] - p1[1]) * k)
        ts = np.linspace(0.0, 1.0, steps, endpoint=include_end)
        for t in ts:
            u = 1.0 - t
            out.append((u ** 3 * p1[0] + 3 * u * u * t * c1[0]
                        + 3 * u * t * t * c2[0] + t ** 3 * p2[0],
                        u ** 3 * p1[1] + 3 * u * u * t * c1[1]
                        + 3 * u * t * t * c2[1] + t ** 3 * p2[1]))

    if closed:
        for i in range(n):
            seg(pts[(i - 1) % n], pts[i], pts[(i + 1) % n], pts[(i + 2) % n], False)
    else:
        for i in range(n - 1):
            p0 = pts[i - 1] if i > 0 else pts[0]
            p3 = pts[i + 2] if i + 2 < n else pts[n - 1]
            seg(p0, pts[i], pts[i + 1], p3, i == n - 2)
    return np.asarray(out, dtype=np.float64)


def coverage(paths: list[tuple[np.ndarray, bool]], binary: np.ndarray, *,
             smooth: float, thick: int = 0) -> tuple[float, float]:
    """栅格化后跟原图比较：返回 (IoU, 原墨线被覆盖的召回率)。"""
    canvas = np.zeros(binary.shape, np.uint8)
    for pts, closed in paths:
        poly = sample_poly(pts, smooth, closed)
        if thick > 0:
            cv2.polylines(canvas, [np.round(poly).astype(np.int32)], closed,
                          255, thick, cv2.LINE_8)
        else:
            layer = np.zeros(binary.shape, np.uint8)
            cv2.fillPoly(layer, [np.round(poly).astype(np.int32)], 255)
            canvas ^= layer
    ink = binary > 0
    drawn = canvas > 0
    inter = int(np.count_nonzero(drawn & ink))
    union = int(np.count_nonzero(drawn | ink))
    iou = inter / union if union else 1.0
    recall = inter / int(np.count_nonzero(ink)) if ink.any() else 1.0
    return iou, recall


# ---------------------------------------------------------------- 入口
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="二值简笔画 PNG -> SVG（纯 cv2，无额外依赖）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("input", type=Path, help="输入 PNG")
    ap.add_argument("output", type=Path, nargs="?",
                    help="输出 SVG，默认与输入同名（中心线模式加 _centerline）")
    ap.add_argument("--threshold", type=int, default=128)
    ap.add_argument("--simplify", type=float, default=0.8,
                    help="路径简化容差（像素），越大点越少")
    ap.add_argument("--min-area", type=float, default=8.0,
                    help="填充模式：丢弃小于该面积的轮廓")
    ap.add_argument("--smooth", type=float, default=0.6,
                    help="Catmull-Rom 圆滑强度，0 = 纯折线")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--invert", action="store_true")
    ap.add_argument("--stroke", action="store_true",
                    help="填充模式改成描边输出（fill=none）")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--centerline", action="store_true",
                    help="中心线模式：细化骨架后输出描边路径")
    mode.add_argument("--plotter", action="store_true",
                      help="机器人走笔模式：按中心线输出，每笔一个路径，无背景矩形")
    ap.add_argument("--stroke-width", type=float, default=0.0,
                    help="中心线模式线宽；0 = 每条笔画按原图粗细自动给")
    ap.add_argument("--min-length", type=float, default=6.0,
                    help="中心线模式：短于该像素长度的毛刺丢弃")
    ap.add_argument("--stitch-gap", type=float, default=6.0,
                    help="中心线模式：端点相距小于该值且方向接得上的断线自动缝合，0 = 不缝合")
    ap.add_argument("--fill-pen", type=float, default=0.0,
                    help="走笔模式：笔尖宽度（像素），比它粗的线多补几圈画出粗细；0 = 只画中心线")
    ap.add_argument("--no-keep-holes", action="store_true",
                    help="兼容旧命令；骨架图已保留闭环，不再额外补洞")
    ap.add_argument("--precision", type=int, default=2, help="坐标保留小数位")
    ap.add_argument("--check", action="store_true",
                    help="栅格化回来跟原图比 IoU / 覆盖率")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    binary = load_binary(args.input, args.threshold, args.invert)
    h, w = binary.shape

    if args.centerline or args.plotter:
        skeleton = zhang_suen(binary)
        raw_paths = trace_skeleton(skeleton, args.simplify, args.min_length)
        # Auto widths must be measured before any differently sized strokes
        # are joined: otherwise a thin hair detail inherits the outline width.
        paths = (stitch_paths(raw_paths, args.stitch_gap)
                 if args.stroke_width > 0 else raw_paths)
        # The edge graph already preserves cycles. Adding approximate hole
        # polygons here drew straight chords across the face, hair and arms.
        if not paths:
            print("骨架为空，检查阈值/输入是否全白", file=sys.stderr)
            return 1
        if args.fill_pen > 0:
            paths = [*paths, *fill_paths(binary, paths, args.fill_pen)]
        auto_w = estimate_stroke_width(binary, skeleton)
        per_path = args.stroke_width <= 0
        width_px = args.stroke_width if args.stroke_width > 0 else auto_w
        widths = path_widths(binary, paths) if per_path else None
        svg = build_svg(paths, w, h, smooth=args.smooth, scale=args.scale,
                        stroke=True, stroke_width=width_px,
                        precision=args.precision, plotter=args.plotter,
                        widths=widths)
        mode_name = "plotter" if args.plotter else "centerline"
        out = args.output or args.input.with_name(f"{args.input.stem}_{mode_name}.svg")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(svg, encoding="utf-8")

        if not args.quiet:
            total = sum(len(p) for p, _ in paths)
            n_closed = sum(1 for _, c in paths if c)
            print(f"[svg:{mode_name}] {args.input.name} -> {out}")
            print(f"      {w}x{h}, 路径 {len(paths)} 条（原始 {len(raw_paths)}，闭合 {n_closed}）, "
                  f"控制点 {total} 个, 线宽 "
                  + (f"{min(widths):.1f}~{max(widths):.1f}px 逐笔" if widths
                     else f"{width_px:.2f}px") + ", "
                  f"{len(svg.encode('utf-8')) / 1024:.1f} KB")
            if args.check:
                thick = (int(round(max(widths))) if widths
                         else max(1, int(round(width_px))))
                iou_v, rec = coverage(paths, binary, smooth=args.smooth, thick=thick)
                print(f"      重绘 IoU = {iou_v:.4f}, 原墨线覆盖率 = {rec:.4f}")
        return 0

    shapes = trace_contours(binary, args.simplify, args.min_area)
    if not shapes:
        print("没找到任何轮廓，检查阈值/输入是否全白或全黑", file=sys.stderr)
        return 1

    paths = [(s, True) for s in shapes]
    svg = build_svg(paths, w, h, smooth=args.smooth, scale=args.scale,
                    stroke=args.stroke, precision=args.precision)
    out = args.output or args.input.with_suffix(".svg")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(svg, encoding="utf-8")

    if not args.quiet:
        total_pts = sum(len(s) for s in shapes)
        print(f"[svg:fill] {args.input.name} -> {out}")
        print(f"      {w}x{h}, 轮廓 {len(shapes)} 个, 顶点 {total_pts} 个, "
              f"{len(svg.encode('utf-8')) / 1024:.1f} KB")
        if args.check:
            iou_v, _ = coverage(paths, binary, smooth=args.smooth)
            print(f"      几何 IoU = {iou_v:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
