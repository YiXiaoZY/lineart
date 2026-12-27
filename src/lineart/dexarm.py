"""走笔 SVG → DexArm G-code → USB 串口直连机械臂。

不经过 Rotrics Studio：读 `_plotter.svg` 里的每条 path，压成折线，按配置缩放到纸面（毫米），
排好笔顺，生成 G-code，再一行一行发给 DexArm（等到 "ok" 才发下一行）。

坐标约定（DexArm 固件）：HOME = X0 Y300 Z0；X 左右，Y 离底座的距离，Z 上下。
落笔高度 z_down 要在现场用 `scripts/draw.py pos` 量出来，写进 configs/dexarm.yaml。
"""
from __future__ import annotations

import math
import re
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

Poly = np.ndarray  # (N, 2) float，单位：SVG 用户坐标或毫米

DEFAULTS: dict = {
    "port": "",              # 空 = 只有一个串口时自动选
    "baud": 115200,
    "paper": {
        "center_x": 0.0,      # 画面中心（机械臂坐标，mm）
        "center_y": 285.0,
        "width_mm": 85.0,     # 画面最大宽高，按比例缩放后放进这个框
        "height_mm": 106.0,   # 中心 (0,285)：X ±42.5、Y ±53
        "rotate": 0,          # 0/90/180/270：图在纸上的朝向，现场画一次看对不对再改
        "mirror_x": False,
    },
    "pen": {
        "z_up": 10.0,         # 抬笔高度（绝对 Z），必须高于 z_down
        "z_down": 0.0,        # 落笔高度（绝对 Z），现场量
        "travel_feed": 4000,  # 抬笔移动 mm/min
        "draw_feed": 2000,    # 画线 mm/min
        "z_feed": 1500,       # 抬落笔 mm/min
        "settle_ms": 0,       # 落笔后停多少毫秒再走线
    },
    "path": {
        "tolerance_mm": 0.15,   # 曲线压折线的精度
        "min_step_mm": 0.3,     # 比这短的点合并掉
        "min_stroke_mm": 0.8,   # 比这短的笔画丢掉（噪点）
        "join_gap_mm": 0.0,     # 两笔首尾距离小于它就不抬笔直接连上（0 = 关）
        "optimize_order": True,
    },
    "limits": {
        # 允许落笔的矩形区域（现场实测），任何一点超出就拒绝画
        "x_min": -42.5,
        "x_max": 42.5,
        "y_min": 232.0,
        "y_max": 338.0,
        "z_min": -120.0,
        "z_max": 60.0,
    },
    "home_before": True,
    "home_after": True,
}


def merge_config(base: dict, override: dict | None) -> dict:
    out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in base.items()}
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = merge_config(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: Path | None) -> dict:
    data: dict = {}
    if path and Path(path).exists():
        import yaml
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        data = data.get("dexarm", data)
    return merge_config(DEFAULTS, data)


# ---------------------------------------------------------------- SVG 解析
_TOKEN = re.compile(r"[MmLlHhVvCcSsQqTtZz]|[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?")
_ARGC = {"M": 2, "L": 2, "H": 1, "V": 1, "C": 6, "S": 4, "Q": 4, "T": 2, "Z": 0}


def _bezier(p0, p1, p2, p3, tol: float) -> list[tuple[float, float]]:
    """三次贝塞尔按控制多边形长度分段，返回不含起点的点列。"""
    ctrl = (math.dist(p0, p1) + math.dist(p1, p2) + math.dist(p2, p3))
    n = max(1, min(200, int(math.ceil(math.sqrt(ctrl / max(tol, 1e-6))))))
    pts = []
    for i in range(1, n + 1):
        t = i / n
        u = 1 - t
        pts.append((u**3 * p0[0] + 3 * u * u * t * p1[0] + 3 * u * t * t * p2[0] + t**3 * p3[0],
                    u**3 * p0[1] + 3 * u * u * t * p1[1] + 3 * u * t * t * p2[1] + t**3 * p3[1]))
    return pts


def parse_path_d(d: str, tol: float = 0.5) -> list[Poly]:
    """SVG path 的 d 属性 → 折线列表。支持 M L H V C S Q T Z（大小写），不支持 A（圆弧）。"""
    tokens = _TOKEN.findall(d)
    if any(c in d for c in "Aa"):
        raise ValueError("暂不支持 SVG 圆弧命令 A")
    polys: list[Poly] = []
    cur: list[tuple[float, float]] = []
    pos = (0.0, 0.0)
    start = (0.0, 0.0)
    last_ctrl = None
    cmd = None
    i = 0

    def flush():
        nonlocal cur
        if len(cur) >= 2:
            polys.append(np.asarray(cur, dtype=float))
        cur = []

    while i < len(tokens):
        tk = tokens[i]
        if tk.isalpha():
            cmd = tk
            i += 1
            if cmd in "Zz":
                if cur:
                    cur.append(start)
                pos = start
                flush()
                last_ctrl = None
                continue
        elif cmd is None:
            raise ValueError(f"path 数据缺命令: {d[:40]}")
        up = cmd.upper()
        n = _ARGC[up]
        args = [float(t) for t in tokens[i:i + n]]
        if len(args) < n:
            raise ValueError(f"path 参数不够: {d[:40]}")
        i += n
        rel = cmd.islower()
        ox, oy = pos if rel else (0.0, 0.0)

        if up == "M":
            flush()
            pos = (ox + args[0], oy + args[1])
            start = pos
            cur = [pos]
            cmd = "l" if rel else "L"   # M 后续的坐标对按 L 处理
            last_ctrl = None
            continue
        if not cur:
            cur = [pos]
        if up == "L":
            pos = (ox + args[0], oy + args[1]); cur.append(pos); last_ctrl = None
        elif up == "H":
            pos = ((pos[0] if rel else 0.0) + args[0], pos[1]); cur.append(pos); last_ctrl = None
        elif up == "V":
            pos = (pos[0], (pos[1] if rel else 0.0) + args[0]); cur.append(pos); last_ctrl = None
        elif up in "CS":
            if up == "C":
                c1 = (ox + args[0], oy + args[1]); c2 = (ox + args[2], oy + args[3])
                end = (ox + args[4], oy + args[5])
            else:
                c1 = (2 * pos[0] - last_ctrl[0], 2 * pos[1] - last_ctrl[1]) if last_ctrl else pos
                c2 = (ox + args[0], oy + args[1]); end = (ox + args[2], oy + args[3])
            cur.extend(_bezier(pos, c1, c2, end, tol))
            last_ctrl, pos = c2, end
        elif up in "QT":
            if up == "Q":
                q = (ox + args[0], oy + args[1]); end = (ox + args[2], oy + args[3])
            else:
                q = (2 * pos[0] - last_ctrl[0], 2 * pos[1] - last_ctrl[1]) if last_ctrl else pos
                end = (ox + args[0], oy + args[1])
            c1 = (pos[0] + 2 / 3 * (q[0] - pos[0]), pos[1] + 2 / 3 * (q[1] - pos[1]))
            c2 = (end[0] + 2 / 3 * (q[0] - end[0]), end[1] + 2 / 3 * (q[1] - end[1]))
            cur.extend(_bezier(pos, c1, c2, end, tol))
            last_ctrl, pos = q, end
    flush()
    return polys


def _strip_ns(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def read_svg(path: Path, tol: float = 0.5) -> tuple[list[Poly], tuple[float, float, float, float]]:
    """读 SVG 里的 path/line/polyline/polygon，返回 (折线列表, viewBox)。不处理 transform。"""
    root = ET.parse(path).getroot()
    vb = root.get("viewBox")
    if vb:
        box = tuple(float(v) for v in vb.replace(",", " ").split())
    else:
        num = lambda s: float(re.match(r"[-+\d.eE]+", s or "0").group())
        box = (0.0, 0.0, num(root.get("width")), num(root.get("height")))
    polys: list[Poly] = []
    for el in root.iter():
        tag = _strip_ns(el.tag)
        if el.get("transform"):
            raise ValueError("暂不支持带 transform 的 SVG 元素")
        if tag == "path" and el.get("d"):
            polys += parse_path_d(el.get("d"), tol)
        elif tag == "line":
            polys.append(np.array([[float(el.get("x1", 0)), float(el.get("y1", 0))],
                                   [float(el.get("x2", 0)), float(el.get("y2", 0))]]))
        elif tag in ("polyline", "polygon"):
            nums = [float(v) for v in re.findall(r"[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?",
                                                 el.get("points", ""))]
            pts = np.array(nums, dtype=float).reshape(-1, 2)
            if tag == "polygon" and len(pts):
                pts = np.vstack([pts, pts[:1]])
            if len(pts) >= 2:
                polys.append(pts)
    return polys, box  # type: ignore[return-value]


# ---------------------------------------------------------------- 纸面映射
def fit_to_paper(polys: list[Poly], box: tuple[float, float, float, float], paper: dict) -> list[Poly]:
    """SVG 坐标（y 向下）→ 机械臂毫米坐标。整个 viewBox 按比例放进纸框并居中。

    rotate=0 时图的上方朝 +Y（远离底座），图的右方朝 +X。
    """
    bx, by, bw, bh = box
    rot = int(paper.get("rotate", 0)) % 360
    if rot not in (0, 90, 180, 270):
        raise ValueError("paper.rotate 只能是 0/90/180/270")
    w_mm, h_mm = float(paper["width_mm"]), float(paper["height_mm"])
    # 旋转 90/270 后图的宽高对调
    iw, ih = (bw, bh) if rot in (0, 180) else (bh, bw)
    s = min(w_mm / iw, h_mm / ih)
    cx, cy = float(paper["center_x"]), float(paper["center_y"])
    out = []
    for p in polys:
        u = (p[:, 0] - (bx + bw / 2)) * s      # 图中心为原点，向右为正
        v = ((by + bh / 2) - p[:, 1]) * s      # 向上为正
        if rot == 90:
            u, v = -v, u
        elif rot == 180:
            u, v = -u, -v
        elif rot == 270:
            u, v = v, -u
        if paper.get("mirror_x"):
            u = -u
        out.append(np.column_stack([cx + u, cy + v]))
    return out


def simplify(p: Poly, min_step: float) -> Poly:
    keep = [p[0]]
    for q in p[1:-1]:
        if math.dist(q, keep[-1]) >= min_step:
            keep.append(q)
    if len(p) > 1:
        if math.dist(p[-1], keep[-1]) < min_step and len(keep) > 1:
            keep[-1] = p[-1]
        else:
            keep.append(p[-1])
    return np.asarray(keep, dtype=float)


def stroke_length(p: Poly) -> float:
    return float(np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1))) if len(p) > 1 else 0.0


def order_strokes(polys: list[Poly], start=(0.0, 300.0)) -> list[Poly]:
    """贪心最近邻排笔顺，允许把笔画反过来画，减少空走。"""
    left = list(polys)
    out: list[Poly] = []
    pos = np.asarray(start, dtype=float)
    while left:
        best, best_d, flip = 0, float("inf"), False
        for i, p in enumerate(left):
            d0 = float(np.sum((p[0] - pos) ** 2))
            d1 = float(np.sum((p[-1] - pos) ** 2))
            if d0 < best_d:
                best, best_d, flip = i, d0, False
            if d1 < best_d:
                best, best_d, flip = i, d1, True
        p = left.pop(best)
        p = p[::-1] if flip else p
        out.append(p)
        pos = p[-1]
    return out


def join_strokes(polys: list[Poly], gap: float) -> list[Poly]:
    if gap <= 0 or not polys:
        return polys
    out = [polys[0]]
    for p in polys[1:]:
        if math.dist(out[-1][-1], p[0]) <= gap:
            out[-1] = np.vstack([out[-1], p])
        else:
            out.append(p)
    return out


@dataclass
class Plan:
    strokes: list[Poly]
    draw_mm: float = 0.0
    travel_mm: float = 0.0
    bbox: tuple[float, float, float, float] = (0, 0, 0, 0)
    problems: list[str] = field(default_factory=list)

    def estimate_s(self, pen: dict) -> float:
        z = 2 * abs(float(pen["z_up"]) - float(pen["z_down"])) * len(self.strokes)
        return 60 * (self.draw_mm / float(pen["draw_feed"])
                     + self.travel_mm / float(pen["travel_feed"])
                     + z / float(pen["z_feed"]))


def check_limits(polys: Iterable[Poly], cfg: dict) -> list[str]:
    lim, pen = cfg["limits"], cfg["pen"]
    problems = []
    zu, zd = float(pen["z_up"]), float(pen["z_down"])
    if zu <= zd:
        problems.append(f"抬笔高度 z_up={zu} 必须高于落笔高度 z_down={zd}")
    for name, z in (("z_up", zu), ("z_down", zd)):
        if not (float(lim["z_min"]) <= z <= float(lim["z_max"])):
            problems.append(f"{name}={z} 超出 Z 范围 [{lim['z_min']}, {lim['z_max']}]")
    x0, x1, y0, y1 = (float(lim[k]) for k in ("x_min", "x_max", "y_min", "y_max"))
    paper = cfg["paper"]
    cx, cy = float(paper["center_x"]), float(paper["center_y"])
    pw, ph = float(paper["width_mm"]) / 2, float(paper["height_mm"]) / 2
    if cx - pw < x0 - 1e-6 or cx + pw > x1 + 1e-6 or cy - ph < y0 - 1e-6 or cy + ph > y1 + 1e-6:
        problems.append(
            f"纸框 X {cx - pw:g}~{cx + pw:g} Y {cy - ph:g}~{cy + ph:g} 超出允许范围 "
            f"X {x0:g}~{x1:g} Y {y0:g}~{y1:g}：改小 paper.width_mm/height_mm 或挪 center")
    polys = list(polys)
    pts = np.vstack(polys) if polys else np.zeros((0, 2))
    if len(pts):
        px0, py0 = pts.min(axis=0)
        px1, py1 = pts.max(axis=0)
        if px0 < x0 - 1e-6 or px1 > x1 + 1e-6 or py0 < y0 - 1e-6 or py1 > y1 + 1e-6:
            problems.append(
                f"笔画范围 X {px0:.1f}~{px1:.1f} Y {py0:.1f}~{py1:.1f} 超出允许范围 "
                f"X {x0:g}~{x1:g} Y {y0:g}~{y1:g}")
    return problems


def point_allowed(x: float | None, y: float | None, cfg: dict) -> bool:
    lim = cfg["limits"]
    return ((x is None or float(lim["x_min"]) <= x <= float(lim["x_max"]))
            and (y is None or float(lim["y_min"]) <= y <= float(lim["y_max"])))


def plan_svg(svg: Path, cfg: dict) -> Plan:
    pc = cfg["path"]
    raw, box = read_svg(svg, tol=0.5)
    # 先映射到毫米，再按毫米精度简化
    scale_probe = fit_to_paper([np.array([[box[0], box[1]], [box[0] + 1, box[1]]])], box, cfg["paper"])
    mm_per_unit = max(stroke_length(scale_probe[0]), 1e-9)
    raw, box = read_svg(svg, tol=float(pc["tolerance_mm"]) / mm_per_unit)
    mm = fit_to_paper(raw, box, cfg["paper"])
    mm = [simplify(p, float(pc["min_step_mm"])) for p in mm]
    mm = [p for p in mm if len(p) >= 2 and stroke_length(p) >= float(pc["min_stroke_mm"])]
    home = (0.0, 300.0)
    if pc.get("optimize_order", True):
        mm = order_strokes(mm, start=home)
    mm = join_strokes(mm, float(pc.get("join_gap_mm", 0)))
    plan = Plan(strokes=mm)
    pos = np.asarray(home)
    for p in mm:
        plan.travel_mm += float(np.linalg.norm(p[0] - pos))
        plan.draw_mm += stroke_length(p)
        pos = p[-1]
    plan.travel_mm += float(np.linalg.norm(pos - np.asarray(home)))
    if mm:
        allp = np.vstack(mm)
        plan.bbox = (float(allp[:, 0].min()), float(allp[:, 1].min()),
                     float(allp[:, 0].max()), float(allp[:, 1].max()))
    plan.problems = check_limits(mm, cfg)
    return plan


# ---------------------------------------------------------------- G-code
def _f(v: float) -> str:
    s = f"{v:.2f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def to_gcode(plan: Plan, cfg: dict) -> list[str]:
    pen = cfg["pen"]
    zu, zd = _f(float(pen["z_up"])), _f(float(pen["z_down"]))
    tf, df, zf = int(pen["travel_feed"]), int(pen["draw_feed"]), int(pen["z_feed"])
    settle = int(pen.get("settle_ms", 0))
    g = ["; lineart -> DexArm", f"; strokes={len(plan.strokes)} draw={plan.draw_mm:.0f}mm",
         "M888 P0", "G90"]
    if cfg.get("home_before", True):
        g.append("M1112")
    g.append(f"G0 Z{zu} F{zf}")
    for p in plan.strokes:
        g.append(f"G0 X{_f(p[0][0])} Y{_f(p[0][1])} F{tf}")
        g.append(f"G1 Z{zd} F{zf}")
        if settle:
            g.append(f"G4 P{settle}")
        first = True
        for x, y in p[1:]:
            g.append(f"G1 X{_f(x)} Y{_f(y)}" + (f" F{df}" if first else ""))
            first = False
        g.append(f"G0 Z{zu} F{zf}")
    if cfg.get("home_after", True):
        g.append("M1112")
    return g


def frame_gcode(plan: Plan, cfg: dict) -> list[str]:
    """抬着笔沿画面外框走一圈，用来确认纸放的位置，不会落笔。"""
    x0, y0, x1, y1 = plan.bbox
    zu, tf = _f(float(cfg["pen"]["z_up"])), int(cfg["pen"]["travel_feed"])
    g = ["M888 P0", "G90", f"G0 Z{zu} F{int(cfg['pen']['z_feed'])}"]
    for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)):
        g.append(f"G0 X{_f(x)} Y{_f(y)} F{tf}")
    g.append("M1112")
    return g


def render_preview(plan: Plan, cfg: dict, out: Path, px_per_mm: float = 4.0) -> Path:
    """画出机械臂坐标下的笔画（黑）、空走（浅红）、纸框（蓝）和允许范围（灰）。上方 = 远离底座。"""
    import cv2
    paper, lim = cfg["paper"], cfg["limits"]
    lx0, lx1, ly0, ly1 = (float(lim[k]) for k in ("x_min", "x_max", "y_min", "y_max"))
    x0, x1 = lx0 - 10, lx1 + 10
    y0, y1 = ly0 - 10, ly1 + 10
    w, h = int((x1 - x0) * px_per_mm), int((y1 - y0) * px_per_mm)
    img = np.full((h, w, 3), 255, np.uint8)

    def px(x, y):
        return int((x - x0) * px_per_mm), int((y1 - y) * px_per_mm)

    cv2.rectangle(img, px(lx0, ly1), px(lx1, ly0), (170, 170, 170), 1)
    cx, cy = float(paper["center_x"]), float(paper["center_y"])
    pw, ph = float(paper["width_mm"]) / 2, float(paper["height_mm"]) / 2
    cv2.rectangle(img, px(cx - pw, cy + ph), px(cx + pw, cy - ph), (220, 120, 0), 1)
    cv2.drawMarker(img, px(cx, cy), (220, 120, 0), cv2.MARKER_CROSS, 10, 1)
    cv2.putText(img, "base side", px(lx0, ly0 - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    pos = (0.0, 300.0)
    for p in plan.strokes:
        cv2.line(img, px(*pos), px(*p[0]), (180, 180, 255), 1, cv2.LINE_AA)
        pts = np.array([px(x, y) for x, y in p], np.int32)
        cv2.polylines(img, [pts], False, (0, 0, 0), 1, cv2.LINE_AA)
        pos = tuple(p[-1])
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), img)
    return out


# ---------------------------------------------------------------- 串口
class DexArmError(RuntimeError):
    pass


def list_ports() -> list[tuple[str, str]]:
    from serial.tools import list_ports as lp
    return [(p.device, f"{p.description} [{p.hwid}]") for p in lp.comports()]


class DexArm:
    """最小串口驱动：发一行，等 "ok"。连接对象可注入（测试用假串口）。"""

    def __init__(self, port: str = "", baud: int = 115200, *, conn=None,
                 timeout_s: float = 60.0, log: Callable[[str], None] | None = None):
        self.log = log or (lambda s: None)
        self.timeout_s = timeout_s
        if conn is not None:
            self.ser = conn
            return
        import serial
        if not port:
            ports = list_ports()
            if len(ports) != 1:
                raise DexArmError(
                    "找到 %d 个串口，请用 --port 指定：%s" % (len(ports), ", ".join(p for p, _ in ports) or "无"))
            port = ports[0][0]
        self.port = port
        self.ser = serial.Serial(port, baud, timeout=0.5, write_timeout=5)
        time.sleep(2.0)          # 有的板子开串口会复位
        self.ser.reset_input_buffer()

    def close(self) -> None:
        try:
            self.ser.close()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def send(self, line: str, timeout_s: float | None = None) -> list[str]:
        line = line.split(";", 1)[0].strip()
        if not line:
            return []
        self.ser.write((line + "\r\n").encode("ascii"))
        deadline = time.monotonic() + (timeout_s or self.timeout_s)
        replies: list[str] = []
        while True:
            raw = self.ser.readline()
            if raw:
                text = raw.decode("ascii", "replace").strip()
                if not text:
                    continue
                if text.lower().startswith("ok"):
                    return replies
                low = text.lower()
                if low.startswith("echo:busy") or low.startswith("busy"):
                    deadline = time.monotonic() + (timeout_s or self.timeout_s)
                    continue
                if low.startswith("error"):
                    raise DexArmError(f"{line} -> {text}")
                replies.append(text)
                self.log(text)
            elif time.monotonic() > deadline:
                raise DexArmError(f"等 ok 超时: {line}")

    def position(self) -> dict[str, float]:
        for text in self.send("M114"):
            found = dict(re.findall(r"([XYZE]):\s*(-?\d+(?:\.\d+)?)", text))
            if {"X", "Y", "Z"} <= found.keys():
                return {k: float(v) for k, v in found.items()}
        raise DexArmError("M114 没有返回坐标")

    def run(self, lines: list[str], progress: Callable[[int, int], None] | None = None,
            should_stop: Callable[[], bool] | None = None) -> None:
        todo = [l for l in lines if l.split(";", 1)[0].strip()]
        for i, line in enumerate(todo, 1):
            if should_stop and should_stop():
                raise DexArmError("已中止")
            # 回零可能要很久
            self.send(line, timeout_s=120 if line.startswith("M1112") else None)
            if progress:
                progress(i, len(todo))
