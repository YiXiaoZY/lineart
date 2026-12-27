"""DexArm 直连画图工具（不经过 Rotrics Studio）。

  python scripts\\draw.py ports                    列出串口
  python scripts\\draw.py plan  图_plotter.svg     只生成 G-code 和预览图，不碰机械臂
  python scripts\\draw.py home                     回零（X0 Y300 Z0）
  python scripts\\draw.py pos                      读当前坐标（标定 z_down 用）
  python scripts\\draw.py move --z -40             移动到指定坐标（没给的轴不动）
  python scripts\\draw.py square --size 30         在纸中心画一个正方形（试笔）
  python scripts\\draw.py frame 图_plotter.svg     抬着笔沿画面外框走一圈，对纸的位置
  python scripts\\draw.py draw  图_plotter.svg     正式画
  python scripts\\draw.py send "G1 X0 Y300 Z0"     发任意一行 G-code

用 Rotrics Studio 时先关掉它：串口同一时间只能被一个程序占用。
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from lineart import dexarm as dx  # noqa: E402

DEFAULT_CFG = ROOT / "configs" / "dexarm.yaml"


def _open(cfg: dict, args) -> dx.DexArm:
    port = args.port or cfg.get("port", "")
    arm = dx.DexArm(port, int(cfg.get("baud", 115200)), log=lambda s: print(f"  < {s}"))
    print(f"[arm] 已连接 {arm.port}")
    return arm


def _plan(cfg: dict, svg: Path) -> dx.Plan:
    plan = dx.plan_svg(svg, cfg)
    x0, y0, x1, y1 = plan.bbox
    print(f"[plan] {len(plan.strokes)} 笔，画线 {plan.draw_mm:.0f} mm，空走 {plan.travel_mm:.0f} mm，"
          f"预计 {plan.estimate_s(cfg['pen']) / 60:.1f} 分钟")
    print(f"[plan] 画面范围 X {x0:.1f}~{x1:.1f}  Y {y0:.1f}~{y1:.1f} mm "
          f"（{x1 - x0:.0f} x {y1 - y0:.0f} mm）")
    for p in plan.problems:
        print(f"[plan] 问题: {p}")
    return plan


def _run(arm: dx.DexArm, lines: list[str], cfg: dict) -> int:
    t0 = time.time()
    last = [0.0]

    def progress(i, n):
        now = time.time()
        if now - last[0] > 2 or i == n:
            last[0] = now
            print(f"\r[draw] {i}/{n} 行  {i * 100 // n}%  {now - t0:.0f}s", end="", flush=True)

    try:
        arm.run(lines, progress=progress)
        print(f"\n[draw] 完成，用时 {time.time() - t0:.0f}s")
        return 0
    except KeyboardInterrupt:
        print("\n[draw] 手动中止，抬笔")
    except dx.DexArmError as exc:
        print(f"\n[draw] 出错: {exc}，抬笔")
    try:
        arm.send(f"G0 Z{cfg['pen']['z_up']} F{cfg['pen']['z_feed']}", timeout_s=10)
    except Exception as exc:  # noqa: BLE001
        print(f"[draw] 抬笔失败: {exc}（请手动按急停/断电）")
    return 2


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="DexArm 直连画图")
    ap.add_argument("--config", type=Path, default=DEFAULT_CFG)
    ap.add_argument("--port", default="", help="串口，例如 COM5")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("ports")
    sub.add_parser("home")
    sub.add_parser("pos")
    mv = sub.add_parser("move")
    for a in ("x", "y", "z"):
        mv.add_argument(f"--{a}", type=float)
    mv.add_argument("--feed", type=int, default=1000)
    sq = sub.add_parser("square")
    sq.add_argument("--size", type=float, default=30.0)
    sd = sub.add_parser("send")
    sd.add_argument("line")
    for name in ("plan", "frame", "draw"):
        p = sub.add_parser(name)
        p.add_argument("svg", type=Path)
        p.add_argument("--out", type=Path, default=None, help="G-code/预览输出位置（默认和 SVG 同目录）")
        if name == "draw":
            p.add_argument("--yes", action="store_true", help="不再询问，直接画")
    args = ap.parse_args(argv)
    cfg = dx.load_config(args.config)

    if args.cmd == "ports":
        ports = dx.list_ports()
        for dev, desc in ports:
            print(f"{dev}\t{desc}")
        if not ports:
            print("没有串口。检查 USB 线、机械臂电源和驱动。")
        return 0

    if args.cmd in ("plan", "frame", "draw"):
        plan = _plan(cfg, args.svg)
        if plan.problems:
            return 1
        out = args.out or args.svg.with_suffix("")
        gcode = dx.to_gcode(plan, cfg)
        gfile = Path(f"{out}.gcode")
        gfile.parent.mkdir(parents=True, exist_ok=True)
        gfile.write_text("\n".join(gcode) + "\n", encoding="ascii")
        print(f"[plan] G-code: {gfile}")
        try:
            prev = dx.render_preview(plan, cfg, Path(f"{out}_dexarm.png"))
            print(f"[plan] 预览: {prev}")
        except ImportError:
            print("[plan] 没装 opencv，跳过预览图")
        if args.cmd == "plan":
            return 0
        if args.cmd == "draw" and not args.yes:
            if input("纸放好了、笔高标定过了？输入 y 开始画: ").strip().lower() != "y":
                return 1
        with _open(cfg, args) as arm:
            return _run(arm, dx.frame_gcode(plan, cfg) if args.cmd == "frame" else gcode, cfg)

    with _open(cfg, args) as arm:
        if args.cmd == "home":
            arm.send("M888 P0")
            arm.send("M1112", timeout_s=120)
        elif args.cmd == "pos":
            print(arm.position())
        elif args.cmd == "send":
            for r in arm.send(args.line, timeout_s=120):
                print(r)
        elif args.cmd == "move":
            if args.z is not None and not (cfg["limits"]["z_min"] <= args.z <= cfg["limits"]["z_max"]):
                print(f"Z={args.z} 超出 limits 范围")
                return 1
            if not dx.point_allowed(args.x, args.y, cfg):
                lim = cfg["limits"]
                print(f"X/Y 超出允许范围 X {lim['x_min']}~{lim['x_max']} Y {lim['y_min']}~{lim['y_max']}")
                return 1
            axes = "".join(f" {a.upper()}{v:g}" for a, v in (("x", args.x), ("y", args.y), ("z", args.z))
                           if v is not None)
            if not axes:
                print("至少给一个 --x/--y/--z")
                return 1
            arm.send("G90")
            arm.send(f"G1{axes} F{args.feed}")
            print(arm.position())
        elif args.cmd == "square":
            s = args.size / 2
            cx, cy = float(cfg["paper"]["center_x"]), float(cfg["paper"]["center_y"])
            sq_pts = np.array([[cx - s, cy - s], [cx + s, cy - s], [cx + s, cy + s],
                               [cx - s, cy + s], [cx - s, cy - s]])
            plan = dx.Plan(strokes=[sq_pts], bbox=(cx - s, cy - s, cx + s, cy + s))
            plan.problems = dx.check_limits(plan.strokes, cfg)
            if plan.problems:
                print("\n".join(plan.problems))
                return 1
            return _run(arm, dx.to_gcode(plan, cfg), cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
