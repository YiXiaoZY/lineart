"""轻薄本上的自动处理程序（上传文件夹 → 生图 → 换纸确认 → 机械臂画）。

    python scripts\\kiosk.py run              # 一直运行；第一次启动会跳过已有照片
    python scripts\\kiosk.py run --no-confirm # 不等回车，生成好就画（纸不会自动换，慎用）
    python scripts\\kiosk.py init             # 只把现有照片记为跳过（不画）
    python scripts\\kiosk.py status           # 每张照片的状态
    python scripts\\kiosk.py retry 访客/文件名 # 失败或跳过的照片重新处理

配置：configs/kiosk.yaml（目录、算力主机地址）和 configs/dexarm.yaml（机械臂）。
运行时不要打开 Rotrics Studio，它会占串口。
"""
from __future__ import annotations

import argparse
import os
import sys
import threading
import time
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:  # noqa: BLE001
    pass

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from lineart import dexarm as dx  # noqa: E402
from lineart import kiosk as ks  # noqa: E402
from lineart.service import Client  # noqa: E402

LABELS = {
    "new": "待提交", "generating": "生图中", "ready": "等画", "drawing": "正在画",
    "drawn": "已画完", "skipped": "启动前已有（跳过）", "rejected": "工作人员跳过",
    "gen_failed": "生图失败", "draw_failed": "画图失败",
}


def make_drawer(arm_cfg: dict, port: str):
    import draw as draw_cli  # scripts/draw.py：出错时负责抬笔

    def draw_svg(svg: Path) -> None:
        plan = dx.plan_svg(svg, arm_cfg)
        if plan.problems:
            raise RuntimeError("；".join(plan.problems))
        gcode = dx.to_gcode(plan, arm_cfg)
        (svg.parent / "plotter.gcode").write_text("\n".join(gcode) + "\n", encoding="ascii")
        with dx.DexArm(port or arm_cfg.get("port", ""), int(arm_cfg.get("baud", 115200))) as arm:
            code = draw_cli._run(arm, gcode, arm_cfg)
        if code != 0:
            raise RuntimeError("画图中断（已尝试抬笔）")

    return draw_svg


def console_confirm(open_preview: bool):
    def confirm(key: str, rec: dict, out: Path) -> str:
        preview = out / "result.png"
        if open_preview and preview.exists():
            try:
                os.startfile(str(preview))  # type: ignore[attr-defined]
            except Exception:  # noqa: BLE001
                pass
        print(f"\n===== 下一张：{key}（生图 {rec.get('gen_seconds')}s）=====")
        ans = input("换好纸后按回车开始画；输入 s 跳过这张；输入 l 稍后再说: ").strip().lower()
        return {"s": "skip", "l": "later"}.get(ans, "draw")

    return confirm


def cmd_status(k: ks.Kiosk) -> int:
    items = sorted(k.state.items(), key=lambda kr: (kr[1].get("found", ""), kr[0]))
    for key, rec in items:
        extra = rec.get("error") or rec.get("reason") or ""
        print(f"{LABELS.get(rec['status'], rec['status']):<12} {key}  {rec.get('updated', '')}  {extra}")
    print("合计:", ", ".join(f"{LABELS.get(s, s)} {n}" for s, n in k.summary().items()) or "无")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="上传文件夹 → 生图 → 机械臂")
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "kiosk.yaml")
    ap.add_argument("--arm-config", type=Path, default=ROOT / "configs" / "dexarm.yaml")
    ap.add_argument("--port", default="")
    sub = ap.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run")
    run.add_argument("--no-confirm", action="store_true")
    sub.add_parser("status")
    sub.add_parser("init", help="只做第一次启动的记录：现有照片全部记为跳过")
    rt = sub.add_parser("retry")
    rt.add_argument("key")
    args = ap.parse_args(argv)

    cfg = ks.load_config(args.config)
    arm_cfg = dx.load_config(args.arm_config)
    client = Client(cfg["server"], cfg.get("token") or "", timeout=30)
    confirm = None
    if args.cmd == "run" and not args.no_confirm and cfg.get("confirm_each", True):
        confirm = console_confirm(bool(cfg.get("open_preview", True)))
    k = ks.Kiosk(cfg, client, make_drawer(arm_cfg, args.port), confirm)

    if args.cmd == "status":
        return cmd_status(k)
    if args.cmd == "init":
        n = k.baseline()
        print(f"[kiosk] {n} 张已有照片记为跳过" if k.state.items() or n else "[kiosk] 已初始化过，没有改动")
        return cmd_status(k)
    if args.cmd == "retry":
        rec = k.state.get(args.key)
        if not rec:
            print("没有这张照片的记录")
            return 1
        has_svg = (k.out_dir(args.key) / "plotter.svg").exists()
        k.state.set(args.key, status="ready" if has_svg else "new", error="", tries=0)
        print(f"{args.key} -> {'等画' if has_svg else '待提交'}")
        return 0

    skipped = k.baseline()
    if skipped:
        print(f"[kiosk] 第一次启动：{skipped} 张已有照片记为跳过，只处理之后的新照片")
    k.recover()
    print(f"[kiosk] 上传目录 {k.uploads}")
    print(f"[kiosk] 结果目录 {k.results}")
    print(f"[kiosk] 算力主机 {cfg['server']}  每张{'需要确认' if confirm else '自动画（不确认）'}")
    try:
        h = client.health()
        print(f"[kiosk] 算力主机在线，ComfyUI {'在线' if h.get('comfy') else '按需启动' if h.get('on_demand') else '不在线！'}")
    except Exception as exc:  # noqa: BLE001
        print(f"[kiosk] 暂时连不上算力主机（{exc}），会一直重试")

    stop = threading.Event()

    def draw_loop():
        while not stop.is_set():
            if k.draw_next() is None:
                time.sleep(1)

    threading.Thread(target=draw_loop, daemon=True).start()
    try:
        while True:
            try:
                k.tick()
            except Exception as exc:  # noqa: BLE001  扫描出错不退出
                print(f"[kiosk] 本轮出错: {exc}")
            time.sleep(float(cfg["scan_interval_s"]))
    except KeyboardInterrupt:
        stop.set()
        print("\n[kiosk] 已停止（正在画的那张会继续到结束或出错）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
