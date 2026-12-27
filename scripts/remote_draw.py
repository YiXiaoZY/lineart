"""在轻薄本上：把一张照片发给算力主机生图，拿回走笔 SVG，（可选）直接让机械臂画。

    python scripts\\remote_draw.py 照片.jpg --server http://192.168.1.100:8700
    python scripts\\remote_draw.py 照片.jpg --server http://192.168.1.100:8700 --draw

结果放在 work/remote/<任务号>/。只依赖标准库（画图时再加 pyserial）。
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:  # noqa: BLE001
    pass

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lineart.service import Client  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="照片 -> 算力主机生图 -> 走笔 SVG -> 机械臂")
    ap.add_argument("image", type=Path)
    ap.add_argument("--server", required=True, help="例如 http://192.168.1.100:8700")
    ap.add_argument("--token", default="")
    ap.add_argument("--style", default="")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out", type=Path, default=ROOT / "work" / "remote")
    ap.add_argument("--draw", action="store_true", help="拿到 SVG 后直接让机械臂画")
    ap.add_argument("--yes", action="store_true", help="画之前不再询问")
    args = ap.parse_args(argv)

    client = Client(args.server, args.token)
    h = client.health()
    print(f"[remote] 服务在线，排队 {h['queued']}，ComfyUI {'在线' if h['comfy'] else '按需启动' if h.get('on_demand') else '不在线'}")
    t0 = time.time()
    job = client.submit(args.image.read_bytes(), style=args.style, seed=args.seed)
    print(f"[remote] 已提交 {job['id']}")

    def show(st):
        pos = f"，前面还有 {st['position'] - 1} 个" if st.get("position") else ""
        print(f"[remote] {st['status']}{pos}  {time.time() - t0:.0f}s")

    st = client.wait(job["id"], on_update=show)
    if st["status"] != "done":
        print(f"[remote] 失败: {st['error']}")
        return 1
    d = args.out / job["id"]
    d.mkdir(parents=True, exist_ok=True)
    for name in ("plotter.svg", "vector.svg", "result.png"):
        if name in st["files"]:
            (d / name).write_bytes(client.download(job["id"], name))
    svg = d / "plotter.svg"
    print(f"[remote] 生成 {st['seconds']}s，总共 {time.time() - t0:.0f}s -> {svg}")

    if args.draw:
        import draw  # scripts/draw.py
        return draw.main(["draw", str(svg)] + (["--yes"] if args.yes else []))
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    raise SystemExit(main())
