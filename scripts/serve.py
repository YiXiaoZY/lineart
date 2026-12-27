"""在算力主机上启动局域网生图服务。

    python scripts\\serve.py                     # 读 configs/service.yaml，默认 0.0.0.0:8700
    python scripts\\serve.py --port 8700 --token 一串密码

ComfyUI 要先用 scripts\\comfy_qwen.ps1 启动（只听本机即可）。接口说明见 src/lineart/service.py。
"""
from __future__ import annotations

import argparse
import socket
import sys
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:  # noqa: BLE001
    pass

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lineart import gpu_turn, service  # noqa: E402


def lan_ips() -> list[str]:
    ips = set()
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ips.add(info[4][0])
    except OSError:
        pass
    return sorted(ip for ip in ips if not ip.startswith("127."))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="lineart 局域网生图服务")
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "service.yaml")
    ap.add_argument("--host")
    ap.add_argument("--port", type=int)
    ap.add_argument("--token")
    ap.add_argument("--log", type=Path, help="输出写到这个文件（计划任务里没有窗口）")
    args = ap.parse_args(argv)
    if args.log:
        args.log.parent.mkdir(parents=True, exist_ok=True)
        sys.stdout = sys.stderr = open(args.log, "w", encoding="utf-8", buffering=1)
    cfg = service.load_config(args.config)
    if cfg.get("comfy_dir"):
        gpu_turn.die_together()
    for key in ("host", "port", "token"):
        if getattr(args, key) is not None:
            cfg[key] = getattr(args, key)

    httpd = service.serve(cfg)
    port = int(cfg["port"])
    print(f"[service] 监听 {cfg['host']}:{port}，任务目录 {httpd.jobs.dir}")  # type: ignore[attr-defined]
    for ip in lan_ips():
        print(f"[service] 局域网地址 http://{ip}:{port}")
    if cfg.get("comfy_dir"):
        print(f"[service] ComfyUI 按需启动；生图期间停掉 {cfg.get('pause_task') or '（无）'}")
    else:
        print(f"[service] ComfyUI {cfg['comfy_url']} {'在线' if service.comfy_online(cfg['comfy_url']) else '不在线！先启动它'}")
    print(f"[service] token {'已设置' if cfg.get('token') else '未设置（局域网内任何人都能提交）'}")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[service] 已停止")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
