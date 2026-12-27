"""局域网生图服务：收一张照片，排队跑 scripts/qwen_edit.py，返回走笔 SVG。

只用标准库 + Pillow，放在算力主机上跑；ComfyUI 仍只听本机 127.0.0.1，
对局域网开放的只有这个服务。

接口（JSON）::

    GET  /health                    服务状态、排队数、ComfyUI 是否在线
    POST /jobs?style=&seed=         请求体 = 图片原始字节（jpg/png/webp…），返回 {"id": ...}
    GET  /jobs/<id>                 {"status": queued|running|done|failed, "position", "error", "files"}
    GET  /jobs/<id>/plotter.svg     走笔 SVG（也有 vector.svg / result.png / line.png / input.png）

设了 token 时，每个请求都要带请求头 ``X-Token: <token>``。
每张图一个子进程：提词模型和 ComfyUI 不会同时占着显存，某一张出错也不会拖垮服务。
"""
from __future__ import annotations

import io
import json
import os
import queue
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field, replace
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[2]

DEFAULTS = {
    "host": "0.0.0.0",
    "port": 8700,
    "token": "",                 # 空 = 不校验；也可用环境变量 LINEART_TOKEN
    "jobs_dir": "work/jobs",
    "max_upload_mb": 200,
    "max_queue": 20,
    "job_timeout_s": 1800,
    "keep_hours": 24,            # 游客照片和结果保留多久，过期自动删除
    "styles": [],                # 允许的风格；空 = 不限制
    "python": "",                # 跑 qwen_edit.py 的 Python，空 = 和服务同一个
    "comfy_url": "http://127.0.0.1:8188",
    # 显卡和别的服务轮流用（见 gpu_turn.py）。comfy_dir 为空 = 不管，ComfyUI 由人自己启动
    "comfy_dir": "",             # ComfyUI 目录；填了就由本服务按需启动/关闭 ComfyUI
    "comfy_python": "",          # 空 = comfy_dir/venv/Scripts/python.exe
    "pause_task": "",            # 生图期间要停掉的计划任务名，生图空闲后自动启动回来
    "idle_release_s": 60,        # 队列空了多久才让出显卡（连着来照片时不反复切换）
    "gpu_free_mb": 6500,         # 至少空出这么多显存才开始
    "gpu_free_timeout_s": 60,
    "comfy_start_timeout_s": 240,
}

FILES = {  # 对外文件名 -> 任务目录里的相对路径
    "plotter.svg": "out/input_plotter.svg",
    "vector.svg": "out/input_vector.svg",
    "result.png": "out/input.png",
    "line.png": "out/input_line.png",
    "input.png": "input.png",
}
CONTENT_TYPES = {".svg": "image/svg+xml", ".png": "image/png", ".json": "application/json"}
JOB_ID = re.compile(r"^[0-9a-f]{16}$")


def load_config(path: Path | None) -> dict:
    cfg = dict(DEFAULTS)
    if path and Path(path).exists():
        import yaml
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        cfg.update(data.get("service", data))
    if os.environ.get("LINEART_TOKEN"):
        cfg["token"] = os.environ["LINEART_TOKEN"]
    return cfg


@dataclass
class Job:
    id: str
    status: str = "queued"
    style: str = ""
    seed: int | None = None
    error: str = ""
    created: float = field(default_factory=time.time)
    started: float | None = None
    finished: float | None = None

    def public(self, position: int | None, files: list[str]) -> dict:
        d = asdict(self)
        d["position"] = position
        d["files"] = files
        d["seconds"] = round((self.finished or time.time()) - self.started, 1) if self.started else None
        return d


# ---------------------------------------------------------------- 任务队列
class JobQueue:
    """单个工作线程按顺序跑任务。runner(job, job_dir) 抛异常 = 失败。"""

    def __init__(self, jobs_dir: Path, runner: Callable[[Job, Path], None], *, max_queue: int = 20,
                 turn=None, idle_release_s: float = 60):
        self.dir = jobs_dir
        self.dir.mkdir(parents=True, exist_ok=True)
        self.runner = runner
        self.max_queue = max_queue
        self.turn = turn                    # GpuTurn；None = 不切换
        self.idle_release_s = idle_release_s
        self.jobs: dict[str, Job] = {}
        self.pending: list[str] = []
        self.lock = threading.Lock()
        self.q: queue.Queue[str] = queue.Queue()
        self.worker = threading.Thread(target=self._loop, name="lineart-worker", daemon=True)
        self.worker.start()

    def job_dir(self, job_id: str) -> Path:
        return self.dir / job_id

    def submit(self, image_png: bytes, *, style: str = "", seed: int | None = None) -> Job:
        with self.lock:
            if len(self.pending) >= self.max_queue:
                raise OverflowError("排队已满，请稍后再试")
            job = Job(id=secrets.token_hex(8), style=style, seed=seed)
            d = self.job_dir(job.id)
            d.mkdir(parents=True)
            (d / "input.png").write_bytes(image_png)
            self.jobs[job.id] = job
            self.pending.append(job.id)
            self._save(job)
        self.q.put(job.id)
        return job

    def get(self, job_id: str) -> Job | None:
        with self.lock:
            job = self.jobs.get(job_id)
        if job is None and JOB_ID.match(job_id):
            meta = self.job_dir(job_id) / "job.json"
            if meta.exists():   # 服务重启前的任务
                data = json.loads(meta.read_text(encoding="utf-8"))
                job = Job(**{k: data[k] for k in Job.__dataclass_fields__ if k in data})
                if job.status in ("queued", "running"):
                    return None    # 没做完服务就重启了：当作任务丢失（404），客户端会重新提交
        return job

    def position(self, job_id: str) -> int | None:
        with self.lock:
            return self.pending.index(job_id) + 1 if job_id in self.pending else None

    def files(self, job_id: str) -> list[str]:
        d = self.job_dir(job_id)
        return [name for name in FILES if self.resolve_file(job_id, name) is not None] if d.exists() else []

    def resolve_file(self, job_id: str, name: str) -> Path | None:
        if not JOB_ID.match(job_id) or name not in FILES:
            return None
        p = self.job_dir(job_id) / FILES[name]
        return p if p.is_file() else None

    def queued_count(self) -> int:
        with self.lock:
            return len(self.pending)

    def _save(self, job: Job) -> None:
        (self.job_dir(job.id) / "job.json").write_text(
            json.dumps(asdict(job), ensure_ascii=False, indent=2), encoding="utf-8")

    def _loop(self) -> None:
        if self.turn:
            self.turn.recover()      # 上次没来得及启动回来的，先补上
        while True:
            busy = self.turn and (self.turn.active or self.turn.owes_restart)
            try:
                job_id = self.q.get(timeout=self.idle_release_s if busy else None)
            except queue.Empty:
                self.turn.release()
                continue
            with self.lock:
                job = self.jobs[job_id]
                job.status, job.started = "running", time.time()
                self.pending.remove(job_id)
                self._save(job)
            try:
                if self.turn:
                    self.turn.acquire()
                self.runner(job, self.job_dir(job_id))
                status, error = "done", ""
            except Exception as exc:  # noqa: BLE001
                status, error = "failed", f"{type(exc).__name__}: {exc}"[:500]
            with self.lock:
                job.status, job.error, job.finished = status, error, time.time()
                self._save(job)

    def cleanup(self, keep_hours: float) -> int:
        """删掉过期任务目录（游客照片不长期保留）。正在排队/运行的不删。"""
        cutoff = time.time() - keep_hours * 3600
        removed = 0
        with self.lock:
            busy = set(self.pending) | {j.id for j in self.jobs.values() if j.status == "running"}
        for d in self.dir.iterdir():
            if not d.is_dir() or d.name in busy:
                continue
            if d.stat().st_mtime < cutoff:
                shutil.rmtree(d, ignore_errors=True)
                with self.lock:
                    self.jobs.pop(d.name, None)
                removed += 1
        return removed


def qwen_runner(cfg: dict) -> Callable[[Job, Path], None]:
    """每个任务起一个子进程跑 scripts/qwen_edit.py，日志写到任务目录的 log.txt。"""
    python = cfg.get("python") or sys.executable
    script = ROOT / "scripts" / "qwen_edit.py"

    def run(job: Job, d: Path) -> None:
        # 每个任务的图都叫 input.png，提词缓存 work/describe/input.json 会撞名：
        # 必须 --refresh-keys 每次重抽（顺带不会把游客照片的描述攒在缓存里）
        argv = [python, str(script), str(d / "input.png"), "--out", str(d / "out"),
                "--refresh-keys"]
        if job.style:
            argv += ["--style", job.style]
        if job.seed is not None:
            argv += ["--seed", str(job.seed)]
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
        with open(d / "log.txt", "wb") as log:
            proc = subprocess.run(argv, cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT,
                                  env=env, timeout=int(cfg["job_timeout_s"]))
        if proc.returncode != 0:
            tail = (d / "log.txt").read_text(encoding="utf-8", errors="replace").strip().splitlines()[-3:]
            raise RuntimeError(f"qwen_edit 返回 {proc.returncode}: {' | '.join(tail)}")
        if not (d / "out" / "input_plotter.svg").is_file():
            raise RuntimeError("没有生成走笔 SVG，见 log.txt")

    return run


# ---------------------------------------------------------------- 图片
def normalize_image(data: bytes, max_side: int = 2048) -> bytes:
    """校验是图片；按 EXIF 摆正（手机照片常横着）；去掉 EXIF（含定位）；缩到 max_side；转 PNG。"""
    from PIL import Image, ImageOps
    try:
        with Image.open(io.BytesIO(data)) as im:
            im.load()
            im = ImageOps.exif_transpose(im)
            im = im.convert("RGBA" if im.mode in ("RGBA", "LA", "P") else "RGB")
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"不是能识别的图片: {exc}") from exc
    if max(im.size) > max_side:
        im.thumbnail((max_side, max_side))
    if im.mode == "RGBA":   # 透明底按白底处理
        bg = Image.new("RGB", im.size, "white")
        bg.paste(im, mask=im.split()[3])
        im = bg
    out = io.BytesIO()
    im.save(out, format="PNG")
    return out.getvalue()


# ---------------------------------------------------------------- HTTP
def comfy_online(url: str, timeout: float = 2.0) -> bool:
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/system_stats", timeout=timeout) as r:
            return r.status == 200
    except (urllib.error.URLError, OSError, ValueError):
        return False


def make_handler(jobs: JobQueue, cfg: dict):
    token = str(cfg.get("token") or "")
    max_bytes = int(float(cfg["max_upload_mb"]) * 1024 * 1024)
    styles = set(cfg.get("styles") or [])

    class Handler(BaseHTTPRequestHandler):
        server_version = "lineart/1"

        def log_message(self, fmt, *args):  # 简短日志
            sys.stderr.write(f"[service] {self.address_string()} {fmt % args}\n")

        def _json(self, code: int, obj: dict) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _authorized(self) -> bool:
            if not token or secrets.compare_digest(self.headers.get("X-Token", ""), token):
                return True
            self._json(HTTPStatus.UNAUTHORIZED, {"error": "token 不对"})
            return False

        def do_GET(self):  # noqa: N802
            if not self._authorized():
                return
            parts = [p for p in urlparse(self.path).path.split("/") if p]
            if parts == ["health"]:
                return self._json(200, {"ok": True, "queued": jobs.queued_count(),
                                        "comfy": comfy_online(cfg["comfy_url"]),
                                        "on_demand": jobs.turn is not None})
            if len(parts) == 2 and parts[0] == "jobs":
                job = jobs.get(parts[1])
                if not job:
                    return self._json(404, {"error": "没有这个任务"})
                # 先定格状态再列文件：反过来会出现「已完成但文件列表是旧的」
                job = replace(job)
                return self._json(200, job.public(jobs.position(job.id), jobs.files(job.id)))
            if len(parts) == 3 and parts[0] == "jobs":
                path = jobs.resolve_file(parts[1], parts[2])
                if not path:
                    return self._json(404, {"error": "没有这个文件"})
                data = path.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", CONTENT_TYPES.get(Path(parts[2]).suffix, "application/octet-stream"))
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            self._json(404, {"error": "没有这个接口"})

        def do_POST(self):  # noqa: N802
            if not self._authorized():
                return
            url = urlparse(self.path)
            if url.path.rstrip("/") != "/jobs":
                return self._json(404, {"error": "没有这个接口"})
            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0:
                return self._json(400, {"error": "请求体里要放图片"})
            if length > max_bytes:
                return self._json(413, {"error": f"图片超过 {cfg['max_upload_mb']} MB"})
            data = self.rfile.read(length)
            q = parse_qs(url.query)
            style = (q.get("style") or [""])[0].strip()
            if style and styles and style not in styles:
                return self._json(400, {"error": f"不支持的风格 {style}"})
            if style and not re.fullmatch(r"[A-Za-z0-9_]{1,40}", style):
                return self._json(400, {"error": "风格名不合法"})
            seed_s = (q.get("seed") or [""])[0].strip()
            try:
                seed = int(seed_s) if seed_s else None
                png = normalize_image(data)
            except ValueError as exc:
                return self._json(400, {"error": str(exc)})
            try:
                job = jobs.submit(png, style=style, seed=seed)
            except OverflowError as exc:
                return self._json(503, {"error": str(exc)})
            self._json(202, job.public(jobs.position(job.id), []))

    return Handler


class Server(ThreadingHTTPServer):
    # Windows 上 SO_REUSEADDR 会让两个服务同时占住一个端口，重复启动必须直接报错
    allow_reuse_address = sys.platform != "win32"


def bind(host: str, port: int, wait_s: float = 30) -> Server:
    """占端口；刚重启时旧进程可能还没退干净，等一会儿再试。"""
    deadline = time.monotonic() + wait_s
    while True:
        try:
            return Server((host, port), BaseHTTPRequestHandler)
        except OSError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(1)


def serve(cfg: dict, *, runner: Callable[[Job, Path], None] | None = None) -> ThreadingHTTPServer:
    jobs_dir = Path(cfg["jobs_dir"])
    if not jobs_dir.is_absolute():
        jobs_dir = ROOT / jobs_dir
    httpd = bind(cfg["host"], int(cfg["port"]))   # 先占端口，占不到就别动显卡
    turn = None
    if cfg.get("comfy_dir"):
        from .gpu_turn import GpuTurn, WindowsOps
        turn = GpuTurn(cfg, jobs_dir.parent / "gpu_turn.paused",
                       WindowsOps(cfg, jobs_dir.parent / "comfy.log"))
    jobs = JobQueue(jobs_dir, runner or qwen_runner(cfg), max_queue=int(cfg["max_queue"]),
                    turn=turn, idle_release_s=float(cfg["idle_release_s"]))
    removed = jobs.cleanup(float(cfg["keep_hours"]))
    if removed:
        print(f"[service] 清理了 {removed} 个过期任务")

    def janitor():
        while True:
            time.sleep(600)
            jobs.cleanup(float(cfg["keep_hours"]))

    threading.Thread(target=janitor, daemon=True).start()
    httpd.RequestHandlerClass = make_handler(jobs, cfg)
    httpd.jobs = jobs  # type: ignore[attr-defined]
    return httpd


# ---------------------------------------------------------------- 客户端（轻薄本用，只依赖标准库）
class Client:
    def __init__(self, base_url: str, token: str = "", timeout: float = 30.0):
        self.base = base_url.rstrip("/")
        self.token = token
        self.timeout = timeout

    def _req(self, method: str, path: str, data: bytes | None = None) -> bytes:
        req = urllib.request.Request(self.base + path, data=data, method=method)
        if self.token:
            req.add_header("X-Token", self.token)
        if data is not None:
            req.add_header("Content-Type", "application/octet-stream")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return r.read()
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", "replace")
            try:
                msg = json.loads(body).get("error", body)
            except ValueError:
                msg = body
            raise RuntimeError(f"HTTP {exc.code}: {msg}") from None

    def health(self) -> dict:
        return json.loads(self._req("GET", "/health"))

    def submit(self, image: bytes, *, style: str = "", seed: int | None = None) -> dict:
        qs = "&".join(f"{k}={v}" for k, v in (("style", style), ("seed", seed)) if v not in ("", None))
        return json.loads(self._req("POST", "/jobs" + (f"?{qs}" if qs else ""), image))

    def status(self, job_id: str) -> dict:
        return json.loads(self._req("GET", f"/jobs/{job_id}"))

    def download(self, job_id: str, name: str) -> bytes:
        return self._req("GET", f"/jobs/{job_id}/{name}")

    def wait(self, job_id: str, *, poll_s: float = 2.0, timeout_s: float = 1800,
             on_update: Callable[[dict], None] | None = None) -> dict:
        deadline = time.monotonic() + timeout_s
        last = None
        while True:
            st = self.status(job_id)
            key = (st["status"], st.get("position"))
            if on_update and key != last:
                on_update(st)
                last = key
            if st["status"] in ("done", "failed"):
                return st
            if time.monotonic() > deadline:
                raise TimeoutError(f"任务 {job_id} 等了 {timeout_s:.0f}s 还没完成")
            time.sleep(poll_s)
