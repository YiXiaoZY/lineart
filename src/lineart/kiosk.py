"""轻薄本上的自动处理：盯着上传文件夹，新照片 → 算力主机生图 → 排队 → 换纸确认 → 机械臂画。

上传文件夹结构（网页那边负责写）::

    uploads/<访客编号>/<日期_时间_毫秒_照片编号>.jpg      先写 .jpg.part，写完改名

这里只读上传文件夹，不改名、不移动、不删除。处理结果和状态写到 results 目录::

    results/state.json                         每张照片的状态（按 "访客/文件名" 记）
    results/<访客编号>/<照片文件名去扩展名>/     plotter.svg、result.png、vector.svg、plotter.gcode

状态流转：new → generating → ready → drawing → drawn；出错是 gen_failed / draw_failed；
第一次启动时已有的照片记为 skipped（不画）。
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Protocol

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
NAME_OK = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

DEFAULTS = {
    "uploads_dir": "D:/lineart_data/uploads",
    "results_dir": "D:/lineart_data/results",
    "server": "http://192.168.1.100:8700",
    "token": "",
    "style": "",
    "scan_interval_s": 3,
    "stable_s": 3,            # 文件大小这么久没变才算写完
    "confirm_each": True,     # 每画一张前等工作人员按回车（换纸 + 看一眼线稿）
    "open_preview": True,     # 确认前自动打开生成的线稿图
    "max_gen_retries": 3,     # 连不上算力主机等可重试错误的次数
}

FINAL = {"drawn", "skipped", "gen_failed", "draw_failed", "rejected"}


def load_config(path: Path | None) -> dict:
    cfg = dict(DEFAULTS)
    if path and Path(path).exists():
        import yaml
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        cfg.update(data.get("kiosk", data))
    return cfg


class GenClient(Protocol):
    def submit(self, image: bytes, *, style: str = "", seed: int | None = None) -> dict: ...
    def status(self, job_id: str) -> dict: ...
    def download(self, job_id: str, name: str) -> bytes: ...


@dataclass
class Photo:
    key: str          # "访客/文件名"
    path: Path
    visitor: str
    mtime: float


def now_s() -> str:
    return datetime.now().isoformat(timespec="seconds")


class State:
    """state.json：{key: {status, job, error, updated, ...}}，原子写入，线程安全。"""

    def __init__(self, path: Path):
        self.path = path
        self.lock = threading.RLock()
        self.data: dict[str, dict] = {}
        self.exists = path.exists()
        if self.exists:
            self.data = json.loads(path.read_text(encoding="utf-8") or "{}")

    def get(self, key: str) -> dict | None:
        with self.lock:
            return self.data.get(key)

    def set(self, key: str, **fields) -> dict:
        with self.lock:
            rec = self.data.setdefault(key, {})
            rec.update(fields)
            rec["updated"] = now_s()
            self._save()
            return dict(rec)

    def items(self) -> list[tuple[str, dict]]:
        with self.lock:
            return [(k, dict(v)) for k, v in self.data.items()]

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, self.path)


def scan(uploads: Path) -> list[Photo]:
    """列出上传文件夹里所有正式图片（不含 .part），按修改时间、文件名排序。"""
    photos = []
    if not uploads.is_dir():
        return photos
    for vdir in uploads.iterdir():
        if not vdir.is_dir() or not NAME_OK.match(vdir.name):
            continue
        for f in vdir.iterdir():
            if f.is_file() and f.suffix.lower() in IMAGE_EXTS:
                try:
                    st = f.stat()
                except OSError:
                    continue
                photos.append(Photo(f"{vdir.name}/{f.name}", f, vdir.name, st.st_mtime))
    photos.sort(key=lambda p: (p.mtime, p.key))
    return photos


class Kiosk:
    """主循环 tick() 做三件事：发现新照片、提交生图、收结果；画图在单独线程里排队。"""

    def __init__(self, cfg: dict, client: GenClient,
                 draw_fn: Callable[[Path], None],
                 confirm_fn: Callable[[str, dict, Path], str] | None = None,
                 log: Callable[[str], None] = print):
        self.cfg = cfg
        self.client = client
        self.draw_fn = draw_fn
        self.confirm_fn = confirm_fn
        self.log = log
        self.uploads = Path(cfg["uploads_dir"])
        self.results = Path(cfg["results_dir"])
        self.state = State(self.results / "state.json")
        self._sizes: dict[str, tuple[int, float]] = {}
        self._draw_lock = threading.Lock()
        self.drawing: str | None = None

    def out_dir(self, key: str) -> Path:
        visitor, name = key.split("/", 1)
        return self.results / visitor / Path(name).stem

    # -------------------------------------------------- 第一次启动
    def baseline(self) -> int:
        """state.json 不存在时：把现有照片都记为 skipped，只画之后的新照片。"""
        if self.state.exists:
            return 0
        n = 0
        for p in scan(self.uploads):
            self.state.set(p.key, status="skipped", reason="启动前已存在", visitor=p.visitor)
            n += 1
        if n == 0:
            self.state._save()
        self.state.exists = True
        return n

    # -------------------------------------------------- 发现 + 生图
    def _stable(self, p: Photo) -> bool:
        size = p.path.stat().st_size
        seen = self._sizes.get(p.key)
        now = time.monotonic()
        if seen is None or seen[0] != size:
            self._sizes[p.key] = (size, now)
            return float(self.cfg["stable_s"]) <= 0 and size > 0
        return size > 0 and now - seen[1] >= float(self.cfg["stable_s"])

    def discover(self) -> list[str]:
        new = []
        for p in scan(self.uploads):
            if self.state.get(p.key) is not None:
                continue
            try:
                if not self._stable(p):
                    continue
            except OSError:
                continue
            self.state.set(p.key, status="new", visitor=p.visitor, path=str(p.path),
                           found=now_s())
            self.log(f"[kiosk] 新照片 {p.key}")
            new.append(p.key)
        return new

    def submit_pending(self) -> None:
        for key, rec in self.state.items():
            if rec["status"] != "new":
                continue
            try:
                job = self.client.submit(Path(rec["path"]).read_bytes(), style=self.cfg.get("style") or "")
            except Exception as exc:  # noqa: BLE001  连不上就下一轮再试
                tries = int(rec.get("tries", 0)) + 1
                if tries >= int(self.cfg["max_gen_retries"]):
                    self.state.set(key, status="gen_failed", error=f"提交失败: {exc}", tries=tries)
                    self.log(f"[kiosk] {key} 提交失败，放弃: {exc}")
                else:
                    self.state.set(key, tries=tries, error=f"提交失败: {exc}")
                    self.log(f"[kiosk] {key} 提交失败，稍后重试: {exc}")
                continue
            self.state.set(key, status="generating", job=job["id"], error="")
            self.log(f"[kiosk] {key} 已提交生图 {job['id']}")

    def collect(self) -> None:
        for key, rec in self.state.items():
            if rec["status"] != "generating":
                continue
            try:
                st = self.client.status(rec["job"])
            except Exception as exc:  # noqa: BLE001
                if "404" in str(exc):   # 算力主机重启/清理过，任务没了：重新提交
                    self.state.set(key, status="new", job=None, error="生图任务丢失，重新提交")
                    self.log(f"[kiosk] {key} 生图任务丢失，重新提交")
                else:
                    self.log(f"[kiosk] 查询 {key} 失败: {exc}")
                continue
            if st["status"] == "failed":
                self.state.set(key, status="gen_failed", error=st.get("error", ""))
                self.log(f"[kiosk] {key} 生图失败: {st.get('error')}")
            elif st["status"] == "done":
                d = self.out_dir(key)
                d.mkdir(parents=True, exist_ok=True)
                try:
                    for name in ("plotter.svg", "result.png", "vector.svg"):
                        if name in st.get("files", []):
                            (d / name).write_bytes(self.client.download(rec["job"], name))
                except Exception as exc:  # noqa: BLE001
                    self.log(f"[kiosk] 下载 {key} 失败，下轮重试: {exc}")
                    continue
                self.state.set(key, status="ready", gen_seconds=st.get("seconds"), out=str(d))
                self.log(f"[kiosk] {key} 线稿好了（{st.get('seconds')}s），排队等画")

    def tick(self) -> None:
        self.discover()
        self.submit_pending()
        self.collect()

    # -------------------------------------------------- 画
    def next_ready(self) -> tuple[str, dict] | None:
        ready = [(k, r) for k, r in self.state.items() if r["status"] == "ready"]
        ready.sort(key=lambda kr: (kr[1].get("found", ""), kr[0]))
        return ready[0] if ready else None

    def draw_next(self) -> str | None:
        """画队列里最早的一张。返回处理的 key；没有可画的返回 None。"""
        with self._draw_lock:
            item = self.next_ready()
            if not item:
                return None
            key, rec = item
            svg = Path(rec["out"]) / "plotter.svg"
            if self.confirm_fn:
                answer = self.confirm_fn(key, rec, Path(rec["out"]))
                if answer == "skip":
                    self.state.set(key, status="rejected", reason="工作人员跳过")
                    self.log(f"[kiosk] {key} 已跳过")
                    return key
                if answer == "later":
                    return None
            self.drawing = key
            self.state.set(key, status="drawing", draw_started=now_s())
            self.log(f"[kiosk] 开始画 {key}")
            try:
                self.draw_fn(svg)
            except Exception as exc:  # noqa: BLE001
                self.state.set(key, status="draw_failed", error=str(exc))
                self.log(f"[kiosk] {key} 画图失败: {exc}")
            else:
                self.state.set(key, status="drawn", drawn_at=now_s())
                self.log(f"[kiosk] {key} 画完了")
            finally:
                self.drawing = None
            return key

    # -------------------------------------------------- 恢复 / 汇总
    def recover(self) -> None:
        """上次中途退出：正在画的标成 draw_failed（纸上可能画了一半，要人看）。"""
        for key, rec in self.state.items():
            if rec["status"] == "drawing":
                self.state.set(key, status="draw_failed", error="上次画到一半程序退出")

    def summary(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for _k, rec in self.state.items():
            out[rec["status"]] = out.get(rec["status"], 0) + 1
        return out
