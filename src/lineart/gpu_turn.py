"""显卡轮流用：来生图任务时停掉占显存的另一个服务，生图空闲后再把它启动回来。

用在一台 8GB 显卡的主机同时放着两个服务的场合。流程::

    acquire()  停掉计划任务 pause_task → 等显存腾出来 → 启动 ComfyUI → 等它就绪
    release()  关掉 ComfyUI → 等显存腾出来 → 重新启动 pause_task

- 只有 acquire() 时对方确实在运行，release() 才会启动它；人手动停掉的不会被擅自打开。
- 停之前先写标记文件，生图服务中途崩溃/断电，下次启动时 recover() 会把对方启动回来。
- 服务用 die_together() 让子进程跟着自己一起结束，不会留下占着显存的孤儿进程。

只在 Windows 上用；需要有权限启停该计划任务（以管理员身份运行）。
"""
from __future__ import annotations

import ctypes
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable

NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


# ---------------------------------------------------------------- 系统操作（测试里会换成假的）
class WindowsOps:
    def __init__(self, cfg: dict, log_path: Path):
        self.cfg = cfg
        self.log_path = log_path

    def _ps(self, script: str) -> str:
        r = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command",
                            "$ErrorActionPreference='Stop'; " + script],
                           capture_output=True, text=True, errors="replace", timeout=60,
                           stdin=subprocess.DEVNULL, creationflags=NO_WINDOW)
        if r.returncode != 0:
            raise RuntimeError((r.stderr or r.stdout).strip()[:300] or f"powershell 返回 {r.returncode}")
        return r.stdout.strip()

    @staticmethod
    def _quote(name: str) -> str:
        return "'" + name.replace("'", "''") + "'"

    def task_running(self, name: str) -> bool:
        return self._ps(f"(Get-ScheduledTask -TaskName {self._quote(name)}).State.ToString()") == "Running"

    def stop_task(self, name: str) -> None:
        self._ps(f"Stop-ScheduledTask -TaskName {self._quote(name)}")

    def start_task(self, name: str) -> None:
        self._ps(f"Start-ScheduledTask -TaskName {self._quote(name)}")

    def free_vram_mb(self) -> int:
        r = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=20,
                           stdin=subprocess.DEVNULL, creationflags=NO_WINDOW)
        return int(r.stdout.strip().splitlines()[0])

    def start_comfy(self):
        root = Path(self.cfg["comfy_dir"]).expanduser()
        python = self.cfg.get("comfy_python") or str(root / "venv" / "Scripts" / "python.exe")
        port = self.cfg["comfy_url"].rstrip("/").rsplit(":", 1)[-1]
        argv = [python, "main.py", "--listen", "127.0.0.1", "--port", port,   # 与 comfy_qwen.ps1 一致
                "--cache-none", "--reserve-vram", "0.5", "--preview-method", "none", "--lowvram"]
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log_path, "wb") as log:
            return subprocess.Popen(argv, cwd=str(root), stdout=log, stderr=subprocess.STDOUT,
                                    stdin=subprocess.DEVNULL, creationflags=NO_WINDOW)

    def stop_comfy(self, proc) -> None:
        # venv 的 python.exe 只是启动器，真正占显存的是它的子进程，要连子进程一起结束
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True,
                       stdin=subprocess.DEVNULL, creationflags=NO_WINDOW, timeout=30)
        proc.wait(timeout=30)

    def comfy_online(self) -> bool:
        try:
            with urllib.request.urlopen(self.cfg["comfy_url"].rstrip("/") + "/system_stats", timeout=2) as r:
                return r.status == 200
        except (urllib.error.URLError, OSError, ValueError):
            return False


_JOB = None


def die_together() -> None:
    """把本进程放进 Job：一退出（含崩溃、被强制结束），它启动的所有子进程一起结束。"""
    global _JOB   # 句柄要活到进程结束
    if sys.platform != "win32" or _JOB:
        return
    from ctypes import wintypes as w

    class Basic(ctypes.Structure):
        _fields_ = [("a", ctypes.c_int64), ("b", ctypes.c_int64), ("LimitFlags", w.DWORD),
                    ("c", ctypes.c_size_t), ("d", ctypes.c_size_t), ("e", w.DWORD),
                    ("f", ctypes.c_size_t), ("g", w.DWORD), ("h", w.DWORD)]

    class Extended(ctypes.Structure):
        _fields_ = [("Basic", Basic), ("Io", ctypes.c_uint64 * 6), ("m", ctypes.c_size_t * 4)]

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateJobObjectW.restype = w.HANDLE
    k32.GetCurrentProcess.restype = w.HANDLE
    k32.SetInformationJobObject.argtypes = [w.HANDLE, ctypes.c_int, ctypes.c_void_p, w.DWORD]
    k32.AssignProcessToJobObject.argtypes = [w.HANDLE, w.HANDLE]
    job = k32.CreateJobObjectW(None, None)
    info = Extended()
    info.Basic.LimitFlags = 0x2000   # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if not (job and k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info))
            and k32.AssignProcessToJobObject(job, k32.GetCurrentProcess())):
        raise OSError(ctypes.get_last_error(), "无法创建 Job")
    _JOB = job


# ---------------------------------------------------------------- 轮流逻辑
class GpuTurn:
    def __init__(self, cfg: dict, marker: Path, ops, *,
                 log: Callable[[str], None] = lambda s: print(s, flush=True),
                 sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.monotonic):
        self.task = str(cfg.get("pause_task") or "")
        self.need_mb = int(cfg["gpu_free_mb"])
        self.free_timeout = float(cfg["gpu_free_timeout_s"])
        self.start_timeout = float(cfg["comfy_start_timeout_s"])
        self.marker = marker
        self.ops = ops
        self.log, self.sleep, self.clock = log, sleep, clock
        self.proc = None

    @property
    def active(self) -> bool:
        return self.proc is not None

    def _wait_free(self) -> int:
        deadline = self.clock() + self.free_timeout
        while True:
            free = self.ops.free_vram_mb()
            if free >= self.need_mb or self.clock() >= deadline:
                return free
            self.sleep(1)

    def acquire(self) -> None:
        """轮到生图。已经轮到时只确认 ComfyUI 还活着。失败会把对方启动回来再抛异常。"""
        if self.proc is not None:
            if self.proc.poll() is None and self.ops.comfy_online():
                return
            self.log("[gpu] ComfyUI 不在了，重新启动")
            self._stop_comfy()
        try:
            if self.task and self.ops.task_running(self.task):
                self.marker.parent.mkdir(parents=True, exist_ok=True)
                self.marker.write_text(self.task, encoding="utf-8")   # 先记下，再停
                self.log(f"[gpu] 停掉 {self.task}")
                self.ops.stop_task(self.task)
            free = self._wait_free()
            if free < self.need_mb:
                raise RuntimeError(f"显存只空出 {free} MB，需要 {self.need_mb} MB")
            if self.ops.comfy_online():
                raise RuntimeError("ComfyUI 端口上已有别的实例在运行，请先关掉它")
            self.log(f"[gpu] 显存空闲 {free} MB，启动 ComfyUI")
            self.proc = self.ops.start_comfy()
            deadline = self.clock() + self.start_timeout
            while not self.ops.comfy_online():
                if self.proc.poll() is not None:
                    raise RuntimeError("ComfyUI 启动后退出了，见 comfy.log")
                if self.clock() >= deadline:
                    raise RuntimeError(f"ComfyUI {self.start_timeout:.0f}s 内没有就绪，见 comfy.log")
                self.sleep(1)
            self.log("[gpu] ComfyUI 就绪")
        except Exception:
            self.release()
            raise

    def _stop_comfy(self) -> None:
        proc, self.proc = self.proc, None
        if proc is not None:
            try:
                self.ops.stop_comfy(proc)
            except Exception as exc:  # noqa: BLE001
                self.log(f"[gpu] 关闭 ComfyUI 出错: {exc}")

    def release(self) -> None:
        """生图让出显卡：关 ComfyUI，把之前停掉的服务启动回来。"""
        if self.proc is not None:
            self.log("[gpu] 关闭 ComfyUI")
            self._stop_comfy()
            self._wait_free()
        self.recover()

    def recover(self) -> None:
        """有标记 = 是我们停的，负责启动回来。启动失败保留标记，下次再试。"""
        if not self.marker.exists():
            return
        task = self.marker.read_text(encoding="utf-8").strip()
        try:
            if task and not self.ops.task_running(task):
                self.ops.start_task(task)
                self.log(f"[gpu] 已重新启动 {task}")
            self.marker.unlink()
        except Exception as exc:  # noqa: BLE001
            self.log(f"[gpu] 启动 {task} 失败，稍后重试: {exc}")

    @property
    def owes_restart(self) -> bool:
        return self.marker.exists()
