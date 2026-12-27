"""显卡轮流用的离线测试：假的计划任务、显存和 ComfyUI。

    $env:PYTHONPATH="$PWD\\src"; python tests\\test_gpu_turn.py -q
"""
from __future__ import annotations

import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lineart import service as sv  # noqa: E402
from lineart.gpu_turn import GpuTurn  # noqa: E402


class Proc:
    def __init__(self):
        self.code = None

    def poll(self):
        return self.code


class FakeOps:
    """other=占显存的服务是否在跑；同时记录动作顺序，并检查两边从不同时占显卡。"""

    def __init__(self, other=True):
        self.other, self.comfy = other, None
        self.events: list[str] = []
        self.release_works = True
        self.comfy_dies = False
        self.start_fails = 0

    def task_running(self, name):
        return self.other

    def stop_task(self, name):
        self.events.append("stop"); self.other = False

    def start_task(self, name):
        if self.start_fails:
            self.start_fails -= 1
            raise RuntimeError("拒绝访问")
        assert self.comfy is None, "ComfyUI 还占着显卡"
        self.events.append("start"); self.other = True

    def free_vram_mb(self):
        return 1300 if self.other or self.comfy or not self.release_works else 7800

    def start_comfy(self):
        assert not self.other, "对方还占着显卡"
        self.events.append("comfy+"); self.comfy = Proc()
        if self.comfy_dies:
            self.comfy.code = 1
        return self.comfy

    def stop_comfy(self, proc):
        self.events.append("comfy-"); proc.code = 1; self.comfy = None

    def comfy_online(self):
        return self.comfy is not None and self.comfy.code is None


class Clock:
    t = 0.0

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += s


class GpuTurnTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.marker = self.tmp / "paused"

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def turn(self, ops):
        c = Clock()
        return GpuTurn(dict(sv.DEFAULTS, pause_task="Other"), self.marker, ops,
                       log=lambda s: None, sleep=c.sleep, clock=c)

    def test_full_cycle_in_order(self):
        ops = FakeOps(); t = self.turn(ops)
        t.acquire()
        self.assertTrue(self.marker.exists())
        t.acquire()                                  # 第二张：不重复切换
        t.release()
        self.assertEqual(ops.events, ["stop", "comfy+", "comfy-", "start"])
        self.assertFalse(self.marker.exists())

    def test_not_running_before_stays_stopped(self):
        ops = FakeOps(other=False); t = self.turn(ops)
        t.acquire(); t.release()
        self.assertNotIn("start", ops.events)

    def test_failures_bring_other_back(self):
        for field, value in (("release_works", False), ("comfy_dies", True)):
            ops = FakeOps(); setattr(ops, field, value)
            with self.assertRaises(RuntimeError):
                self.turn(ops).acquire()
            self.assertTrue(ops.other, field)
            self.assertFalse(self.marker.exists())

    def test_recover_after_crash(self):
        ops = FakeOps()
        self.turn(ops).acquire()
        ops.comfy = None                             # 服务崩溃，ComfyUI 随 Job 结束
        self.turn(ops).recover()
        self.assertTrue(ops.other)

    def test_start_failure_keeps_marker(self):
        ops = FakeOps(); ops.start_fails = 1; t = self.turn(ops)
        t.acquire(); t.release()
        self.assertTrue(t.owes_restart)
        t.release()
        self.assertTrue(ops.other)
        self.assertFalse(t.owes_restart)

    def test_comfy_crash_restarts_it(self):
        ops = FakeOps(); t = self.turn(ops)
        t.acquire(); ops.comfy.code = 1
        t.acquire()
        self.assertTrue(ops.comfy_online())

    def test_queue_switches_once_for_burst_and_restores_when_idle(self):
        ops = FakeOps(); ran = []

        def runner(job, d):
            self.assertTrue(ops.comfy_online())
            ran.append(job.id)
            if len(ran) == 1:
                raise RuntimeError("这张失败也不影响切回去")
        jobs = sv.JobQueue(self.tmp / "jobs", runner, turn=self.turn(ops), idle_release_s=0.2)
        for _ in range(3):
            jobs.submit(b"x")
        end = time.time() + 5
        while time.time() < end and "start" not in ops.events:
            time.sleep(0.02)
        self.assertEqual(len(ran), 3)
        self.assertEqual(ops.events, ["stop", "comfy+", "comfy-", "start"])


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0]] + [a for a in sys.argv[1:] if a != "-q"],
                  verbosity=1 if "-q" in sys.argv else 2)
