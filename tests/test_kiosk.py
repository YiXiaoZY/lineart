"""自动处理程序的离线测试：假的生图服务和假的机械臂。

    $env:PYTHONPATH="$PWD\\src"; python tests\\test_kiosk.py -q
"""
from __future__ import annotations

import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lineart import kiosk as ks  # noqa: E402


class FakeClient:
    def __init__(self):
        self.jobs: dict[str, str] = {}
        self.submitted: list[bytes] = []
        self.fail_submit = 0
        self.fail_job = False
        self.lost = False

    def submit(self, image, *, style="", seed=None):
        if self.fail_submit:
            self.fail_submit -= 1
            raise RuntimeError("连不上")
        jid = f"{len(self.jobs):016x}"
        self.jobs[jid] = "running"
        self.submitted.append(image)
        return {"id": jid}

    def finish_all(self):
        for j in self.jobs:
            self.jobs[j] = "failed" if self.fail_job else "done"

    def status(self, job_id):
        if self.lost:
            raise RuntimeError("HTTP 404: 没有这个任务")
        st = self.jobs[job_id]
        return {"status": st, "files": ["plotter.svg", "result.png"] if st == "done" else [],
                "error": "模拟失败" if st == "failed" else "", "seconds": 1.0}

    def download(self, job_id, name):
        return f"{name}:{job_id}".encode()


class KioskTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.up = self.tmp / "uploads"
        self.up.mkdir()
        self.cfg = dict(ks.DEFAULTS, uploads_dir=str(self.up), results_dir=str(self.tmp / "results"),
                        stable_s=0, max_gen_retries=2)
        self.client = FakeClient()
        self.drawn: list[Path] = []
        self.answers: list[str] = []

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def put(self, visitor, name, data=b"jpgdata"):
        d = self.up / visitor
        d.mkdir(exist_ok=True)
        (d / name).write_bytes(data)
        return f"{visitor}/{name}"

    def kiosk(self, confirm=None, draw_fn=None):
        return ks.Kiosk(self.cfg, self.client, draw_fn or self.drawn.append, confirm, log=lambda s: None)

    def test_first_start_skips_existing_then_draws_new(self):
        old = self.put("P3BF7C1A88634", "20261221_165739_761_P3BF7C1A88634.jpg")
        k = self.kiosk()
        self.assertEqual(k.baseline(), 1)
        self.assertEqual(k.state.get(old)["status"], "skipped")
        new = self.put("U4B0E22D1364A04EF", "20261221_170358_123_PF166096EF73C.jpg")
        self.put("U4B0E22D1364A04EF", "20261221_170414_560_P0601A6D16AF6.jpg.part")  # 没写完
        k.tick()
        self.assertEqual(k.state.get(new)["status"], "generating")
        self.assertEqual(len(self.client.submitted), 1)
        self.client.finish_all()
        k.tick()
        rec = k.state.get(new)
        self.assertEqual(rec["status"], "ready")
        out = k.out_dir(new)
        self.assertTrue((out / "plotter.svg").exists())
        self.assertEqual(k.draw_next(), new)
        self.assertEqual(k.state.get(new)["status"], "drawn")
        self.assertEqual(self.drawn, [out / "plotter.svg"])
        self.assertIsNone(k.draw_next())
        # 上传文件夹没被改动
        self.assertEqual(sorted(p.name for p in (self.up / "U4B0E22D1364A04EF").iterdir()),
                         ["20261221_170358_123_PF166096EF73C.jpg",
                          "20261221_170414_560_P0601A6D16AF6.jpg.part"])

    def test_second_start_does_not_skip_again(self):
        k = self.kiosk()
        k.baseline()
        key = self.put("U1", "a.jpg")
        k2 = self.kiosk()
        self.assertEqual(k2.baseline(), 0)
        k2.tick()
        self.assertEqual(k2.state.get(key)["status"], "generating")

    def test_same_visitor_new_photo_later(self):
        k = self.kiosk()
        k.baseline()
        a = self.put("U1", "1.jpg")
        k.tick(); self.client.finish_all(); k.tick(); k.draw_next()
        b = self.put("U1", "2.jpg")
        k.tick()
        self.assertEqual(k.state.get(a)["status"], "drawn")
        self.assertEqual(k.state.get(b)["status"], "generating")

    def test_waits_until_file_stable(self):
        self.cfg["stable_s"] = 60
        k = self.kiosk()
        k.baseline()
        key = self.put("U1", "1.jpg")
        k.tick()
        self.assertIsNone(k.state.get(key))

    def test_submit_retry_then_give_up(self):
        k = self.kiosk()
        k.baseline()
        key = self.put("U1", "1.jpg")
        self.client.fail_submit = 1
        k.tick()
        self.assertEqual(k.state.get(key)["status"], "new")
        k.tick()
        self.assertEqual(k.state.get(key)["status"], "generating")
        key2 = self.put("U2", "1.jpg")
        self.client.fail_submit = 5
        k.tick(); k.tick()
        self.assertEqual(k.state.get(key2)["status"], "gen_failed")

    def test_generation_failure_and_lost_job(self):
        k = self.kiosk()
        k.baseline()
        key = self.put("U1", "1.jpg")
        k.tick()
        self.client.lost = True
        k.tick()
        self.assertEqual(k.state.get(key)["status"], "new")          # 任务丢了，回到待提交
        self.client.lost = False
        k.tick()
        self.assertEqual(k.state.get(key)["status"], "generating")   # 下一轮重新提交
        self.assertEqual(len(self.client.submitted), 2)
        self.client.fail_job = True
        self.client.finish_all()
        k.tick()
        self.assertEqual(k.state.get(key)["status"], "gen_failed")

    def test_confirm_skip_later_and_draw_failure(self):
        answers = iter(["later", "skip", "draw"])
        k = self.kiosk(confirm=lambda key, rec, out: next(answers),
                       draw_fn=lambda svg: (_ for _ in ()).throw(RuntimeError("串口断了")))
        k.baseline()
        a = self.put("U1", "1.jpg")
        k.tick(); self.client.finish_all(); k.tick()
        self.assertIsNone(k.draw_next())                         # 稍后
        self.assertEqual(k.state.get(a)["status"], "ready")
        self.assertEqual(k.draw_next(), a)                       # 跳过
        self.assertEqual(k.state.get(a)["status"], "rejected")
        b = self.put("U2", "1.jpg")
        k.tick(); self.client.finish_all(); k.tick()
        k.draw_next()                                            # 画，失败
        self.assertEqual(k.state.get(b)["status"], "draw_failed")
        self.assertIn("串口断了", k.state.get(b)["error"])

    def test_recover_marks_interrupted_drawing(self):
        k = self.kiosk()
        k.baseline()
        k.state.set("U1/1.jpg", status="drawing")
        k.recover()
        self.assertEqual(k.state.get("U1/1.jpg")["status"], "draw_failed")

    def test_ignores_bad_folder_names_and_other_files(self):
        k = self.kiosk()
        k.baseline()
        self.put("bad name!", "1.jpg")
        self.put("U1", "notes.txt")
        (self.up / "loose.jpg").write_bytes(b"x")
        k.tick()
        self.assertEqual(k.state.items(), [])


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0]] + [a for a in sys.argv[1:] if a != "-q"],
                  verbosity=1 if "-q" in sys.argv else 2)
