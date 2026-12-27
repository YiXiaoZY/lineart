"""生图服务的离线测试：用假的 runner 代替 ComfyUI，不需要显卡。

    $env:PYTHONPATH="$PWD\\src"; python tests\\test_service.py -q
"""
from __future__ import annotations

import io
import os
import shutil
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lineart import service as sv  # noqa: E402


def jpeg(size=(40, 20), exif_orientation: int | None = None) -> bytes:
    im = Image.new("RGB", size, "red")
    buf = io.BytesIO()
    if exif_orientation:
        exif = Image.Exif()
        exif[0x0112] = exif_orientation
        im.save(buf, format="JPEG", exif=exif)
    else:
        im.save(buf, format="JPEG")
    return buf.getvalue()


class Runner:
    """假的生图：写一个 SVG；style=boom 时失败；gate 控制什么时候完成。"""

    def __init__(self):
        self.gate = threading.Event()
        self.gate.set()
        self.order: list[str] = []

    def __call__(self, job: sv.Job, d: Path) -> None:
        self.gate.wait(5)
        self.order.append(job.id)
        if job.style == "boom":
            raise RuntimeError("模拟失败")
        (d / "out").mkdir(exist_ok=True)
        (d / "out" / "input_plotter.svg").write_text("<svg/>", encoding="utf-8")


class ServiceTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.runner = Runner()
        cfg = dict(sv.DEFAULTS, host="127.0.0.1", port=0, token="t0k",
                   jobs_dir=str(self.tmp / "jobs"), comfy_url="http://127.0.0.1:1", max_queue=3)
        self.httpd = sv.serve(cfg, runner=self.runner)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.client = sv.Client(self.url, "t0k", timeout=5)

    def tearDown(self):
        self.runner.gate.set()
        self.httpd.shutdown()
        self.httpd.server_close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_round_trip(self):
        self.assertEqual(self.client.health()["queued"], 0)
        job = self.client.submit(jpeg())
        st = self.client.wait(job["id"], poll_s=0.05, timeout_s=5)
        self.assertEqual(st["status"], "done")
        self.assertIn("plotter.svg", st["files"])
        self.assertEqual(self.client.download(job["id"], "plotter.svg"), b"<svg/>")
        with Image.open(io.BytesIO(self.client.download(job["id"], "input.png"))) as im:
            self.assertEqual(im.format, "PNG")

    def test_unfinished_job_is_lost_after_restart(self):
        for status, found in (("running", False), ("queued", False), ("done", True)):
            job = sv.Job(id=sv.secrets.token_hex(8), status=status)
            self.httpd.jobs.job_dir(job.id).mkdir()
            self.httpd.jobs._save(job)
            self.assertEqual(self.httpd.jobs.get(job.id) is not None, found, status)

    def test_bind_waits_for_old_process(self):
        old = sv.bind("127.0.0.1", 0)
        port = old.server_address[1]
        with self.assertRaises(OSError):              # 不允许两个服务占同一个端口
            sv.bind("127.0.0.1", port, wait_s=0)
        threading.Timer(0.3, old.server_close).start()
        sv.bind("127.0.0.1", port, wait_s=5).server_close()

    def test_token_required(self):
        with self.assertRaisesRegex(RuntimeError, "401"):
            sv.Client(self.url, "wrong", timeout=5).health()

    def test_rejects_non_image_and_bad_style(self):
        with self.assertRaisesRegex(RuntimeError, "400"):
            self.client.submit(b"not an image")
        with self.assertRaisesRegex(RuntimeError, "400"):
            self.client.submit(jpeg(), style="../x")

    def test_failure_is_reported(self):
        job = self.client.submit(jpeg(), style="boom")
        st = self.client.wait(job["id"], poll_s=0.05, timeout_s=5)
        self.assertEqual(st["status"], "failed")
        self.assertIn("模拟失败", st["error"])

    def test_queue_order_position_and_limit(self):
        self.runner.gate.clear()
        first = self.client.submit(jpeg())
        time.sleep(0.2)   # 第一个已在跑
        a = self.client.submit(jpeg())
        b = self.client.submit(jpeg())
        self.assertEqual(self.client.status(b["id"])["position"], 2)
        self.client.submit(jpeg())
        with self.assertRaisesRegex(RuntimeError, "503"):
            self.client.submit(jpeg())   # 排队已满（max_queue=3）
        self.runner.gate.set()
        self.client.wait(b["id"], poll_s=0.05, timeout_s=5)
        self.assertEqual(self.runner.order[:3], [first["id"], a["id"], b["id"]])

    def test_unknown_job_and_path_traversal(self):
        with self.assertRaisesRegex(RuntimeError, "404"):
            self.client.status("0123456789abcdef")
        job = self.client.submit(jpeg())
        self.client.wait(job["id"], poll_s=0.05, timeout_s=5)
        for name in ("..%2Fjob.json", "log.txt", "job.json"):
            with self.assertRaisesRegex(RuntimeError, "404"):
                self.client.download(job["id"], name)

    def test_cleanup_removes_old_jobs(self):
        job = self.client.submit(jpeg())
        self.client.wait(job["id"], poll_s=0.05, timeout_s=5)
        d = self.httpd.jobs.job_dir(job["id"])
        old = time.time() - 48 * 3600
        os.utime(d, (old, old))
        self.assertEqual(self.httpd.jobs.cleanup(24), 1)
        self.assertFalse(d.exists())


class ImageTest(unittest.TestCase):
    def test_exif_rotation_applied_and_stripped(self):
        png = sv.normalize_image(jpeg((40, 20), exif_orientation=6))  # 6 = 需顺时针转 90°
        with Image.open(io.BytesIO(png)) as im:
            self.assertEqual(im.size, (20, 40))
            self.assertFalse(im.getexif())

    def test_large_image_shrunk(self):
        png = sv.normalize_image(jpeg((5000, 1000)))
        with Image.open(io.BytesIO(png)) as im:
            self.assertEqual(max(im.size), 2048)


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0]] + [a for a in sys.argv[1:] if a != "-q"],
                  verbosity=1 if "-q" in sys.argv else 2)
