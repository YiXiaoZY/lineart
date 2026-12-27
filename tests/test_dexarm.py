"""DexArm 直连部分的离线测试：不需要机械臂、不需要 pyserial。

    $env:PYTHONPATH="$PWD\\src"; python tests\\test_dexarm.py -q
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lineart import dexarm as dx  # noqa: E402

SVG = """<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="200" height="100" viewBox="0 0 200 100">
  <path d="M 0 0 L 200 0" fill="none" stroke="#000"/>
  <path d="M 10 50 C 40 10 70 90 100 50" fill="none" stroke="#000"/>
  <path d="M 150 40 l 20 0 l 0 20 l -20 0 Z" fill="none" stroke="#000"/>
  <path d="M 5 95 L 5.2 95" fill="none" stroke="#000"/>
</svg>
"""


def write_svg(text: str = SVG) -> Path:
    d = Path(tempfile.mkdtemp())
    p = d / "t_plotter.svg"
    p.write_text(text, encoding="utf-8")
    return p


class FakeSerial:
    def __init__(self, replies: dict[str, list[str]] | None = None):
        self.sent: list[str] = []
        self.replies = replies or {}
        self.queue: list[bytes] = []

    def write(self, data: bytes):
        line = data.decode().strip()
        self.sent.append(line)
        for r in self.replies.get(line.split()[0], ["ok"]):
            self.queue.append((r + "\n").encode())

    def readline(self) -> bytes:
        return self.queue.pop(0) if self.queue else b""

    def close(self):
        pass


class TestParse(unittest.TestCase):
    def test_lines_curves_and_close(self):
        polys = dx.parse_path_d("M 0 0 L 10 0 C 10 5 5 10 0 10 Z", tol=0.1)
        self.assertEqual(len(polys), 1)
        p = polys[0]
        np.testing.assert_allclose(p[0], [0, 0])
        np.testing.assert_allclose(p[-1], [0, 0])   # Z 回到起点
        self.assertGreater(len(p), 5)                # 曲线被拆成多段

    def test_relative_and_multiple_subpaths(self):
        polys = dx.parse_path_d("m 1 1 l 2 0 0 2 M 10 10 h 5 v 5", tol=0.5)
        self.assertEqual(len(polys), 2)
        np.testing.assert_allclose(polys[0], [[1, 1], [3, 1], [3, 3]])
        np.testing.assert_allclose(polys[1], [[10, 10], [15, 10], [15, 15]])

    def test_arc_rejected(self):
        with self.assertRaises(ValueError):
            dx.parse_path_d("M 0 0 A 5 5 0 0 1 10 0")


class TestFit(unittest.TestCase):
    paper = {"center_x": 0, "center_y": 300, "width_mm": 100, "height_mm": 100,
             "rotate": 0, "mirror_x": False}

    def test_fits_box_and_keeps_aspect(self):
        box = (0, 0, 200, 100)
        mm = dx.fit_to_paper([np.array([[0, 0], [200, 100]])], box, self.paper)[0]
        np.testing.assert_allclose(mm, [[-50, 325], [50, 275]])   # 宽 100、高 50

    def test_image_top_points_away_from_base(self):
        box = (0, 0, 100, 100)
        top, bottom = dx.fit_to_paper([np.array([[50, 0], [50, 100]])], box, self.paper)[0]
        self.assertGreater(top[1], bottom[1])

    def test_rotate_90_swaps_axes(self):
        paper = dict(self.paper, rotate=90)
        mm = dx.fit_to_paper([np.array([[50, 0]])], (0, 0, 100, 100), paper)[0][0]
        np.testing.assert_allclose(mm, [-50, 300])


class TestPlan(unittest.TestCase):
    def setUp(self):
        self.cfg = dx.merge_config(dx.DEFAULTS, {"pen": {"z_up": 5, "z_down": -40}})

    def test_plan_drops_specks_and_stays_in_paper(self):
        plan = dx.plan_svg(write_svg(), self.cfg)
        self.assertEqual(len(plan.strokes), 3)        # 0.1 mm 的点被丢掉
        x0, y0, x1, y1 = plan.bbox
        self.assertGreaterEqual(x0, -42.51)
        self.assertLessEqual(x1, 42.51)
        self.assertEqual(plan.problems, [])

    def test_gcode_lifts_pen_between_strokes(self):
        plan = dx.plan_svg(write_svg(), self.cfg)
        g = dx.to_gcode(plan, self.cfg)
        self.assertIn("M888 P0", g)
        self.assertEqual(g.count("G1 Z-40 F1500"), len(plan.strokes))
        self.assertEqual(g.count("G0 Z5 F1500"), len(plan.strokes) + 1)
        for i, line in enumerate(g):
            if line.startswith("G0 X"):
                self.assertTrue(g[i - 1].startswith("G0 Z5"), "空走前必须先抬笔")

    def test_limits(self):
        bad = dx.merge_config(self.cfg, {"pen": {"z_up": -50}})
        self.assertTrue(any("z_up" in p for p in dx.check_limits([], bad)))
        far = dx.merge_config(self.cfg, {"paper": {"center_y": 500}})
        self.assertTrue(dx.plan_svg(write_svg(), far).problems)
        big = dx.merge_config(self.cfg, {"paper": {"width_mm": 120}})
        self.assertTrue(any("纸框" in p for p in dx.check_limits([], big)))
        stray = [np.array([[0.0, 300.0], [43.0, 300.0]])]
        self.assertTrue(any("笔画范围" in p for p in dx.check_limits(stray, self.cfg)))

    def test_default_paper_fills_allowed_box(self):
        # 竖图（宽:高 = 2:3）按高度撑满：106 mm 高，以 (0,285) 为中心
        svg = write_svg('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 300">'
                        '<path d="M 0 0 L 200 0 L 200 300 L 0 300 Z"/></svg>')
        plan = dx.plan_svg(svg, self.cfg)
        x0, y0, x1, y1 = plan.bbox
        self.assertAlmostEqual(y1 - y0, 106, delta=0.5)
        self.assertAlmostEqual((y0 + y1) / 2, 285, delta=0.5)
        self.assertAlmostEqual((x0 + x1) / 2, 0, delta=0.5)
        self.assertEqual(plan.problems, [])
        self.assertTrue(dx.point_allowed(42.5, 232, self.cfg))
        self.assertFalse(dx.point_allowed(0, 339, self.cfg))
        self.assertFalse(dx.point_allowed(0, 231, self.cfg))

    def test_order_flips_strokes_to_cut_travel(self):
        a = np.array([[0.0, 300.0], [10.0, 300.0]])
        b = np.array([[30.0, 300.0], [11.0, 300.0]])
        out = dx.order_strokes([b, a], start=(0.0, 300.0))
        np.testing.assert_allclose(out[0], a)
        np.testing.assert_allclose(out[1][0], [11, 300])   # b 被反过来画


class TestSerial(unittest.TestCase):
    def test_waits_for_ok_and_strips_comments(self):
        fake = FakeSerial({"M114": ["X:1.00 Y:300.00 Z:-5.50 E:0.00", "ok"]})
        arm = dx.DexArm(conn=fake, timeout_s=0.2)
        arm.run(["; comment", "G90", "", "G1 X0 Y300 ; move"])
        self.assertEqual(fake.sent, ["G90", "G1 X0 Y300"])
        self.assertEqual(arm.position(), {"X": 1.0, "Y": 300.0, "Z": -5.5, "E": 0.0})

    def test_error_and_timeout(self):
        arm = dx.DexArm(conn=FakeSerial({"G1": ["Error:bad"]}), timeout_s=0.2)
        with self.assertRaises(dx.DexArmError):
            arm.send("G1 X0")
        arm = dx.DexArm(conn=FakeSerial({"G4": []}), timeout_s=0.2)
        with self.assertRaises(dx.DexArmError):
            arm.send("G4 P10")


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0]] + [a for a in sys.argv[1:] if a != "-q"],
                  verbosity=1 if "-q" in sys.argv else 2)
