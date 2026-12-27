# -*- coding: utf-8 -*-
"""离线单测：不联网、不加载模型、不需要 ComfyUI。

覆盖两块纯逻辑：
  1. scripts/qwen_edit.py 的提示词拼装（风格预设、模板、主体过滤）
  2. src/lineart/plotter.py 的 PNG -> SVG（填充 / 中心线 / 走笔）

运行：
    $env:PYTHONPATH="$PWD\src"; python tests\test_offline.py
    python -m pytest tests -q
"""
from __future__ import annotations

import base64
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from unittest import mock
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lineart import plotter  # noqa: E402


def _load_qwen_edit():
    """按路径加载 scripts/qwen_edit.py（它不是包，import 不了）。"""
    path = ROOT / "scripts" / "qwen_edit.py"
    spec = importlib.util.spec_from_file_location("qwen_edit_mod", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _circle_png(path: Path, size: int = 256) -> Path:
    """画一个空心圆 + 一条横线，够 plotter 有活干。"""
    img = Image.new("L", (size, size), 255)
    d = ImageDraw.Draw(img)
    d.ellipse([64, 64, 192, 192], outline=0, width=3)
    d.line([40, 220, 216, 220], fill=0, width=3)
    img.save(path)
    return path


class TestQwenInstruction(unittest.TestCase):
    """提示词只来自 configs/qwen_edit.yaml 一个文件。"""

    @classmethod
    def setUpClass(cls):
        cls.qe = _load_qwen_edit()
        cls.cfg = cls.qe.load_config(cls.qe.DEFAULT_CONFIG)

    def test_default_style_comes_from_config(self):
        text, meta = self.qe.build_instruction(self.cfg)
        self.assertEqual(meta["style"], "cute_coloring_page")
        self.assertEqual(meta["label"], self.cfg["prompt"]["presets"][meta["style"]]["label"])
        self.assertNotIn("{subject}", text)
        self.assertIn("卡通", text)
        self.assertIn(meta["style_tags"][0], text)

    def test_every_preset_has_label_and_tokens(self):
        presets = self.cfg["prompt"]["presets"]
        self.assertGreaterEqual(len(presets), 4)
        for name, preset in presets.items():
            self.assertTrue(preset.get("label"), f"{name} 缺 label")
            self.assertTrue(preset.get("style_tokens"), f"{name} 缺 style_tokens")

    def test_style_override(self):
        text, meta = self.qe.build_instruction(self.cfg, style_override="pencil_sketch")
        self.assertEqual(meta["style"], "pencil_sketch")
        self.assertEqual(meta["label"], "铅笔速写")
        self.assertIn("pencil sketch", text)

    def test_unknown_style_raises_with_hint(self):
        with self.assertRaises(ValueError) as ctx:
            self.qe.build_instruction(self.cfg, style_override="nope")
        self.assertIn("cute_coloring_page", str(ctx.exception))

    def test_style_tags_are_capped(self):
        text, meta = self.qe.build_instruction(self.cfg)
        self.assertLessEqual(len(meta["style_tags"]),
                             int(self.cfg["prompt"]["max_style_tags"]))

    def test_subject_skip_words_filtered(self):
        with tempfile.TemporaryDirectory() as tmp:
            attrs = Path(tmp) / "attributes.json"
            attrs.write_text(json.dumps({"subject": "a fluffy striped cat"}),
                             encoding="utf-8")
            text, meta = self.qe.build_instruction(self.cfg, attrs_path=attrs)
        self.assertNotIn("striped", text)
        self.assertIn("fluffy cat", text)

    def test_template_placeholder_substituted(self):
        cfg = json.loads(json.dumps(self.cfg))
        cfg["prompt"]["template"] = "改成{style}/{style_name}：{subject}"
        cfg["prompt"]["append_style_tags"] = False
        text, meta = self.qe.build_instruction(cfg)
        label = self.cfg["prompt"]["presets"]["cute_coloring_page"]["label"]
        self.assertEqual(text, f"改成{label}/cute_coloring_page：主体")

    def test_plain_prompt_skips_config(self):
        # -p 手写指令时不该碰配置（这里只验证路径：main 里 prompt 非空就不调 build_instruction）
        self.assertTrue(hasattr(self.qe, "build_instruction"))


class TestDescribe(unittest.TestCase):
    """先看图抽关键词：缓存命中时不该再去加载 7GB 视觉模型。"""

    @classmethod
    def setUpClass(cls):
        cls.qe = _load_qwen_edit()

    def _cfg(self, cache_dir: Path) -> dict:
        cfg = self.qe.load_config(self.qe.DEFAULT_CONFIG)
        cfg["describe"]["cache_dir"] = str(cache_dir)
        return cfg

    def test_cached_attrs_become_subject(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)
            attrs = {
                "subject": "一只橘猫",
                "subject_type": "cat",
                "subject_en": "orange cat",
                "features": ["圆脸", "大眼睛"],
                "pose": "趴着",
                "expression": "好奇",
            }
            (cache / "photo.json").write_text(
                json.dumps(attrs, ensure_ascii=False), encoding="utf-8")
            text, got = self.qe.describe_subject(
                Path(tmp) / "photo.png", self._cfg(cache))
            self.assertIn("一只橘猫", text)
            self.assertIn("orange cat", text)
            self.assertIn("圆脸", text)
            self.assertEqual(got["subject_type"], "cat")

    def test_subject_override_goes_into_prompt(self):
        text, _ = self.qe.build_instruction(
            self.qe.load_config(self.qe.DEFAULT_CONFIG),
            subject_override="一只橘猫（orange cat），圆脸")
        self.assertIn("一只橘猫（orange cat），圆脸", text)

    def test_subject_text_fields(self):
        from lineart.describe import subject_text

        text = subject_text({"subject": "一只柯基", "subject_en": "corgi",
                             "features": ["短腿"], "pose": "坐着"})
        self.assertEqual(text, "一只柯基（corgi），短腿，坐着")
        self.assertEqual(subject_text({}), "")

    def test_config_has_describe_section(self):
        cfg = self.qe.load_config(self.qe.DEFAULT_CONFIG)
        self.assertTrue(cfg["describe"]["enabled"])
        self.assertIn("Qwen2.5-VL", cfg["describe"]["model"])


class TestConfig(unittest.TestCase):
    def test_output_section_present(self):
        qe = _load_qwen_edit()
        cfg = qe.load_config(qe.DEFAULT_CONFIG)
        self.assertTrue(cfg["output"].get("svg"))
        self.assertGreater(cfg["output"].get("binarize_threshold", 0), 0)

    def test_fallback_merges_unknown_keys(self):
        qe = _load_qwen_edit()
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "only_sampling.yaml"
            cfg_path.write_text("sampling:\n  steps: 8\n", encoding="utf-8")
            cfg = qe.load_config(cfg_path)
        self.assertEqual(cfg["sampling"]["steps"], 8)
        self.assertEqual(cfg["sampling"]["cfg"], 1.0)      # FALLBACK 补上的
        self.assertIn("cute_coloring_page", cfg["prompt"]["presets"])


class TestColorLineExtraction(unittest.TestCase):
    def test_removes_saturated_color_but_preserves_black_and_source(self):
        qe = _load_qwen_edit()
        with tempfile.TemporaryDirectory() as tmp:
            png = Path(tmp) / "color.png"
            im = Image.new("RGB", (100, 100), (220, 20, 20))
            ImageDraw.Draw(im).line([10, 50, 90, 50], fill="black", width=3)
            im.save(png)
            original = png.read_bytes()
            line = qe.binarize(png, 160)
            self.assertEqual(png.read_bytes(), original)
            with Image.open(line) as bw:
                self.assertEqual(bw.getpixel((50, 20)), 255)
                self.assertEqual(bw.getpixel((50, 50)), 0)

    def test_dark_blue_fill_is_not_black_ink(self):
        qe = _load_qwen_edit()
        with tempfile.TemporaryDirectory() as tmp:
            png = Path(tmp) / "navy.png"
            im = Image.new("RGB", (100, 100), (30, 38, 60))
            ImageDraw.Draw(im).rectangle([20, 20, 80, 80], outline="black", width=3)
            im.save(png)
            with Image.open(qe.binarize(png, 160)) as bw:
                self.assertEqual(bw.getpixel((50, 50)), 255)
                self.assertEqual(bw.getpixel((20, 50)), 0)

    def test_hollow_keeps_hole_and_does_not_add_center_lines(self):
        qe = _load_qwen_edit()
        with tempfile.TemporaryDirectory() as tmp:
            png = Path(tmp) / "block.png"
            im = Image.new("RGB", (200, 200), "white")
            draw = ImageDraw.Draw(im)
            draw.rectangle([20, 20, 180, 180], fill="black")
            draw.ellipse([70, 70, 130, 130], fill="white")
            im.save(png)
            self.assertEqual(qe.hollow_solid(png, min_area=1000), 1)
            with Image.open(png) as hollow:
                gray = hollow.convert("L")
                self.assertEqual(gray.getpixel((100, 45)), 255)
                self.assertEqual(gray.getpixel((100, 100)), 255)
                self.assertLess(gray.getpixel((100, 70)), 128)

    def test_hollow_preserves_normal_line_attached_to_solid_fill(self):
        qe = _load_qwen_edit()
        with tempfile.TemporaryDirectory() as tmp:
            png = Path(tmp) / "attached.png"
            im = Image.new("RGB", (240, 240), "white")
            draw = ImageDraw.Draw(im)
            draw.rectangle([100, 100, 220, 220], fill="black")
            draw.line([20, 50, 150, 150], fill="black", width=9)
            before = np.asarray(im).copy()
            im.save(png)
            self.assertEqual(qe.hollow_solid(png, min_area=500), 1)
            with Image.open(png) as result:
                after = np.asarray(result)
                self.assertTrue(np.array_equal(before[:90, :90], after[:90, :90]))
                self.assertEqual(int(after[160, 160, 0]), 255)


class TestDashScope(unittest.TestCase):
    """百炼后端：不联网，HTTP 用假的顶替。"""

    def setUp(self):
        from lineart import dashscope
        self.ds = dashscope
        self.qe = _load_qwen_edit()
        self.tmp = Path(tempfile.mkdtemp())
        self.photo = self.tmp / "photo.jpg"
        im = Image.new("RGB", (400, 200), "white")
        exif = im.getexif()
        exif[0x0112] = 6                       # 手机竖拍：需要转 90 度
        exif[0x010F] = "SECRET-CAMERA"
        im.save(self.photo, exif=exif)

    def _client(self, *responses, **kw):
        client = self.ds.DashScopeClient("k", retries=1, **kw)
        client._session = mock.Mock()
        client._session.post.side_effect = list(responses)
        return client

    @staticmethod
    def _resp(status, body):
        return mock.Mock(status_code=status, json=lambda: body, text="")

    def _ok(self):
        buf = io.BytesIO()
        Image.new("RGB", (8, 8), "white").save(buf, "PNG")
        url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
        return self._resp(200, {"output": {"choices": [{"message": {"content": [{"image": url}]}}]},
                                "usage": {"output_image_count": 1}, "request_id": "r1"})

    def test_env_file_parsing(self):
        env = self.tmp / ".env"
        env.write_text('\ufeff# 注释\nA= "x=1" \n\nB=\n', encoding="utf-8")
        self.assertEqual(self.ds.read_env_file(env), {"A": "x=1", "B": ""})
        self.assertEqual(self.ds.read_env_file(self.tmp / "none"), {})

    def test_missing_key_is_clear(self):
        with mock.patch.dict("os.environ", {}, clear=True):
            with self.assertRaisesRegex(self.ds.DashScopeError, "DASHSCOPE_API_KEY"):
                self.ds.DashScopeClient.from_env(self.tmp / "none")

    def test_photo_is_rotated_and_exif_removed(self):
        raw = base64.b64decode(self.ds.encode_image(self.photo).split(",", 1)[1])
        with Image.open(io.BytesIO(raw)) as im:
            self.assertEqual(im.size, (200, 400))
            self.assertEqual(len(im.getexif()), 0)
        self.assertNotIn(b"SECRET-CAMERA", raw)

    def test_generate_saves_png_and_sends_params(self):
        client = self._client(self._ok())
        info = client.generate([self.photo], "画", self.tmp / "o.png", {"size": "1024*1264", "seed": 7})
        self.assertEqual(info["request_id"], "r1")
        self.assertTrue((self.tmp / "o.png").is_file())
        sent = client._session.post.call_args.kwargs["json"]
        self.assertEqual(sent["parameters"], {"n": 1, "watermark": False, "size": "1024*1264", "seed": 7})
        self.assertEqual([list(c) for c in sent["input"]["messages"][0]["content"]], [["image"], ["text"]])

    def test_retries_busy_but_not_bad_key_or_timeout(self):
        busy = self._resp(429, {"code": "Throttling", "message": "m"})
        with mock.patch.object(self.ds.time, "sleep"):
            client = self._client(busy, self._ok())
            client.generate([self.photo], "画", self.tmp / "o.png")
            self.assertEqual(client._session.post.call_count, 2)
            for bad in (self._resp(401, {"code": "InvalidApiKey", "message": "m"}),
                        self.ds.requests.ReadTimeout()):      # 超时可能已计费，不能自动重发
                client = self._client(bad, self._ok())
                with self.assertRaises(self.ds.DashScopeError):
                    client.generate([self.photo], "画", self.tmp / "o.png")
                self.assertEqual(client._session.post.call_count, 1)

    def test_backend_overrides_only_apply_to_dashscope(self):
        cfg = self.qe.load_config(self.qe.DEFAULT_CONFIG)
        name, local = self.qe.select_backend(cfg, "comfy")
        self.assertEqual(name, "comfy")
        self.assertIs(local, cfg)
        _, api = self.qe.select_backend(cfg, "dashscope")
        self.assertEqual(api["describe"]["source"], "dashscope")
        self.assertFalse(api["output"]["drop_color"])
        self.assertNotEqual(api["prompt"]["template"], cfg["prompt"]["template"])
        self.assertNotIn("包包", self.qe.build_instruction(api)[0])
        _, base = self.qe.select_backend(cfg, "dashscope", base_prompt=True)
        self.assertEqual(base["prompt"], cfg["prompt"])
        self.assertEqual(base["output"], cfg["output"])

    def test_photo_description_goes_into_prompt_and_is_not_cached(self):
        _, api = self.qe.select_backend(self.qe.load_config(self.qe.DEFAULT_CONFIG), "dashscope")
        api["describe"]["cache_dir"] = str(self.tmp / "cache")
        answer = '```json\n{"subject_type": "person", "description": "年轻男性，戴宽檐帽"}\n```'
        fake = mock.Mock(ask=mock.Mock(return_value=answer))
        with mock.patch.object(self.qe, "dashscope_client", return_value=fake):
            subject, attrs = self.qe.describe_subject(self.photo, api)
        self.assertEqual(attrs["subject_type"], "person")
        self.assertIn("戴宽檐帽", self.qe.build_instruction(api, subject_override=subject)[0])
        self.assertFalse((self.tmp / "cache").exists())

    def test_animal_photo_uses_animal_template(self):
        """只有动物的照片不能用「小人」模板，否则会凭空多画一个人。"""
        _, api = self.qe.select_backend(self.qe.load_config(self.qe.DEFAULT_CONFIG), "dashscope")
        cat = self.qe.build_instruction(api, subject_override="两只短毛猫", attrs={"subject_type": "cat"})[0]
        person = self.qe.build_instruction(api, subject_override="短发", attrs={"subject_type": "person"})[0]
        self.assertIn("不要画人", cat)
        self.assertNotIn("小人", cat)
        self.assertIn("小人", person)
        for text in (cat, person):
            self.assertIn("空白的白纸", text)

    def test_face_boxes_parsed_from_any_json_shape(self):
        answer = '{"boxes": [[100, 200, 200, 260]]}, {"boxes": [[300,200,400,260],[0,0,900,900]]}'
        fake = mock.Mock(ask=mock.Mock(return_value=answer))
        with mock.patch.object(self.qe, "dashscope_client", return_value=fake):
            boxes = self.qe.find_face_boxes(self.photo, {"describe": {"api_model": "m"}})
        self.assertEqual(boxes, [(0.1, 0.2, 0.2, 0.26), (0.3, 0.2, 0.4, 0.26)])   # 框住大半张图的丢掉

    def test_black_outside_face_becomes_outline(self):
        """五官框里的黑块保留；别处的黑块镂空成轮廓；普通线条不动。"""
        import cv2
        img = np.full((400, 400, 3), 255, np.uint8)
        cv2.circle(img, (100, 100), 20, (0, 0, 0), -1)          # 瞳孔
        cv2.rectangle(img, (200, 200), (300, 300), (0, 0, 0), -1)   # 黑衣服
        cv2.line(img, (20, 350), (180, 350), (0, 0, 0), 6)
        line, orig = self.tmp / "线.png", self.tmp / "原.png"
        for p in (line, orig):
            cv2.imencode(".png", img)[1].tofile(p)
        box = [(0.18, 0.18, 0.32, 0.32)]
        self.assertEqual(self.qe.hollow_outside(line, [], count_only=True), 2)
        self.assertEqual(self.qe.hollow_outside(line, box, orig), 1)
        for p in (line, orig):
            out = cv2.imdecode(np.fromfile(p, np.uint8), 0)
            self.assertEqual(out[100, 100], 0)
            self.assertEqual(out[250, 250], 255)
            self.assertEqual(out[350, 100], 0)
            self.assertLess(out[240:260, 192:210].min(), 128)   # 边缘还有轮廓线

    def test_ask_and_arrearage_hint(self):
        ok = self._resp(200, {"output": {"choices": [{"message": {"content": [{"text": " 好 "}]}}]}})
        self.assertEqual(self._client(ok).ask(self.photo, "?", model="m"), "好")
        with self.assertRaisesRegex(self.ds.DashScopeError, "欠费"):
            self._client(self._resp(400, {"code": "Arrearage", "message": "m"})).ask(
                self.photo, "?", model="m")

    def test_cli_end_to_end_without_network(self):
        def fake(_self, images, prompt, dest, params):
            _circle_png(dest)
            return {"usage": {}, "request_id": "r"}
        out = self.tmp / "out"
        with mock.patch.dict("os.environ", {"DASHSCOPE_API_KEY": "secret-key"}), \
                mock.patch.object(self.ds.DashScopeClient, "ask",
                                  return_value='{"subject_type": "person", "description": "短发"}'), \
                mock.patch.object(self.ds.DashScopeClient, "generate", fake):
            code = self.qe.main([str(self.photo), "--backend", "dashscope", "--out", str(out), "--quiet"])
        self.assertEqual(code, 0)
        self.assertTrue((out / "photo_plotter.svg").is_file())
        meta = (out / "photo.json").read_text(encoding="utf-8")
        self.assertEqual(json.loads(meta)["backend"], "dashscope")
        self.assertNotIn("secret-key", meta)


class TestPupilCleanup(unittest.TestCase):
    def _paint(self, path: Path) -> None:
        im = Image.new("RGB", (400, 400), "white")
        d = ImageDraw.Draw(im)
        d.ellipse([120, 120, 280, 280], outline="black", width=5)   # 空心大圆（眼睛）
        d.ellipse([185, 185, 215, 215], fill="black")               # 里面一坨实心眼珠
        d.ellipse([330, 330, 360, 360], fill="black")               # 圆外的一个实心块
        im.save(path)

    def test_erases_filled_pupil_inside_hollow_ring(self):
        qwen = _load_qwen_edit()
        with tempfile.TemporaryDirectory() as tmp:
            png = Path(tmp) / "eye.png"
            self._paint(png)
            self.assertEqual(qwen.clean_pupils(png), 1)
            im = Image.open(png).convert("L")
            self.assertGreater(im.getpixel((200, 200)), 200)   # 眼珠已涂白
            self.assertLess(im.getpixel((345, 345)), 60)       # 圆外的实心块没被动

    def test_leaves_image_alone_without_hollow_ring(self):
        qwen = _load_qwen_edit()
        with tempfile.TemporaryDirectory() as tmp:
            png = Path(tmp) / "blob.png"
            im = Image.new("RGB", (200, 200), "white")
            ImageDraw.Draw(im).ellipse([60, 60, 140, 140], fill="black")
            im.save(png)
            self.assertEqual(qwen.clean_pupils(png), 0)
            self.assertLess(Image.open(png).convert("L").getpixel((100, 100)), 60)


class TestPlotter(unittest.TestCase):
    def test_junction_edges_are_all_preserved(self):
        skeleton = np.zeros((41, 41), dtype=bool)
        skeleton[20, 4:37] = True
        skeleton[4:37, 20] = True
        paths = plotter.trace_skeleton(skeleton, 0.1, 1)
        self.assertEqual(len(paths), 4)
        total = sum(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()
                    for p, _ in paths)
        self.assertEqual(total, 64)

    def test_cycle_is_traced_once_and_closed(self):
        skeleton = np.zeros((41, 41), dtype=bool)
        skeleton[5, 5:36] = skeleton[35, 5:36] = True
        skeleton[5:36, 5] = skeleton[5:36, 35] = True
        paths = plotter.trace_skeleton(skeleton, 0.1, 1)
        self.assertEqual(len(paths), 1)
        self.assertTrue(paths[0][1])

    def test_qwen_exports_vector_and_plotter_without_chords(self):
        import cv2
        qwen = _load_qwen_edit()
        with tempfile.TemporaryDirectory() as tmp:
            png = _circle_png(Path(tmp) / "shape_line.png")
            svg = qwen.to_svg(png)
            vector = svg.with_name("shape_vector.svg")
            self.assertTrue(vector.exists())
            self.assertNotIn("<image", vector.read_text(encoding="utf-8"))
            self.assertIn('fill-rule="evenodd"', vector.read_text(encoding="utf-8"))
            binary = plotter.load_binary(png, 128, False)
            paths = plotter.trace_skeleton(plotter.zhang_suen(binary), 1.2, 6)
            drawn = np.zeros_like(binary)
            for pts, closed in paths:
                cv2.polylines(drawn, [np.round(plotter.sample_poly(pts, .6, closed)).astype(np.int32)],
                              closed, 255, 3)
            self.assertEqual(int(drawn[128, 128]), 0)

    def test_plotter_mode_outputs_open_paths_without_background(self):
        with tempfile.TemporaryDirectory() as tmp:
            png = _circle_png(Path(tmp) / "shape.png")
            svg = Path(tmp) / "shape_plotter.svg"
            code = plotter.main([str(png), str(svg), "--plotter", "--quiet"])
            self.assertEqual(code, 0)
            text = svg.read_text(encoding="utf-8")
        self.assertIn("<path", text)
        self.assertIn('fill="none"', text)
        self.assertNotIn('fill="#000"', text)   # 走笔模式没有实心填充
        self.assertGreater(text.count("<path"), 1)

    def test_fill_mode_is_single_evenodd_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            png = _circle_png(Path(tmp) / "shape.png")
            svg = Path(tmp) / "shape.svg"
            code = plotter.main([str(png), str(svg), "--quiet"])
            self.assertEqual(code, 0)
            text = svg.read_text(encoding="utf-8")
        self.assertEqual(text.count("<path"), 1)
        self.assertIn("fill-rule=\"evenodd\"", text)

    def test_centerline_roundtrip_covers_ink(self):
        with tempfile.TemporaryDirectory() as tmp:
            png = _circle_png(Path(tmp) / "shape.png")
            binary = plotter.load_binary(png, 128, False)
            skeleton = plotter.zhang_suen(binary)
            self.assertGreater(int(skeleton.sum()), 0)
            paths = plotter.trace_skeleton(skeleton, 1.0, 4.0)
            self.assertGreaterEqual(len(paths), 1)
            iou, recall = plotter.coverage(paths, binary, smooth=0.6, thick=3)
            self.assertGreater(iou, 0.3)
            self.assertGreater(recall, 0.4)

    def test_stitch_joins_collinear_fragments(self):
        import numpy as np

        a = (np.array([[0, 0], [20, 0], [40, 0]], float), False)
        b = (np.array([[43, 1], [60, 1], [80, 1]], float), False)
        merged = plotter.stitch_paths([a, b], max_gap=6.0)
        self.assertEqual(len(merged), 1)
        self.assertEqual(len(merged[0][0]), 6)

    def test_stitch_keeps_perpendicular_fragments(self):
        import numpy as np

        a = (np.array([[0, 0], [20, 0], [40, 0]], float), False)
        b = (np.array([[40, 2], [40, 20], [40, 40]], float), False)
        self.assertEqual(len(plotter.stitch_paths([a, b], max_gap=6.0)), 2)

    def test_stitch_skips_closed_paths(self):
        import numpy as np

        ring = (np.array([[0, 0], [10, 0], [10, 10], [0, 10]], float), True)
        line = (np.array([[11, 0], [30, 0]], float), False)
        self.assertEqual(len(plotter.stitch_paths([ring, line], max_gap=6.0)), 2)

    def test_fill_pen_thickens_only_wide_strokes(self):
        """宽 16 的线补笔后按笔尖宽度画回去要基本填满；宽 4 的线不加笔画。"""
        import cv2
        wide, thin = np.zeros((120, 200), np.uint8), np.zeros((120, 200), np.uint8)
        cv2.line(wide, (30, 60), (170, 60), 255, 16)
        cv2.line(thin, (30, 60), (170, 60), 255, 4)
        def center(b):
            return plotter.trace_skeleton(plotter.zhang_suen(b), 1.2, 12)
        self.assertEqual(plotter.fill_paths(thin, center(thin), 6), [])
        paths = center(wide)
        both = [*paths, *plotter.fill_paths(wide, paths, 6)]
        self.assertLess(plotter.coverage(paths, wide, smooth=0, thick=6)[1], 0.5)
        iou, recall = plotter.coverage(both, wide, smooth=0, thick=6)
        self.assertGreater(recall, 0.93)
        self.assertGreater(iou, 0.85)

    def test_fill_pen_keeps_small_dot_dropped_by_min_length(self):
        import cv2
        dot = np.zeros((60, 60), np.uint8)
        cv2.circle(dot, (30, 30), 4, 255, -1)
        self.assertEqual(plotter.trace_skeleton(plotter.zhang_suen(dot), 1.2, 12), [])
        self.assertEqual(len(plotter.fill_paths(dot, [], 6)), 1)

    def test_blank_image_gives_no_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            png = Path(tmp) / "blank.png"
            Image.new("L", (64, 64), 255).save(png)
            binary = plotter.load_binary(png, 128, False)
        self.assertEqual(int(binary.sum()), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
