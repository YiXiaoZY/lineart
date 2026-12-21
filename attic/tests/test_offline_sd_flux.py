# -*- coding: utf-8 -*-
"""离线单测：不联网、不加载任何模型、不需要 ComfyUI。

运行：
    python tests/test_offline.py
    # 或
    python -m pytest tests -q
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from lineart.config import load_config  # noqa: E402
from lineart.evaluate import evaluate_pair, structure_metrics  # noqa: E402
from lineart.imaging import SDXL_BUCKETS, fit_to_bucket, pick_bucket  # noqa: E402
from lineart.postprocess import process_file  # noqa: E402
from lineart.prompt import build_prompt, normalize_attributes, parse_json_lenient, resolve_style, strip_colors  # noqa: E402
from lineart.workflows import bucket_for, build_workflow, validate_workflow  # noqa: E402


def _cfg():
    return load_config()


# ---------------------------------------------------------------- 提示词
class TestPrompt(unittest.TestCase):
    def test_strip_colors_keeps_nouns(self):
        self.assertEqual(strip_colors("a fluffy grey tabby cat"), "a fluffy tabby cat")
        self.assertEqual(strip_colors("black and white shirt"), "and shirt")

    def test_normalize_fills_schema_and_clamps_count(self):
        attrs = normalize_attributes({"subject": "  a cat  ", "count": "99"})
        self.assertEqual(attrs["subject"], "a cat")
        self.assertEqual(attrs["count"], 8)
        self.assertEqual(attrs["pose"], "")

    def test_build_prompt_contains_subject_and_style(self):
        attrs = {"subject_type": "cat", "subject": "a grey cat", "pose": "sitting", "expression": "calm",
                 "scene": "a park with trees", "lighting": "sunset"}
        positive, negative = build_prompt(
            attrs,
            style_tokens=["lineart", "monochrome"],
            quality_tokens=["highres"],
            negative_tokens=["color", "blurry"],
            carry_over=["subject", "pose", "expression"],
            resample=["scene", "lighting"],
        )
        self.assertIn("cat", positive)
        self.assertIn("sitting", positive)
        self.assertIn("lineart", positive)
        self.assertNotIn("park", positive, "scene 应被重采样丢弃")
        self.assertIn("blurry", negative)
        self.assertIn("color", negative)

    def test_count_prefix(self):
        positive, _ = build_prompt(
            {"subject": "cat", "count": 3},
            style_tokens=[], quality_tokens=[], negative_tokens=[],
        )
        self.assertTrue(positive.startswith("3 cat"), positive)

    def test_minimal_prompt_keeps_pose_without_fur_details(self):
        positive, _ = build_prompt(
            {"subject_type": "cat", "subject": "fluffy striped tabby cat", "pose": "lying down",
             "framing": "close-up", "notes": "dense fur texture"},
            style_tokens=["simple black outlines"], quality_tokens=[], negative_tokens=[],
            simplify_details=True,
        )
        self.assertIn("cat", positive)
        self.assertIn("lying down", positive)
        self.assertIn("close-up", positive)
        self.assertNotIn("fur", positive)
        self.assertNotIn("striped", positive)


class TestJsonParse(unittest.TestCase):
    def test_json_fence(self):
        text = '```json\n{"subject": "a cat"}\n```'
        self.assertEqual(parse_json_lenient(text)["subject"], "a cat")

    def test_trailing_prose(self):
        text = 'Here you go: {"subject": "a dog", "notes": "hi {x}"} hope it helps'
        self.assertEqual(parse_json_lenient(text)["notes"], "hi {x}")

    def test_garbage_raises(self):
        with self.assertRaises(ValueError):
            parse_json_lenient("no json here")


# ---------------------------------------------------------------- 图像
class TestImaging(unittest.TestCase):
    def test_pick_bucket_square(self):
        self.assertEqual(pick_bucket(1000, 1000, SDXL_BUCKETS), (1024, 1024))

    def test_pick_bucket_landscape(self):
        w, h = pick_bucket(1920, 1080, SDXL_BUCKETS)
        self.assertGreater(w, h)

    def test_fit_keeps_aspect(self):
        img = Image.new("RGB", (400, 200), "white")
        out = fit_to_bucket(img, (512, 512))
        self.assertEqual(out.size, (512, 512))
        arr = np.array(out)
        # 上下应被填充为纯白：内容只占中间一条
        self.assertTrue((arr[0, :, :] == 255).all())
        self.assertTrue((arr[-1, :, :] == 255).all())


# ---------------------------------------------------------------- 工作流
class TestWorkflow(unittest.TestCase):
    def _build(self, cfg, control_name="control.png"):
        cfg = cfg.with_overrides(generate__use_controlnet=True)
        return build_workflow(
            cfg,
            positive="a cat, lineart",
            negative="color",
            image_name="input/cat.png",
            width=512,
            height=512,
            seed=42,
            control_name=control_name,
        )

    def test_sd15_graph_valid(self):
        graph = self._build(_cfg().with_overrides(generate__profile="sd15"))
        self.assertEqual(validate_workflow(graph), [])
        self.assertEqual(graph["11"]["inputs"]["seed"], 42)
        self.assertEqual(graph["9"]["inputs"]["control_net"], ["7", 0], "sd15 不需要 union 节点")
        self.assertEqual(graph["5"]["class_type"], "LoadImage")

    def test_default_flux_edits_source_without_controlnet(self):
        graph = build_workflow(_cfg(), "", "", "input/portrait.png", 0, 0, 42)
        self.assertEqual(validate_workflow(graph), [])
        self.assertEqual(graph["1"]["inputs"]["image"], "input/portrait.png")
        self.assertEqual(graph["10"]["inputs"]["latent"], ["9", 0])
        self.assertIn("flux-2-klein-4b", graph["4"]["inputs"]["unet_name"])
        self.assertNotIn("ControlNetLoader", {node["class_type"] for node in graph.values()})

    def test_prompt_reconstruction_does_not_require_reference_or_control_model(self):
        cfg = _cfg().with_overrides(generate__profile="sd15", generate__use_controlnet=False,
                                   generate__profiles__sd15__controlnet="")
        graph = build_workflow(cfg, "cartoon cat", "shading", "", 512, 512, 42)
        self.assertEqual(validate_workflow(graph), [])
        self.assertFalse(any(n["class_type"] in {"LoadImage", "ControlNetLoader", "ControlNetApplyAdvanced"}
                             for n in graph.values()))
        self.assertEqual(graph["11"]["inputs"]["positive"], ["3", 0])

    def test_sdxl_union_inserts_type_node(self):
        cfg = _cfg().with_overrides(generate__profile="sdxl")
        graph = self._build(cfg)
        self.assertEqual(validate_workflow(graph), [])
        self.assertIn("8", graph)
        self.assertEqual(graph["8"]["class_type"], "SetUnionControlNetType")
        self.assertEqual(graph["8"]["inputs"]["type"], "lineart")
        self.assertEqual(graph["9"]["inputs"]["control_net"], ["8", 0])

    def test_no_control_name_uses_preprocessor(self):
        graph = self._build(_cfg().with_overrides(generate__profile="sd15"), control_name=None)
        self.assertIn("6", graph)
        self.assertEqual(graph["6"]["class_type"], "LineArtPreprocessor")
        self.assertEqual(validate_workflow(graph), [])

    def test_missing_model_raises(self):
        cfg = _cfg().with_overrides(generate__profile="sd15", generate__profiles__sd15__base_model="")
        with self.assertRaises(ValueError):
            self._build(cfg)


# ---------------------------------------------------------------- 后处理
class TestPostprocess(unittest.TestCase):
    def test_remove_small_components(self):
        from lineart.postprocess import remove_small_components
        arr = np.full((20, 20), 255, dtype=np.uint8)
        arr[2, 2] = 0
        arr[10:14, 10:14] = 0
        out = remove_small_components(arr, 5)
        self.assertEqual(int(out[2, 2]), 255)
        self.assertEqual(int(out[11, 11]), 0)

    def test_binarize_and_metrics(self):
        img = Image.new("RGB", (256, 256), "white")
        draw = ImageDraw.Draw(img)
        draw.rectangle((64, 64, 192, 192), outline="black", width=3)
        draw.line((64, 64, 192, 192), fill="black", width=2)

        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "raw.png"
            out = Path(tmp) / "out.png"
            img.save(raw)
            stats = process_file(raw, out, _cfg())
            self.assertTrue(out.exists())

            arr = np.array(Image.open(out).convert("L"))
            self.assertTrue(set(np.unique(arr)).issubset({0, 255}), "输出必须二值")
            self.assertGreater(stats["white_ratio"], 0.7)
            self.assertLess(stats["white_ratio"], 1.0)


# ---------------------------------------------------------------- 质检
class TestEvaluate(unittest.TestCase):
    def test_identical_images_f1_one(self):
        arr = np.full((64, 64), 255, dtype=np.uint8)
        arr[30:34, 10:54] = 0
        metrics = structure_metrics(arr, arr.copy(), dilate=3)
        self.assertAlmostEqual(metrics["recall"], 1.0, places=3)
        self.assertAlmostEqual(metrics["precision"], 1.0, places=3)
        self.assertAlmostEqual(metrics["f1"], 1.0, places=3)

    def test_evaluate_pair_ok(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "images"
            root.mkdir()
            img = Image.new("L", (128, 128), 255)
            draw = ImageDraw.Draw(img)
            draw.line((10, 64, 118, 64), fill=0, width=3)
            src = Path(tmp) / "src.png"
            out = root / "job1.png"
            img.save(src)
            img.save(out)
            row = evaluate_pair(src, out, src, _cfg(), compute_semantic=False)
            self.assertIn("ok", row)
            self.assertEqual(row["line_purity"], 0.0, "纯黑白像素应零不纯")


# ---------------------------------------------------------------- 配置
class TestConfig(unittest.TestCase):
    def test_defaults_and_dotted_access(self):
        cfg = _cfg()
        self.assertEqual(cfg.get("generate.profile"), "flux_klein")
        self.assertEqual(cfg.get("不存在的键", "fallback"), "fallback")
        self.assertTrue(cfg.work_dir.name == "work")
        self.assertEqual(cfg.section("prompt")["strip_colors"], True)

    def test_with_overrides(self):
        cfg = _cfg().with_overrides(generate__profile="sdxl", generate__comfy__timeout_s=10)
        self.assertEqual(cfg.get("generate.profile"), "sdxl")
        self.assertEqual(cfg.get("generate.comfy.timeout_s"), 10)
        self.assertEqual(cfg.get("generate.comfy.base_url"), "http://127.0.0.1:8188")

    def test_env_expansion(self):
        import os

        os.environ["LINEART_TEST_DIR"] = "C:/tmp/lineart_test"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "c.yaml"
            path.write_text("project:\n  work_dir: ${LINEART_TEST_DIR}/work\n", encoding="utf-8")
            cfg = load_config(path)
            self.assertEqual(str(cfg.work_dir), "C:\\tmp\\lineart_test\\work")

    def test_require_raises(self):
        with self.assertRaises(KeyError):
            _cfg().require("nope.nothing")


class TestStylePreset(unittest.TestCase):
    """style_preset / framing / tag 去重 —— 换画风与控构图的开关。"""

    def _cfg(self, data: dict):
        from lineart.config import Config

        return Config(data)

    def test_preset_overrides_top_level_tokens(self):
        cfg = self._cfg(
            {
                "prompt": {
                    "style_preset": "ghibli_lineart",
                    "style_tokens": ["lineart"],
                    "quality_tokens": ["highres"],
                    "negative_tokens": ["blurry"],
                    "presets": {"ghibli_lineart": {"style_tokens": ["studio ghibli style"], "negative_tokens": ["color"]}},
                }
            }
        )
        style = resolve_style(cfg)
        self.assertEqual(style["name"], "ghibli_lineart")
        self.assertEqual(style["style_tokens"], ["studio ghibli style"], "预设应覆盖顶层")
        self.assertEqual(style["negative_tokens"], ["color"])
        self.assertEqual(style["quality_tokens"], ["highres"], "预设缺的键回落到顶层")

    def test_preset_empty_falls_back(self):
        cfg = self._cfg({"prompt": {"style_preset": "", "style_tokens": ["lineart"], "presets": {}}})
        self.assertEqual(resolve_style(cfg)["style_tokens"], ["lineart"])

    def test_preset_can_clear_inherited_tokens(self):
        cfg = self._cfg({"prompt": {"style_preset": "simple", "quality_tokens": ["detailed"],
                                    "presets": {"simple": {"quality_tokens": []}}}})
        self.assertEqual(resolve_style(cfg)["quality_tokens"], [])

    def test_framing_sits_between_subject_and_pose(self):
        positive, _ = build_prompt(
            {"subject": "tabby cat", "framing": "close-up", "pose": "sitting"},
            style_tokens=[], quality_tokens=[], negative_tokens=[],
            carry_over=["subject", "framing", "pose"],
        )
        self.assertIn("close-up", positive)
        self.assertLess(positive.index("tabby cat"), positive.index("close-up"))
        self.assertLess(positive.index("close-up"), positive.index("sitting"))

    def test_dedupe_drops_repeated_tag(self):
        positive, _ = build_prompt(
            {"subject": "tabby cat", "pose": "sitting"},
            style_tokens=["monochrome", "Monochrome"], quality_tokens=["tabby cat"], negative_tokens=[],
            carry_over=["subject", "pose"],
        )
        self.assertEqual(positive.lower().count("tabby cat"), 1, positive)
        self.assertEqual(positive.lower().count("monochrome"), 1, positive)


class TestRouting(unittest.TestCase):
    def test_human_and_cat_use_separate_prompt_and_generation(self):
        from lineart.routing import route_config
        from lineart.cli import load_prompt_bundle

        with tempfile.TemporaryDirectory() as tmp:
            for kind, expected in [("woman", "human"), ("cat", "cat")]:
                job = Path(tmp) / kind
                job.mkdir()
                attrs = {"subject_type": kind, "subject": kind, "pose": "head tilted"}
                (job / "attributes.json").write_text(json.dumps(attrs), encoding="utf-8")
                bundle = load_prompt_bundle(_cfg(), job)
                route, cfg = route_config(_cfg(), attrs)
                self.assertEqual(route, expected)
                self.assertEqual(bundle["route"], expected)
                self.assertIn("head tilted", bundle["positive"])
                if route == "human":
                    self.assertIn("kawaii chibi shoujo cartoon", bundle["positive"])
                    self.assertIn("hair outline with white interior", bundle["positive"])
                    self.assertTrue(bundle["positive"].startswith("arsmjstyle, "))
                    self.assertNotIn("dot eyes", bundle["positive"])
                    self.assertEqual(cfg.get("generate.profiles.sd15.controlnet_strength"), 0.5)
                else:
                    self.assertNotIn("dot eyes", bundle["positive"])
                    self.assertEqual(cfg.get("generate.profiles.sd15.controlnet_strength"), 0.65)
                    self.assertEqual(cfg.get("generate.profile"), "flux_klein")

    def test_generic_animal_can_resolve_cat_and_unknown_falls_back(self):
        from lineart.routing import route_config
        self.assertEqual(route_config(_cfg(), {"subject_type": "animal", "subject": "tabby cat"})[0], "cat")
        self.assertEqual(route_config(_cfg(), {"subject_type": "object", "subject": "car"})[0], "default")
        self.assertEqual(route_config(_cfg(), {"subject_type": "human", "subject": "woman with cat"})[0], "human")


class TestPipeline(unittest.TestCase):
    def test_run_limits_jobs_to_current_input_and_stops_on_failure(self):
        from lineart import cli

        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "new.png"
            Image.new("RGB", (32, 32), "white").save(source)
            cfg = _cfg().with_overrides(
                generate__profile="sd15",
                project__work_dir=str(Path(tmp) / "work"),
                project__out_dir=str(Path(tmp) / "out"),
            )
            old = cfg.work_dir / "old"
            old.mkdir(parents=True)
            Image.new("RGB", (32, 32), "white").save(old / "src.png")
            args = cli.build_parser().parse_args(["run", "--input", str(source)])
            seen = []

            def fail_extract(current_cfg, args):
                seen.extend(j.name for j in cli.find_jobs(current_cfg))
                return 1

            with patch.object(cli, "cmd_extract", new=fail_extract), patch.object(cli, "cmd_control") as control:
                self.assertEqual(cli.cmd_run(cfg, args), 1)
                control.assert_not_called()
            self.assertEqual(seen, ["new"])

    def test_crop_disabled_ignores_cached_crop(self):
        from lineart.cli import generation_source

        with tempfile.TemporaryDirectory() as tmp:
            job = Path(tmp)
            (job / "subject.png").touch()
            cfg = _cfg().with_overrides(project__crop_subject=False)
            self.assertEqual(generation_source(cfg, job), job / "src.png")

    def test_seed_is_stable_across_python_processes(self):
        import os
        import subprocess

        code = "from lineart.cli import _seed_for; from lineart.config import load_config; from pathlib import Path; print(_seed_for(load_config(), Path('OIP')))"
        seeds = [subprocess.check_output([sys.executable, "-c", code], env={**os.environ, "PYTHONPATH": str(SRC), "PYTHONHASHSEED": seed}).strip()
                 for seed in ("1", "2")]
        self.assertEqual(seeds[0], seeds[1])


class TestRunDirs(unittest.TestCase):
    """out/ 每次运行一个带时间戳的目录，历史批次互不覆盖。"""

    def _cfg(self, tmp: str):
        return _cfg().with_overrides(project__out_dir=str(Path(tmp) / "out"))

    def test_new_run_dir_is_timestamped(self):
        from lineart import cli

        with tempfile.TemporaryDirectory() as tmp:
            run = cli._new_run_dir(self._cfg(tmp))
            self.assertTrue(run.is_dir())
            self.assertRegex(run.name, r"^\d{8}-\d{6}$")

    def test_same_second_gets_suffix(self):
        from datetime import datetime as real_datetime

        from lineart import cli

        with tempfile.TemporaryDirectory() as tmp:
            cfg = self._cfg(tmp)
            with patch.object(cli, "datetime") as fake:
                fake.now.return_value = real_datetime(2026, 11, 24, 14, 31, 34)
                first = cli._new_run_dir(cfg)
                second = cli._new_run_dir(cfg)
            self.assertEqual(first.name, "20261124-143134")
            self.assertEqual(second.name, "20261124-143134_2")

    def test_named_run_is_reused_and_remains_latest(self):
        from lineart import cli

        with tempfile.TemporaryDirectory() as tmp:
            cfg = self._cfg(tmp)
            named = cli.resolve_run_dir(cfg, cli.build_parser().parse_args(["postprocess", "--run-name", "try 1"]))
            self.assertEqual(named.name, "try_1")
            self.assertEqual(cli.latest_run_dir(cfg), named)
            self.assertEqual(cli.resolve_run_dir(cfg, cli.build_parser().parse_args(["eval"])), named)

    def test_postprocess_and_eval_write_into_run_dir(self):
        from lineart import cli

        with tempfile.TemporaryDirectory() as tmp:
            cfg = _cfg().with_overrides(
                project__work_dir=str(Path(tmp) / "work"),
                project__out_dir=str(Path(tmp) / "out"),
            )
            job = cfg.work_dir / "OIP"
            job.mkdir(parents=True)
            Image.new("RGB", (32, 32), "white").save(job / "src.png")
            raw = Image.new("L", (32, 32), 255)
            ImageDraw.Draw(raw).line((4, 4, 28, 28), fill=0, width=2)
            raw.save(job / "raw.png")

            self.assertEqual(cli.cmd_postprocess(cfg, cli.build_parser().parse_args(["postprocess"])), 0)
            run_dir = cli.latest_run_dir(cfg)
            self.assertIsNotNone(run_dir)
            self.assertTrue((run_dir / "images" / "OIP.png").exists())
            self.assertTrue((run_dir / "images" / "OIP_plotter.svg").exists())

            cli.cmd_eval(cfg, cli.build_parser().parse_args(["eval"]))
            self.assertTrue((run_dir / "report.csv").exists())


class TestControlStretch(unittest.TestCase):
    def test_stretch_makes_faint_lines_darker(self):

        from lineart.control import _stretch_lines

        gray = np.full((32, 32), 254, dtype=np.uint8)
        gray[10:12, :] = 120  # 很淡的两条线
        out = _stretch_lines(gray)
        self.assertLess(int(out.min()), 40, "最暗的线应被拉到接近 0")
        self.assertGreaterEqual(int(out.max()), 200)

    def test_stretch_keeps_blank_image(self):
        from lineart.control import _stretch_lines

        gray = np.full((8, 8), 255, dtype=np.uint8)
        self.assertEqual(int(_stretch_lines(gray).min()), 255)

    def test_anime2sketch_missing_repo_raises(self):
        from lineart.config import Config
        from lineart.control import anime2sketch_lineart

        cfg = Config({"control": {"anime2sketch": {"repo": "C:/definitely/not/here"}}})
        with self.assertRaises(FileNotFoundError):
            anime2sketch_lineart(Path("whatever.png"), cfg)


# ---------------------------------------------------------------- Qwen 编辑指令
def _load_qwen_edit():
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "scripts" / "qwen_edit.py"
    spec = importlib.util.spec_from_file_location("qwen_edit_mod", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestQwenInstruction(unittest.TestCase):
    """qwen_edit.py 的提示词要和 SD 线共用 configs/lineart.yaml 的风格预设。"""

    @classmethod
    def setUpClass(cls):
        cls.qe = _load_qwen_edit()
        cls.cfg = cls.qe.load_config(cls.qe.DEFAULT_CONFIG)

    def test_reads_style_from_lineart_yaml(self):
        text, meta = self.qe.build_instruction(self.cfg)
        self.assertEqual(meta["style"], "cute_coloring_page")
        self.assertIn("简笔画卡通", text)
        self.assertIn("minimal line art", text)
        self.assertIn("few lines", text)
        self.assertNotIn("coloring book", text)
        self.assertIn("纯白背景", text)
        self.assertNotIn("VARPJ1", text)      # skip_tags 生效
        self.assertNotIn(":1.4)", text)       # 权重写法转成自然语言

    def test_style_override(self):
        text, meta = self.qe.build_instruction(self.cfg, style_override="pencil_sketch")
        self.assertEqual(meta["style"], "pencil_sketch")
        self.assertIn("铅笔速写", text)
        self.assertIn("pencil sketch", text)

    def test_attrs_subject_fills_in(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "attributes.json"
            path.write_text(json.dumps({"subject": "a fluffy tabby cat"}), encoding="utf-8")
            text, meta = self.qe.build_instruction(self.cfg, attrs_path=path)
        self.assertEqual(meta["subject"], "a fluffy tabby cat")
        self.assertIn("a fluffy tabby cat", text)

    def test_follows_lineart_yaml_style_preset(self):
        cfg = self.qe.load_config(self.qe.DEFAULT_CONFIG)
        with tempfile.TemporaryDirectory() as tmp:
            styles = Path(tmp) / "lineart.yaml"
            styles.write_text("prompt:\n  style_preset: pencil_sketch\n", encoding="utf-8")
            cfg["prompt"]["styles"] = str(styles)
            text, meta = self.qe.build_instruction(cfg)
        self.assertEqual(meta["style"], "pencil_sketch")
        self.assertIn("铅笔速写", text)

if __name__ == "__main__":
    unittest.main(verbosity=2)
