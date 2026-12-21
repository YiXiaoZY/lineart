#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Qwen-Image-Edit-2511（FP8）：给图 + 一句指令 -> 简笔画，默认顺手出一张走笔 SVG。

整个项目就这一条生成线路：不读 work/、不跑提词模型、不碰 SD/FLUX，
只调 ComfyUI 的 /prompt 接口，结果落到 out/<日期-时间>/qwen_edit/。
提示词和风格预设全在 configs/qwen_edit.yaml。

用法：
    python scripts/qwen_edit.py 输入.png                  # 默认风格（Q 版简笔画）
    python scripts/qwen_edit.py 输入.png --style pencil_sketch
    python scripts/qwen_edit.py 输入.png -p "换成蓝色毛衣" --seed 42
    python scripts/qwen_edit.py 输入.png --ref 沙发.png -p "把猫放到沙发上"
    python scripts/qwen_edit.py 输入.png --no-svg         # 只要 PNG，不转 SVG
    python scripts/qwen_edit.py --doctor                  # 查模型文件/磁盘/ComfyUI
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml
from PIL import Image

try:  # Windows 控制台默认 GBK，中文日志容易乱码
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:  # noqa: BLE001
    pass

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lineart.comfy import ComfyClient, ComfyError  # noqa: E402

DEFAULT_CONFIG = ROOT / "configs" / "qwen_edit.yaml"
FALLBACK = {
    "comfy": {"base_url": "http://127.0.0.1:8188", "timeout_s": 1800},
    "comfy_path": str(Path.home() / "Documents" / "ComfyUI"),
    "models": {
        "unet": "qwen_image_edit_2511_fp8mixed.safetensors",
        "clip": "qwen_2.5_vl_7b_fp8_scaled.safetensors",
        "clip_type": "qwen_image",
        "vae": "qwen_image_vae.safetensors",
        "lightning_lora": "Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors",
    },
    "sampling": {
        "use_lightning": True,
        "steps": 4,
        "cfg": 1.0,
        "sampler": "euler",
        "scheduler": "simple",
        "shift": 3.1,
        "denoise": 1.0,
        "megapixels": 1.0,
        "seed": 0,
    },
    "output": {"dir": "out", "svg": True, "binarize_threshold": 160,
               "hollow_solid": True, "hollow_min_area": 2500},
    "prompt": {
        "style": "cute_coloring_page",
        "template": (
            "把图1重画成{style}：{subject}。"
            "只画最关键的几根线——外轮廓、眼睛、嘴，别的细节全部省略。"
            "线要细、粗细均匀，不要粗线、不要黑块、不要阴影，不要碎线和杂点。"
            "不要纹理、条纹、发丝、衣褶、背景杂物，轮廓内部全部留白。"
            "纯白背景，黑色细线，线条越少越好。"
        ),
        "append_style_tags": True,
        "max_style_tags": 5,
        "presets": {
            "cute_coloring_page": {"label": "简笔画卡通", "style_tokens": [
                "minimal line art", "white background", "few lines", "simple cartoon"]},
        },
    },
}

# 没有 label 时的中文兜底
STYLE_LABELS = {
    "cute_coloring_page": "简笔画卡通",
    "ghibli_lineart": "吉卜力风格线稿",
    "clean_anime_lineart": "日系动画线稿",
    "pencil_sketch": "铅笔速写",
}

# ComfyUI 里各文件该待的目录
MODEL_DIRS = {
    "unet": "diffusion_models",
    "clip": "text_encoders",
    "vae": "vae",
    "lightning_lora": "loras",
}


def _deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(path: Path) -> dict:
    data = {}
    if path.exists():
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return _deep_merge(FALLBACK, data)


def gb(num_bytes: float) -> str:
    return f"{num_bytes / 1024 ** 3:.2f} GiB"


# ------------------------------------------------------------ 提示词（全部来自本配置）
def load_style(cfg: dict, name: str = "") -> dict:
    """从 configs/qwen_edit.yaml 的 prompt.presets 取风格；name 为空时用 prompt.style。"""
    section = cfg.get("prompt") or {}
    presets = section.get("presets") or {}
    preset_name = (name or str(section.get("style") or "")).strip()
    if preset_name and preset_name not in presets:
        raise ValueError(
            f"没有叫 {preset_name!r} 的风格，可选：{', '.join(presets) or '（配置里没写 presets）'}"
        )
    preset = presets.get(preset_name) or {}
    label = str(preset.get("label") or STYLE_LABELS.get(preset_name) or preset_name or "简笔画")
    return {
        "name": preset_name,
        "label": label,
        "style_tokens": [str(t) for t in (preset.get("style_tokens") or [])],
        "quality_tokens": [str(t) for t in (preset.get("quality_tokens") or [])],
        "extra_positive": str(preset.get("extra_positive") or ""),
    }


_WEIGHT_RE = re.compile(r"^\((?P<text>.+?):\s*\d+(?:\.\d+)?\)$")


def _clean_tag(tag: str) -> str:
    """把 SD 的权重写法 "(coloring book lineart:1.4)" 转成自然语言 "coloring book lineart"。"""
    text = str(tag).strip()
    m = _WEIGHT_RE.match(text)
    if m:
        text = m.group("text").strip()
    return text


def subject_from_attrs(path: Path | None) -> str:
    """从 work/<job>/attributes.json 取主体描述（没有就留空）。"""
    if not path:
        return ""
    try:
        attrs = json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return ""
    for key in ("subject", "subject_type"):
        value = str(attrs.get(key) or "").strip()
        if value:
            return value
    return ""


def describe_subject(image: Path, cfg: dict, *, refresh: bool = False) -> tuple[str, dict]:
    """先看图抽关键词（缓存到 work/describe/<stem>.json），返回 (主体描述, 属性)。"""
    section = cfg.get("describe") or {}
    cache_dir = Path(section.get("cache_dir") or "work/describe")
    if not cache_dir.is_absolute():
        cache_dir = ROOT / cache_dir
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache = cache_dir / f"{image.stem}.json"
    model_dir = Path(section.get("model") or "") if section.get("model") else None
    from lineart.describe import DEFAULT_MODEL, describe_image, subject_text

    quiet = bool(section.get("quiet", False))
    if cache.exists() and not refresh:
        try:
            attrs = json.loads(cache.read_text(encoding="utf-8"))
            subject = subject_text(attrs)
            _log_keywords(attrs, subject, cache, quiet, cached=True)
            return subject, attrs
        except (OSError, ValueError):  # 缓存坏了就重抽
            pass
    if not quiet:
        print(f"[qwen] 看图抽关键词（{image.name}）…", flush=True)
    attrs = describe_image(image, model_dir=model_dir or DEFAULT_MODEL)
    cache.write_text(json.dumps(attrs, ensure_ascii=False, indent=2), encoding="utf-8")
    subject = subject_text(attrs)
    _log_keywords(attrs, subject, cache, quiet, cached=False)
    return subject, attrs


def _log_keywords(attrs: dict, subject: str, cache: Path, quiet: bool,
                  *, cached: bool) -> None:
    """把抽出来的关键词明确打出来——不然缓存命中时用户会以为没抽。"""
    if quiet:
        return
    where = "缓存" if cached else "刚抽"
    print(f"[qwen] 主体关键词 {subject}")
    feats = [str(x) for x in (attrs.get("features") or []) if str(x).strip()]
    if feats:
        print(f"[qwen] 特征     {'、'.join(feats)[:100]}")
    print(f"[qwen] 关键词来源 {cache}（{where}）")


def build_instruction(cfg: dict, *, style_override: str = "",
                      attrs_path: Path | None = None,
                      subject_override: str = "") -> tuple[str, dict]:
    """拼出编辑指令：中文骨架 + 风格词都来自 configs/qwen_edit.yaml。"""
    section = cfg.get("prompt") or {}
    style = load_style(cfg, style_override)
    subject = (subject_override or subject_from_attrs(attrs_path) or "主体")
    subject_skip = [str(x).lower() for x in (section.get("subject_skip_words") or [])]
    if subject_skip and subject != "主体":
        # 只删掉冲突的词（striped），不要把整段主体描述丢掉
        kept = []
        for part in str(subject).split(","):
            words = [w for w in part.split()
                     if not any(s in w.lower() for s in subject_skip)]
            if words:
                kept.append(" ".join(words))
        subject = ", ".join(kept) or "主体"

    skip = [str(x).lower() for x in (section.get("skip_tags") or [])]
    raw_tags = [t for t in (*style["style_tokens"], *style["quality_tokens"]) if t]
    if style["extra_positive"]:
        raw_tags.append(style["extra_positive"])
    tags = []
    for tag in raw_tags:
        cleaned = _clean_tag(tag)
        if not cleaned or len(cleaned) > 48:
            continue
        if any(word in cleaned.lower() for word in skip):
            continue
        if cleaned not in tags:
            tags.append(cleaned)
    tags = tags[: int(section.get("max_style_tags", 8) or 8)]

    template = str(section.get("template") or "").strip() or (
        "把图1重画成{style}：{subject}，线条尽量少，只保留主体和神态，"
        "纯白背景，黑色干净线条，不涂色、不加阴影、不画灰底。"
    )
    text = (template.replace("{subject}", subject)
                    .replace("{style}", style["label"])
                    .replace("{style_name}", style["name"])
                    .replace("{tags}", "、".join(tags)))
    if section.get("append_style_tags", True) and tags:
        text = f"{text.rstrip('。')}。画面要求：{', '.join(tags)}。"

    text = re.sub(r"\s*([，。：、；])\s*", r"\1", text)
    text = re.sub(r"[ \t]{2,}", " ", text).strip()
    meta = {
        "config": str(DEFAULT_CONFIG),
        "style": style["name"],
        "label": style["label"],
        "subject": subject,
        "style_tags": tags,
    }
    return text, meta


# ---------------------------------------------------------------- 工作流
def build_graph(cfg: dict, images: list[str], prompt: str, *, seed: int,
                steps: int, cfg_scale: float, use_lightning: bool,
                megapixels: float) -> dict:
    """拼 ComfyUI API 格式的工作流（节点 id 固定，方便对着改）。"""
    m, s = cfg["models"], cfg["sampling"]

    graph: dict = {
        "1": {"class_type": "UNETLoader",
              "inputs": {"unet_name": m["unet"], "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader",
              "inputs": {"clip_name": m["clip"], "type": m.get("clip_type", "qwen_image")}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": m["vae"]}},
    }

    # 每张输入图一个 LoadImage + 缩放到约 1MP
    image_slots: list[list] = []
    for idx, name in enumerate(images):
        load_id = f"1{idx}0"
        scale_id = f"1{idx}1"
        graph[load_id] = {"class_type": "LoadImage", "inputs": {"image": name}}
        graph[scale_id] = {
            "class_type": "ImageScaleToTotalPixels",
            "inputs": {"image": [load_id, 0], "upscale_method": "lanczos",
                       "megapixels": megapixels, "resolution_steps": 8},
        }
        image_slots.append([scale_id, 0])

    model_ref = ["1", 0]
    if use_lightning:
        graph["6"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"model": model_ref, "lora_name": m["lightning_lora"],
                       "strength_model": 1.0},
        }
        model_ref = ["6", 0]

    graph["7"] = {"class_type": "ModelSamplingAuraFlow",
                  "inputs": {"model": model_ref, "shift": float(s.get("shift", 3.1))}}

    cond_inputs: dict = {"clip": ["2", 0], "prompt": prompt, "vae": ["3", 0]}
    for idx, ref in enumerate(image_slots[:3]):
        cond_inputs[f"image{idx + 1}"] = ref
    graph["8"] = {"class_type": "TextEncodeQwenImageEditPlus", "inputs": cond_inputs}

    graph["9"] = {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["8", 0]}}
    graph["10"] = {"class_type": "VAEEncode",
                   "inputs": {"pixels": image_slots[0], "vae": ["3", 0]}}
    graph["11"] = {
        "class_type": "KSampler",
        "inputs": {
            "model": ["7", 0], "seed": int(seed), "steps": int(steps),
            "cfg": float(cfg_scale),
            "sampler_name": s.get("sampler", "euler"),
            "scheduler": s.get("scheduler", "simple"),
            "positive": ["8", 0], "negative": ["9", 0],
            "latent_image": ["10", 0],
            "denoise": float(s.get("denoise", 1.0)),
        },
    }
    graph["12"] = {"class_type": "VAEDecode", "inputs": {"samples": ["11", 0], "vae": ["3", 0]}}
    graph["13"] = {"class_type": "SaveImage",
                   "inputs": {"images": ["12", 0], "filename_prefix": "qwen_edit"}}
    return graph


def validate_graph(client: ComfyClient, graph: dict) -> list[str]:
    """拿 /object_info 校验节点名和必填输入，返回问题列表（空 = 通过）。"""
    info = client._session.get(client._url("/object_info"), timeout=120).json()
    problems: list[str] = []
    for node_id, node in graph.items():
        ctype = node["class_type"]
        if ctype not in info:
            problems.append(f"节点 {node_id}: ComfyUI 里没有 {ctype}（版本太老？）")
            continue
        spec = info[ctype]["input"]
        required = [k for k, v in (spec.get("required") or {}).items()]
        optional = set((spec.get("optional") or {}).keys())
        given = set(node["inputs"].keys())
        missing = [k for k in required if k not in given]
        if missing:
            problems.append(f"节点 {node_id}({ctype}): 缺必填输入 {missing}")
        unknown = given - set(required) - optional
        if unknown:
            problems.append(f"节点 {node_id}({ctype}): 多了未知输入 {sorted(unknown)}")
    return problems


# ---------------------------------------------------------------- doctor
def doctor(cfg: dict) -> int:
    comfy = Path(cfg["comfy_path"]).expanduser()
    print(f"ComfyUI 目录: {comfy}  {'OK' if comfy.exists() else '不存在！'}")
    print(f"{'文件':<58}{'位置':<18}{'大小':>12}  状态")
    files_ok = True
    total = 0
    for key, sub in MODEL_DIRS.items():
        name = cfg["models"].get(key)
        if not name:
            continue
        path = comfy / "models" / sub / name
        exists = path.exists()
        size = path.stat().st_size if exists else 0
        total += size
        files_ok = files_ok and exists
        size_txt = gb(size) if exists else "-"
        print(f"{name:<60}{'  models/' + sub:<26}{size_txt:>12}  {'OK' if exists else '缺失'}")
    print(f"合计已下载: {gb(total)}")
    free = shutil.disk_usage(comfy).free
    print(f"安装盘剩余: {gb(free)}")
    online = True
    try:
        client = ComfyClient(cfg["comfy"]["base_url"])
        stats = client.ping()
        vram = stats.get("devices", [{}])[0]
        print(f"ComfyUI 在线: {stats.get('system', {}).get('comfyui_version', '?')} | "
              f"显存 {vram.get('vram_total', 0) / 1024 ** 3:.1f} GiB "
              f"空闲 {vram.get('vram_free', 0) / 1024 ** 3:.1f} GiB")
    except ComfyError as exc:
        print(f"ComfyUI 不在线: {exc}")
        online = False
    if not files_ok:
        print("\n还有文件没下载完，命令见 docs/qwen_edit_2511.md 第 2 步。")
    if not online:
        print(f"\nComfyUI 接口没开：另开一个窗口跑  .\\scripts\\comfy_qwen.ps1  "
              f"（或 {cfg['comfy']['base_url']} 对应的 main.py），"
              f"等它打印出 http://127.0.0.1:8188 再重试。")
    return 0 if (files_ok and online) else 1


# ---------------------------------------------------------------- 后处理：二值化 + SVG
def binarize(png: Path, threshold: int) -> Path:
    """提取黑色墨线，过滤彩色填充；原始 PNG 不变，返回 <stem>_line.png。"""
    import numpy as np

    out = png.with_name(f"{png.stem}_line.png")
    with Image.open(png) as im:
        # 用最亮通道过滤彩色区域，避免灰度阈值把粉色、黄色等填充转成黑块。
        rgb = np.asarray(im.convert("RGBA"), dtype=np.float32)
        alpha = rgb[:, :, 3:4] / 255.0
        color = rgb[:, :, :3] * alpha + 255.0 * (1.0 - alpha)
        brightest = color.max(axis=2)
        chroma = brightest - color.min(axis=2)
        # 深蓝裙子等深色填充也应过滤；保留接近中性的黑色笔画。
        ink = (brightest <= threshold) & ((brightest <= 32) | (chroma <= brightest * 0.10 + 2))
        bw = np.where(ink, 0, 255).astype(np.uint8)
        Image.fromarray(bw).convert("1").save(out)
    return out


def clean_pupils(png: Path) -> int:
    """把「眼白圆圈里那一坨实心黑眼珠」擦成纯白，返回擦掉的眼珠个数。

    模型经常把眼睛画成「大圆圈 + 里面一个实心黑点」，提示词改不动，索性在像素层
    确定性地处理：找空心大圆圈（眼睛），凡完全落在圆内、又足够实心的连通块一律涂白。
    """
    import cv2
    import numpy as np

    img = cv2.imread(str(png), cv2.IMREAD_COLOR)
    if img is None:
        return 0
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ink = (gray < 128).astype(np.uint8)
    count, lab, stats, _ = cv2.connectedComponentsWithStats(ink, 8)

    rings = []
    for i in range(1, count):
        x, y, w, h, area = stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP], \
            stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT], stats[i, cv2.CC_STAT_AREA]
        if not (80 <= w <= 400 and 80 <= h <= 400) or not 0.7 <= w / h <= 1.45:
            continue
        mask = (lab == i).astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filled = np.zeros_like(mask)
        cv2.drawContours(filled, contours, -1, 1, -1)
        hole = int(filled.sum() - area)
        if hole > 0 and hole >= 0.45 * filled.sum():
            rings.append((x, y, w, h, hole))
    if not rings:
        return 0

    erased = 0
    for i in range(1, count):
        x, y, w, h, area = stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP], \
            stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT], stats[i, cv2.CC_STAT_AREA]
        if area < 200 or area > 0.5 * max(r[4] for r in rings):
            continue
        if area / max(w * h, 1) < 0.5:          # 不够实心，可能是轮廓线，别动
            continue
        inside = any(x >= rx and y >= ry and x + w <= rx + rw and y + h <= ry + rh
                     for rx, ry, rw, rh, _ in rings if (rw, rh) != (w, h))
        if not inside:
            continue
        mask = cv2.dilate((lab == i).astype(np.uint8), np.ones((3, 3), np.uint8))
        img[mask > 0] = (255, 255, 255)
        erased += 1
    if erased:
        cv2.imwrite(str(png), img)
    return erased


def hollow_solid(png: Path, *, min_area: int = 2500,
                 solid_ratio: float = 0.12) -> int:
    """只镂空局部实心块，保留与它相连的普通墨线，不生成内部骨架。

    不能直接镂空整个连通块：黑色裤子可能和全身轮廓相连，整块描边会让
    普通线条变成双线。用较宽的形态学开运算分离实心区，仅在这些局部重画边界。
    solid_ratio 保留作连通块的初筛，局部实心区还必须满足 min_area。
    """
    import cv2
    import numpy as np

    img = cv2.imread(str(png), cv2.IMREAD_COLOR)
    if img is None:
        return 0
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ink = (gray < 128).astype(np.uint8)
    count, lab, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    kernel = np.ones((11, 11), np.uint8)
    changed = 0
    for i in range(1, count):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        mask = (lab == i).astype(np.uint8)
        core = int(cv2.erode(mask, kernel).sum())
        if core / area < solid_ratio:
            continue
        # 21px 开运算去掉普通墨线，只留下有足够厚度的实心填充。
        # 必须在局部掩膜上镂空，不能把 mask 整体改成边界。
        local_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
        solid = cv2.morphologyEx(mask, cv2.MORPH_OPEN, local_kernel)
        local_count, local_lab, local_stats, _ = cv2.connectedComponentsWithStats(solid, 8)
        for j in range(1, local_count):
            if local_stats[j, cv2.CC_STAT_AREA] < min_area:
                continue
            local = (local_lab == j).astype(np.uint8)
            contours, _ = cv2.findContours(local, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            img[local > 0] = (255, 255, 255)
            cv2.drawContours(img, contours, -1, (0, 0, 0), 2, cv2.LINE_AA)
            changed += 1
    if changed:
        cv2.imwrite(str(png), img)
    return changed


def to_svg(line_png: Path, *, stroke_width: float = 0.0,
           min_length: float = 6.0) -> Path:
    """同时出保真填充矢量和机器人中心线，返回走笔文件以兼容调用方。"""
    from lineart import plotter

    stem = line_png.stem[:-5] if line_png.stem.endswith("_line") else line_png.stem
    svg = line_png.with_name(f"{stem}_plotter.svg")
    vector = line_png.with_name(f"{stem}_vector.svg")
    code = plotter.main([str(line_png), str(vector), "--quiet",
                         "--simplify", "0.65", "--smooth", "0.6",
                         "--min-area", "2"])
    if code != 0:
        raise RuntimeError(f"vector 返回 {code}")
    argv = [str(line_png), str(svg), "--plotter", "--quiet",
            "--simplify", "1.2", "--min-length", str(min_length)]
    if stroke_width > 0:
        argv += ["--stroke-width", str(stroke_width)]
    code = plotter.main(argv)
    if code != 0:
        raise RuntimeError(f"plotter 返回 {code}")
    return svg


# ---------------------------------------------------------------- 主流程
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Qwen-Image-Edit-2511 FP8：一句话改图（单独一条线）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("image", type=Path, nargs="?", help="要改的图（--doctor 时可省）")
    ap.add_argument("-p", "--prompt", default="",
                    help="手写指令；不给就用 configs/lineart.yaml 的风格预设自动拼")
    ap.add_argument("--style", default="",
                    help="临时换风格预设（cute_coloring_page / ghibli_lineart / clean_anime_lineart / pencil_sketch）")
    ap.add_argument("--attrs", type=Path, default=None,
                    help="work/<job>/attributes.json，用里面的主体描述填进指令")
    ap.add_argument("--describe", dest="describe", action="store_true", default=None,
                    help="先用本地 Qwen2.5-VL 看图抽主体关键词（默认按配置 describe.enabled）")
    ap.add_argument("--no-describe", dest="describe", action="store_false",
                    help="不抽关键词，直接用指令里的「主体」占位")
    ap.add_argument("--refresh-keys", action="store_true",
                    help="忽略 work/describe 缓存，重新抽关键词")
    ap.add_argument("--keywords", action="store_true",
                    help="只抽关键词并打印 JSON，不生图（不需要 ComfyUI）")
    ap.add_argument("--ref", type=Path, action="append", default=[],
                    help="参考图，可重复，最多再加 2 张（共 3 张）")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--out", type=Path, default=None, help="输出目录，默认 out/<时间>/qwen_edit")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--cfg", type=float, default=None, dest="cfg_scale")
    ap.add_argument("--megapixels", type=float, default=None)
    ap.add_argument("--no-lightning", action="store_true", help="不用 4 步 LoRA（改回 20 步普通采样）")
    ap.add_argument("--doctor", action="store_true", help="只检查环境，不生成")
    ap.add_argument("--dry-run", action="store_true", help="只校验工作流，不排队")
    ap.add_argument("--svg", dest="svg", action="store_true", default=None,
                    help="出完图转成走笔 SVG（默认按配置 output.svg）")
    ap.add_argument("--no-svg", dest="svg", action="store_false",
                    help="只出 PNG，不转 SVG")
    ap.add_argument("--keep", action="store_true", help="保留工作流 JSON 便于排查")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)

    if args.doctor:
        return doctor(cfg)

    if args.image is None:
        ap.error("需要给一张输入图（除了 --doctor）")
    if not args.image.exists():
        print(f"找不到图片: {args.image}", file=sys.stderr)
        return 2

    if args.keywords:
        _subject, attrs = describe_subject(args.image, cfg, refresh=args.refresh_keys)
        print(json.dumps(attrs, ensure_ascii=False, indent=2))
        return 0

    s = cfg["sampling"]
    use_lightning = (not args.no_lightning) and bool(s.get("use_lightning", True))
    steps = args.steps if args.steps is not None else (s["steps"] if use_lightning else 20)
    cfg_scale = args.cfg_scale if args.cfg_scale is not None else (s["cfg"] if use_lightning else 2.5)
    megapixels = args.megapixels if args.megapixels is not None else float(s.get("megapixels", 1.0))
    seed = args.seed if args.seed is not None else (
        int(s.get("seed", 0)) or int(time.time()) % 2 ** 31
    )
    style_meta: dict = {}
    attrs_meta: dict = {}
    prompt = args.prompt.strip()
    if not prompt:
        describe_on = (args.describe if args.describe is not None
                       else bool((cfg.get("describe") or {}).get("enabled", True)))
        subject = ""
        if not args.attrs and describe_on:
            try:
                subject, attrs_meta = describe_subject(
                    args.image, cfg, refresh=args.refresh_keys)
            except Exception as exc:  # noqa: BLE001  抽词失败不该让生图失败
                print(f"[qwen] 抽关键词失败（{type(exc).__name__}: {exc}），退回通用主体",
                      file=sys.stderr)
        try:
            prompt, style_meta = build_instruction(
                cfg, style_override=args.style, attrs_path=args.attrs,
                subject_override=subject)
        except ValueError as exc:
            print(f"[qwen] {exc}", file=sys.stderr)
            return 2

    client = ComfyClient(cfg["comfy"]["base_url"], timeout_s=int(cfg["comfy"]["timeout_s"]))

    # 先上传（工作流里 LoadImage 只认 ComfyUI 的 input 目录）
    t0 = time.time()
    uploaded = [client.upload_image(args.image, subfolder="lineart_qwen")]
    for ref in args.ref[:2]:
        uploaded.append(client.upload_image(ref, subfolder="lineart_qwen"))
    upload_s = time.time() - t0

    graph = build_graph(cfg, uploaded, prompt, seed=seed, steps=steps,
                        cfg_scale=cfg_scale, use_lightning=use_lightning,
                        megapixels=megapixels)

    if args.dry_run:
        problems = validate_graph(client, graph)
        if problems:
            print("[dry-run] 工作流有问题:")
            for p in problems:
                print("  -", p)
            return 1
        print(f"[dry-run] 工作流校验通过：{len(graph)} 个节点，"
              f"steps={steps} cfg={cfg_scale} lightning={use_lightning} seed={seed}")
        if not args.quiet:
            print(json.dumps(graph, ensure_ascii=False, indent=2)[:2000])
        return 0

    if not args.quiet:
        print(f"[qwen] 模型 {cfg['models']['unet']}")
        print(f"[qwen] 指令 {prompt}")
        if style_meta:
            print(f"[qwen] 风格 {style_meta['label']}（{style_meta['style']}）"
                  f"来自 {style_meta['config']}")
        print(f"[qwen] steps={steps} cfg={cfg_scale} lightning={use_lightning} "
              f"seed={seed} 约 {megapixels:g}MP（首次加载 19GB 权重，慢是正常的）")

    t1 = time.time()
    try:
        prompt_id = client.submit(graph)
        if not args.quiet:
            print(f"[qwen] 已排队 {prompt_id}，等出图…")
        entry = client.wait(prompt_id)
        images = client.history_images(entry)
        if not images:
            raise ComfyError("工作流没有产出图片")
    except ComfyError as exc:
        print(f"[qwen] 失败: {exc}", file=sys.stderr)
        return 1
    gen_s = time.time() - t1

    if args.out is not None:
        out_dir = args.out
    else:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        out_dir = ROOT / cfg["output"].get("dir", "out") / stamp / "qwen_edit"
    out_dir.mkdir(parents=True, exist_ok=True)

    saved: list[Path] = []
    for idx, image in enumerate(images):
        stem = args.image.stem + ("" if idx == 0 else f"_{idx}")
        saved.append(client.download(image, out_dir / f"{stem}.png"))

    wants_svg = bool(cfg["output"].get("svg", True)) if args.svg is None else args.svg
    line_png: Path | None = None
    svg_path: Path | None = None
    if wants_svg:
        try:
            # 后处理只操作黑白副本，保留模型生成的原始彩色 PNG。
            line_png = binarize(saved[0], int(cfg["output"].get("binarize_threshold", 160)))
            if cfg["output"].get("hollow_solid", True):
                hollowed = hollow_solid(line_png, min_area=int(cfg["output"].get("hollow_min_area", 2500)))
                if hollowed:
                    print(f"[qwen] 把 {hollowed} 处实心黑块改成了线条")
            if cfg["output"].get("clean_eyes", True):
                removed = clean_pupils(line_png)
                if removed:
                    print(f"[qwen] 擦掉 {removed} 个实心眼珠")
            svg_path = to_svg(
                line_png,
                stroke_width=float(cfg["output"].get("svg_stroke_width", 0) or 0),
                min_length=float(cfg["output"].get("svg_min_length", 6) or 6),
            )
        except Exception as exc:  # noqa: BLE001  SVG 失败不该让整次生成算失败
            print(f"[qwen] SVG 转换失败: {exc}", file=sys.stderr)

    sidecar = out_dir / f"{args.image.stem}.json"
    sidecar.write_text(json.dumps({
        "prompt": prompt,
        "instruction_meta": style_meta,
        "image": str(args.image),
        "refs": [str(r) for r in args.ref],
        "seed": seed, "steps": steps, "cfg": cfg_scale,
        "lightning": use_lightning, "megapixels": megapixels,
        "models": cfg["models"],
        "uploaded": uploaded,
        "line_png": str(line_png) if line_png else None,
        "svg": str(svg_path) if svg_path else None,
        "vector_svg": str(svg_path.with_name(svg_path.name.replace("_plotter.svg", "_vector.svg"))) if svg_path else None,
        "seconds": round(gen_s, 1),
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.keep:
        (out_dir / "workflow.json").write_text(
            json.dumps(graph, ensure_ascii=False, indent=2), encoding="utf-8")

    if not args.quiet:
        with Image.open(saved[0]) as im:
            size = im.size
        print(f"[qwen] 上传 {upload_s:.1f}s / 生成 {gen_s:.1f}s / {size[0]}x{size[1]}")
        for path in saved:
            print(f"[qwen] -> {path}")
        if line_png:
            print(f"[qwen] -> {line_png}（二值，描线用）")
        if svg_path:
            print(f"[qwen] -> {svg_path.with_name(svg_path.name.replace('_plotter.svg', '_vector.svg'))}（保真矢量）")
            print(f"[qwen] -> {svg_path}（走笔）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
