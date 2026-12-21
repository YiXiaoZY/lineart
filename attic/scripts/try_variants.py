# -*- coding: utf-8 -*-
"""对同一张控制图跑多组提示词，比较「像不像线稿」。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from lineart.comfy import ComfyClient
from lineart.config import load_config
from lineart.workflows import build_workflow

JOB = Path("work") / "OIP"
OUT = JOB.parent.parent / "out" / "variants"
OUT.mkdir(parents=True, exist_ok=True)

BASE = "fluffy tabby cat, big round eyes, striped fur, sitting, head tilted, close-up, studio ghibli style"
NEG_BASE = ("color, colored, gradient, shading, soft shading, realistic photo, 3d render, blurry, "
            "jpeg artifacts, watermark, signature, text, messy lines, rough sketch, crosshatching, "
            "extra limbs, bad anatomy, lowres, dark background")

VARIANTS = {
    "v1_cfg55": dict(positive=f"({BASE}), lineart, monochrome, white background, black ink lines, "
                              f"clean bold outlines, no shading, masterpiece, best quality",
                     negative=NEG_BASE, cfg=5.5, strength=0.85, steps=28),
    "v2_coloring": dict(positive=f"({BASE}), coloring book page, lineart, (white background:1.3), "
                                 f"(monochrome:1.2), thick black outlines, no shading, masterpiece",
                        negative=NEG_BASE + ", filled areas, solid black areas, screentone, texture",
                        cfg=6.0, strength=0.90, steps=28),
    "v3_strong": dict(positive=f"(lineart:1.4), (white background:1.4), (monochrome:1.3), {BASE}, "
                               f"clean bold black outlines, coloring page, no shading",
                      negative="(shading:1.4), (color:1.4), (gradient:1.3), " + NEG_BASE,
                      cfg=7.0, strength=0.95, steps=32),
}


def stats(path: Path) -> str:
    im = Image.open(path).convert("RGB")
    a = np.asarray(im).astype(np.float32)
    g = a.mean(2)
    sat = (a.max(2) - a.min(2)) / (a.max(2) + 1e-6)
    return (f"ink<128={(g < 128).mean() * 100:5.1f}%  ink<200={(g < 200).mean() * 100:5.1f}%  "
            f"sat={sat.mean():.3f}  mean={g.mean():5.1f}")


def preview(path: Path, width: int = 52) -> str:
    im = Image.open(path).convert("L")
    h = max(1, int(width * im.height / im.width * 0.5))
    small = np.asarray(im.resize((width, h)))
    chars = "@%#*+=-:. "
    return "\n".join("".join(chars[min(len(chars) - 1, int(v / 256 * len(chars)))] for v in row)
                     for row in small)


def main() -> int:
    cfg = load_config()
    client = ComfyClient(base_url=str(cfg.get("generate.comfy.base_url")))

    src = JOB / "src.png"
    with Image.open(src) as im:
        w, h = im.size
    control_name = client.upload_image(JOB / "control.png", subfolder="lineart/OIP")

    for name, v in VARIANTS.items():
        cfg2 = cfg.with_overrides(
            generate__profiles__sd15__cfg=v["cfg"],
            generate__profiles__sd15__controlnet_strength=v["strength"],
            generate__profiles__sd15__steps=v["steps"],
        )
        graph = build_workflow(cfg2, positive=v["positive"], negative=v["negative"],
                               image_name=control_name, width=576, height=448,
                               seed=1234, control_name=control_name,
                               filename_prefix=f"var_{name}")
        prompt_id = client.submit(graph)
        entry = client.wait(prompt_id)
        images = client.history_images(entry)
        if not images:
            print(f"[{name}] 无输出", flush=True)
            continue
        dest = OUT / f"{name}.png"
        client.download(images[0], dest)
        print(f"[{name}] {stats(dest)}", flush=True)
        print(preview(dest), flush=True)
        print(flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
