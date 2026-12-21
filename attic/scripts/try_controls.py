# -*- coding: utf-8 -*-
"""同一提示词，比较不同控制图来源对线稿结构的影响。"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from lineart.comfy import ComfyClient
from lineart.config import load_config
from lineart.control import adaptive, xdog
from lineart.workflows import build_workflow

JOB = Path("work") / "OIP"
OUT = JOB.parent.parent / "out" / "variants"

POS = ("(lineart:1.4), (white background:1.4), (monochrome:1.3), fluffy tabby cat, big round eyes, "
       "striped fur, sitting, head tilted, close-up, studio ghibli style, clean bold black outlines, "
       "coloring page, no shading, masterpiece, best quality")
NEG = ("(shading:1.4), (color:1.4), (gradient:1.3), color, colored, shading, soft shading, "
       "realistic photo, 3d render, blurry, jpeg artifacts, watermark, signature, text, messy lines, "
       "rough sketch, crosshatching, extra limbs, bad anatomy, lowres, dark background")


def stats(path: Path) -> str:
    im = Image.open(path).convert("RGB")
    a = np.asarray(im).astype(np.float32)
    g = a.mean(2)
    sat = (a.max(2) - a.min(2)) / (a.max(2) + 1e-6)
    lum = np.asarray(Image.open(path).convert("L"), dtype=np.float32)
    sharp = float(np.abs(lum[1:] - lum[:-1]).mean())
    return (f"ink<128={(g < 128).mean() * 100:5.1f}% sat={sat.mean():.3f} "
            f"mean={g.mean():5.1f} sharp={sharp:4.1f}")


def preview(path: Path, width: int = 54) -> str:
    im = Image.open(path).convert("L")
    h = max(1, int(width * im.height / im.width * 0.5))
    small = np.asarray(im.resize((width, h)))
    chars = "@%#*+=-:. "
    return "\n".join("".join(chars[min(9, int(v / 256 * 10))] for v in row) for row in small)


def main() -> int:
    cfg = load_config()
    client = ComfyClient(base_url=str(cfg.get("generate.comfy.base_url")))
    OUT.mkdir(parents=True, exist_ok=True)
    gray = np.asarray(Image.open(JOB / "src.png").convert("L"))

    controls = {
        "xdog012": xdog(gray, sigma=1.0, k=1.6, ink_ratio=0.12),
        "adaptive": adaptive(gray),
    }

    ctrl = cfg.with_overrides(
        generate__profiles__sd15__cfg=7.0,
        generate__profiles__sd15__controlnet_strength=0.90,
        generate__profiles__sd15__steps=30,
    )

    for name, arr in controls.items():
        path = OUT / f"ctl_{name}.png"
        Image.fromarray(arr).convert("L").save(path)
        upl = client.upload_image(path, subfolder="lineart/OIP")
        graph = build_workflow(ctrl, positive=POS, negative=NEG, image_name=upl,
                               width=640, height=480, seed=7, control_name=upl,
                               filename_prefix=f"ctl_{name}")
        entry = client.wait(client.submit(graph))
        images = client.history_images(entry)
        if not images:
            print(f"[{name}] no output", flush=True)
            continue
        dest = OUT / f"gen_{name}.png"
        client.download(images[0], dest)
        print(f"[{name}] {stats(dest)}", flush=True)
        print(preview(dest), flush=True)
        print(flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
