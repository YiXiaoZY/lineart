#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""百炼对比试用：每张照片用「现在的提示词」和「新提示词」各出一张，排成一页给人看。

用法（会真实计费，每张照片 2 次调用；加 --yes 才会发出去）：
    python scripts/compare_api.py 照片1.jpg 照片2.jpg
    python scripts/compare_api.py 照片文件夹 --yes
结果在 out/compare-<时间>/index.html，走笔线稿 = 机械臂实际画的线。
"""
from __future__ import annotations

import argparse
import html
import importlib.util
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
VARIANTS = {"old": ("现在的提示词", ["--base-prompt"]), "new": ("新提示词", [])}


def load_qwen_edit():
    spec = importlib.util.spec_from_file_location("qwen_edit_mod", ROOT / "scripts" / "qwen_edit.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def collect(paths: list[Path]) -> list[Path]:
    out: list[Path] = []
    for p in paths:
        if p.is_dir():
            out += sorted(f for f in p.iterdir() if f.suffix.lower() in EXTS)
        elif p.is_file():
            out.append(p)
        else:
            raise SystemExit(f"找不到 {p}")
    return out


def run_one(qe, photo: Path, variant: str, dest: Path, extra: list[str]) -> dict:
    code = qe.main([str(photo), "--backend", "dashscope", "--out", str(dest), "--quiet", "--svg",
                    *VARIANTS[variant][1], *extra])
    meta = dest / f"{photo.stem}.json"
    if code != 0 or not meta.is_file():
        return {"ok": False}
    return {"ok": True, "seconds": json.loads(meta.read_text(encoding="utf-8"))["seconds"]}


def page(rows: list[tuple[Path, str, dict[str, dict]]], variants: list[str]) -> str:
    def cell(folder: str, stem: str, v: str, res: dict) -> str:
        if not res["ok"]:
            return "<td>失败，原因见终端输出</td>"
        base = html.escape(f"{folder}/{v}/{stem}", quote=True)
        return (f'<td><img class="line" src="{base}_plotter.svg" alt="走笔线稿">'
                f'<img class="raw" src="{base}.png" alt="模型原图"><p>{res["seconds"]} 秒</p></td>')

    head = "".join(f"<th>{VARIANTS[v][0]}</th>" for v in variants)
    body = "".join(
        f'<tr><td><img src="{folder}/photo.jpg" alt="照片"><p>{html.escape(photo.name)}</p></td>'
        + "".join(cell(folder, photo.stem, v, res[v]) for v in variants) + "</tr>"
        for photo, folder, res in rows)
    return f"""<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>线稿对比</title>
<style>body{{font:16px system-ui,"Microsoft YaHei",sans-serif;margin:24px;background:#f3f3f0;color:#222}}
table{{border-collapse:separate;border-spacing:12px;width:100%;table-layout:fixed}}
td{{background:#fff;padding:12px;text-align:center;vertical-align:top}}
img{{width:100%;height:60vh;object-fit:contain}}p{{margin:8px 0 0;color:#666}}
.raw{{display:none}}#c:checked~table .raw{{display:inline}}#c:checked~table .line{{display:none}}</style>
<h1>线稿对比</h1><input type="checkbox" id="c"><label for="c"> 看模型原图（不勾 = 机械臂实际画的线）</label>
<table><tr><th>照片</th>{head}</tr>{body}</table></html>"""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="百炼新旧提示词对比")
    ap.add_argument("photos", type=Path, nargs="+", help="照片或文件夹")
    ap.add_argument("--only", choices=list(VARIANTS), help="只跑一种提示词")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--config", type=Path, default=None, help="换一份配置跑，默认 configs/qwen_edit.yaml")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--workers", type=int, default=2, help="同时请求几张")
    ap.add_argument("--yes", action="store_true", help="确认发送照片并计费")
    args = ap.parse_args(argv)

    qe = load_qwen_edit()
    photos = collect(args.photos)
    if not photos:
        raise SystemExit("没有找到照片")
    variants = [args.only] if args.only else list(VARIANTS)
    print(f"{len(photos)} 张照片 × {len(variants)} 种提示词 = {len(photos) * len(variants)} 次调用，"
          f"照片会发给阿里百炼并计费")
    if not args.yes:
        print("确认的话加 --yes 再跑一次")
        return 0

    out = (args.out or ROOT / "out" / f"compare-{datetime.now():%Y%m%d-%H%M%S}").resolve()
    out.mkdir(parents=True, exist_ok=True)
    extra = ["--seed", str(args.seed)] if args.seed is not None else []
    extra += ["--config", str(args.config)] if args.config else []
    folders = [f"{i:02d}" for i in range(1, len(photos) + 1)]   # 不同文件夹里的同名照片不会互相覆盖
    for photo, folder in zip(photos, folders):
        (out / folder).mkdir(exist_ok=True)
        with Image.open(photo) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((1200, 1200))
            im.save(out / folder / "photo.jpg", quality=88)
    with ThreadPoolExecutor(max(1, args.workers)) as pool:
        jobs = {(folder, v): pool.submit(run_one, qe, photo, v, out / folder / v, extra)
                for photo, folder in zip(photos, folders) for v in variants}
        results = {}
        for key, job in jobs.items():
            try:
                results[key] = job.result()
            except Exception as exc:  # noqa: BLE001  一张失败不影响其他
                print(f"{key} 失败: {type(exc).__name__}: {exc}", file=sys.stderr)
                results[key] = {"ok": False}
    rows = [(photo, folder, {v: results[folder, v] for v in variants})
            for photo, folder in zip(photos, folders)]
    index = out / "index.html"
    index.write_text(page(rows, variants), encoding="utf-8")
    ok = sum(r["ok"] for r in results.values())
    print(f"成功 {ok}/{len(results)} -> {index}")
    return 0 if ok == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
