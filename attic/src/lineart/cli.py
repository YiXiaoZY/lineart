# -*- coding: utf-8 -*-
"""命令行编排：doctor / extract / control / generate / postprocess / eval / run。

设计原则：每个阶段都幂等、可单独重跑；中间产物全部落盘在 work/<job>/，
所以 8G 显存可以“先跑完提词、卸载再跑生成”，也方便以后拆到服务器上分阶段跑。
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path

from PIL import Image

from . import __version__
from .comfy import ComfyClient, ComfyError
from .config import Config, load_config
from .control import make_control
from .evaluate import evaluate_pair
from .extract import extract_to_json, make_extractor
from .imaging import IMAGE_SUFFIXES, crop_box, crop_to_bbox, list_images, saliency_box
from .postprocess import process_file
from .plotter import main as export_svg
from .prompt import build_prompt, normalize_attributes, resolve_style
from .routing import route_config
from .workflows import FLUX_PROFILE, build_workflow, bucket_for, validate_workflow

_JOB_NAME_RE = re.compile(r"[^0-9A-Za-z_\u4e00-\u9fff-]+")

# out/ 下记录最近一次运行目录的文件；单独跑 postprocess/eval 时据此续到同一次运行
RUN_POINTER = ".latest_run"
RUN_STAMP_FORMAT = "%Y%m%d-%H%M%S"


# ------------------------------------------------------------------ 工具
def _say(msg: str) -> None:
    print(msg, flush=True)


def _fix_console() -> None:
    """Windows 控制台若是 cp936，中文会 UnicodeEncodeError 直接崩；退化成替换字符更稳。"""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except Exception:  # noqa: BLE001
            pass


def find_jobs(cfg: Config) -> list[Path]:
    work = cfg.work_dir
    if not work.exists():
        return []
    jobs = sorted(d for d in work.iterdir() if d.is_dir() and any(d.glob("src.*")))
    selected = cfg.get("project.job_names")
    return [j for j in jobs if j.name in selected] if selected is not None else jobs


def load_prompt_bundle(cfg: Config, job: Path, rebuild: bool = False) -> dict:
    """优先用 prompt.json 里已保存（可能被人工改过）的提示词。"""
    prompt_file = job / "prompt.json"
    attrs_file = job / "attributes.json"
    if not rebuild and prompt_file.exists():
        try:
            bundle = json.loads(prompt_file.read_text(encoding="utf-8"))
            if bundle.get("positive") and bundle.get("negative"):
                bundle.setdefault("attributes", {})
                return bundle
        except Exception:
            pass

    attrs = {}
    if attrs_file.exists():
        attrs = normalize_attributes(json.loads(attrs_file.read_text(encoding="utf-8")))
    route, cfg = route_config(cfg, attrs)
    p = cfg.section("prompt")
    style = resolve_style(cfg)
    positive, negative = build_prompt(
        attrs,
        style_tokens=style["style_tokens"],
        quality_tokens=style["quality_tokens"],
        negative_tokens=style["negative_tokens"],
        carry_over=p.get("carry_over", ["subject", "framing", "pose", "expression"]),
        resample=p.get("resample", ["scene", "lighting"]),
        strip_colors_enabled=bool(p.get("strip_colors", True)),
        extra_positive=style["extra_positive"],
        extra_negative=style["extra_negative"],
        simplify_details=bool(p.get("simplify_details", False)),
        style_first=bool(p.get("style_first", False)),
    )
    bundle = {
        "attributes": attrs,
        "route": route,
        "style_preset": style["name"],
        "positive": positive,
        "negative": negative,
    }
    prompt_file.write_text(json.dumps(bundle, ensure_ascii=False, indent=2), encoding="utf-8")
    return bundle


def _ensure_job(work: Path, file: Path) -> Path:
    """幂等导入：同一个源文件重复导入必须回到同一个 job 目录，不能生成 xxx_2。

    job 目录里写 .source.json 记录来源绝对路径；名字冲突且来源不同时才加序号。
    """
    origin = str(file.resolve())
    base = _JOB_NAME_RE.sub("_", file.stem).strip("_")[:60] or "job"

    for attempt in range(1000):
        name = base if attempt == 0 else f"{base}_{attempt + 1}"
        job = work / name
        marker = job / ".source.json"
        if job.exists():
            try:
                recorded = json.loads(marker.read_text(encoding="utf-8")).get("source")
            except Exception:  # noqa: BLE001
                recorded = None
            if recorded != origin:
                continue  # 同名但不同源，换下一个名字
        else:
            job.mkdir(parents=True)

        target = job / "src.png"
        if not target.exists():
            with Image.open(file) as raw:
                raw.convert("RGB").save(target, format="PNG")
        marker.write_text(json.dumps({"source": origin}, ensure_ascii=False), encoding="utf-8")
        return job

    raise RuntimeError(f"无法为 {file} 分配任务目录（同名任务过多）")


def _ingest(cfg: Config, source: Path) -> list[Path]:
    work = cfg.work_dir
    work.mkdir(parents=True, exist_ok=True)

    files: list[Path] = []
    if source.is_file():
        files = [source]
    elif source.is_dir():
        files = list_images(source)
    else:
        raise FileNotFoundError(f"输入路径不存在: {source}")
    if not files:
        raise FileNotFoundError(f"{source} 下没有找到图片（支持 {sorted(IMAGE_SUFFIXES)}）")

    return [_ensure_job(work, file) for file in files]


def _seed_for(cfg: Config, job: Path) -> int:
    base = int(cfg.get("project.seed", 1234) or 1234)
    return base + (int.from_bytes(hashlib.sha256(job.name.encode("utf-8")).digest()[:8], "big") % 100000)


# ------------------------------------------------------------------ 输出目录
def _new_run_dir(cfg: Config, name: str | None = None) -> Path:
    """在 out/ 下开独立输出目录：默认 out/<YYYYMMDD-HHMMSS>/，一次运行一个。

    传 name 时复用同名目录（断点续跑/给一次运行起名字）；否则用当前时间命名，
    同一秒内重名自动加 _2、_3 后缀。
    """
    base = cfg.out_dir
    base.mkdir(parents=True, exist_ok=True)
    if name:
        clean = _JOB_NAME_RE.sub("_", name).strip("_")[:60] or "run"
        run = base / clean
        run.mkdir(parents=True, exist_ok=True)
        return run

    stamp = datetime.now().strftime(RUN_STAMP_FORMAT)
    for attempt in range(1000):
        run = base / (stamp if attempt == 0 else f"{stamp}_{attempt + 1}")
        try:
            run.mkdir()
            return run
        except FileExistsError:
            continue
    raise RuntimeError(f"无法在 {base} 下创建运行目录（同一秒内重名过多）")


def _remember_run(cfg: Config, run: Path) -> None:
    """记下最近一次运行目录，单独跑 postprocess/eval 时接着用同一个。"""
    try:
        (cfg.out_dir / RUN_POINTER).write_text(run.name, encoding="utf-8")
    except OSError:
        pass


def latest_run_dir(cfg: Config) -> Path | None:
    """最近一次运行的目录；没有或已被删就返回 None。"""
    pointer = cfg.out_dir / RUN_POINTER
    try:
        name = pointer.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    run = cfg.out_dir / name if name else None
    return run if run is not None and run.is_dir() else None


def resolve_run_dir(cfg: Config, args, create: bool = True) -> Path | None:
    """确定本次要写入的运行目录。

    --run-name 指定优先；否则接着最近一次运行；都没有时按需新建。
    create=False 供只读的 eval 用：没有历史运行目录就返回 None，不造空目录。
    """
    name = getattr(args, "run_name", None)
    if name:
        run = _new_run_dir(cfg, name)
    else:
        run = latest_run_dir(cfg)
        if run is None:
            if not create:
                return None
            run = _new_run_dir(cfg)
    _remember_run(cfg, run)
    return run



# ------------------------------------------------------------------ 各阶段
def _write_subject_crop(cfg: Config, job: Path, attrs: dict) -> Path | None:
    """裁出主体写 subject.png；失败就返回 None（后面回退原图）。

    crop_mode:
      saliency（默认）—— 频谱残差找主体，不依赖 VLM 的定位能力
      vlm            —— 用模型给的 bbox（3B 模型定位不可靠，慎用）
    """
    if not cfg.get("project.crop_subject", True):
        return None
    mode = str(cfg.get("project.crop_mode", "saliency")).lower()
    padding = float(cfg.get("project.crop_padding", 0.12))

    with Image.open(job / "src.png") as raw:
        img = raw.convert("RGB")
        cropped = None
        if mode == "vlm":
            cropped = crop_to_bbox(img, attrs.get("bbox") or [], padding=padding)
        else:
            box = saliency_box(img)
            if box:
                cropped = crop_box(img, box, padding=min(padding, 0.08))
            else:
                _say("      显著性没找到主体框，回退整图")
        if cropped is None:
            if mode == "vlm":
                _say("      bbox 无效，跳过裁剪")
            return None
        dest = job / "subject.png"
        cropped.save(dest, format="PNG")
    _say(f"      主体裁剪 -> subject.png {cropped.size[0]}x{cropped.size[1]}")
    return dest


def subject_image(job: Path) -> Path:
    """裁剪后的主体优先，没有就用原图。"""
    crop = job / "subject.png"
    return crop if crop.exists() else job / "src.png"


def generation_source(cfg: Config, job: Path) -> Path:
    return subject_image(job) if cfg.get("project.crop_subject", True) else job / "src.png"


def cmd_extract(cfg: Config, args) -> int:
    jobs = find_jobs(cfg)
    if args.only:
        jobs = [j for j in jobs if args.only in j.name]
    if args.limit:
        jobs = jobs[: args.limit]
    if not jobs:
        _say("没有待处理任务，先执行: python -m lineart run --input <图片目录>")
        return 1

    force = bool(args.force)
    todo = [j for j in jobs if force or not (j / "attributes.json").exists()]
    if not todo:
        _say(f"全部 {len(jobs)} 个任务都已有 attributes.json，跳过（--force 可重跑）")
        return 0

    _say(f"[extract] {len(todo)}/{len(jobs)} 个任务，backend={cfg.get('extract.backend')}, model={cfg.get('extract.model_id')}")
    extractor = make_extractor(cfg)
    ok = 0
    try:
        for i, job in enumerate(todo, 1):
            try:
                attrs = extract_to_json(
                    extractor,
                    job / "src.png",
                    job / "attributes.json",
                    bbox=bool(cfg.get("project.crop_subject", True)),
                )
                _say(f"  [{i}/{len(todo)}] {job.name}: {attrs.get('subject_type')} / {attrs.get('subject','')[:60]}")
                _write_subject_crop(cfg, job, attrs)
                bundle = load_prompt_bundle(cfg, job, rebuild=True)
                _say(f"      prompt: {bundle['positive']}")
                ok += 1
            except Exception as exc:  # noqa: BLE001
                _say(f"  [{i}/{len(todo)}] {job.name} 失败: {exc}")
    finally:
        extractor.close()

    if args.unload_after:
        _say("[extract] 已释放 VLM 显存，可以接着跑 generate")
    return 0 if ok == len(todo) else 1


def cmd_control(cfg: Config, args) -> int:
    jobs = find_jobs(cfg)
    if args.only:
        jobs = [j for j in jobs if args.only in j.name]
    if args.limit:
        jobs = jobs[: args.limit]
    if not jobs:
        _say("没有待处理任务")
        return 1

    ok = 0
    for i, job in enumerate(jobs, 1):
        try:
            attrs_file = job / "attributes.json"
            attrs = json.loads(attrs_file.read_text(encoding="utf-8")) if attrs_file.exists() else {}
            _, job_cfg = route_config(cfg, attrs)
            if not job_cfg.get("generate.use_controlnet", True):
                _say(f"  [{i}/{len(jobs)}] {job.name}: 提示词重构，跳过结构控制图")
                ok += 1
                continue
            made = make_control(generation_source(job_cfg, job), job / "control.png", job_cfg.with_overrides(control__force=bool(args.force)))
            _say(f"  [{i}/{len(jobs)}] {job.name}: {'control.png' if made else '交给 ComfyUI 预处理器'}")
            ok += 1
        except Exception as exc:  # noqa: BLE001
            _say(f"  [{i}/{len(jobs)}] {job.name} 失败: {exc}")
    return 0 if ok == len(jobs) else 1


def cmd_generate(cfg: Config, args) -> int:
    jobs = find_jobs(cfg)
    if args.only:
        jobs = [j for j in jobs if args.only in j.name]
    if args.limit:
        jobs = jobs[: args.limit]
    if not jobs:
        _say("没有待处理任务")
        return 1

    client = ComfyClient(
        base_url=cfg.get("generate.comfy.base_url", "http://127.0.0.1:8188"),
        timeout_s=int(cfg.get("generate.comfy.timeout_s", 600)),
    )
    if not args.dry_run:
        try:
            stats = client.ping()
            _say(f"[generate] ComfyUI 就绪: {cfg.get('generate.comfy.base_url')} {stats.get('system',{}).get('comfyui_version','')}")
        except ComfyError as exc:
            _say(f"[generate] {exc}")
            _say("  先启动 ComfyUI：python main.py --listen 127.0.0.1 --port 8188")
            return 2

    flux = cfg.get("generate.profile") == FLUX_PROFILE
    flux_seed = int(cfg.get("generate.profiles.flux_klein.seed", 42))
    ok = 0
    for i, job in enumerate(jobs, 1):
        completed_workflow = job / "workflow.json"
        if not flux and (job / "raw.png").exists() and not (args.force or args.dry_run or args.rebuild_prompt):
            _say(f"  [{i}/{len(jobs)}] {job.name}: 已存在 raw.png，跳过")
            ok += 1
            continue
        try:
            prefix = f"lineart_{job.name}"
            if flux:
                subfolder = f"lineart/{job.name}"
                graph = build_workflow(
                    cfg, "", "", f"{subfolder}/src.png", 0, 0,
                    args.seed if args.seed is not None else flux_seed, filename_prefix=prefix,
                )
                if (job / "raw.png").exists() and not (args.force or args.dry_run or args.rebuild_prompt):
                    try:
                        previous = json.loads(completed_workflow.read_text(encoding="utf-8"))
                    except (OSError, ValueError):
                        previous = None
                    if previous == graph:
                        _say(f"  [{i}/{len(jobs)}] {job.name}: 复用 FLUX 成品")
                        ok += 1
                        continue
            else:
                bundle = load_prompt_bundle(cfg, job, rebuild=bool(args.rebuild_prompt))
                route, job_cfg = route_config(cfg, bundle["attributes"])
                _say(f"      route={route}, style={bundle.get('style_preset')}")
                source = generation_source(job_cfg, job)
                with Image.open(source) as src:
                    width, height = bucket_for(job_cfg, src.width, src.height)

                control_path = job / "control.png"
                control_name, src_name = None, ""
                if job_cfg.get("generate.use_controlnet", True):
                    if args.dry_run:
                        control_name = "lineart/control.png" if control_path.exists() else None
                        src_name = f"lineart/{job.name}/src.png"
                    else:
                        if control_path.exists():
                            control_name = client.upload_image(control_path, subfolder=f"lineart/{job.name}")
                        src_name = client.upload_image(source, subfolder=f"lineart/{job.name}")
                graph = build_workflow(
                    job_cfg, bundle["positive"], bundle["negative"], src_name, width, height,
                    args.seed if args.seed is not None else _seed_for(cfg, job),
                    control_name=control_name, filename_prefix=prefix,
                )
            problems = validate_workflow(graph)
            if problems:
                raise RuntimeError("工作流校验失败: " + "; ".join(problems))

            if args.dry_run:
                (job / "workflow.dry-run.json").write_text(json.dumps(graph, ensure_ascii=False, indent=2), encoding="utf-8")
                _say(f"  [{i}/{len(jobs)}] {job.name}: dry-run，已写 workflow.dry-run.json ({len(graph)} 节点)")
                ok += 1
                continue

            if flux:
                graph["1"]["inputs"]["image"] = client.upload_image(job / "src.png", subfolder=subfolder)
                _say(f"  [{i}/{len(jobs)}] {job.name}: FLUX.2 Klein 4B 编辑原图")
            prompt_id = client.submit(graph)
            entry = client.wait(prompt_id)
            images = client.history_images(entry)
            if not images:
                raise RuntimeError("工作流没有输出图片")
            client.download(images[0], job / "raw.png")
            completed_workflow.write_text(json.dumps(graph, ensure_ascii=False, indent=2), encoding="utf-8")
            if flux:
                with Image.open(job / "raw.png") as image:
                    width, height = image.size
            _say(f"  [{i}/{len(jobs)}] {job.name}: ok ({width}x{height})")
            ok += 1
        except Exception as exc:  # noqa: BLE001
            _say(f"  [{i}/{len(jobs)}] {job.name} 失败: {exc}")
    return 0 if ok == len(jobs) else 1


def cmd_postprocess(cfg: Config, args) -> int:
    jobs = find_jobs(cfg)
    if args.only:
        jobs = [j for j in jobs if args.only in j.name]
    if args.limit:
        jobs = jobs[: args.limit]
    pending = [j for j in jobs if (j / "raw.png").exists()]
    if not pending:
        _say("没有可后处理的 raw.png，先跑 generate")
        return 1

    run_dir = resolve_run_dir(cfg, args)
    out_root = run_dir / "images"
    out_root.mkdir(parents=True, exist_ok=True)
    _say(f"[postprocess] 输出目录 {run_dir}")

    flux = cfg.get("generate.profile") == FLUX_PROFILE
    if flux:
        for key, value in cfg.section("generate")["profiles"][FLUX_PROFILE].get("postprocess", {}).items():
            cfg = cfg.with_overrides(**{f"postprocess__{key}": value})
    ok = 0
    for i, job in enumerate(pending, 1):
        raw = job / "raw.png"
        dest = out_root / f"{job.name}.png"
        svg = dest.with_name(f"{job.name}_plotter.svg")
        try:
            refresh = (args.force or getattr(args, "rebuild_prompt", False)
                       or not dest.exists() or raw.stat().st_mtime_ns > dest.stat().st_mtime_ns)
            if refresh:
                stats = process_file(raw, dest, cfg)
                _say(f"  [{i}/{len(pending)}] {job.name}: -> {dest.name} 空白率={stats['white_ratio']}")
            if flux and (refresh or not svg.exists() or dest.stat().st_mtime_ns > svg.stat().st_mtime_ns):
                if export_svg([str(dest), str(svg), "--plotter", "--simplify", "1.1", "--quiet"]):
                    raise RuntimeError("无法生成走笔 SVG")
                _say(f"      -> {svg.name}")
            ok += 1
        except Exception as exc:  # noqa: BLE001
            _say(f"  [{i}/{len(pending)}] {job.name} 失败: {exc}")
    return 0 if ok == len(pending) else 1


def cmd_eval(cfg: Config, args) -> int:
    jobs = find_jobs(cfg)
    if args.only:
        jobs = [j for j in jobs if args.only in j.name]
    run_dir = resolve_run_dir(cfg, args, create=False)
    if run_dir is None:
        _say("没有可评估的成品，先跑 postprocess")
        return 1
    out_root = run_dir / "images"
    rows = []
    for job in jobs:
        out = out_root / f"{job.name}.png"
        if not out.exists():
            continue
        attrs_file = job / "attributes.json"
        attrs = json.loads(attrs_file.read_text(encoding="utf-8")) if attrs_file.exists() else {}
        flux = cfg.get("generate.profile") == FLUX_PROFILE
        _, job_cfg = ("flux", cfg) if flux else route_config(cfg, attrs)
        control = job / "control.png"
        rows.append(
            evaluate_pair(
                job / "src.png",
                out,
                control if not flux and job_cfg.get("generate.use_controlnet", True) and control.exists() else None,
                job_cfg,
                compute_semantic=bool(args.semantic),
            )
        )

    if not rows:
        _say(f"没有可评估的成品（{run_dir}），先跑 postprocess")
        return 1

    report = run_dir / "report.csv"
    report.parent.mkdir(parents=True, exist_ok=True)
    with open(report, "w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    bad = [r for r in rows if not r.get("ok")]
    _say(f"[eval] {len(rows)} 张，通过 {len(rows) - len(bad)}，报告 {report}")
    for row in bad[:10]:
        _say(f"  ✗ {row['job']}: {row['reasons']}")
    return 0 if not bad else 3


def cmd_doctor(cfg: Config, args) -> int:
    _say(f"lineart {__version__}  配置: {cfg.source}")

    try:
        import torch

        cuda = torch.cuda.is_available()
        _say(f"  torch {torch.__version__} cuda={cuda}" + (f" gpu={torch.cuda.get_device_name(0)}" if cuda else ""))
        if cuda:
            total = torch.cuda.get_device_properties(0).total_memory / 1024**3
            _say(f"  显存 {total:.1f} GiB")
    except Exception as exc:  # noqa: BLE001
        _say(f"  torch 不可用: {exc}")

    for mod in ("cv2", "numpy", "PIL", "yaml", "requests", "transformers"):
        try:
            m = __import__(mod)
            _say(f"  {mod} {getattr(m, '__version__', 'ok')}")
        except Exception:  # noqa: BLE001
            _say(f"  {mod} 缺失")

    backend = str(cfg.get("extract.backend", "transformers")).lower()
    if backend == "openai":
        url = cfg.get("extract.openai.base_url")
        try:
            import requests

            r = requests.get(f"{str(url).rstrip('/')}/models", timeout=5)
            _say(f"  VLM 服务 {url}: HTTP {r.status_code}")
        except Exception as exc:  # noqa: BLE001
            _say(f"  VLM 服务 {url} 不可达: {exc}")
    else:
        _say(f"  VLM 本地模型: {cfg.get('extract.model_id')}（首次运行会下载）")

    ctrl = str(cfg.get("control.backend", "opencv")).lower()
    if ctrl == "anime2sketch":
        repo = Path(str(cfg.get("control.anime2sketch.repo", "")))
        model = Path(str(cfg.get("control.anime2sketch.model", "")))
        _say(f"  Anime2Sketch repo={'OK' if (repo / 'test.py').exists() else '缺失'} model={'OK' if model.exists() else '缺失'}")
    else:
        _say(f"  控制图 backend: {ctrl}")

    base_url = cfg.get("generate.comfy.base_url", "http://127.0.0.1:8188")
    try:
        stats = ComfyClient(base_url=base_url, timeout_s=5).ping()
        _say(f"  ComfyUI {base_url}: OK ({stats.get('system',{}).get('comfyui_version','?')})")
    except Exception as exc:  # noqa: BLE001
        _say(f"  ComfyUI {base_url}: 未连接（{exc}）")

    profile = str(cfg.get("generate.profile", "sd15"))
    _say(f"  profile={profile} base_model={cfg.get(f'generate.profiles.{profile}.base_model')}")
    return 0


# ------------------------------------------------------------------ run
def cmd_ingest(cfg: Config, args) -> int:
    created = _ingest(cfg, Path(args.input).expanduser())
    for job in created:
        _say(f"  + {job.name}")
    _say(f"[ingest] 共 {len(created)} 个任务，位置 {cfg.work_dir}")
    return 0


def cmd_run(cfg: Config, args) -> int:
    source = Path(args.input).expanduser()
    created = _ingest(cfg, source)
    run_dir = _new_run_dir(cfg, getattr(args, "run_name", None))
    _remember_run(cfg, run_dir)
    (run_dir / "run.json").write_text(
        json.dumps(
            {
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "input": str(source),
                "jobs": [j.name for j in created],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    cfg = cfg.with_overrides(project__job_names=[j.name for j in created])
    _say(f"[run] 导入 {len(created)} 张到 {cfg.work_dir}，本次输出 {run_dir}")

    flux = cfg.get("generate.profile") == FLUX_PROFILE
    if flux:
        _say("[run] FLUX.2 Klein 4B 直接读取原图，跳过提词和控制图")
    for skip, stage in (
        (flux or args.skip_extract, cmd_extract),
        (flux or args.skip_control, cmd_control),
        (args.skip_generate, cmd_generate),
        (False, cmd_postprocess),
    ):
        if not skip:
            status = stage(cfg, args)
            if status:
                _say(f"[run] {stage.__name__.removeprefix('cmd_')} 失败，停止后续阶段")
                return status
    return cmd_eval(cfg, args)


# ------------------------------------------------------------------ 入口
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="lineart", description="图 → 特征 → 提示词 → 线稿（路线 A）")
    parser.add_argument("--config", default=None, help="配置文件路径，默认 configs/lineart.yaml")
    parser.add_argument("--version", action="version", version=f"lineart {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--only", default=None, help="只处理名字包含该子串的任务")
        p.add_argument("--limit", type=int, default=None, help="最多处理 N 个任务")
        p.add_argument("--force", action="store_true", help="覆盖已有产物")

    p_ing = sub.add_parser("ingest", help="阶段 0：导入图片，建 work/<job>/ 任务目录")
    p_ing.add_argument("--input", required=True, help="图片文件或目录")
    add_common(p_ing)
    p_ing.set_defaults(func=cmd_ingest, dry_run=False, seed=None, unload_after=False, semantic=False)

    p_run = sub.add_parser("run", help="一键跑全流程")
    p_run.add_argument("--input", required=True, help="图片文件或目录")
    p_run.add_argument("--skip-extract", action="store_true")
    p_run.add_argument("--skip-control", action="store_true")
    p_run.add_argument("--skip-generate", action="store_true")
    p_run.add_argument("--seed", type=int, default=None, help="覆盖生成种子")
    p_run.add_argument("--rebuild-prompt", action="store_true", help="按当前风格重建提示词（覆盖手工编辑）")
    p_run.add_argument("--semantic", action="store_true", help="额外计算 CLIP 语义相似度")
    p_run.add_argument("--run-name", default=None, help="输出目录名（默认 out/<日期-时间>；同名目录复用）")
    add_common(p_run)
    p_run.set_defaults(func=cmd_run, dry_run=False, seed=None, unload_after=True)

    p_ext = sub.add_parser("extract", help="阶段 1：Qwen2.5-VL 提特征")
    add_common(p_ext)
    p_ext.add_argument("--unload-after", action="store_true", help="跑完释放显存")
    p_ext.set_defaults(func=cmd_extract, dry_run=False, seed=None, semantic=False)

    p_ctrl = sub.add_parser("control", help="阶段 2：生成线稿控制图")
    add_common(p_ctrl)
    p_ctrl.set_defaults(func=cmd_control, dry_run=False, seed=None, unload_after=False, semantic=False)

    p_gen = sub.add_parser("generate", help="阶段 3：调用 ComfyUI 生成")
    add_common(p_gen)
    p_gen.add_argument("--seed", type=int, default=None)
    p_gen.add_argument("--dry-run", action="store_true", help="只构建并校验工作流，不提交")
    p_gen.add_argument("--rebuild-prompt", action="store_true", help="按当前风格重建提示词（覆盖手工编辑）")
    p_gen.set_defaults(func=cmd_generate, unload_after=False, semantic=False)

    p_post = sub.add_parser("postprocess", help="阶段 4：二值化/去噪/线宽")
    add_common(p_post)
    p_post.add_argument("--run-name", default=None, help="写入哪次运行的目录（默认最近一次）")
    p_post.set_defaults(func=cmd_postprocess, dry_run=False, seed=None, unload_after=False, semantic=False)

    p_eval = sub.add_parser("eval", help="阶段 5：质检出 CSV")
    add_common(p_eval)
    p_eval.add_argument("--semantic", action="store_true")
    p_eval.add_argument("--run-name", default=None, help="评估哪次运行的目录（默认最近一次）")
    p_eval.set_defaults(func=cmd_eval, dry_run=False, seed=None, unload_after=False)

    p_doc = sub.add_parser("doctor", help="环境自检")
    p_doc.set_defaults(func=cmd_doctor, only=None, limit=None, force=False, dry_run=False, seed=None,
                        unload_after=False, semantic=False)
    return parser


def main(argv: list[str] | None = None) -> int:
    _fix_console()
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        cfg = load_config(args.config)
    except Exception as exc:  # noqa: BLE001
        print(f"配置加载失败: {exc}", file=sys.stderr)
        return 2
    return args.func(cfg, args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
