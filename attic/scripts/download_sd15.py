# -*- coding: utf-8 -*-
"""下载 ComfyUI 用的 SD1.5 底模与 lineart ControlNet（走 hf-mirror）。"""
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")

from huggingface_hub import hf_hub_download

MODELS = Path.home() / "Documents" / "ComfyUI" / "models"

JOBS = [
    # (repo_id, 候选文件名, 目标目录, 目标文件名)
    ("gsdf/Counterfeit-V2.5", ["Counterfeit-V2.5_fp16.safetensors", "Counterfeit-V2.5.safetensors"],
     MODELS / "checkpoints", "counterfeit_v25_fp16.safetensors"),
    ("lllyasviel/control_v11p_sd15_lineart",
     ["diffusion_pytorch_model.fp16.safetensors", "diffusion_pytorch_model.safetensors"],
     MODELS / "controlnet", "control_v11p_sd15_lineart_fp16.safetensors"),
]


def grab(repo: str, names: list[str], dest_dir: Path, dest_name: str) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / dest_name
    if dest.exists() and dest.stat().st_size > 1024 * 1024:
        print(f"[skip] {dest.name} 已存在 {dest.stat().st_size / 1024**2:.0f} MB", flush=True)
        return dest

    last = None
    for name in names:
        for attempt in range(3):
            try:
                print(f"[get ] {repo}/{name} (attempt {attempt + 1})", flush=True)
                path = hf_hub_download(repo_id=repo, filename=name, local_dir=str(dest_dir / ".cache"),
                                       local_dir_use_symlinks=False)
                src = Path(path)
                if dest.exists():
                    dest.unlink()
                src.replace(dest)
                print(f"[ok  ] {dest.name} {dest.stat().st_size / 1024**2:.0f} MB", flush=True)
                return dest
            except Exception as exc:  # noqa: BLE001
                last = exc
                print(f"[err ] {exc}", flush=True)
                time.sleep(3)
    raise SystemExit(f"下载失败 {repo}: {last}")


for repo, names, dest_dir, dest_name in JOBS:
    grab(repo, names, dest_dir, dest_name)

print("ALL DONE", flush=True)
