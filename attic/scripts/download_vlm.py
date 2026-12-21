"""预下载 Qwen2.5-VL 权重（可选，extract 首次运行也会自动下）。

用法::

    python scripts/download_vlm.py                 # 3B（8G 卡推荐）
    python scripts/download_vlm.py --model 7B      # 7B（16G+）
    python scripts/download_vlm.py --mirror        # 走 hf-mirror.com
"""

from __future__ import annotations

import argparse
import os
import sys


MODELS = {
    "3B": "Qwen/Qwen2.5-VL-3B-Instruct",
    "7B": "Qwen/Qwen2.5-VL-7B-Instruct",
}


def main() -> int:
    parser = argparse.ArgumentParser(description="下载 Qwen2.5-VL 到 HuggingFace 缓存")
    parser.add_argument("--model", default="3B", choices=sorted(MODELS), help="3B / 7B")
    parser.add_argument("--dir", default=None, help="下载到指定目录（默认用 HF 缓存）")
    parser.add_argument("--mirror", action="store_true", help="使用 hf-mirror.com 镜像")
    parser.add_argument("--token", default=None, help="HF token（私有仓库才需要）")
    args = parser.parse_args()

    if args.mirror:
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
        print("[i] HF_ENDPOINT=https://hf-mirror.com")

    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("缺少 huggingface_hub：pip install huggingface_hub", file=sys.stderr)
        return 2

    repo_id = MODELS[args.model]
    print(f"[i] 下载 {repo_id} ...")
    path = snapshot_download(
        repo_id=repo_id,
        local_dir=args.dir,
        token=args.token,
        # 不要把 .bin 也下一遍，safetensors 够了
        ignore_patterns=["*.bin", "*.h5", "*.msgpack", "*.onnx", "*.gguf"],
        resume_download=True,
    )
    print(f"[ok] 已就绪: {path}")
    print("     把 configs/lineart.yaml 的 extract.model_id 改成这个路径也能用（离线更快）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
