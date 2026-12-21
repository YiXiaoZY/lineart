import os, shutil, sys
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
from huggingface_hub import hf_hub_download
dest_dir = os.path.join(os.path.expanduser("~"), "Documents", "ComfyUI", "models", "checkpoints")
target = os.path.join(dest_dir, "sd15_base_emaonly.safetensors")
if os.path.exists(target) and os.path.getsize(target) > 3_000_000_000:
    print("already", os.path.getsize(target)); sys.exit(0)
tmp = target + ".part"
path = hf_hub_download("stable-diffusion-v1-5/stable-diffusion-v1-5", "v1-5-pruned-emaonly.safetensors",
                       local_dir=dest_dir, local_dir_use_symlinks=False)
print("downloaded", path, os.path.getsize(path))
os.replace(path, tmp); os.replace(tmp, target)
print("moved ->", target, os.path.getsize(target))
