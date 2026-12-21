"""生成一张带纹理的测试图（模拟照片），用于端到端冒烟测试。"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

out = Path(sys.argv[1] if len(sys.argv) > 1 else "smoke_in")
out.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(0)
w, h = 640, 480
arr = np.full((h, w, 3), 200, dtype=np.uint8)
arr[:, :, 2] = 170  # 偏暖背景
noise = rng.normal(0, 12, (h, w, 3))
arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
img = Image.fromarray(arr)
draw = ImageDraw.Draw(img)
# 一个“猫”的剪影 + 两只眼睛
draw.ellipse((200, 180, 380, 360), fill=(90, 70, 60))
draw.polygon([(220, 200), (250, 120), (285, 195)], fill=(90, 70, 60))
draw.polygon([(300, 195), (335, 120), (365, 200)], fill=(90, 70, 60))
draw.ellipse((255, 240, 285, 270), fill=(30, 30, 30))
draw.ellipse((315, 240, 345, 270), fill=(30, 30, 30))
draw.line((280, 320, 320, 320), fill=(30, 30, 30), width=4)
for i in range(12):
    draw.line((0, 400 + i * 6, w, 400 + i * 6), fill=(150, 140, 130), width=2)

path = out / "cat_with_texture.png"
img.save(path)
print(path)
