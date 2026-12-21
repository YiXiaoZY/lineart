"""先用本地 Qwen2.5-VL 看照片、抽出主体关键词，再交给 Qwen-Image-Edit 生图。

为什么要多这一步：直接给「统一提示词」时，模型不知道图里是猫还是人，只能靠猜，
泛化性差。先让视觉模型把「主体是什么、有什么特征、什么姿态、什么表情」写成结构化
JSON，再拼进编辑指令，换一张图就能自动换描述。

用法（命令行）::

    python -m lineart.describe 照片.webp            # 打印 JSON
    python -m lineart.describe 照片.webp -o out.json
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = ROOT / "models" / "Qwen2.5-VL-3B-Instruct"

SYSTEM = "你是一个只输出 JSON 的图像观察助手，不要输出任何解释文字。"

PROMPT = """看这张图，用 JSON 描述画面主体，字段如下：
{
  "subject": "主体是什么（中文，10 字以内，例如：一只橘色虎斑猫 / 一位年轻女性 / 一只柯基犬）",
  "subject_type": "cat | dog | person | cartoon | object | scene 选一个",
  "subject_en": "主体英文短描述，用于绘画提示词，例如：orange tabby cat sitting",
  "features": ["3~6 个外观特征，中文短词，例如：圆脸、大眼睛、条纹毛、白色胸口"],
  "pose": "姿态（中文，10 字以内，例如：正坐、趴着、侧身站）",
  "expression": "表情（中文，10 字以内，例如：好奇、微笑、发呆）",
  "background": "背景一句话（中文，可空）"
}
只输出这个 JSON。"""

_CACHE: dict[str, object] = {}


def _load(model_dir: Path):
    """加载处理器 + 模型（进程内缓存，第二次调用不再加载）。"""
    key = str(model_dir)
    if key in _CACHE:
        return _CACHE[key]

    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    processor = AutoProcessor.from_pretrained(
        str(model_dir), max_pixels=1024 * 1024, min_pixels=256 * 28 * 28)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        str(model_dir), dtype=torch.float16, device_map="auto",
        attn_implementation="sdpa", low_cpu_mem_usage=True,
    )
    model.eval()
    _CACHE[key] = (processor, model)
    return processor, model


def _clean_json(text: str) -> dict:
    text = text.strip()
    fenced = re.search(r"```(?:json)?\s*(.+?)```", text, re.S)
    if fenced:
        text = fenced.group(1).strip()
    start, end = text.find("{"), text.rfind("}")
    if start >= 0 and end > start:
        text = text[start:end + 1]
    try:
        data = json.loads(text)
    except Exception:  # noqa: BLE001  模型偶尔尾巴多一个逗号
        data = json.loads(re.sub(r",\s*([}\]])", r"\1", text))
    if not isinstance(data, dict):
        raise ValueError("模型没有返回 JSON 对象")
    return data


def describe_image(image: Path, *, model_dir: Path = DEFAULT_MODEL,
                   max_new_tokens: int = 320) -> dict:
    """把一张图丢给 Qwen2.5-VL，返回 {subject, subject_type, subject_en, features, ...}。"""
    import torch
    from PIL import Image as PILImage
    from qwen_vl_utils import process_vision_info  # type: ignore[import-not-found]

    processor, model = _load(Path(model_dir))
    with PILImage.open(image) as im:
        rgb = im.convert("RGB")
    messages = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
        {"role": "user", "content": [
            {"type": "image", "image": rgb},
            {"type": "text", "text": PROMPT},
        ]},
    ]
    chat = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True)
    images, videos = process_vision_info(messages)
    inputs = processor(text=[chat], images=images, videos=videos,
                       padding=True, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens,
                             do_sample=False)
    trimmed = out[:, inputs["input_ids"].shape[1]:]
    text = processor.batch_decode(trimmed, skip_special_tokens=True,
                                  clean_up_tokenization_spaces=False)[0]
    data = _clean_json(text)
    data["_raw"] = text.strip()
    return data


def subject_text(attrs: dict) -> str:
    """把结构化属性拼成一句话，供编辑指令的 {subject} 使用。"""
    parts: list[str] = []
    subject = str(attrs.get("subject") or "").strip()
    subject_en = str(attrs.get("subject_en") or "").strip()
    if subject:
        parts.append(subject)
    if subject_en:
        parts.append(f"（{subject_en}）")
    feats = [str(x).strip() for x in (attrs.get("features") or []) if str(x).strip()]
    if feats:
        parts.append("，" + "、".join(feats[:6]))
    for key in ("pose", "expression"):
        value = str(attrs.get(key) or "").strip()
        if value:
            parts.append("，" + value)
    return "".join(parts).strip("，")


def main(argv: list[str] | None = None) -> int:
    import argparse

    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass

    ap = argparse.ArgumentParser(description="看图抽关键词（本地 Qwen2.5-VL）")
    ap.add_argument("image", type=Path)
    ap.add_argument("-o", "--out", type=Path, default=None, help="把 JSON 写到该文件")
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--quiet", action="store_true", help="只写文件，不打印")
    args = ap.parse_args(argv)

    attrs = describe_image(args.image, model_dir=args.model)
    text = json.dumps(attrs, ensure_ascii=False, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    if not args.quiet:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
