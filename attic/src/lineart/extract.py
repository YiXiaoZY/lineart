# -*- coding: utf-8 -*-
"""阶段 1：图 → 结构化属性（Qwen2.5-VL，本地 transformers 或 OpenAI 兼容服务）。

两个 backend 共用同一套 prompt 与解析逻辑：
  - transformers：单机直跑（8G 显存建议 3B fp16 + device_map=auto 溢出到内存）
  - openai      ：连 vLLM / LMDeploy 起的 OpenAI 兼容端点，迁服务器后只改配置
"""
from __future__ import annotations

import base64
import gc
import io
import json
import math
import time
from pathlib import Path
from typing import Any

from PIL import Image

from .prompt import _clean_bbox, normalize_attributes, parse_json_lenient

SYSTEM_PROMPT = (
    "You are a precise visual keyword extractor for an image-to-lineart pipeline. "
    "You describe only the central subject, in short English keyword tags. "
    "You only output a single JSON object, never prose, never markdown fences."
)

USER_PROMPT = """Look at the image and extract the keywords needed to redraw its MAIN SUBJECT as a black-and-white lineart.

Return ONE JSON object with exactly these keys:

{
  "subject_type": "human" | "cat" | "animal" | "object" | "scenery" | "other",
  "count": <integer, number of main subjects>,
  "subject": "<central subject, 3-10 words, comma separated tags>",
  "framing": "<full body | upper body | close-up | headshot | wide shot>",
  "pose": "<body pose / action, comma separated tags>",
  "expression": "<facial expression, or ''>",
  "clothing": "<clothing, or ''>",
  "accessories": "<glasses, hat, bag, jewelry, or ''>",
  "scene": "<background, 6 words max>",
  "lighting": "",
  "bbox": [<x1>, <y1>, <x2>, <y2>],
  "notes": "<distinctive features: fur pattern, hairstyle, markings; or ''>"
}

Field rules:
- "subject": the single most prominent thing in the middle of the frame. Tags, e.g. "young woman, long wavy hair, round face" or "fluffy tabby cat, big round eyes".
- "framing": how much of the subject is visible, pick one value above.
- "pose": e.g. "sitting, hands on knees, looking up".
- "clothing": e.g. "white shirt, denim overalls".
- "bbox": tight box around the main subject, coordinates normalized to 0-1000 with (0,0) at top-left. Include the whole body/head, exclude background.
- "notes": only what makes this subject recognizable; skip generic adjectives.

Hard rules:
- Keywords only: lowercase, comma separated, short. NO full sentences, NO "the image shows", NO captions.
- Describe ONLY the main subject. Ignore other small objects, background clutter, text, logos, borders, watermarks.
- Do NOT mention colors, art style, medium, camera, lighting or quality words — those are fixed downstream.
- Use "" when something is not clearly visible.
- "bbox" must be 4 integers, x1 < x2, y1 < y2, all within 0-1000.
- Output ONE JSON object only. No explanation, no code fence.
"""

# 3B 模型在长 schema 里经常忽略 bbox，所以单独问一次（短的 grounding 提示成功率更高）
BBOX_SYSTEM = "You are a precise object grounding model. You answer with JSON only."

BBOX_PROMPT = """Locate the MAIN SUBJECT of this image (the single most prominent thing near the center).

Reply with ONLY this JSON, no other text:
{"bbox_2d": [x1, y1, x2, y2]}

Rules:
- 4 integers in ABSOLUTE PIXELS of this image, (0,0) = top-left corner.
- x1 < x2, y1 < y2.
- The box must cover the whole subject (head to feet, ears to tail), not just the face.
- Exclude background clutter, furniture, text and watermarks.
"""


def _fit_image(img: Image.Image, max_pixels: int) -> Image.Image:
    """按像素预算等比缩放，避免 8G 卡上视觉 token 爆炸。"""
    img = img.convert("RGB")
    w, h = img.size
    if w * h <= max_pixels:
        return img
    scale = math.sqrt(max_pixels / float(w * h))
    return img.resize((max(64, int(w * scale)), max(64, int(h * scale))), Image.LANCZOS)


class BaseExtractor:
    def extract(self, image_path: str | Path) -> dict[str, Any]:
        raise NotImplementedError

    def close(self) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class TransformersQwenVL(BaseExtractor):
    """本地 transformers 推理。模型延迟加载，避免仅做后处理时占用显存。"""

    def __init__(
        self,
        model_id: str,
        dtype: str = "float16",
        device_map: str | None = "auto",
        max_pixels: int = 921600,
        max_new_tokens: int = 512,
        max_memory: dict | None = None,
    ):
        self.model_id = model_id
        self.dtype = dtype
        self.device_map = device_map
        self.max_pixels = max_pixels
        self.max_new_tokens = max_new_tokens
        self.max_memory = max_memory or {}
        self._model = None
        self._processor = None

    # ---------- 加载 ----------
    def _model_classes(self):
        """transformers 4.x / 5.x 的类名与推荐入口不同，按可用性降级。"""
        import transformers

        candidates = [
            getattr(transformers, "AutoModelForImageTextToText", None),
            getattr(transformers, "Qwen2_5_VLForConditionalGeneration", None),
            getattr(transformers, "Qwen2VLForConditionalGeneration", None),
        ]
        return [c for c in candidates if c is not None]

    def _load(self):
        if self._model is not None:
            return
        import torch
        from transformers import AutoProcessor

        dtype_map = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }
        torch_dtype = dtype_map.get(self.dtype, torch.float16)
        if not torch.cuda.is_available():
            torch_dtype = torch.float32
            self.device_map = None

        classes = self._model_classes()
        if not classes:
            raise RuntimeError("当前 transformers 不支持 Qwen2.5-VL，请升级到 >= 4.49 或改走 extract.backend=openai")

        last_error: Exception | None = None
        for cls in classes:
            for dtype_key in ("dtype", "torch_dtype"):
                kwargs: dict[str, Any] = {dtype_key: torch_dtype}
                if self.device_map:
                    kwargs["device_map"] = self.device_map
                    if self.max_memory:
                        kwargs["max_memory"] = self.max_memory
                try:
                    self._model = cls.from_pretrained(self.model_id, **kwargs)
                    break
                except (TypeError, ValueError) as exc:
                    last_error = exc
                    continue
            if self._model is not None:
                break
        if self._model is None:
            raise RuntimeError(f"加载 {self.model_id} 失败: {last_error}")

        self._model.eval()
        self._processor = AutoProcessor.from_pretrained(self.model_id, min_pixels=256 * 28 * 28)

    # ---------- 推理 ----------
    def _chat(self, img: Image.Image, system: str, user: str) -> str:
        self._load()
        import torch

        messages = [
            {"role": "system", "content": [{"type": "text", "text": system}]},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": img},
                    {"type": "text", "text": user},
                ],
            },
        ]
        text = self._processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self._processor(text=[text], images=[img], padding=True, return_tensors="pt")
        device = next(self._model.parameters()).device
        inputs = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in inputs.items()}

        with torch.inference_mode():
            generated = self._model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        trimmed = generated[:, inputs["input_ids"].shape[1] :]
        return self._processor.batch_decode(trimmed, skip_special_tokens=True)[0]

    def ask(self, image_path: str | Path, system: str = SYSTEM_PROMPT, user: str = USER_PROMPT) -> str:
        with Image.open(Path(image_path)) as raw:
            img = _fit_image(raw, self.max_pixels)
        return self._chat(img, system, user)

    def extract(self, image_path: str | Path) -> dict[str, Any]:
        return normalize_attributes(parse_json_lenient(self.ask(image_path)))

    def close(self) -> None:
        if self._model is None:
            return
        try:
            import torch

            del self._model
            self._model = None
            self._processor = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            self._model = None


class OpenAICompatExtractor(BaseExtractor):
    """连 vLLM / LMDeploy 的 /v1/chat/completions；迁服务器时无需改代码。"""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "EMPTY",
        max_pixels: int = 921600,
        max_new_tokens: int = 512,
        temperature: float = 0.0,
        timeout: int = 120,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.max_pixels = max_pixels
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.timeout = timeout

    def _data_url(self, path: Path) -> str:
        with Image.open(path) as raw:
            img = _fit_image(raw, self.max_pixels)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    def ask(self, image_path: str | Path, system: str = SYSTEM_PROMPT, user: str = USER_PROMPT) -> str:
        import requests

        payload = {
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_new_tokens,
            "messages": [
                {"role": "system", "content": system},
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": self._data_url(Path(image_path))}},
                        {"type": "text", "text": user},
                    ],
                },
            ],
        }
        resp = requests.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            json=payload,
            timeout=self.timeout,
        )
        if resp.status_code >= 400:
            raise RuntimeError(f"VLM 服务返回 {resp.status_code}: {resp.text[:300]}")
        return resp.json()["choices"][0]["message"]["content"]

    def extract(self, image_path: str | Path) -> dict[str, Any]:
        return normalize_attributes(parse_json_lenient(self.ask(image_path)))


def resolve_model_id(cfg) -> str:
    """model_id 可以写 HF 仓库名，也可以写项目内相对路径（models/Qwen2.5-VL-3B-Instruct）。

    写相对路径的好处：权重跟仓库一起搬走，迁到服务器不用改任何东西。
    """
    raw = str(cfg.get("extract.model_id", "Qwen/Qwen2.5-VL-3B-Instruct")).strip()
    if not raw:
        raw = "Qwen/Qwen2.5-VL-3B-Instruct"
    candidate = Path(raw)
    if not candidate.is_absolute():
        try:
            resolved = Path(cfg.path_of(raw))
            if resolved.exists():
                return str(resolved)
        except Exception:  # noqa: BLE001
            pass
    return raw


def make_extractor(cfg) -> BaseExtractor:
    backend = str(cfg.get("extract.backend", "transformers")).lower()
    max_pixels = int(cfg.get("extract.max_pixels", 921600) or 921600)
    if backend == "openai":
        return OpenAICompatExtractor(
            base_url=cfg.get("extract.openai.base_url", "http://127.0.0.1:8000/v1"),
            model=cfg.get("extract.openai.model", "") or cfg.get("extract.model_id", ""),
            api_key=cfg.get("extract.openai.api_key", "EMPTY"),
            max_pixels=max_pixels,
            max_new_tokens=int(cfg.get("extract.max_new_tokens", 512)),
            temperature=float(cfg.get("extract.temperature", 0.0)),
        )
    max_memory = cfg.get("extract.max_memory", {}) or {}
    return TransformersQwenVL(
        model_id=resolve_model_id(cfg),
        dtype=cfg.get("extract.dtype", "float16"),
        device_map=cfg.get("extract.device_map", "auto"),
        max_pixels=max_pixels,
        max_new_tokens=int(cfg.get("extract.max_new_tokens", 512)),
        max_memory=max_memory,
    )


def detect_bbox(extractor: BaseExtractor, image_path: Path) -> list[int]:
    """单独问一次主体框，返回 0-1000 归一化坐标；失败就返回 []，绝不让流水线挂掉。

    Qwen2.5-VL 的原生 grounding 格式是 {"bbox_2d": [...]} 且用绝对像素坐标，
    比塞进长 schema 的 0-1000 归一化坐标靠谱得多（后者实测直接给错半张图）。
    """
    ask = getattr(extractor, "ask", None)
    if ask is None:
        return []
    try:
        with Image.open(image_path) as raw:
            fitted = _fit_image(raw, int(getattr(extractor, "max_pixels", 921600) or 921600))
        width, height = fitted.size
        text = ask(image_path, system=BBOX_SYSTEM, user=BBOX_PROMPT)
    except Exception:  # noqa: BLE001
        return []

    data = parse_json_lenient(text)
    if not isinstance(data, dict):
        return []
    box = data.get("bbox_2d") or data.get("bbox") or data.get("box_2d") or []
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return []
    try:
        vals = [float(v) for v in box]
    except (TypeError, ValueError):
        return []

    # 模型偶尔还是给 0-1000 归一化坐标，按超出图像边界判断
    if max(vals) > max(width, height) * 1.05:
        vals = [v / 1000.0 * (width if i % 2 == 0 else height) for i, v in enumerate(vals)]

    x1, y1, x2, y2 = vals
    x1, x2 = max(0.0, min(x1, width)), max(0.0, min(x2, width))
    y1, y2 = max(0.0, min(y1, height)), max(0.0, min(y2, height))
    if x2 - x1 < 8 or y2 - y1 < 8:
        return []
    norm = [
        int(round(x1 / width * 1000)),
        int(round(y1 / height * 1000)),
        int(round(x2 / width * 1000)),
        int(round(y2 / height * 1000)),
    ]
    return _clean_bbox(norm)


def extract_to_json(extractor: BaseExtractor, image_path: Path, out_path: Path, bbox: bool = True) -> dict:
    started = time.time()
    attrs = extractor.extract(image_path)
    if bbox and not attrs.get("bbox"):
        found = detect_bbox(extractor, image_path)
        if found:
            attrs["bbox"] = found
    attrs["_meta"] = {"model_seconds": round(time.time() - started, 2), "source": image_path.name}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(attrs, ensure_ascii=False, indent=2), encoding="utf-8")
    return attrs
