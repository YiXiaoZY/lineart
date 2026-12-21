# -*- coding: utf-8 -*-
"""属性 JSON → 提示词。纯函数，无模型依赖，便于单测。

设计要点：不把 VLM 的自由描述直接当 prompt，而是先落成结构化属性，
再按 carry_over / resample 策略决定哪些字段继承原图、哪些丢弃重采样。
"""
from __future__ import annotations

import re
from typing import Any, Iterable

# 颜色词：线稿是单色的，继承颜色描述会诱导模型上色或加灰阶
COLOR_WORDS = {
    "black", "white", "grey", "gray", "silver", "red", "orange", "yellow", "gold", "golden",
    "green", "cyan", "teal", "blue", "navy", "purple", "violet", "pink", "magenta", "brown",
    "tan", "beige", "cream", "ivory", "maroon", "olive", "khaki", "turquoise", "lavender",
    "color", "colors", "colored", "colored", "colorful", "multicolored", "rainbow",
    "vibrant", "saturated", "pastel", "neon",
}

FIELD_ORDER = ["subject", "framing", "pose", "expression", "clothing", "accessories", "scene"]
DEFAULT_SCHEMA: dict[str, Any] = {
    "subject_type": "",
    "count": 1,
    "subject": "",
    "framing": "",
    "pose": "",
    "expression": "",
    "clothing": "",
    "accessories": "",
    "scene": "",
    "lighting": "",
    "notes": "",
    "bbox": [],
}

_WS_RE = re.compile(r"\s+")
_TAG_SEP_RE = re.compile(r"[,，;；\n]+")


def _clean_bbox(raw: Any) -> list[int]:
    """主体框：[x1,y1,x2,y2]，0-1000 归一化坐标；不合法就当没有。"""
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        return []
    try:
        vals = [int(round(float(v))) for v in raw]
    except (TypeError, ValueError):
        return []
    vals = [max(0, min(1000, v)) for v in vals]
    x1, y1, x2, y2 = vals
    if x1 >= x2 or y1 >= y2:
        return []
    return vals


def _clean(text: Any) -> str:
    if text is None:
        return ""
    if isinstance(text, (list, tuple)):
        text = ", ".join(str(t) for t in text)
    text = str(text).strip()
    text = _WS_RE.sub(" ", text)
    return text.strip(" ,，.;；")


def strip_colors(text: str) -> str:
    """去掉颜色形容词，保留其余描述。'a fluffy grey tabby cat' -> 'a fluffy tabby cat'."""
    if not text:
        return ""
    out: list[str] = []
    for token in re.split(r"([\s,]+)", text):
        if not token.strip():
            out.append(token)
            continue
        if token.strip().lower() in COLOR_WORDS:
            continue
        out.append(token)
    return _WS_RE.sub(" ", "".join(out)).strip(" ,")


def normalize_attributes(raw: dict | None) -> dict[str, Any]:
    """把 VLM 返回的任意 JSON 规整成固定 schema，缺字段补空串。"""
    attrs = dict(DEFAULT_SCHEMA)
    for key, value in (raw or {}).items():
        if key in attrs:
            attrs[key] = value
    # count 容错：可能是 "1"、1、None
    try:
        count = int(attrs.get("count") or 1)
    except (TypeError, ValueError):
        count = 1
    attrs["count"] = max(1, min(count, 8))
    for key in (
        "subject_type", "subject", "framing", "pose", "expression", "clothing",
        "accessories", "scene", "lighting", "notes",
    ):
        attrs[key] = _clean(attrs[key])
    attrs["bbox"] = _clean_bbox(attrs.get("bbox"))
    return attrs


def merge_tags(attrs: dict[str, Any], tags: Iterable[str], max_tags: int = 12) -> dict[str, Any]:
    """把 WD14 类标签作为补充词拼到 subject 之后（标签对 SD 语义更友好）。"""
    tags = [str(t).strip().replace("_", " ") for t in tags if str(t).strip()]
    seen, picked = set(), []
    for tag in tags:
        low = tag.lower()
        if low in seen:
            continue
        seen.add(low)
        picked.append(tag)
        if len(picked) >= max_tags:
            break
    if picked:
        attrs = dict(attrs)
        attrs["notes"] = _clean(", ".join(filter(None, [attrs.get("notes", ""), ", ".join(picked)])))
    return attrs


def select_fields(attrs: dict[str, Any], carry_over: Iterable[str], resample: Iterable[str]) -> dict[str, str]:
    """按策略挑出最终进入 prompt 的字段。

    carry_over 中的字段继承原图；resample 中的字段丢弃。
    未列出的字段按 carry_over 处理（保守继承）。
    """
    carry = {c.strip() for c in carry_over}
    drop = {c.strip() for c in resample}
    chosen: dict[str, str] = {}
    for field in FIELD_ORDER:
        value = _clean(attrs.get(field, ""))
        if not value:
            continue
        if field in drop:
            continue
        if field in carry or field not in drop:
            chosen[field] = value
    return chosen


def build_prompt(
    attrs: dict[str, Any],
    style_tokens: Iterable[str],
    quality_tokens: Iterable[str],
    negative_tokens: Iterable[str],
    carry_over: Iterable[str] = ("subject", "pose", "expression"),
    resample: Iterable[str] = ("scene", "lighting"),
    strip_colors_enabled: bool = True,
    extra_positive: str = "",
    extra_negative: str = "",
    simplify_details: bool = False,
    style_first: bool = False,
) -> tuple[str, str]:
    """生成 (positive, negative)。"""
    attrs = normalize_attributes(attrs)
    if simplify_details:
        attrs = dict(attrs)
        # 花纹、毛发等识别细节不进入极简版；保留主体种类、构图和姿态。
        attrs["subject"] = attrs["subject_type"] or attrs["subject"]
        attrs["notes"] = ""
    fields = select_fields(attrs, carry_over, resample)

    subject = fields.get("subject", "") or "a subject"
    count = attrs.get("count", 1)
    if count > 1 and not re.search(r"\b\d+\b", subject):
        subject = f"{count} {subject}"

    parts: list[str] = [subject]
    for field in ("framing", "pose", "expression", "clothing", "accessories", "scene"):
        if fields.get(field):
            parts.append(fields[field])
    notes = _clean(attrs.get("notes", ""))
    if notes:
        parts.append(notes)

    if strip_colors_enabled:
        parts = [strip_colors(p) for p in parts]

    style = ", ".join(dict.fromkeys(_clean(t) for t in style_tokens if _clean(t)))
    quality = ", ".join(dict.fromkeys(_clean(t) for t in quality_tokens if _clean(t)))
    content = ", ".join(parts)
    lead = (style, content) if style_first else (content, style)
    positive = _dedupe_tags(", ".join(x for x in (*lead, quality, _clean(extra_positive)) if x))

    negatives = [_clean(t) for t in negative_tokens if _clean(t)]
    negatives.append(_clean(extra_negative))
    negative = ", ".join(dict.fromkeys(n for n in negatives if n))
    return positive, negative


def _dedupe_tags(text: str) -> str:
    """按 tag 去重（保留首次出现顺序）。

    为什么要做到 tag 级：VLM 会同时给出 "alert expression"（subject 里）和 "alert"（expression 里），
    SD1.5 的 CLIP 只有 77 token，重复词白吃预算还降低权重集中度。
    """
    seen: set[str] = set()
    out: list[str] = []
    for tag in text.split(","):
        norm = re.sub(r"\s+", " ", tag).strip().lower()
        if not norm or norm in seen:
            continue
        seen.add(norm)
        out.append(norm)
    return ", ".join(out)


def resolve_style(cfg) -> dict[str, Any]:
    """读出当前风格预设：presets.<style_preset> 覆盖 prompt 顶层的同名键。

    这样换风格只改 style_preset 一行（ghibli_lineart / clean_anime_lineart / pencil_sketch），
    不用整段重写 token 列表。
    """
    section = cfg.section("prompt") if hasattr(cfg, "section") else (cfg or {})
    name = str(section.get("style_preset") or "").strip()
    presets = section.get("presets") or {}
    preset = presets.get(name, {}) if name else {}

    def pick(key: str, default):
        value = preset.get(key)
        if value is not None:
            return value
        value = section.get(key)
        return default if value is None else value

    return {
        "name": name,
        "style_tokens": pick("style_tokens", []),
        "quality_tokens": pick("quality_tokens", []),
        "negative_tokens": pick("negative_tokens", []),
        "extra_positive": pick("extra_positive", ""),
        "extra_negative": pick("extra_negative", ""),
    }


def parse_json_lenient(text: str) -> dict:
    """从模型输出里抠出第一个完整的 JSON 对象（容忍 ```json 围栏与前后废话）。"""
    if not text:
        raise ValueError("模型返回为空")
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        import json

        return json.loads(cleaned)
    except Exception:
        pass

    import json

    start = cleaned.find("{")
    if start < 0:
        raise ValueError(f"未找到 JSON 对象: {text[:200]!r}")
    depth, in_str, escape = 0, False, False
    for i in range(start, len(cleaned)):
        ch = cleaned[i]
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return json.loads(cleaned[start : i + 1])
    raise ValueError(f"JSON 括号不闭合: {text[:200]!r}")
