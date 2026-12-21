"""从结构化识别结果选择独立的主体风格与生成参数。"""
from __future__ import annotations

import re

from .config import Config, deep_merge


def route_config(cfg: Config, attrs: dict) -> tuple[str, Config]:
    routing = cfg.section("routing")
    if not routing.get("enabled", False):
        return "default", cfg
    kind = str(attrs.get("subject_type", "")).strip().lower()
    subject = str(attrs.get("subject", "")).lower()
    routes = routing.get("routes", {})
    # 优先尊重类型；仅在 animal/other 等泛化类型下补看主体关键词。
    for name, route in routes.items():
        types = {str(t).lower() for t in route.get("subject_types", [])}
        if kind in types:
            return name, Config(deep_merge(cfg.as_dict(), route.get("overrides", {})), cfg.source)
    if kind in {"", "animal", "other", "object"}:
        for name, route in routes.items():
            if any(re.search(r"\b" + re.escape(word.lower()) + r"\b", subject)
                   for word in route.get("keywords", [])):
                return name, Config(deep_merge(cfg.as_dict(), route.get("overrides", {})), cfg.source)
    return "default", cfg
