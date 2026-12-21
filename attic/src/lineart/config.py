# -*- coding: utf-8 -*-
"""YAML 配置加载：默认值 + 深度合并 + ${ENV} 展开 + 相对路径解析。"""
from __future__ import annotations

import copy
import os
import re
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "lineart.yaml"

_ENV_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def _expand(value: Any) -> Any:
    if isinstance(value, str):
        return _ENV_RE.sub(
            lambda m: os.environ.get(m.group(1), m.group(2) if m.group(2) is not None else ""),
            value,
        )
    if isinstance(value, list):
        return [_expand(v) for v in value]
    if isinstance(value, dict):
        return {k: _expand(v) for k, v in value.items()}
    return value


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


DEFAULTS: dict[str, Any] = {
    "project": {"work_dir": "work", "out_dir": "out"},
    "extract": {
        "backend": "transformers",
        "model_id": "Qwen/Qwen2.5-VL-3B-Instruct",
        "dtype": "float16",
        "device_map": "auto",
        "max_pixels": 921600,
        "max_new_tokens": 512,
        "temperature": 0.0,
        "openai": {"base_url": "http://127.0.0.1:8000/v1", "api_key": "EMPTY", "model": ""},
    },
    "prompt": {"strip_colors": True, "carry_over": ["subject", "pose", "expression"], "resample": ["scene", "lighting"]},
    "control": {"backend": "opencv", "resolution": 1024},
    "generate": {
        "profile": "sd15",
        "comfy": {"base_url": "http://127.0.0.1:8188", "timeout_s": 600},
    },
    "postprocess": {"binarize": "otsu", "threshold": 180, "despeckle": 3, "line_width": 0, "close_gaps": 0, "invert": False},
}


class Config:
    """点号访问的只读配置视图。"""

    def __init__(self, data: dict, source: Path | None = None):
        self._data = data
        self.source = source

    # ---------- 访问 ----------
    def get(self, dotted: str, default: Any = None) -> Any:
        cur: Any = self._data
        for part in dotted.split("."):
            if not isinstance(cur, dict) or part not in cur:
                return default
            cur = cur[part]
        return cur

    def require(self, dotted: str) -> Any:
        sentinel = object()
        value = self.get(dotted, sentinel)
        if value is sentinel:
            raise KeyError(f"缺少配置项: {dotted}")
        return value

    def section(self, name: str) -> dict:
        value = self.get(name, {}) or {}
        if not isinstance(value, dict):
            raise TypeError(f"配置节 {name} 应为字典，实际为 {type(value).__name__}")
        return value

    def as_dict(self) -> dict:
        return copy.deepcopy(self._data)

    # ---------- 路径 ----------
    def path_of(self, dotted: str, default: str | None = None) -> Path:
        raw = self.get(dotted, default)
        if raw is None:
            raise KeyError(f"缺少路径配置: {dotted}")
        p = Path(os.path.expandvars(str(raw))).expanduser()
        return p if p.is_absolute() else (PROJECT_ROOT / p)

    @property
    def work_dir(self) -> Path:
        return self.path_of("project.work_dir", "work")

    @property
    def out_dir(self) -> Path:
        return self.path_of("project.out_dir", "out")

    def with_overrides(self, **dotted_kv: Any) -> "Config":
        data = self.as_dict()
        for dotted, value in dotted_kv.items():
            if value is None:
                continue
            cur = data
            parts = dotted.split("__")
            for part in parts[:-1]:
                cur = cur.setdefault(part, {})
            cur[parts[-1]] = value
        return Config(data, self.source)

    def __repr__(self) -> str:  # pragma: no cover
        return f"Config(source={self.source}, keys={list(self._data)})"


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> Config:
    src = Path(path).expanduser().resolve() if path else DEFAULT_CONFIG
    raw: dict = {}
    if src.exists():
        with open(src, "r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
    data = deep_merge(DEFAULTS, _expand(raw))
    if overrides:
        data = deep_merge(data, _expand(overrides))
    return Config(data, src if src.exists() else None)
