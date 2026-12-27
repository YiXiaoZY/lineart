# -*- coding: utf-8 -*-
"""阿里云百炼生图客户端（qwen-image-3.0-pro 等）：照片 + 指令 -> 一张 PNG。

只依赖 requests + Pillow。Key 从环境变量或项目根目录的 .env 读，不写进配置、不打印。
接口文档：https://help.aliyun.com/zh/model-studio/qwen-image-generation-and-editing-api-reference
"""
from __future__ import annotations

import base64
import io
import os
import time
from pathlib import Path

import requests
from PIL import Image, ImageOps

DEFAULT_URL = "https://dashscope.aliyuncs.com/api/v1/services/aigc/multimodal-generation/generation"
DEFAULT_MODEL = "qwen-image-3.0-pro"
MAX_IMAGES = 3
RETRY_STATUS = {429, 500, 502, 503, 504}


class DashScopeError(RuntimeError):
    pass


def read_env_file(path: Path) -> dict[str, str]:
    """读 KEY=VALUE 格式的 .env；没有这个文件就返回空。"""
    out: dict[str, str] = {}
    path = Path(path)
    if not path.is_file():
        return out
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        out[key.strip()] = value.strip().strip("\"'").strip()
    return out


def encode_image(path: Path, max_side: int = 2048) -> str:
    """按 EXIF 摆正、缩到 max_side、重新编码（顺带去掉定位等 EXIF），返回 data URL。"""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        if im.mode in ("RGBA", "LA", "P"):
            im = im.convert("RGBA")
            bg = Image.new("RGB", im.size, "white")
            bg.paste(im, mask=im.getchannel("A"))
            im = bg
        else:
            im = im.convert("RGB")
        if max(im.size) > max_side:
            im.thumbnail((max_side, max_side))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=92)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


class DashScopeClient:
    def __init__(self, api_key: str, *, url: str = DEFAULT_URL, model: str = DEFAULT_MODEL,
                 timeout_s: float = 300, retries: int = 4):
        if not api_key:
            raise DashScopeError("没有 DASHSCOPE_API_KEY：把 .env.example 复制成 .env 并填上 Key")
        self._key = api_key
        self.url = url
        self.model = model
        self.timeout_s = timeout_s
        self.retries = retries
        self._session = requests.Session()

    @classmethod
    def from_env(cls, env_file: Path, **kw) -> "DashScopeClient":
        """系统环境变量优先，其次 .env。"""
        env = {**read_env_file(env_file), **{k: v for k, v in os.environ.items() if v}}
        return cls(env.get("DASHSCOPE_API_KEY", ""),
                   url=env.get("DASHSCOPE_IMAGE_URL") or DEFAULT_URL,
                   model=env.get("DASHSCOPE_IMAGE_MODEL") or DEFAULT_MODEL, **kw)

    # ---------------- 请求 ----------------
    def build_payload(self, images: list[Path], prompt: str, params: dict | None = None) -> dict:
        if not 1 <= len(images) <= MAX_IMAGES:
            raise DashScopeError(f"输入图要 1~{MAX_IMAGES} 张，给了 {len(images)} 张")
        content = [{"image": encode_image(p)} for p in images] + [{"text": prompt}]
        parameters = {"n": 1, "watermark": False}
        parameters.update({k: v for k, v in (params or {}).items() if v not in (None, "")})
        return {"model": self.model,
                "input": {"messages": [{"role": "user", "content": content}]},
                "parameters": parameters}

    def _post(self, payload: dict) -> dict:
        headers = {"Authorization": f"Bearer {self._key}"}
        for attempt in range(self.retries + 1):
            last = attempt == self.retries
            try:
                resp = self._session.post(self.url, json=payload, headers=headers,
                                          timeout=(15, self.timeout_s))
            except requests.ReadTimeout as exc:
                # 对方可能已经出图计费，不自动重试
                raise DashScopeError(f"百炼 {self.timeout_s:.0f}s 内没有返回") from exc
            except requests.RequestException as exc:
                if last:
                    raise DashScopeError(f"连不上百炼：{type(exc).__name__}") from exc
            else:
                if resp.status_code == 200:
                    return resp.json()
                if last or resp.status_code not in RETRY_STATUS:
                    raise DashScopeError(self._explain(resp))
            time.sleep(3 * 2 ** attempt)      # 3、6、12、24 秒：限流（429）要等一会儿才放行
        raise AssertionError("unreachable")

    @staticmethod
    def _explain(resp) -> str:
        try:
            body = resp.json()
        except ValueError:
            body = {}
        code = str(body.get("code") or "")
        msg = str(body.get("message") or resp.text or "")[:300]
        hint = ""
        if resp.status_code == 401:
            hint = "（检查 .env 里的 Key，且必须是北京地域创建的）"
        elif code == "Arrearage":
            hint = "（阿里云账号欠费，到控制台充值后再试）"
        elif "DataInspection" in code:
            hint = "（内容审核没通过，换一张照片）"
        return f"百炼返回 HTTP {resp.status_code} {code}: {msg}{hint}"

    # ---------------- 对外 ----------------
    def check_key(self) -> None:
        """发一个缺参数的请求验证 Key：不会出图、不计费。Key 不对时抛 DashScopeError。"""
        try:
            resp = self._session.post(self.url, json={"model": self.model, "input": {}},
                                      headers={"Authorization": f"Bearer {self._key}"}, timeout=20)
        except requests.RequestException as exc:
            raise DashScopeError(f"连不上百炼：{type(exc).__name__}") from exc
        if resp.status_code in (401, 403) or resp.status_code >= 500:
            raise DashScopeError(self._explain(resp))

    def ask(self, image: Path, question: str, *, model: str) -> str:
        """看图问答（视觉理解模型，同一个接口、同一个 Key），返回文字。"""
        body = self._post({
            "model": model,
            "input": {"messages": [{"role": "user", "content": [
                {"image": encode_image(image, max_side=1024)}, {"text": question}]}]},
            "parameters": {"enable_thinking": False},
        })
        try:
            content = body["output"]["choices"][0]["message"]["content"]
            text = content if isinstance(content, str) else "".join(c.get("text", "") for c in content)
        except (KeyError, IndexError, TypeError, AttributeError):
            text = ""
        if not text.strip():
            raise DashScopeError(f"{model} 没有返回文字")
        return text.strip()

    def generate(self, images: list[Path], prompt: str, dest: Path,
                 params: dict | None = None) -> dict:
        """出一张图存成 dest（PNG），返回 {"usage", "request_id"}。"""
        body = self._post(self.build_payload(images, prompt, params))
        try:
            content = body["output"]["choices"][0]["message"]["content"]
            image = next(c["image"] for c in content if c.get("image"))
        except (KeyError, IndexError, TypeError, StopIteration):
            raise DashScopeError(
                f"百炼没有返回图片：{body.get('code', '')} {body.get('message', '')}".strip()) from None
        data = self._fetch(image)
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(io.BytesIO(data)) as im:
            im.save(dest, format="PNG")
        return {"usage": body.get("usage") or {}, "request_id": body.get("request_id", "")}

    def _fetch(self, image: str) -> bytes:
        if image.startswith("data:"):
            return base64.b64decode(image.split(",", 1)[1])
        # 图已经生成并计费，下载失败要多试几次
        for attempt in range(4):
            try:
                resp = self._session.get(image, timeout=60)   # 签名 URL，不带 Key
                resp.raise_for_status()
                return resp.content
            except requests.RequestException as exc:
                if attempt == 3:
                    raise DashScopeError(f"图已生成但下载失败：{type(exc).__name__}") from None
                time.sleep(1 + attempt)
        raise AssertionError("unreachable")
