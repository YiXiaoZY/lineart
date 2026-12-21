# -*- coding: utf-8 -*-
"""ComfyUI HTTP 客户端：上传 → 提交 → 轮询 → 取图。

只依赖 requests，不需要在管线进程里 import torch/comfy，天然适合“本地跑、以后迁服务器”。
"""
from __future__ import annotations

import io
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests
from PIL import Image


class ComfyError(RuntimeError):
    pass


@dataclass
class ComfyImage:
    filename: str
    subfolder: str
    type: str

    @property
    def reference(self) -> str:
        return f"{self.subfolder}/{self.filename}" if self.subfolder else self.filename


class ComfyClient:
    def __init__(self, base_url: str = "http://127.0.0.1:8188", timeout_s: int = 600, poll_s: float = 1.0):
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self.poll_s = poll_s
        self.client_id = str(uuid.uuid4())
        self._session = requests.Session()

    # ---------------- 基础 ----------------
    def _url(self, path: str) -> str:
        return f"{self.base_url}{path}"

    def ping(self, timeout: float = 5.0) -> dict:
        try:
            resp = self._session.get(self._url("/system_stats"), timeout=timeout)
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:  # noqa: BLE001
            raise ComfyError(f"连不上 ComfyUI ({self.base_url}): {exc}") from exc

    def interrupt(self) -> None:
        self._session.post(self._url("/interrupt"), timeout=10)

    # ---------------- 上传 ----------------
    def upload_image(self, path: Path, subfolder: str = "", overwrite: bool = True) -> str:
        """统一转 PNG 后上传，返回 LoadImage 可用的名字（subfolder/name）。"""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(path)

        with Image.open(path) as raw:
            img = raw.convert("RGB")
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        buf.seek(0)
        upload_name = f"{path.stem}.png"

        files = {"image": (upload_name, buf, "image/png")}
        data = {"overwrite": "true" if overwrite else "false", "type": "input"}
        if subfolder:
            data["subfolder"] = subfolder

        resp = self._session.post(self._url("/upload/image"), files=files, data=data, timeout=60)
        if resp.status_code >= 400:
            raise ComfyError(f"上传失败 {resp.status_code}: {resp.text[:300]}")
        info = resp.json()
        name = info.get("name", upload_name)
        sub = info.get("subfolder", subfolder) or ""
        return f"{sub}/{name}" if sub else name

    # ---------------- 提交 ----------------
    def submit(self, graph: dict[str, Any]) -> str:
        payload = {"prompt": graph, "client_id": self.client_id}
        resp = self._session.post(self._url("/prompt"), json=payload, timeout=60)
        if resp.status_code >= 400:
            detail = resp.text[:1200]
            try:
                body = resp.json()
                node_errors = body.get("node_errors") or {}
                if node_errors:
                    detail = "; ".join(
                        f"{nid}: {err.get('class_type','?')} -> "
                        + "; ".join(e.get("message", "") + " " + str(e.get("details", "")) for e in err.get("errors", []))
                        for nid, err in node_errors.items()
                    )
                elif body.get("error"):
                    detail = str(body["error"])
            except Exception:  # noqa: BLE001
                pass
            raise ComfyError(f"提交被拒 {resp.status_code}: {detail}")
        body = resp.json()
        prompt_id = body.get("prompt_id")
        if not prompt_id:
            raise ComfyError(f"响应里没有 prompt_id: {body}")
        return prompt_id

    # ---------------- 等待 ----------------
    def wait(self, prompt_id: str, timeout_s: int | None = None) -> dict:
        timeout_s = timeout_s or self.timeout_s
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            resp = self._session.get(self._url(f"/history/{prompt_id}"), timeout=30)
            if resp.status_code == 200:
                body = resp.json()
                entry = body.get(prompt_id)
                if entry:
                    status = entry.get("status", {}) or {}
                    if status.get("status_str") == "error":
                        messages = status.get("messages", [])
                        raise ComfyError(f"执行失败: {messages[-3:] if messages else 'unknown'}")
                    if entry.get("outputs"):
                        return entry
                    if status.get("completed"):
                        return entry
            time.sleep(self.poll_s)
        raise ComfyError(f"等待超时 ({timeout_s}s)，prompt_id={prompt_id}")

    # ---------------- 取图 ----------------
    def history_images(self, entry: dict) -> list[ComfyImage]:
        images: list[ComfyImage] = []
        for node_out in (entry.get("outputs") or {}).values():
            for item in node_out.get("images", []) or []:
                images.append(
                    ComfyImage(
                        filename=item.get("filename", ""),
                        subfolder=item.get("subfolder", ""),
                        type=item.get("type", "output"),
                    )
                )
        return [i for i in images if i.filename]

    def download(self, image: ComfyImage, dest: Path) -> Path:
        params = {"filename": image.filename, "subfolder": image.subfolder, "type": image.type}
        resp = self._session.get(self._url("/view"), params=params, timeout=120)
        if resp.status_code >= 400:
            raise ComfyError(f"下载失败 {resp.status_code}: {image.reference}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(resp.content)
        return dest

    # ---------------- 组合 ----------------
    def run(self, graph: dict[str, Any], dest: Path | None = None) -> list[Path]:
        prompt_id = self.submit(graph)
        entry = self.wait(prompt_id)
        images = self.history_images(entry)
        if not images:
            raise ComfyError("工作流没有产出图片")
        saved: list[Path] = []
        for idx, image in enumerate(images):
            target = dest if (dest and len(images) == 1) else Path(
                (dest or Path("out.png")).with_name(f"{(dest or Path('out')).stem}_{idx}{Path(image.filename).suffix or '.png'}")
            )
            saved.append(self.download(image, target))
        return saved
