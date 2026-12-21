# -*- coding: utf-8 -*-
"""lineart —— 图 → Qwen-Image-Edit-2511 → 极简线稿 → 走笔 SVG。

模块分工：
    comfy    ComfyUI HTTP 客户端（上传 / 排队 / 等结果 / 取图）
    plotter  二值图 → SVG：填充 / 中心线 / 机器人走笔三种模式

生成入口是 scripts/qwen_edit.py，配置只有一份：configs/qwen_edit.yaml。
早先的 SD15/FLUX/提词线路已整体挪到 attic/，不再维护。
"""

__version__ = "0.2.0"

__all__ = ["__version__"]