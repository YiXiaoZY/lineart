# -*- coding: utf-8 -*-
"""阶段 3：构造 ComfyUI API 格式工作流（纯字典，无 ComfyUI 依赖，可离线单测）。

用代码建图而不是 JSON 打补丁：节点 id、连线、参数都在一处，改一处不会漏。
"""
from __future__ import annotations

from typing import Any

from .imaging import pick_bucket, SD15_BUCKETS, SDXL_BUCKETS

# 需要的自定义节点包（缺失时 ComfyUI 会在 /prompt 校验阶段报 missing node type）
REQUIRED_CUSTOM_NODES = {
    "LineArtPreprocessor": "comfyui_controlnet_aux (Fannovel16)",
    "DepthAnythingV2Preprocessor": "comfyui_controlnet_aux (Fannovel16)",
    "SetUnionControlNetType": "ComfyUI 内置（SDXL union controlnet）",
}


def _warn_placeholder(value: str, key: str) -> str:
    if not value or str(value).startswith("<<") or str(value).startswith("CHANGE_ME"):
        raise ValueError(
            f"配置项 {key} 未填写（当前值 {value!r}）。请先在 ComfyUI/models 下放好模型，"
            f"再把文件名写进 configs/lineart.yaml。"
        )
    return value


def _checkpoint_node(node_id: str, ckpt_name: str, kind: str) -> dict[str, Any]:
    return {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": _warn_placeholder(ckpt_name, kind)}}


FLUX_PROFILE = "flux_klein"


def build_flux_workflow(prof, image: str, seed: int, filename_prefix: str) -> dict:
    if not image:
        raise ValueError("FLUX.2 Klein 需要原图")
    model = _warn_placeholder(prof.get("base_model", ""), "flux_klein.base_model")
    encoder = _warn_placeholder(prof.get("text_encoder", ""), "flux_klein.text_encoder")
    vae = _warn_placeholder(prof.get("vae", ""), "flux_klein.vae")
    instruction = _warn_placeholder(prof.get("edit_prompt", ""), "flux_klein.edit_prompt")
    # The official single-reference distilled workflow uses four Euler steps and CFG 1.
    nodes = {
        "1": ("LoadImage", {"image": image}),
        "2": ("ImageScaleToTotalPixels", {"image": ["1", 0], "upscale_method": "lanczos",
                                         "megapixels": float(prof.get("megapixels", 0.52)), "resolution_steps": 16}),
        "3": ("GetImageSize", {"image": ["2", 0]}),
        "4": ("UNETLoader", {"unet_name": model, "weight_dtype": "default"}),
        "5": ("CLIPLoader", {"clip_name": encoder, "type": "flux2", "device": "default"}),
        "6": ("VAELoader", {"vae_name": vae}),
        "7": ("CLIPTextEncode", {"clip": ["5", 0], "text": instruction}),
        "8": ("ConditioningZeroOut", {"conditioning": ["7", 0]}),
        "9": ("VAEEncode", {"pixels": ["2", 0], "vae": ["6", 0]}),
        "10": ("ReferenceLatent", {"conditioning": ["7", 0], "latent": ["9", 0]}),
        "11": ("ReferenceLatent", {"conditioning": ["8", 0], "latent": ["9", 0]}),
        "12": ("CFGGuider", {"model": ["4", 0], "positive": ["10", 0], "negative": ["11", 0], "cfg": 1.0}),
        "13": ("Flux2Scheduler", {"steps": 4, "width": ["3", 0], "height": ["3", 1]}),
        "14": ("EmptyFlux2LatentImage", {"width": ["3", 0], "height": ["3", 1], "batch_size": 1}),
        "15": ("KSamplerSelect", {"sampler_name": "euler"}),
        "16": ("RandomNoise", {"noise_seed": seed}),
        "17": ("SamplerCustomAdvanced", {"noise": ["16", 0], "guider": ["12", 0], "sampler": ["15", 0],
                                         "sigmas": ["13", 0], "latent_image": ["14", 0]}),
        "18": ("VAEDecode", {"samples": ["17", 0], "vae": ["6", 0]}),
        "19": ("SaveImage", {"images": ["18", 0], "filename_prefix": filename_prefix}),
    }
    return {key: {"class_type": kind, "inputs": inputs} for key, (kind, inputs) in nodes.items()}


def build_workflow(
    cfg,
    positive: str,
    negative: str,
    image_name: str,
    width: int,
    height: int,
    seed: int,
    control_name: str | None = None,
    filename_prefix: str = "lineart",
) -> dict[str, dict[str, Any]]:
    """返回 ComfyUI /prompt 可直接提交的图（{node_id: {class_type, inputs}}）。

    control_name 为空时，在工作流内插入 lineart 预处理器节点（需要 controlnet_aux）。
    """
    profile = str(cfg.get("generate.profile", "sd15")).lower()
    gen = cfg.section("generate")
    comfy_cfg = gen.get("comfy", {}) or {}
    profiles = gen.get("profiles", {}) or {}
    prof = profiles.get(profile, {}) or {}
    if profile == FLUX_PROFILE:
        return build_flux_workflow(prof, image_name, seed, filename_prefix)
    use_controlnet = bool(gen.get("use_controlnet", True))

    base_model = prof.get("base_model", "")
    controlnet = prof.get("controlnet", "")
    cn_mode = str(prof.get("controlnet_mode", "lineart")).lower()
    strength = float(prof.get("controlnet_strength", 0.8))
    steps = int(prof.get("steps", 30))
    cfg_scale = float(prof.get("cfg", 5.0))
    sampler = prof.get("sampler", "dpmpp_2m_sde")
    scheduler = prof.get("scheduler", "karras")
    denoise = float(prof.get("denoise", 1.0))
    lora = prof.get("lora") or {}
    extra_pos = prof.get("extra_positive", "") or ""
    extra_neg = prof.get("extra_negative", "") or ""

    pos_text = ", ".join(x for x in (positive, extra_pos) if x)
    neg_text = ", ".join(x for x in (negative, extra_neg) if x)

    if use_controlnet and not image_name:
        raise ValueError("image_name 为空：需要先上传参考图到 ComfyUI 的 input 目录")

    g: dict[str, dict[str, Any]] = {}
    g["1"] = _checkpoint_node("1", base_model, f"generate.profiles.{profile}.base_model")

    model_ref: list = ["1", 0]

    # ---------- 可选 LoRA ----------
    if lora.get("name"):
        g["2"] = {
            "class_type": "LoraLoader",
            "inputs": {
                "model": ["1", 0],
                "clip": ["1", 1],
                "lora_name": _warn_placeholder(str(lora["name"]), f"generate.profiles.{profile}.lora.name"),
                "strength_model": float(lora.get("strength_model", lora.get("strength", 0.7))),
                "strength_clip": float(lora.get("strength_clip", lora.get("strength", 0.7))),
            },
        }
        model_ref, clip_ref = ["2", 0], ["2", 1]
    else:
        clip_ref = ["1", 1]

    g["3"] = {"class_type": "CLIPTextEncode", "inputs": {"text": pos_text, "clip": clip_ref}}
    g["4"] = {"class_type": "CLIPTextEncode", "inputs": {"text": neg_text, "clip": clip_ref}}

    # ---------- 控制图 ----------
    if control_name:
        g["5"] = {"class_type": "LoadImage", "inputs": {"image": control_name}}
        control_image_ref = ["5", 0]
    else:
        g["5"] = {"class_type": "LoadImage", "inputs": {"image": image_name}}
        preprocessor = str(comfy_cfg.get("preprocessor", "LineArtPreprocessor"))
        preset = str(comfy_cfg.get("preprocessor_resolution", "1024"))
        g["6"] = {
            "class_type": preprocessor,
            "inputs": {"image": ["5", 0], "resolution": preset},
        }
        control_image_ref = ["6", 0]

    if prof.get("control_image_invert", False):
        g["14"] = {"class_type": "ImageInvert", "inputs": {"image": control_image_ref}}
        control_image_ref = ["14", 0]

    g["7"] = {
        "class_type": "ControlNetLoader",
        "inputs": {"control_net_name": _warn_placeholder(controlnet, f"generate.profiles.{profile}.controlnet") if use_controlnet else "unused"},
    }
    cn_ref: list = ["7", 0]
    if cn_mode and str(prof.get("controlnet_type", "")):  # union 模型需要先设 mode
        g["8"] = {
            "class_type": "SetUnionControlNetType",
            "inputs": {"control_net": ["7", 0], "type": str(prof["controlnet_type"])},
        }
        cn_ref = ["8", 0]

    g["9"] = {
        "class_type": "ControlNetApplyAdvanced",
        "inputs": {
            "positive": ["3", 0],
            "negative": ["4", 0],
            "control_net": cn_ref,
            "image": control_image_ref,
            "strength": strength,
            "start_percent": float(prof.get("controlnet_start", 0.0)),
            "end_percent": float(prof.get("controlnet_end", 1.0)),
        },
    }

    g["10"] = {"class_type": "EmptyLatentImage", "inputs": {"width": int(width), "height": int(height), "batch_size": 1}}

    g["11"] = {
        "class_type": "KSampler",
        "inputs": {
            "model": model_ref,
            "positive": ["9", 0],
            "negative": ["9", 1],
            "latent_image": ["10", 0],
            "seed": int(seed),
            "steps": steps,
            "cfg": cfg_scale,
            "sampler_name": sampler,
            "scheduler": scheduler,
            "denoise": denoise,
        },
    }

    g["12"] = {"class_type": "VAEDecode", "inputs": {"samples": ["11", 0], "vae": ["1", 2]}}
    g["13"] = {"class_type": "SaveImage", "inputs": {"images": ["12", 0], "filename_prefix": filename_prefix}}
    if not use_controlnet:
        for node_id in ("5", "6", "7", "8", "9", "14"):
            g.pop(node_id, None)
        g["11"]["inputs"]["positive"] = ["3", 0]
        g["11"]["inputs"]["negative"] = ["4", 0]
    return g


def build_sdxl_workflow(cfg, *args, **kwargs) -> dict[str, dict[str, Any]]:
    """SDXL + union ControlNet 的便捷入口（profile 里写 controlnet_type: lineart）。"""
    return build_workflow(cfg, *args, **kwargs)


def bucket_for(cfg, width: int, height: int) -> tuple[int, int]:
    profile = str(cfg.get("generate.profile", "sd15")).lower()
    family = cfg.get(f"generate.profiles.{profile}.model_family", profile)
    buckets = cfg.get(f"generate.profiles.{profile}.buckets")
    buckets = [tuple(b) for b in buckets] if buckets else (SDXL_BUCKETS if str(family).startswith("sdxl") else SD15_BUCKETS)
    return pick_bucket(width, height, buckets)


# ---------------------------------------------------------------- 校验
def validate_workflow(graph: dict[str, dict[str, Any]]) -> list[str]:
    """离线校验：连线是否指向存在的节点、是否有输出节点、必填输入是否为空。"""
    problems: list[str] = []
    if not isinstance(graph, dict) or not graph:
        return ["工作流为空"]

    for node_id, node in graph.items():
        if "class_type" not in node or "inputs" not in node:
            problems.append(f"节点 {node_id} 缺少 class_type/inputs")
            continue
        for key, value in node["inputs"].items():
            if isinstance(value, list) and len(value) == 2 and isinstance(value[0], str):
                if value[0] not in graph:
                    problems.append(f"节点 {node_id}.{key} 指向不存在的节点 {value[0]}")
                elif not isinstance(value[1], int):
                    problems.append(f"节点 {node_id}.{key} 的输出索引不是整数: {value[1]}")
            elif value is None:
                problems.append(f"节点 {node_id}.{key} 为 None")

    if not any(n.get("class_type") == "SaveImage" for n in graph.values()):
        problems.append("缺少 SaveImage 输出节点")
    if not any(n.get("class_type") in {"KSampler", "SamplerCustomAdvanced"} for n in graph.values()):
        problems.append("缺少 KSampler 采样节点")
    return problems


def workflow_to_api_payload(graph: dict[str, dict[str, Any]], client_id: str = "") -> dict:
    return {"prompt": graph, "client_id": client_id}
