# -*- coding: utf-8 -*-
"""阶段 5：自动化质检。

四个指标都只依赖 numpy/opencv，批跑时可以直接生成 CSV，人工只看失败样本。
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def load_gray(path: Path) -> np.ndarray:
    with Image.open(path) as raw:
        return np.array(raw.convert("L"), dtype=np.uint8)


def line_purity(binary: np.ndarray) -> float:
    """非纯黑/纯白像素占比。线稿应接近 0。"""
    valid = np.isin(binary, (0, 255))
    return float(1.0 - valid.mean())


def white_ratio(binary: np.ndarray) -> float:
    return float((binary >= 128).mean())


def ink_ratio(binary: np.ndarray) -> float:
    return float((binary < 128).mean())


def structure_metrics(out_binary: np.ndarray, control_binary: np.ndarray, dilate: int = 3) -> dict[str, float]:
    """以控制图为“参考答案”算召回/精确率。

    recall    = 控制图上的线有多少被成品覆盖（跟没跟住结构）
    precision = 成品上的线有多少落在控制图附近（有没有自己乱加东西）
    """
    target = control_binary
    if target.shape != out_binary.shape:
        target = cv2.resize(
            control_binary, (out_binary.shape[1], out_binary.shape[0]), interpolation=cv2.INTER_NEAREST
        )
    a = (out_binary < 128).astype(np.uint8)
    b = (target < 128).astype(np.uint8)
    if b.sum() == 0:
        return {"recall": 0.0, "precision": 0.0, "f1": 0.0}

    k = np.ones((int(dilate), int(dilate)), np.uint8)
    a_dil = cv2.dilate(a, k).astype(bool)
    b_dil = cv2.dilate(b, k).astype(bool)
    b_mask = b.astype(bool)
    a_mask = a.astype(bool)

    recall = float((a_dil & b_mask).sum() / max(int(b_mask.sum()), 1))
    precision = float((b_dil & a_mask).sum() / max(int(a_mask.sum()), 1))
    f1 = 0.0 if (recall + precision) == 0 else 2 * recall * precision / (recall + precision)
    return {"recall": round(recall, 4), "precision": round(precision, 4), "f1": round(f1, 4)}


def semantic_similarity(source: Path, output: Path, model_id: str = "openai/clip-vit-base-patch32") -> float | None:
    """可选：CLIP 图像余弦。transformers 不可用时静默跳过。"""
    try:
        import torch
        from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection
    except Exception:
        return None

    try:
        processor = CLIPImageProcessor.from_pretrained(model_id)
        model = CLIPVisionModelWithProjection.from_pretrained(model_id)
        model.eval()
        feats = []
        for path in (source, output):
            with Image.open(path) as raw:
                inputs = processor(images=raw.convert("RGB"), return_tensors="pt")
            with torch.inference_mode():
                emb = model(**inputs).image_embeds
            feats.append(torch.nn.functional.normalize(emb, dim=-1))
        return float((feats[0] @ feats[1].T).item())
    except Exception:
        return None


def evaluate_pair(
    source: Path,
    output: Path,
    control: Path | None,
    cfg,
    compute_semantic: bool = False,
) -> dict:
    ev = cfg.section("eval")
    out_bin = load_gray(output)

    result: dict = {
        "job": output.parent.name if output.parent.name not in {"images", ""} else output.stem,
        "line_purity": round(line_purity(out_bin), 4),
        "white_ratio": round(white_ratio(out_bin), 4),
        "ink_ratio": round(ink_ratio(out_bin), 4),
    }

    if control and Path(control).exists():
        ctrl = load_gray(Path(control))
        result.update(structure_metrics(out_bin, ctrl, int(ev.get("structure_dilate", 3))))
    else:
        result.update({"recall": None, "precision": None, "f1": None})

    if compute_semantic:
        result["semantic"] = semantic_similarity(source, output)

    # 判定
    min_purity = float(ev.get("min_line_purity", 0.98))
    min_f1 = float(ev.get("min_structure_f1", 0.25))
    wr_range = ev.get("white_ratio_range", [0.85, 0.985]) or [0.85, 0.985]
    reasons: list[str] = []
    if result["line_purity"] > 1 - min_purity:
        reasons.append(f"线条不纯({result['line_purity']:.3f})")
    if result.get("f1") is not None and result["f1"] < min_f1:
        reasons.append(f"结构偏离(f1={result['f1']:.3f})")
    if not (float(wr_range[0]) <= result["white_ratio"] <= float(wr_range[1])):
        reasons.append(f"空白率异常({result['white_ratio']:.3f})")

    result["ok"] = not reasons
    result["reasons"] = "; ".join(reasons)
    return result
