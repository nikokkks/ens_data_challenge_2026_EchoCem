"""Fonctions partagees d'inference et chargement de checkpoints SAM3 EchoCem."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from echocem.constants import TARGET_CATEGORIES

DEFAULT_SCORE_THRESHOLDS: dict[str, float] = {
    "casing": 0.3,
    "TIE": 0.3,
}
DEFAULT_MASK_BIN_THRESHOLD: float = 0.0

INTERP_MODES: dict[str, int] = {
    "NEAREST": cv2.INTER_NEAREST,
    "LINEAR": cv2.INTER_LINEAR,
    "CUBIC": cv2.INTER_CUBIC,
    "AREA": cv2.INTER_AREA,
    "LANCZOS": cv2.INTER_LANCZOS4,
}


def extract_state_dict(checkpoint: dict) -> dict:
    """Extrait le ``state_dict`` depuis les differents formats de checkpoint SAM3."""
    if "model_state_dict" in checkpoint:
        return checkpoint["model_state_dict"]
    if "backbone.vision_backbone.trunk.pos_embed" in checkpoint:
        return checkpoint
    if "model" in checkpoint:
        return checkpoint["model"]
    return checkpoint


def _strip_prefix(state_dict: dict, prefix: str) -> dict:
    return {k[len(prefix):] if k.startswith(prefix) else k: v for k, v in state_dict.items()}


def load_sam3_model(
    checkpoint_path: Path | str | None = None,
    device: str | None = None,
    load_from_hf: bool = True,
):
    """Charge un modele SAM3 et retourne ``(model, processor)`` prets pour l'inference."""
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    if checkpoint_path is None:
        model = build_sam3_image_model(load_from_HF=load_from_hf).to(device)
        model.eval()
        return model, Sam3Processor(model)

    ckpt_path = Path(checkpoint_path)
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    state_dict = extract_state_dict(checkpoint)

    for prefix in ("module.", "sam.", "sam3.", "model."):
        if any(k.startswith(prefix) for k in state_dict):
            state_dict = _strip_prefix(state_dict, prefix)
            break

    model = build_sam3_image_model(load_from_HF=load_from_hf, checkpoint_path=None).to(device)
    try:
        model.load_state_dict(state_dict, strict=True)
    except RuntimeError as exc:
        print(f"[WARN] load_state_dict(strict=True) echoue ({exc}) -> strict=False.")
        model.load_state_dict(state_dict, strict=False)

    model.eval()
    return model, Sam3Processor(model)


def predict_label_map(
    processor,
    image: Image.Image,
    height: int,
    width: int,
    categories: list[str] | None = None,
    score_thresholds: dict[str, float] | None = None,
    mask_bin_threshold: float = DEFAULT_MASK_BIN_THRESHOLD,
    interp_flag: int = cv2.INTER_NEAREST,
    binarize_order: str = "before_resize",
    fusion_mode: str = "score_max",
    input_res: tuple[int, int] | None = None,
) -> np.ndarray:
    """Genere une carte de labels ``(height, width)`` uint8 (0=fond, 1=casing, 2=TIE)."""
    cats = categories or TARGET_CATEGORIES
    thresholds = score_thresholds or DEFAULT_SCORE_THRESHOLDS
    n_cls = len(cats)

    score_map = np.zeros((n_cls, height, width), dtype=np.float32)
    union_map = np.zeros((n_cls, height, width), dtype=bool)

    if input_res is not None:
        ih, iw = input_res
        img_resized = cv2.resize(np.array(image), (iw, ih), interpolation=cv2.INTER_LINEAR)
        image_in = Image.fromarray(img_resized)
    else:
        image_in = image

    state = processor.set_image(image_in)

    for ci, cat in enumerate(cats):
        output = processor.set_text_prompt(state=state, prompt=cat)
        masks = output.get("masks")
        scores = output.get("scores")
        if masks is None or len(masks) == 0:
            continue

        masks_np = masks.detach().cpu().numpy()
        scores_np = scores.detach().cpu().float().numpy().ravel()
        thr = thresholds.get(cat, 0.3)

        for m, s in zip(masks_np, scores_np):
            if s < thr:
                continue
            m = np.squeeze(m).astype(np.float32)

            if binarize_order == "before_resize":
                m_bin = (m > mask_bin_threshold).astype(np.float32)
                if m_bin.shape != (height, width):
                    m_bin = cv2.resize(m_bin, (width, height), interpolation=interp_flag)
                m_bool = m_bin > 0.5
            elif binarize_order == "after_resize":
                if m.shape != (height, width):
                    m = cv2.resize(m, (width, height), interpolation=interp_flag)
                m_bool = m > mask_bin_threshold
            else:
                raise ValueError(f"binarize_order inconnu : {binarize_order!r}")

            if fusion_mode == "score_max":
                score_map[ci][m_bool] = np.maximum(score_map[ci][m_bool], s)
            elif fusion_mode == "union_bool":
                union_map[ci] |= m_bool
            else:
                raise ValueError(f"fusion_mode inconnu : {fusion_mode!r}")

    label_map = np.zeros((height, width), dtype=np.uint8)
    if fusion_mode == "score_max":
        any_pred = score_map.max(axis=0) > 0.0
        winner = score_map.argmax(axis=0)
        label_map[any_pred] = (winner[any_pred] + 1).astype(np.uint8)
    else:
        # En mode union_bool, les classes suivantes ecrasent les precedentes.
        # Pour prioriser Casing (index 0) si besoin, passer categories=["TIE", "casing"]
        # ou utiliser score_max.
        for ci in range(n_cls):
            label_map[union_map[ci]] = ci + 1

    return label_map


def predict_binary_masks(
    processor,
    image: Image.Image,
    height: int,
    width: int,
    thresholds_by_cat: dict[str, float],
    categories: list[str] | None = None,
    mask_bin_threshold: float = DEFAULT_MASK_BIN_THRESHOLD,
    interp_flag: int = cv2.INTER_NEAREST,
) -> dict[str, np.ndarray]:
    """Retourne un dict ``{cat: masque binaire (H, W) uint8}`` independant par classe."""
    cats = categories or TARGET_CATEGORIES
    state = processor.set_image(image)
    out: dict[str, np.ndarray] = {}

    for cat in cats:
        output = processor.set_text_prompt(state=state, prompt=cat)
        masks = output.get("masks")
        scores = output.get("scores")

        combined = np.zeros((height, width), dtype=np.uint8)
        if masks is not None and len(masks) > 0:
            masks_np = masks.detach().cpu().float().numpy()
            scores_np = scores.detach().cpu().float().numpy().ravel()
            keep = scores_np >= thresholds_by_cat[cat]
            for m in masks_np[keep]:
                m = np.squeeze(m).astype(np.float32)
                if m.shape != (height, width):
                    m = cv2.resize(m, (width, height), interpolation=interp_flag)
                combined = np.logical_or(combined, m > mask_bin_threshold).astype(np.uint8)
        out[cat] = combined

    return out


def label_map_to_binary_masks(
    label_map: np.ndarray,
    categories: list[str] | None = None,
) -> dict[str, np.ndarray]:
    """Derive ``{cat_name: masque binaire uint8}`` depuis une carte de labels."""
    cats = categories or TARGET_CATEGORIES
    return {cat: (label_map == (i + 1)).astype(np.uint8) for i, cat in enumerate(cats)}
