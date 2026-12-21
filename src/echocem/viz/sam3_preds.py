"""Visualisation des predictions SAM3 (Casing + TIE) sur patches .npy."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import tqdm

from echocem.constants import CLASS_NAMES, FOREGROUND_CLASS_IDS, TARGET_CATEGORIES
from echocem.data.io import npy_to_pil
from echocem.models.sam3.core import load_sam3_model, predict_label_map

CLASS_COLORS_BGR = {
    1: (210, 100, 30),   # Casing
    2: (20, 50, 220),    # TIE
}
ALPHA = 0.45


def draw_prediction(image_bgr: np.ndarray, prediction: np.ndarray, scale: int = 1) -> np.ndarray:
    """Superpose les masques predits et leurs contours sur une image BGR."""
    h, w = image_bgr.shape[:2]
    if scale != 1:
        image_bgr = cv2.resize(image_bgr, (w * scale, h * scale), interpolation=cv2.INTER_NEAREST)
        prediction = cv2.resize(prediction, (w * scale, h * scale), interpolation=cv2.INTER_NEAREST)

    annotated = image_bgr.copy()
    overlay = image_bgr.copy()

    for class_id, color in CLASS_COLORS_BGR.items():
        mask = prediction == class_id
        if not mask.any():
            continue
        overlay[mask] = color
        contours, _ = cv2.findContours(mask.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(annotated, contours, -1, color, 2)

        if contours:
            largest = max(contours, key=cv2.contourArea)
            m = cv2.moments(largest)
            if m["m00"] > 0:
                cx = int(m["m10"] / m["m00"])
                cy = int(m["m01"] / m["m00"])
                cv2.putText(
                    annotated,
                    CLASS_NAMES.get(class_id, str(class_id)),
                    (max(0, cx - 20), max(12, cy)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )

    cv2.addWeighted(overlay, ALPHA, annotated, 1 - ALPHA, 0, annotated)
    return annotated


def add_legend_and_stats(image: np.ndarray, prediction: np.ndarray, patch_name: str) -> np.ndarray:
    h, _ = image.shape[:2]
    box, margin = 14, 8
    line_h = box + 7
    fg_names = {cid: CLASS_NAMES[cid] for cid in FOREGROUND_CLASS_IDS}
    leg_h = len(fg_names) * line_h + 2 * margin
    leg_w = 120
    y0, x0 = h - leg_h - margin, margin

    roi = image[y0:y0 + leg_h, x0:x0 + leg_w].copy()
    cv2.addWeighted(np.zeros_like(roi), 0.55, roi, 0.45, 0, roi)
    image[y0:y0 + leg_h, x0:x0 + leg_w] = roi

    for i, (cid, name) in enumerate(sorted(fg_names.items())):
        color = CLASS_COLORS_BGR.get(cid, (180, 180, 180))
        by, bx = y0 + margin + i * line_h, x0 + margin
        cv2.rectangle(image, (bx, by), (bx + box, by + box), color, -1)
        cv2.putText(
            image, name, (bx + box + 6, by + box - 1),
            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA,
        )

    total = prediction.size
    lines = [patch_name] + [
        f"{name}: {100.0 * (prediction == cid).sum() / total:.1f}%"
        for cid, name in sorted(fg_names.items())
    ]
    y = 18
    for line in lines:
        cv2.putText(image, line, (11, y + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(image, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        y += 18
    return image


def render_sam3_predictions(
    processor,
    img_dir: Path | str,
    output_dir: Path | str,
    scale: int = 4,
    casing_thr: float = 0.5,
    tie_thr: float = 0.5,
    npy_norm_mode: str = "minmax",
) -> None:
    img_root = Path(img_dir)
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    npy_files = sorted(img_root.glob("*.npy"))
    if not npy_files:
        print(f"[ERREUR] Aucun fichier .npy dans {img_root}")
        return

    thresholds = {TARGET_CATEGORIES[0]: casing_thr, TARGET_CATEGORIES[1]: tie_thr}
    with torch.no_grad():
        for npy_path in tqdm(npy_files, desc="Visualisation SAM3"):
            pil_img = npy_to_pil(np.load(npy_path), mode=npy_norm_mode)
            w, h = pil_img.size
            prediction = predict_label_map(processor, pil_img, h, w, score_thresholds=thresholds)
            bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
            annotated = draw_prediction(bgr, prediction, scale=scale)
            annotated = add_legend_and_stats(annotated, prediction, npy_path.stem)
            cv2.imwrite(str(out_root / f"{npy_path.stem}.png"), annotated)

    print(f"[DONE] Visualisations sauvegardees dans {out_root}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Visualise les predictions SAM3 sur des .npy.")
    ap.add_argument("--ckpt", default=None, help="Checkpoint SAM3 .pt (None = HF).")
    ap.add_argument("--img-dir", default="data/X_test/images")
    ap.add_argument("--out", default="viz_predictions")
    ap.add_argument("--scale", default=4, type=int)
    ap.add_argument("--thr", default=0.5, type=float)
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)

    _, processor = load_sam3_model(args.ckpt, device=args.device)
    render_sam3_predictions(
        processor, args.img_dir, args.out, scale=args.scale, casing_thr=args.thr, tie_thr=args.thr
    )
