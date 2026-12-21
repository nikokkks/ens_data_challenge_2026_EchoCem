"""Visualisation des annotations COCO-Seg superposees aux images."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np

DEFAULT_ANN_FILES = ["data/coco_dataset/annotations/coco_val.json"]
DEFAULT_IMG_DIRS = ["data/coco_dataset/val2024"]
DEFAULT_OUTPUT_DIR = "data/images_to_verify"

PALETTE = [
    (210, 100, 30),
    (20, 50, 220),
    (30, 200, 30),
    (220, 180, 0),
    (200, 40, 200),
    (0, 200, 200),
]
BORDER_THICKNESS = 2
ALPHA = 0.40


def load_coco(ann_path: str) -> tuple[dict, dict, dict, dict]:
    with open(ann_path) as f:
        data = json.load(f)

    images = {img["id"]: img for img in data.get("images", [])}
    anns_by_img: dict[int, list] = {}
    for ann in data.get("annotations", []):
        anns_by_img.setdefault(ann["image_id"], []).append(ann)

    categories = {cat["id"]: cat["name"] for cat in data.get("categories", [])}
    cat_ids = sorted(categories.keys())
    cat_colors = {cid: PALETTE[i % len(PALETTE)] for i, cid in enumerate(cat_ids)}
    return images, anns_by_img, categories, cat_colors


def segmentation_to_polygons(segmentation) -> list[np.ndarray]:
    polygons = []
    if isinstance(segmentation, list):
        for seg in segmentation:
            if len(seg) < 6:
                continue
            pts = np.array(seg, dtype=np.float32).reshape(-1, 2).astype(np.int32)
            polygons.append(pts)
    return polygons


def scale_annotations(annotations: list[dict], scale: int) -> list[dict]:
    if scale == 1:
        return annotations
    scaled = []
    for ann in annotations:
        a = dict(ann)
        if isinstance(a.get("segmentation"), list):
            a["segmentation"] = [[v * scale for v in seg] for seg in a["segmentation"]]
        if a.get("bbox"):
            a["bbox"] = [v * scale for v in a["bbox"]]
        scaled.append(a)
    return scaled


def draw_annotations(
    image: np.ndarray,
    annotations: list[dict],
    categories: dict,
    cat_colors: dict,
) -> np.ndarray:
    annotated = image.copy()
    overlay = image.copy()

    for ann in annotations:
        cat_id = ann.get("category_id", 0)
        color = cat_colors.get(cat_id, (180, 180, 180))
        name = categories.get(cat_id, str(cat_id))

        for pts in segmentation_to_polygons(ann.get("segmentation", [])):
            pts_cv = pts.reshape(-1, 1, 2)
            cv2.fillPoly(overlay, [pts_cv], color)
            cv2.polylines(annotated, [pts_cv], isClosed=True, color=color, thickness=BORDER_THICKNESS)

        if ann.get("bbox"):
            bx, by, bw, bh = [int(v) for v in ann["bbox"]]
            cv2.rectangle(annotated, (bx, by), (bx + bw, by + bh), color, BORDER_THICKNESS)
            (tw, th), _ = cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            tx = max(0, bx)
            ty = max(th + 4, by - 4)
            cv2.rectangle(annotated, (tx, ty - th - 4), (tx + tw + 4, ty + 2), color, -1)
            cv2.putText(
                annotated, name, (tx + 2, ty),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA,
            )

    cv2.addWeighted(overlay, ALPHA, annotated, 1 - ALPHA, 0, annotated)
    return annotated


def add_legend(image: np.ndarray, categories: dict, cat_colors: dict) -> np.ndarray:
    h, _ = image.shape[:2]
    box, margin = 14, 8
    line_h = box + 7
    leg_h = len(categories) * line_h + 2 * margin
    leg_w = 130
    y0, x0 = h - leg_h - margin, margin

    roi = image[y0:y0 + leg_h, x0:x0 + leg_w].copy()
    cv2.addWeighted(np.zeros_like(roi), 0.55, roi, 0.45, 0, roi)
    image[y0:y0 + leg_h, x0:x0 + leg_w] = roi

    for i, (cid, name) in enumerate(sorted(categories.items())):
        color = cat_colors.get(cid, (180, 180, 180))
        by, bx = y0 + margin + i * line_h, x0 + margin
        cv2.rectangle(image, (bx, by), (bx + box, by + box), color, -1)
        cv2.putText(
            image, name, (bx + box + 6, by + box - 1),
            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA,
        )
    return image


def _find_image_path(img_info: dict, img_dir: str) -> str | None:
    candidate = os.path.join(img_dir, img_info["file_name"])
    if os.path.exists(candidate):
        return candidate
    candidate = os.path.join(img_dir, os.path.basename(img_info["file_name"]))
    return candidate if os.path.exists(candidate) else None


def render_coco_split(ann_path: str, img_dir: str, output_dir: str, scale: int = 4) -> tuple[int, int, int]:
    images, anns_by_img, categories, cat_colors = load_coco(ann_path)
    ok = no_ann = skipped = 0

    for img_id, img_info in sorted(images.items()):
        img_path = _find_image_path(img_info, img_dir)
        if img_path is None:
            skipped += 1
            continue

        img = cv2.imread(img_path)
        if img is None:
            skipped += 1
            continue

        if scale != 1:
            h, w = img.shape[:2]
            img = cv2.resize(img, (w * scale, h * scale), interpolation=cv2.INTER_NEAREST)

        anns = anns_by_img.get(img_id, [])
        if not anns:
            no_ann += 1

        annotated = draw_annotations(img, scale_annotations(anns, scale), categories, cat_colors)
        annotated = add_legend(annotated, categories, cat_colors)
        out_name = Path(img_info["file_name"]).stem
        cv2.imwrite(os.path.join(output_dir, f"{out_name}.png"), annotated)
        ok += 1

    return ok, no_ann, skipped


def run(pairs: list[tuple[str, str]], output_dir: str, scale: int = 4) -> None:
    os.makedirs(output_dir, exist_ok=True)
    total_ok = total_no_ann = total_skip = 0
    for ann_path, img_dir in pairs:
        if not os.path.exists(ann_path) or not os.path.isdir(img_dir):
            print(f"[SKIP] introuvable : {ann_path} / {img_dir}")
            continue
        ok, no_ann, skip = render_coco_split(ann_path, img_dir, output_dir, scale)
        total_ok += ok
        total_no_ann += no_ann
        total_skip += skip

    print(f"[DONE] {total_ok} sauvegardees | {total_no_ann} sans ann | {total_skip} erreurs -> {output_dir}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Visualise les annotations COCO-Seg.")
    ap.add_argument("--ann", default=None)
    ap.add_argument("--img", default=None)
    ap.add_argument("--out", default=DEFAULT_OUTPUT_DIR)
    ap.add_argument("--scale", default=4, type=int)
    args = ap.parse_args(argv)

    pairs = [(args.ann, args.img)] if (args.ann and args.img) else list(zip(DEFAULT_ANN_FILES, DEFAULT_IMG_DIRS))
    run(pairs, args.out, args.scale)
