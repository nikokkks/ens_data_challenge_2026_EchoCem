"""Preparation du dataset COCO (PNG + JSON train/val) depuis les patches .npy.

Convertit les patches bruts .npy et le CSV de labels ``Y_train_T9NrBYo.csv``
en dataset COCO pret pour SAM3 / Detectron / outils COCO.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from echocem.constants import (
    COCO_CATEGORIES,
    PATCH_FULL_WIDTH,
    PATCH_HEIGHT,
)
from echocem.data.io import npy_to_uint8_rgb
from echocem.data.submission import reconstruct_mask_from_row

try:
    from pycocotools import mask as mask_utils

    _HAS_PYCOCO = True
except ImportError:
    _HAS_PYCOCO = False


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def align_image_to_mask(img_rgb: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Garantit image et masque exactement de meme taille avant padding."""
    hi, wi = img_rgb.shape[:2]
    hm, wm = mask.shape
    h = min(hi, hm)
    img_rgb, mask = img_rgb[:h], mask[:h]
    if wi > wm:
        img_rgb = img_rgb[:, :wm]
    elif wi < wm:
        pad = np.zeros((h, wm - wi, 3), dtype=np.uint8)
        img_rgb = np.concatenate([img_rgb, pad], axis=1)
    return img_rgb, mask


def pad_to_target(
    img_rgb: np.ndarray,
    mask: np.ndarray,
    target_w: int = PATCH_FULL_WIDTH,
) -> tuple[np.ndarray, np.ndarray]:
    """Pad image et masque a ``target_w`` de facon identique."""
    h, w = img_rgb.shape[:2]
    if w < target_w:
        img_rgb = np.concatenate(
            [img_rgb, np.zeros((h, target_w - w, 3), dtype=np.uint8)], axis=1
        )
        mask = np.concatenate(
            [mask, np.zeros((h, target_w - w), dtype=mask.dtype)], axis=1
        )
    return img_rgb, mask


def mask_to_bbox(binary_mask: np.ndarray) -> list[int] | None:
    """Calcule la bbox COCO ``[x, y, w, h]`` d'un masque binaire."""
    rows = np.any(binary_mask, axis=1)
    cols = np.any(binary_mask, axis=0)
    if not rows.any():
        return None
    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]
    return [int(cmin), int(rmin), int(cmax - cmin + 1), int(rmax - rmin + 1)]


def mask_to_polygons(binary_mask: np.ndarray, min_area: float = 1.0) -> list[list[float]]:
    """Convertit un masque binaire en polygones COCO (``min_area=1`` garde le casing fin)."""
    contours, _ = cv2.findContours(
        binary_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    polygons: list[list[float]] = []
    for c in contours:
        if cv2.contourArea(c) < min_area:
            continue
        pts = c.squeeze()
        if pts.ndim == 1:
            pts = pts.reshape(1, 2)
        if len(pts) >= 3:
            polygons.append(pts.flatten().astype(float).tolist())
    return polygons


def bbox_to_polygon(bbox: list[int]) -> list[list[float]]:
    """Rectangle ferme a partir d'un bbox COCO ``[x, y, w, h]`` (fallback casing fin)."""
    x, y, w, h = bbox
    return [[
        float(x), float(y),
        float(x + w), float(y),
        float(x + w), float(y + h),
        float(x), float(y + h),
    ]]


def build_segmentation(binary_mask: np.ndarray, bbox: list[int], seg_format: str = "polygon"):
    """Genere le champ COCO ``segmentation`` en mode ``polygon`` ou ``rle``."""
    if seg_format == "rle":
        if not _HAS_PYCOCO:
            raise RuntimeError("seg_format='rle' necessite pycocotools (pip install pycocotools).")
        rle = mask_utils.encode(np.asfortranarray(binary_mask.astype(np.uint8)))
        rle["counts"] = rle["counts"].decode("ascii")
        return rle

    if seg_format != "polygon":
        raise ValueError(f"Format segmentation inconnu : {seg_format!r}")

    polys = mask_to_polygons(binary_mask)
    return polys if polys else bbox_to_polygon(bbox)


def build_coco_split(
    patch_names: list[str],
    y_train: pd.DataFrame,
    images_dir: Path,
    out_images_dir: Path,
    start_ann_id: int = 1,
    seg_format: str = "polygon",
    pad_to_full_w: bool = True,
    npy_norm_mode: str = "minmax",
) -> dict:
    """Construit le dictionnaire COCO et exporte les PNG pour une liste de patchs."""
    coco: dict = {
        "info": {"description": "ENS Challenge 153 - Well Segmentation (EchoCem / SLB)"},
        "licenses": [],
        "categories": COCO_CATEGORIES,
        "images": [],
        "annotations": [],
    }
    ann_id = start_ann_id
    total = len(patch_names)

    for img_id, patch_name in enumerate(patch_names, start=1):
        npy_path = images_dir / f"{patch_name}.npy"
        if not npy_path.exists():
            print(f"  [WARN] Manquant : {npy_path}")
            continue

        image_np = np.load(npy_path, allow_pickle=False)
        img_rgb = npy_to_uint8_rgb(image_np, mode=npy_norm_mode)
        mask = reconstruct_mask_from_row(
            y_train.loc[patch_name].values,
            height=PATCH_HEIGHT,
            patch_name=patch_name,
        )

        img_rgb, mask = align_image_to_mask(img_rgb, mask)
        if pad_to_full_w:
            img_rgb, mask = pad_to_target(img_rgb, mask, target_w=PATCH_FULL_WIDTH)

        h, w = img_rgb.shape[:2]
        Image.fromarray(img_rgb).save(out_images_dir / f"{patch_name}.png")

        coco["images"].append({
            "id": img_id,
            "file_name": f"{patch_name}.png",
            "width": w,
            "height": h,
            "patch_name": patch_name,
        })

        for cat_id in (1, 2):
            bm = (mask == cat_id).astype(np.uint8)
            area = int(bm.sum())
            if area == 0:
                continue
            bbox = mask_to_bbox(bm)
            assert bbox is not None
            seg = build_segmentation(bm, bbox, seg_format=seg_format)
            coco["annotations"].append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": cat_id,
                "segmentation": seg,
                "area": area,
                "bbox": bbox,
                "iscrowd": 0,
            })
            ann_id += 1

        if img_id % 200 == 0:
            print(f"  [{img_id}/{total}] patches traites...")

    return coco


def run(
    images_dir: Path | str = Path("data/X_train/images"),
    y_train_csv: Path | str = Path("data/Y_train_T9NrBYo.csv"),
    out_dir: Path | str = Path("data/coco_dataset"),
    seed: int = 42,
    train_ratio: float = 0.95,
    seg_format: str = "polygon",
    pad_to_full_w: bool = True,
    npy_norm_mode: str = "minmax",
) -> tuple[dict, dict]:
    """Genere le dataset COCO complet (train2024, val2024, annotations, splits.json)."""
    images_dir = Path(images_dir)
    y_train_csv = Path(y_train_csv)
    out_dir = Path(out_dir)
    set_seed(seed)

    (out_dir / "train2024").mkdir(parents=True, exist_ok=True)
    (out_dir / "val2024").mkdir(parents=True, exist_ok=True)
    (out_dir / "annotations").mkdir(parents=True, exist_ok=True)

    print(f"Chargement de {y_train_csv}...")
    y_train = pd.read_csv(y_train_csv, index_col=0)
    y_train.columns = y_train.columns.astype(str)
    print(f"  -> {len(y_train)} patches labellises")

    npy_stems = {p.stem for p in images_dir.glob("*.npy")}
    csv_names = set(y_train.index.tolist())
    all_patches = sorted(npy_stems & csv_names)
    print(f"  -> {len(all_patches)} patches utilisables")
    if not all_patches:
        raise RuntimeError("Aucun patch trouve : verifie --images-dir et --y-train.")

    random.shuffle(all_patches)
    n_train = int(len(all_patches) * train_ratio)
    train_patches = all_patches[:n_train]
    val_patches = all_patches[n_train:]

    print(f"\nSplit {int(train_ratio * 100)}/{int((1 - train_ratio) * 100)} :")
    print(f"  Train : {len(train_patches):5d} patches")
    print(f"  Val   : {len(val_patches):5d} patches")

    print("\nConstruction coco_train.json...")
    coco_train = build_coco_split(
        train_patches,
        y_train,
        images_dir,
        out_dir / "train2024",
        start_ann_id=1,
        seg_format=seg_format,
        pad_to_full_w=pad_to_full_w,
        npy_norm_mode=npy_norm_mode,
    )

    print("\nConstruction coco_val.json...")
    coco_val = build_coco_split(
        val_patches,
        y_train,
        images_dir,
        out_dir / "val2024",
        start_ann_id=len(coco_train["annotations"]) + 1,
        seg_format=seg_format,
        pad_to_full_w=pad_to_full_w,
        npy_norm_mode=npy_norm_mode,
    )

    train_json = out_dir / "annotations" / "coco_train.json"
    val_json = out_dir / "annotations" / "coco_val.json"

    print("\nSauvegarde JSON...")
    with open(train_json, "w") as f:
        json.dump(coco_train, f, separators=(",", ":"))
    with open(val_json, "w") as f:
        json.dump(coco_val, f, separators=(",", ":"))
    with open(out_dir / "splits.json", "w") as f:
        json.dump({"train": train_patches, "val": val_patches}, f, indent=2)

    print("\n" + "=" * 55)
    print("RESUME COCO")
    print("=" * 55)
    print(f"Format segmentation : {seg_format}")
    print(f"Pad to {PATCH_FULL_WIDTH}        : {pad_to_full_w}")
    print(f"Total patches       : {len(all_patches)}")
    print(f"Train patches       : {len(train_patches)}")
    print(f"Val patches         : {len(val_patches)}")
    print(f"Annotations train   : {len(coco_train['annotations'])}")
    print(f"Annotations val     : {len(coco_val['annotations'])}")
    print(f"coco_train.json     : {train_json}")
    print(f"coco_val.json       : {val_json}")
    print("=" * 55)
    return coco_train, coco_val


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convertit les patches .npy + Y_train CSV en dataset COCO."
    )
    parser.add_argument("--images-dir", type=str, default="data/X_train/images")
    parser.add_argument("--y-train", type=str, default="data/Y_train_T9NrBYo.csv")
    parser.add_argument("--out-dir", type=str, default="data/coco_dataset")
    parser.add_argument("--train-ratio", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seg-format", choices=["polygon", "rle"], default="polygon")
    parser.add_argument("--no-pad", action="store_true", help="Ne pas padder a largeur 272.")
    parser.add_argument(
        "--npy-norm-mode", choices=["minmax", "percentile"], default="minmax"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    run(
        images_dir=args.images_dir,
        y_train_csv=args.y_train,
        out_dir=args.out_dir,
        seed=args.seed,
        train_ratio=args.train_ratio,
        seg_format=args.seg_format,
        pad_to_full_w=not args.no_pad,
        npy_norm_mode=args.npy_norm_mode,
    )
