"""Conversion des annotations COCO (polygones ou RLE) vers le format YOLO-Seg."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from pycocotools import mask as mask_utils

from echocem.constants import COCO_CAT_ID_TO_YOLO_CLASS, YOLO_CLASS_NAMES

MIN_POLYGON_POINTS = 3


def rle_to_polygon(rle_or_counts: dict) -> list[list[list[int]]]:
    """Convertit un masque RLE COCO en liste de polygones par contours OpenCV."""
    binary = mask_utils.decode(rle_or_counts).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons = []
    for c in contours:
        if len(c) >= MIN_POLYGON_POINTS:
            polygons.append(c.reshape(-1, 2).tolist())
    return polygons


def normalize_polygon(polygon: list, img_w: int, img_h: int) -> list[float]:
    """Normalise un polygone ``[[x, y], ...]`` en coordonnees ``[0, 1]`` aplaties."""
    pts = np.array(polygon, dtype=np.float32)
    pts[:, 0] /= img_w
    pts[:, 1] /= img_h
    pts = np.clip(pts, 0.0, 1.0)
    return pts.flatten().tolist()


def annotation_to_polygons(ann: dict, img_h: int, img_w: int) -> list[list[float]]:
    """Extrait les polygones normalises depuis une annotation COCO (polygone ou RLE)."""
    seg = ann.get("segmentation", [])

    if isinstance(seg, list):
        result = []
        for poly in seg:
            if len(poly) < MIN_POLYGON_POINTS * 2:
                continue
            pts = np.array(poly, dtype=np.float32).reshape(-1, 2)
            result.append(normalize_polygon(pts.tolist(), img_w, img_h))
        return result

    if isinstance(seg, dict):
        rle = mask_utils.frPyObjects(seg, img_h, img_w) if isinstance(seg.get("counts"), list) else seg
        polygons_raw = rle_to_polygon(rle)
        return [normalize_polygon(p, img_w, img_h) for p in polygons_raw]

    return []


def build_label_lines(annotations: list[dict], img_h: int, img_w: int) -> list[str]:
    """Construit les lignes texte d'un fichier label YOLO-Seg pour une image."""
    lines = []
    for ann in annotations:
        cat_id = ann["category_id"]
        if cat_id not in COCO_CAT_ID_TO_YOLO_CLASS:
            print(f"  [WARN] cat_id {cat_id} inconnu, annotation ignoree (id={ann['id']})")
            continue
        class_id = COCO_CAT_ID_TO_YOLO_CLASS[cat_id]
        polys = annotation_to_polygons(ann, img_h, img_w)
        if not polys:
            print(f"  [WARN] annotation id={ann['id']} : aucun polygone valide")
            continue
        for coords in polys:
            coord_str = " ".join(f"{v:.6f}" for v in coords)
            lines.append(f"{class_id} {coord_str}")
    return lines


def _resolve_source_image(
    file_name: str,
    candidate_dirs: list[Path],
    search_root: Path,
) -> Path | None:
    name = Path(file_name).name
    for d in candidate_dirs:
        p = d / name
        if p.exists():
            return p
    matches = list(search_root.rglob(name))
    return matches[0] if matches else None


def convert_split(
    split: str,
    coco_path: Path,
    candidate_img_dirs: list[Path],
    data_root: Path,
    output_root: Path,
    copy_images: bool = True,
) -> None:
    """Convertit un split COCO (train ou val) vers YOLO-Seg."""
    label_out_dir = output_root / "labels" / split
    img_out_dir = output_root / "images" / split
    label_out_dir.mkdir(parents=True, exist_ok=True)
    img_out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'=' * 60}")
    print(f"Split : {split.upper()}   COCO : {coco_path}")
    print(f"{'=' * 60}")

    with open(coco_path) as f:
        coco = json.load(f)

    id2img = {img["id"]: img for img in coco["images"]}
    img2anns: dict[int, list[dict]] = defaultdict(list)
    for ann in coco["annotations"]:
        img2anns[ann["image_id"]].append(ann)

    n_images = 0
    n_instances = 0
    n_empty = 0
    class_counts = {c: 0 for c in YOLO_CLASS_NAMES}

    for img_id, img_info in id2img.items():
        file_name = img_info["file_name"]
        img_h = img_info["height"]
        img_w = img_info["width"]

        img_src = _resolve_source_image(file_name, candidate_img_dirs, data_root)
        if img_src is None:
            print(f"  [SKIP] image introuvable : {file_name}")
            continue

        img_dst = img_out_dir / img_src.name
        if not img_dst.exists():
            if copy_images:
                shutil.copy2(img_src, img_dst)
            else:
                img_dst.symlink_to(img_src.resolve())

        lines = build_label_lines(img2anns[img_id], img_h, img_w)
        label_path = label_out_dir / f"{img_src.stem}.txt"
        with open(label_path, "w") as lf:
            lf.write("\n".join(lines))

        n_images += 1
        n_instances += len(lines)
        if not lines:
            n_empty += 1
        for line in lines:
            cid = int(line.split()[0])
            class_counts[YOLO_CLASS_NAMES[cid]] += 1

    print(f"  Images traitees  : {n_images}")
    print(f"  Instances totales: {n_instances}")
    print(f"  Images sans anno : {n_empty}")
    for cls_name, cnt in class_counts.items():
        print(f"  {cls_name:12s}: {cnt} instances")


def write_dataset_yaml(output_root: Path) -> Path:
    yaml_path = output_root / "dataset.yaml"
    content = (
        "# Dataset YOLO - ENS #153 EchoCem / SLB\n"
        f"path: {output_root.resolve()}\n"
        "train: images/train\n"
        "val: images/val\n\n"
        f"nc: {len(YOLO_CLASS_NAMES)}\n"
        f"names: {YOLO_CLASS_NAMES}\n"
    )
    yaml_path.write_text(content)
    print(f"\ndataset.yaml ecrit -> {yaml_path}")
    return yaml_path


def run(
    coco_root: Path | str = Path("data/coco_dataset"),
    output_root: Path | str = Path("yolo_dataset"),
    copy_images: bool = True,
) -> None:
    coco_root = Path(coco_root)
    output_root = Path(output_root)

    coco_files = {
        "train": coco_root / "annotations" / "coco_train.json",
        "val": coco_root / "annotations" / "coco_val.json",
    }
    candidate_dirs = {
        "train": [coco_root / "train2024", coco_root / "train2024" / "train"],
        "val": [coco_root / "val2024", coco_root / "val2024" / "val"],
    }

    missing = [p for p in coco_files.values() if not p.exists()]
    if missing:
        print(f"[ERREUR] Fichiers COCO manquants : {missing}")
        sys.exit(1)

    print("=== Conversion COCO -> YOLO-Seg ===")
    for split in ("train", "val"):
        convert_split(
            split=split,
            coco_path=coco_files[split],
            candidate_img_dirs=candidate_dirs[split],
            data_root=coco_root,
            output_root=output_root,
            copy_images=copy_images,
        )

    write_dataset_yaml(output_root)
    print(f"\nConversion terminee. Dataset YOLO dans : {output_root.resolve()}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convertit COCO-Seg vers YOLO-Seg.")
    parser.add_argument("--coco-root", type=str, default="data/coco_dataset")
    parser.add_argument("--output-root", type=str, default="yolo_dataset")
    parser.add_argument(
        "--symlink",
        action="store_true",
        help="Creer des liens symboliques au lieu de copier les images.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    run(
        coco_root=args.coco_root,
        output_root=args.output_root,
        copy_images=not args.symlink,
    )
