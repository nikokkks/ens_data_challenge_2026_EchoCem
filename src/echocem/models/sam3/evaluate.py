"""Evaluation IoU, sweeps de seuils/lissage, ablation resize et ensemble SAM3."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from itertools import product
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from pycocotools import mask as coco_mask_utils
from tqdm import tqdm

from echocem.constants import PATCH_FULL_WIDTH, PATCH_HEIGHT, TARGET_CATEGORIES
from echocem.data.io import load_image_as_pil, load_npy_shape_hw
from echocem.metrics.iou import compute_iou_binary
from echocem.models.sam3.core import (
    DEFAULT_MASK_BIN_THRESHOLD,
    INTERP_MODES,
    label_map_to_binary_masks,
    load_sam3_model,
    predict_label_map,
)
from echocem.viz.plots import plot_iou_distribution, plot_iou_vs_threshold


def load_coco_gt(
    ann_file: Path | str,
    img_dir: Path | str,
    target_categories: list[str] | None = None,
) -> tuple[dict[int, dict[str, np.ndarray]], dict[int, dict]]:
    """Charge les masques GT binaires par ``image_id`` et inventorie les images disque."""
    cats = target_categories or TARGET_CATEGORIES
    with open(ann_file) as f:
        coco = json.load(f)

    cat_id_to_name = {c["id"]: c["name"] for c in coco["categories"]}
    target_cat_ids = {c["id"] for c in coco["categories"] if c["name"] in cats}
    if not target_cat_ids:
        raise ValueError(
            f"Categories {cats} introuvables. Disponibles : {list(cat_id_to_name.values())}"
        )

    image_meta = {img["id"]: img for img in coco["images"]}
    anns_by_img_cat: dict[int, dict[int, list]] = defaultdict(lambda: defaultdict(list))
    for ann in coco["annotations"]:
        if ann["category_id"] in target_cat_ids:
            anns_by_img_cat[ann["image_id"]][ann["category_id"]].append(ann)

    gt_by_image: dict[int, dict[str, np.ndarray]] = {}
    for img_id, cat_dict in anns_by_img_cat.items():
        meta = image_meta[img_id]
        h, w = meta["height"], meta["width"]
        gt_by_image[img_id] = {}
        for cat_id, anns in cat_dict.items():
            merged = np.zeros((h, w), dtype=np.uint8)
            for ann in anns:
                seg = ann.get("segmentation")
                if seg is None:
                    continue
                if isinstance(seg, dict):
                    rle = (
                        coco_mask_utils.frPyObjects(seg, h, w)
                        if isinstance(seg.get("counts"), list)
                        else seg
                    )
                    m = coco_mask_utils.decode(rle).astype(np.uint8)
                elif isinstance(seg, list):
                    rles = coco_mask_utils.frPyObjects(seg, h, w)
                    m = coco_mask_utils.decode(coco_mask_utils.merge(rles)).astype(np.uint8)
                else:
                    continue
                merged = np.logical_or(merged, m).astype(np.uint8)
            gt_by_image[img_id][cat_id_to_name[cat_id]] = merged

    # Ajouter d'eventuelles images presentes sur disque mais absentes du JSON
    img_root = Path(img_dir)
    if img_root.is_dir():
        existing_names = {m["file_name"] for m in image_meta.values()}
        next_id = max(image_meta.keys(), default=0) + 1
        for ext in ("*.png", "*.jpg", "*.jpeg", "*.npy"):
            for fpath in sorted(img_root.glob(ext)):
                if fpath.name in existing_names:
                    continue
                try:
                    if fpath.suffix == ".npy":
                        h, w = load_npy_shape_hw(np.load(fpath))
                    else:
                        with Image.open(fpath) as im:
                            w, h = im.size
                except Exception:
                    w, h = 0, 0
                image_meta[next_id] = {
                    "id": next_id,
                    "file_name": fpath.name,
                    "height": h,
                    "width": w,
                }
                next_id += 1

    return gt_by_image, image_meta


def run_inference_store_raw(
    processor,
    image_ids: list[int],
    image_meta: dict[int, dict],
    img_dir: Path | str,
    target_categories: list[str] | None = None,
    npy_norm_mode: str = "minmax",
) -> dict[int, dict[str, dict]]:
    """Execute une passe d'inference SAM3 et stocke masques et scores bruts en memoire."""
    cats = target_categories or TARGET_CATEGORIES
    img_root = Path(img_dir)
    raw: dict[int, dict[str, dict]] = {}

    with torch.no_grad():
        for img_id in tqdm(image_ids, desc="Inference SAM3 (1 passe)"):
            meta = image_meta[img_id]
            img_path = img_root / meta["file_name"]
            if not img_path.exists():
                continue

            image = load_image_as_pil(img_path, npy_norm_mode=npy_norm_mode)
            h, w = meta["height"], meta["width"]
            if h == 0 or w == 0:
                w, h = image.size

            raw[img_id] = {}
            state = processor.set_image(image)
            for cat in cats:
                try:
                    output = processor.set_text_prompt(state=state, prompt=cat)
                    masks_t = output.get("masks")
                    scores_t = output.get("scores")
                    if masks_t is None or len(masks_t) == 0:
                        raw[img_id][cat] = {
                            "masks_np": np.zeros((0, h, w), dtype=np.float32),
                            "scores_np": np.array([], dtype=np.float32),
                            "h": h,
                            "w": w,
                        }
                        continue

                    masks_np = masks_t.detach().cpu().float().numpy()
                    scores_np = scores_t.detach().cpu().float().numpy().ravel()
                    resized = []
                    for m in masks_np:
                        m = np.squeeze(m)
                        if m.shape != (h, w):
                            m = cv2.resize(m.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
                        resized.append(m)

                    raw[img_id][cat] = {
                        "masks_np": np.stack(resized, axis=0) if resized else np.zeros((0, h, w), dtype=np.float32),
                        "scores_np": scores_np,
                        "h": h,
                        "w": w,
                    }
                except Exception as exc:
                    print(f"  [ERR] img={meta['file_name']} cat={cat} : {exc}")
                    raw[img_id][cat] = {
                        "masks_np": np.zeros((0, h, w), dtype=np.float32),
                        "scores_np": np.array([], dtype=np.float32),
                        "h": h,
                        "w": w,
                    }
    return raw


def apply_threshold_raw(
    raw_cat: dict,
    threshold: float,
    mask_bin_threshold: float = DEFAULT_MASK_BIN_THRESHOLD,
) -> np.ndarray:
    """Fusionne en masque binaire ``(H, W)`` les instances depassant ``threshold``."""
    masks_np = raw_cat["masks_np"]
    scores_np = raw_cat["scores_np"]
    h, w = raw_cat["h"], raw_cat["w"]
    combined = np.zeros((h, w), dtype=np.uint8)
    if len(scores_np) == 0:
        return combined
    keep = scores_np >= threshold
    if not keep.any():
        return combined
    for m in masks_np[keep]:
        combined = np.logical_or(combined, m > mask_bin_threshold).astype(np.uint8)
    return combined


def smooth_mask_morph(mask_bin: np.ndarray, kernel_size: int) -> np.ndarray:
    """Lissage morphologique ouverture + fermeture par element elliptique."""
    if kernel_size <= 0:
        return mask_bin
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    opened = cv2.morphologyEx(mask_bin, cv2.MORPH_OPEN, kernel)
    return cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)


def _eval_iou_against_gt(
    pred_bin: np.ndarray,
    img_id: int,
    cat: str,
    gt_by_image: dict[int, dict[str, np.ndarray]],
) -> float | None:
    if img_id not in gt_by_image:
        return None
    gt_img = gt_by_image[img_id]
    if cat in gt_img:
        return compute_iou_binary(pred_bin, gt_img[cat])
    return 1.0 if not pred_bin.any() else 0.0


def evaluate_sam3(
    processor,
    img_dir: Path | str,
    ann_file: Path | str,
    score_thresholds: dict[str, float] | None = None,
    output_dir: Path | str | None = None,
    npy_norm_mode: str = "minmax",
) -> dict:
    """Evalue SAM3 avec ``predict_label_map`` (pipeline bit-identique a la soumission)."""
    gt_by_image, image_meta = load_coco_gt(ann_file, img_dir, TARGET_CATEGORIES)
    img_root = Path(img_dir)
    iou_per_cat: dict[str, list[tuple[int, float]]] = {cat: [] for cat in TARGET_CATEGORIES}

    with torch.no_grad():
        for img_id, meta in tqdm(image_meta.items(), desc="Evaluation SAM3"):
            img_path = img_root / meta["file_name"]
            if not img_path.exists():
                for cat in TARGET_CATEGORIES:
                    if cat in gt_by_image.get(img_id, {}):
                        iou_per_cat[cat].append((img_id, 0.0))
                continue

            image = load_image_as_pil(img_path, npy_norm_mode=npy_norm_mode)
            h, w = meta["height"], meta["width"]
            if h == 0 or w == 0:
                w, h = image.size

            label_map = predict_label_map(processor, image, h, w, score_thresholds=score_thresholds)
            preds = label_map_to_binary_masks(label_map, TARGET_CATEGORIES)

            for cat in TARGET_CATEGORIES:
                iou = _eval_iou_against_gt(preds[cat], img_id, cat, gt_by_image)
                if iou is not None:
                    iou_per_cat[cat].append((img_id, iou))

    print("\n" + "=" * 60)
    print("  RESULTATS SAM3 PAR CATEGORIE")
    print("=" * 60)
    all_ious_flat = []
    ious_only: dict[str, list[float]] = {}
    for cat in TARGET_CATEGORIES:
        ious = [v for _, v in iou_per_cat[cat]]
        ious_only[cat] = ious
        all_ious_flat.extend(ious)
        if ious:
            print(
                f"  {cat:12s} : mIoU={np.mean(ious):.4f} | median={np.median(ious):.4f} "
                f"| IoU=1: {sum(v == 1.0 for v in ious)} | IoU=0: {sum(v == 0.0 for v in ious)} | N={len(ious)}"
            )

    global_miou = float(np.mean(all_ious_flat)) if all_ious_flat else 0.0
    print(f"  Global       : mIoU={global_miou:.4f}")

    if output_dir is not None:
        plot_iou_distribution(
            ious_only,
            TARGET_CATEGORIES,
            {c: c for c in TARGET_CATEGORIES},
            Path(output_dir) / "sam3_iou_distribution.png",
        )

    return {"global_miou": global_miou, "per_cat_ious": iou_per_cat}


def sweep_thresholds(
    processor,
    img_dir: Path | str,
    ann_file: Path | str,
    n_thresholds: int = 200,
    per_class: bool = True,
    output_dir: Path | str | None = None,
) -> dict:
    """Sweep de seuils (global unique ou independant par classe Casing/TIE)."""
    gt_by_image, image_meta = load_coco_gt(ann_file, img_dir, TARGET_CATEGORIES)
    ids_with_gt = [i for i in image_meta if i in gt_by_image]
    raw_preds = run_inference_store_raw(processor, ids_with_gt, image_meta, img_dir)
    grid = np.linspace(0.01, 0.90, n_thresholds)

    if per_class:
        best_thr_by_cat: dict[str, float] = {}
        best_iou_by_cat: dict[str, float] = {}
        for cat in TARGET_CATEGORIES:
            cat_results = []
            for thr in tqdm(grid, desc=f"Sweep [{cat}]"):
                ious = []
                for img_id, cat_raw in raw_preds.items():
                    pred_bin = apply_threshold_raw(cat_raw[cat], float(thr))
                    iou = _eval_iou_against_gt(pred_bin, img_id, cat, gt_by_image)
                    if iou is not None:
                        ious.append(iou)
                cat_results.append((float(thr), float(np.mean(ious)) if ious else 0.0))
            best_thr, best_iou = max(cat_results, key=lambda x: x[1])
            best_thr_by_cat[cat] = best_thr
            best_iou_by_cat[cat] = best_iou
            print(f"  [{cat}] best thr={best_thr:.4f} -> mIoU={best_iou:.4f}")

        global_iou = float(np.mean(list(best_iou_by_cat.values())))
        print(f"  Global mIoU (seuils par classe) = {global_iou:.4f}")
        return {
            "best_thresholds": best_thr_by_cat,
            "best_iou_by_cat": best_iou_by_cat,
            "global_miou": global_iou,
        }

    results = []
    for thr in tqdm(grid, desc="Sweep global"):
        per_cat = {}
        for cat in TARGET_CATEGORIES:
            ious = [
                _eval_iou_against_gt(apply_threshold_raw(raw_preds[img_id][cat], float(thr)), img_id, cat, gt_by_image)
                for img_id in raw_preds
            ]
            ious = [v for v in ious if v is not None]
            per_cat[cat] = float(np.mean(ious)) if ious else 0.0
        results.append((float(thr), float(np.mean(list(per_cat.values()))), per_cat))

    best_thr, best_iou, best_per_cat = max(results, key=lambda x: x[1])
    print(f"  Global best thr={best_thr:.4f} -> mIoU={best_iou:.4f} {best_per_cat}")
    if output_dir is not None:
        plot_iou_vs_threshold(
            results,
            TARGET_CATEGORIES,
            {c: c for c in TARGET_CATEGORIES},
            best_thr,
            best_iou,
            Path(output_dir) / "sam3_iou_vs_threshold.png",
            title="mIoU vs Score Threshold - SAM3 EchoCem",
        )
    return {"best_threshold": best_thr, "global_miou": best_iou, "per_cat": best_per_cat}


def sweep_smoothing(
    processor,
    img_dir: Path | str,
    ann_file: Path | str,
    score_threshold: float = 0.5,
    kernels: list[int] | None = None,
) -> dict:
    """Evalue l'impact d'un lissage morphologique post-prediction."""
    kernels = kernels or [0, 1, 2, 3, 4, 5, 7, 9, 11, 13, 15]
    gt_by_image, image_meta = load_coco_gt(ann_file, img_dir, TARGET_CATEGORIES)
    ids_with_gt = [i for i in image_meta if i in gt_by_image]
    raw_preds = run_inference_store_raw(processor, ids_with_gt, image_meta, img_dir)

    base_masks = {
        img_id: {
            cat: apply_threshold_raw(cat_raw[cat], score_threshold)
            for cat in TARGET_CATEGORIES
        }
        for img_id, cat_raw in raw_preds.items()
    }

    results = []
    for ksize in kernels:
        per_cat = {}
        for cat in TARGET_CATEGORIES:
            ious = []
            for img_id, masks_dict in base_masks.items():
                smoothed = smooth_mask_morph(masks_dict[cat], ksize)
                iou = _eval_iou_against_gt(smoothed, img_id, cat, gt_by_image)
                if iou is not None:
                    ious.append(iou)
            per_cat[cat] = float(np.mean(ious)) if ious else 0.0
        g_iou = float(np.mean(list(per_cat.values())))
        results.append((ksize, g_iou, per_cat))
        print(f"  kernel={ksize:>2d} -> mIoU={g_iou:.4f} {per_cat}")

    best_k, best_iou, best_per_cat = max(results, key=lambda x: x[1])
    return {"best_kernel": best_k, "global_miou": best_iou, "per_cat": best_per_cat}


def evaluate_multi_checkpoint_ensemble(
    checkpoints: dict[str, Path | str],
    img_dir: Path | str,
    ann_file: Path | str,
    vote_threshold: float = 0.5,
    n_thresholds: int = 200,
    device: str | None = None,
) -> dict:
    """Regle les seuils par classe sur chaque checkpoint puis evalue leur vote majoritaire."""
    gt_by_image, image_meta = load_coco_gt(ann_file, img_dir, TARGET_CATEGORIES)
    ids_with_gt = [i for i in image_meta if i in gt_by_image]
    grid = np.linspace(0.01, 0.90, n_thresholds)

    model_binary_preds: dict[str, dict[int, dict[str, np.ndarray]]] = {}
    model_best_thr: dict[str, dict[str, float]] = {}
    model_solo_iou: dict[str, dict[str, float]] = {}

    for name, ckpt_path in checkpoints.items():
        print(f"\n=== Checkpoint {name}: {ckpt_path} ===")
        model, processor = load_sam3_model(ckpt_path, device=device)
        raw_preds = run_inference_store_raw(processor, ids_with_gt, image_meta, img_dir)

        best_thr_by_cat = {}
        best_iou_by_cat = {}
        for cat in TARGET_CATEGORIES:
            cat_res = []
            for thr in grid:
                ious = [
                    _eval_iou_against_gt(apply_threshold_raw(raw_preds[i][cat], float(thr)), i, cat, gt_by_image)
                    for i in raw_preds
                ]
                ious = [v for v in ious if v is not None]
                cat_res.append((float(thr), float(np.mean(ious)) if ious else 0.0))
            b_thr, b_iou = max(cat_res, key=lambda x: x[1])
            best_thr_by_cat[cat] = b_thr
            best_iou_by_cat[cat] = b_iou
            print(f"  [{name}] {cat:8s}: thr={b_thr:.4f} | mIoU={b_iou:.4f}")

        model_best_thr[name] = best_thr_by_cat
        model_solo_iou[name] = best_iou_by_cat
        model_binary_preds[name] = {
            img_id: {cat: apply_threshold_raw(cat_raw[cat], best_thr_by_cat[cat]) for cat in TARGET_CATEGORIES}
            for img_id, cat_raw in raw_preds.items()
        }
        del raw_preds, model, processor
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    ens_ious: dict[str, list[float]] = {cat: [] for cat in TARGET_CATEGORIES}
    for img_id in ids_with_gt:
        if not all(img_id in model_binary_preds[m] for m in checkpoints):
            continue
        for cat in TARGET_CATEGORIES:
            stacked = np.stack(
                [model_binary_preds[m][img_id][cat].astype(np.float32) for m in checkpoints], axis=0
            )
            voted = (stacked.mean(axis=0) >= vote_threshold).astype(np.uint8)
            iou = _eval_iou_against_gt(voted, img_id, cat, gt_by_image)
            if iou is not None:
                ens_ious[cat].append(iou)

    per_cat_mean = {cat: float(np.mean(v)) if v else 0.0 for cat, v in ens_ious.items()}
    ens_global = float(np.mean(list(per_cat_mean.values())))
    print(f"\n=== Ensemble ({len(checkpoints)} checkpoints) mIoU global = {ens_global:.4f} ===")
    for cat, val in per_cat_mean.items():
        print(f"  {cat:10s}: {val:.4f}")

    return {
        "best_thresholds": model_best_thr,
        "solo_iou": model_solo_iou,
        "ensemble_per_cat": per_cat_mean,
        "ensemble_global": ens_global,
    }


def ablate_resize_and_binarize(
    processor,
    img_dir: Path | str,
    ann_file: Path | str,
    output_csv: Path | str = "runs/sam3_exp_resize/exp3_summary.csv",
    h_out: int = PATCH_HEIGHT,
    w_out: int = PATCH_FULL_WIDTH,
    score_thresholds: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Ablation resolution d'entree x interpolation x ordre binarisation x fusion."""
    gt_by_image, image_meta = load_coco_gt(ann_file, img_dir, TARGET_CATEGORIES)
    ids_eval = [i for i in image_meta if i in gt_by_image]

    input_resolutions: dict[str, tuple[int, int] | None] = {
        "original": None,
        "504x504": (504, 504),
        "756x756": (756, 756),
        "1008x1008": (1008, 1008),
        "1344x1344": (1344, 1344),
        "2016x2016": (2016, 2016),
    }

    summary_rows = []
    for res_tag, res in input_resolutions.items():
        for interp_name, interp_flag in INTERP_MODES.items():
            for binarize_order, fusion_mode in product(
                ("before_resize", "after_resize"), ("score_max", "union_bool")
            ):
                iou_acc: dict[str, list[float]] = {cat: [] for cat in TARGET_CATEGORIES}
                for img_id in ids_eval:
                    img_path = Path(img_dir) / image_meta[img_id]["file_name"]
                    if not img_path.exists():
                        continue
                    image = load_image_as_pil(img_path)
                    label_map = predict_label_map(
                        processor,
                        image,
                        h_out,
                        w_out,
                        score_thresholds=score_thresholds,
                        interp_flag=interp_flag,
                        binarize_order=binarize_order,
                        fusion_mode=fusion_mode,
                        input_res=res,
                    )
                    for ci, cat in enumerate(TARGET_CATEGORIES):
                        pred_bin = (label_map == ci + 1).astype(np.uint8)
                        if cat in gt_by_image[img_id]:
                            gt_bin = cv2.resize(
                                gt_by_image[img_id][cat].astype(np.float32),
                                (w_out, h_out),
                                interpolation=cv2.INTER_NEAREST,
                            )
                            iou_acc[cat].append(compute_iou_binary(pred_bin, gt_bin > 0.5))
                        else:
                            iou_acc[cat].append(1.0 if not pred_bin.any() else 0.0)

                cat_mious = {cat: float(np.mean(iou_acc[cat])) for cat in TARGET_CATEGORIES}
                summary_rows.append(
                    {
                        "input_res": res_tag,
                        "interp": interp_name,
                        "binarize_order": binarize_order,
                        "fusion": fusion_mode,
                        "miou_global": float(np.mean(list(cat_mious.values()))),
                        **{f"miou_{cat}": cat_mious[cat] for cat in TARGET_CATEGORIES},
                    }
                )

    df_sum = pd.DataFrame(summary_rows).sort_values("miou_global", ascending=False)
    out = Path(output_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    df_sum.to_csv(out, index=False)
    print(df_sum.head(10).to_string(index=False))
    return df_sum


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluation et sweeps SAM3 sur COCO val.")
    p.add_argument("--mode", choices=["eval", "sweep", "smooth", "ablate"], default="eval")
    p.add_argument("--ckpt", default=None, help="Checkpoint .pt (None = poids HuggingFace).")
    p.add_argument("--img-dir", default="data/coco_dataset/val2024")
    p.add_argument("--ann-file", default="data/coco_dataset/annotations/coco_val.json")
    p.add_argument("--casing-thr", type=float, default=0.3)
    p.add_argument("--tie-thr", type=float, default=0.3)
    p.add_argument("--n-thresholds", type=int, default=200)
    p.add_argument("--single-threshold", action="store_true")
    p.add_argument("--output-dir", default="runs/sam3_eval")
    p.add_argument("--device", default=None)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    _, processor = load_sam3_model(args.ckpt, device=args.device)
    thresholds = {"casing": args.casing_thr, "TIE": args.tie_thr}

    if args.mode == "eval":
        evaluate_sam3(
            processor, args.img_dir, args.ann_file,
            score_thresholds=thresholds, output_dir=args.output_dir,
        )
    elif args.mode == "sweep":
        sweep_thresholds(
            processor, args.img_dir, args.ann_file,
            n_thresholds=args.n_thresholds,
            per_class=not args.single_threshold,
            output_dir=args.output_dir,
        )
    elif args.mode == "smooth":
        sweep_smoothing(processor, args.img_dir, args.ann_file, score_threshold=args.casing_thr)
    elif args.mode == "ablate":
        ablate_resize_and_binarize(
            processor, args.img_dir, args.ann_file,
            output_csv=Path(args.output_dir) / "exp3_summary.csv",
            score_thresholds=thresholds,
        )
