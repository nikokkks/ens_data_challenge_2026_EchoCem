"""Inference SAM3 sur le test set (modele unique ou ensemble multi-checkpoints)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Patch
from tqdm import tqdm

from echocem.constants import TARGET_CATEGORIES
from echocem.data.io import load_image_as_pil
from echocem.data.submission import SubmissionWriter
from echocem.models.sam3.core import (
    DEFAULT_MASK_BIN_THRESHOLD,
    DEFAULT_SCORE_THRESHOLDS,
    INTERP_MODES,
    load_sam3_model,
    predict_binary_masks,
    predict_label_map,
)

CLASS_ID = {"casing": 1, "TIE": 2}
OVERLAY_CLASS_COLORS = {
    0: (0.0, 0.0, 0.0, 0.0),
    1: (0.25, 0.45, 1.0, 1.0),
    2: (0.86, 0.10, 0.10, 1.0),
}
OVERLAY_CLASS_NAMES = {0: "Fond", 1: "Casing", 2: "TIE"}


def predict_single_checkpoint(
    checkpoint_path: Path | str | None,
    test_dir: Path | str,
    template_csv: Path | str,
    output_csv: Path | str,
    score_thresholds: dict[str, float] | None = None,
    npy_norm_mode: str = "minmax",
    interp_name: str = "NEAREST",
    binarize_order: str = "before_resize",
    fusion_mode: str = "score_max",
    device: str | None = None,
) -> None:
    """Genere un CSV de soumission depuis un unique checkpoint SAM3."""
    model, processor = load_sam3_model(checkpoint_path, device=device)
    writer = SubmissionWriter(template_csv)
    test_root = Path(test_dir)
    interp_flag = INTERP_MODES[interp_name]
    thresholds = score_thresholds or DEFAULT_SCORE_THRESHOLDS

    n_found = 0
    n_missing = 0
    with torch.no_grad():
        for patch_name in tqdm(writer.patch_names, desc="Prediction SAM3"):
            img_path = test_root / f"{patch_name}.npy"
            if not img_path.exists():
                n_missing += 1
                continue
            n_found += 1

            image = load_image_as_pil(img_path, npy_norm_mode=npy_norm_mode)
            w, h = image.size
            label_map = predict_label_map(
                processor,
                image,
                h,
                w,
                score_thresholds=thresholds,
                mask_bin_threshold=DEFAULT_MASK_BIN_THRESHOLD,
                interp_flag=interp_flag,
                binarize_order=binarize_order,
                fusion_mode=fusion_mode,
            )
            writer.set_prediction(patch_name, label_map, strict_shape=True)

    df_out = writer.save(output_csv)
    print(f"[INFO] Traites={n_found} | Manquants={n_missing}")
    print(f"Submission sauvegardee : {output_csv}")
    print(df_out.head())
    del model, processor


def _save_overlay_plots(
    ensemble_label_maps: dict[str, np.ndarray],
    patch_names: list[str],
    test_dir: Path,
    output_seg_dir: Path,
    alpha: float = 0.45,
) -> None:
    output_seg_dir.mkdir(parents=True, exist_ok=True)
    legend_handles = [
        Patch(facecolor=OVERLAY_CLASS_COLORS[c][:3], alpha=alpha, label=OVERLAY_CLASS_NAMES[c])
        for c in (1, 2)
    ]

    for patch_name in tqdm(patch_names, desc="Plots overlay"):
        if patch_name not in ensemble_label_maps:
            continue
        img_path = test_dir / f"{patch_name}.npy"
        if not img_path.exists():
            continue

        img_raw = np.nan_to_num(np.load(img_path))
        if img_raw.ndim == 3:
            img_raw = img_raw.mean(axis=-1) if img_raw.shape[-1] in (3, 4) else img_raw[0]

        label_map = ensemble_label_maps[patch_name]
        h, w = label_map.shape
        rgba = np.zeros((h, w, 4), dtype=np.float32)
        for cls_id, color in OVERLAY_CLASS_COLORS.items():
            if cls_id != 0:
                rgba[label_map == cls_id] = (*color[:3], alpha)

        fig, ax = plt.subplots(figsize=(6, 6 * h / w if w else 6))
        ax.imshow(img_raw, cmap="gray")
        ax.imshow(rgba)
        ax.set_title(patch_name, fontsize=9)
        ax.axis("off")
        ax.legend(handles=legend_handles, loc="lower right", fontsize=8, framealpha=0.7)
        plt.tight_layout()
        plt.savefig(output_seg_dir / f"{patch_name}_seg.png", bbox_inches="tight", dpi=150)
        plt.close(fig)


def predict_ensemble_checkpoints(
    checkpoints: dict[str, Path | str],
    thresholds_by_model: dict[str, dict[str, float]],
    test_dir: Path | str,
    template_csv: Path | str,
    output_csv: Path | str,
    vote_threshold: float = 0.5,
    priority_order: tuple[str, ...] = ("TIE", "casing"),
    npy_norm_mode: str = "minmax",
    output_seg_dir: Path | str | None = None,
    device: str | None = None,
) -> None:
    """Ensemble multi-checkpoints SAM3 par vote majoritaire pixel-wise."""
    writer = SubmissionWriter(template_csv)
    test_root = Path(test_dir)
    patch_names = writer.patch_names

    image_hw: dict[str, tuple[int, int]] = {}
    model_binary_preds: dict[str, dict[str, dict[str, np.ndarray]]] = {}

    for model_name, ckpt_path in checkpoints.items():
        print(f"\n=== Inference SAM3 [{model_name}] : {ckpt_path} ===")
        model, processor = load_sam3_model(ckpt_path, device=device)
        thr_map = thresholds_by_model[model_name]

        binary_preds: dict[str, dict[str, np.ndarray]] = {}
        with torch.no_grad():
            for patch_name in tqdm(patch_names, desc=f"Predict [{model_name}]"):
                img_path = test_root / f"{patch_name}.npy"
                if not img_path.exists():
                    continue
                image = load_image_as_pil(img_path, npy_norm_mode=npy_norm_mode)
                w, h = image.size
                image_hw[patch_name] = (h, w)
                binary_preds[patch_name] = predict_binary_masks(processor, image, h, w, thr_map)

        model_binary_preds[model_name] = binary_preds
        del model, processor
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    ensemble_label_maps: dict[str, np.ndarray] = {}
    for patch_name in tqdm(patch_names, desc="Fusion ensembliste"):
        if patch_name not in image_hw:
            continue
        if not all(patch_name in model_binary_preds[m] for m in checkpoints):
            continue

        h, w = image_hw[patch_name]
        label_map = np.zeros((h, w), dtype=np.uint8)
        for cat in priority_order:
            stacked = np.stack(
                [model_binary_preds[m][patch_name][cat].astype(np.float32) for m in checkpoints],
                axis=0,
            )
            voted = stacked.mean(axis=0) >= vote_threshold
            label_map[voted] = CLASS_ID[cat]

        ensemble_label_maps[patch_name] = label_map
        writer.set_prediction(patch_name, label_map, strict_shape=True)

    df_out = writer.save(output_csv)
    print(f"\nSubmission ensembliste sauvegardee : {output_csv}")
    print(df_out.head())

    if output_seg_dir is not None:
        _save_overlay_plots(ensemble_label_maps, patch_names, test_root, Path(output_seg_dir))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Inference test SAM3 (solo ou multi-checkpoints).")
    p.add_argument("--ckpt", default=None, help="Chemin checkpoint .pt (mode solo).")
    p.add_argument(
        "--ensemble-config",
        default=None,
        help="JSON {model_name: {'ckpt': path, 'casing': thr, 'TIE': thr}} pour mode ensemble.",
    )
    p.add_argument("--test-dir", default="data/X_test/images")
    p.add_argument(
        "--template", default="data/submission_csv_file_random_example_3qPSCtv(1).csv"
    )
    p.add_argument("--output", default="submission_sam3.csv")
    p.add_argument("--casing-thr", type=float, default=0.3)
    p.add_argument("--tie-thr", type=float, default=0.3)
    p.add_argument("--vote-threshold", type=float, default=0.5)
    p.add_argument("--interp", choices=list(INTERP_MODES.keys()), default="NEAREST")
    p.add_argument("--binarize-order", choices=["before_resize", "after_resize"], default="before_resize")
    p.add_argument("--fusion-mode", choices=["score_max", "union_bool"], default="score_max")
    p.add_argument("--npy-norm-mode", choices=["minmax", "percentile"], default="minmax")
    p.add_argument("--output-seg-dir", default=None)
    p.add_argument("--device", default=None)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.ensemble_config:
        with open(args.ensemble_config) as f:
            cfg = json.load(f)
        checkpoints = {name: entry["ckpt"] for name, entry in cfg.items()}
        thresholds = {
            name: {"casing": float(entry["casing"]), "TIE": float(entry["TIE"])}
            for name, entry in cfg.items()
        }
        predict_ensemble_checkpoints(
            checkpoints=checkpoints,
            thresholds_by_model=thresholds,
            test_dir=args.test_dir,
            template_csv=args.template,
            output_csv=args.output,
            vote_threshold=args.vote_threshold,
            npy_norm_mode=args.npy_norm_mode,
            output_seg_dir=args.output_seg_dir,
            device=args.device,
        )
        return

    predict_single_checkpoint(
        checkpoint_path=args.ckpt,
        test_dir=args.test_dir,
        template_csv=args.template,
        output_csv=args.output,
        score_thresholds={"casing": args.casing_thr, "TIE": args.tie_thr},
        npy_norm_mode=args.npy_norm_mode,
        interp_name=args.interp,
        binarize_order=args.binarize_order,
        fusion_mode=args.fusion_mode,
        device=args.device,
    )
