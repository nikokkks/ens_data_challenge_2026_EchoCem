"""Courbes et histogrammes partages pour l'evaluation IoU des modeles."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from echocem.metrics.iou import compute_iou_binary


def plot_iou_vs_threshold(
    results: Sequence[tuple[float, float, dict]],
    target_classes: Sequence,
    class_names: dict,
    best_thr: float,
    best_iou: float,
    output_path: Path | str,
    title: str = "mIoU vs Score Threshold",
    xlabel: str = "Score threshold",
    show: bool = False,
) -> Path:
    """Trace l'evolution de la mIoU globale et par classe en fonction du seuil."""
    thresholds = [r[0] for r in results]
    global_ious = [r[1] for r in results]

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(
        thresholds,
        global_ious,
        color="black",
        linewidth=2.5,
        label=f"Global mIoU (best={best_iou:.4f} @ thr={best_thr:.3f})",
    )

    colors = ["steelblue", "darkorange", "forestgreen", "crimson"]
    for i, cls_key in enumerate(target_classes):
        cls_ious = [r[2].get(cls_key, 0.0) for r in results]
        ax.plot(
            thresholds,
            cls_ious,
            linestyle="--",
            color=colors[i % len(colors)],
            linewidth=1.8,
            label=class_names.get(cls_key, str(cls_key)),
        )

    ax.axvline(
        best_thr,
        color="red",
        linestyle=":",
        linewidth=1.5,
        label=f"Best thr={best_thr:.3f}",
    )
    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel("mIoU", fontsize=12)
    ax.set_title(title, fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=130)
    if show:
        plt.show()
    plt.close(fig)
    print(f"[Plot] Courbe sauvegardee : {out}")
    return out


def plot_iou_distribution(
    ious_by_class: dict,
    target_classes: Sequence,
    class_names: dict,
    output_path: Path | str,
    subtitle_suffix: str = "",
    bar_color: str = "steelblue",
    show: bool = False,
) -> Path:
    """Trace les histogrammes de distribution des IoU par image pour chaque classe."""
    n_cats = len(target_classes)
    fig, axes = plt.subplots(1, n_cats, figsize=(7 * n_cats, 4))
    if n_cats == 1:
        axes = [axes]

    for ax, cls_key in zip(axes, target_classes):
        ious = ious_by_class.get(cls_key, [])
        name = class_names.get(cls_key, str(cls_key))
        if not ious:
            ax.set_title(f"{name} - aucune donnee")
            continue

        mean_iou = float(np.mean(ious))
        median_iou = float(np.median(ious))
        n_zero = sum(1 for v in ious if v == 0.0)
        n_perfect = sum(1 for v in ious if v == 1.0)

        ax.hist(ious, bins=25, range=(0, 1), color=bar_color, edgecolor="white")
        ax.axvline(mean_iou, color="red", linestyle="--", linewidth=2, label=f"mean={mean_iou:.3f}")
        ax.axvline(
            median_iou, color="orange", linestyle=":", linewidth=2, label=f"median={median_iou:.3f}"
        )
        suffix = f"  ({subtitle_suffix})" if subtitle_suffix else ""
        ax.set_title(f"{name}{suffix}\nN={len(ious)}  |  IoU=0: {n_zero}  |  IoU=1: {n_perfect}")
        ax.set_xlabel("IoU")
        ax.set_ylabel("Nb images")
        ax.legend(fontsize=9)

    plt.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=130)
    if show:
        plt.show()
    plt.close(fig)
    print(f"[Plot] Histogramme sauvegarde : {out}")
    return out


def collect_per_image_ious(
    items: Sequence[dict],
    pred_fn: Callable[[dict], np.ndarray],
    target_classes: Sequence[int],
) -> dict[int, list[float]]:
    """Calcule la distribution des IoU par image a partir d'une fonction de prediction."""
    ious_by_class: dict[int, list[float]] = {c: [] for c in target_classes}
    for item in items:
        gt = item["gt_np"]
        pred = pred_fn(item)
        for cls_id in target_classes:
            ious_by_class[cls_id].append(compute_iou_binary(pred == cls_id, gt == cls_id))
    return ious_by_class
