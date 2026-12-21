"""Metriques IoU (par image et sur jeu complet) pour la segmentation EchoCem."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from echocem.constants import FOREGROUND_CLASS_IDS, PADDING_VALUE


def compute_iou_binary(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    empty_match_score: float = 1.0,
) -> float:
    """IoU binaire pixel-a-pixel pour un masque unique.

    Retourne ``empty_match_score`` (1.0 par defaut, conforme au challenge) lorsque
    le masque predit et la verite terrain sont tous deux vides.
    """
    pred_b = np.asarray(pred_mask, dtype=bool)
    gt_b = np.asarray(gt_mask, dtype=bool)

    if not pred_b.any() and not gt_b.any():
        return float(empty_match_score)

    inter = int(np.logical_and(pred_b, gt_b).sum())
    union = int(np.logical_or(pred_b, gt_b).sum())
    return float(inter) / float(union) if union > 0 else 0.0


def compute_per_image_miou(
    predictions: Sequence[np.ndarray],
    targets: Sequence[np.ndarray],
    class_ids: Sequence[int] = FOREGROUND_CLASS_IDS,
    empty_match_score: float = 1.0,
) -> tuple[float, dict[int, float]]:
    """Calcule la mIoU officielle par image puis par classe sur une liste de patchs."""
    per_class_scores: dict[int, list[float]] = {c: [] for c in class_ids}
    for pred, gt in zip(predictions, targets):
        for c in class_ids:
            per_class_scores[c].append(
                compute_iou_binary(pred == c, gt == c, empty_match_score=empty_match_score)
            )

    per_class_mean = {
        c: float(np.mean(scores)) if scores else 0.0
        for c, scores in per_class_scores.items()
    }
    global_miou = float(np.mean(list(per_class_mean.values()))) if per_class_mean else 0.0
    return global_miou, per_class_mean


class PerImageIoUTracker:
    """Accumulateur de mIoU par image compatible PyTorch / NumPy."""

    def __init__(self, num_classes: int, ignore_index: int = 255):
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.ious_per_class: list[list[float]] = [[] for _ in range(num_classes)]

    def update(self, preds, labels) -> None:
        preds_np = preds.detach().cpu().numpy() if hasattr(preds, "detach") else np.asarray(preds)
        labels_np = labels.detach().cpu().numpy() if hasattr(labels, "detach") else np.asarray(labels)
        valid = labels_np != self.ignore_index

        for b in range(preds_np.shape[0]):
            valid_b = valid[b]
            for cls_id in range(self.num_classes):
                pred_cls = (preds_np[b] == cls_id) & valid_b
                label_cls = (labels_np[b] == cls_id) & valid_b
                self.ious_per_class[cls_id].append(compute_iou_binary(pred_cls, label_cls))

    def compute_per_class_iou(self) -> list[float]:
        return [
            float(np.mean(ious)) if ious else float("nan")
            for ious in self.ious_per_class
        ]

    def compute_miou(self, class_indices: Sequence[int] = FOREGROUND_CLASS_IDS) -> tuple[float, list[float]]:
        per_class = self.compute_per_class_iou()
        selected = [per_class[i] for i in class_indices]
        return float(np.mean(selected)), per_class


def compute_dataset_iou(
    preds: np.ndarray,
    targets: np.ndarray,
    class_ids: Sequence[int] = FOREGROUND_CLASS_IDS,
    ignore_value: int | None = PADDING_VALUE,
) -> tuple[dict[int, dict], float, int]:
    """Calcule l'IoU agrege (intersection / union cumules) sur un tableau N-D."""
    p = np.asarray(preds)
    t = np.asarray(targets)

    if ignore_value is not None:
        valid_mask = (p != ignore_value) & (t != ignore_value)
        vp = p[valid_mask]
        vt = t[valid_mask]
    else:
        vp = p.ravel()
        vt = t.ravel()

    n_valid = int(vp.size)
    results: dict[int, dict] = {}
    for c in class_ids:
        pred_c = vp == c
        true_c = vt == c
        intersection = int(np.logical_and(pred_c, true_c).sum())
        union = int(np.logical_or(pred_c, true_c).sum())
        iou = float(intersection / union) if union > 0 else float("nan")
        results[c] = {
            "iou": iou,
            "intersection": intersection,
            "union": union,
            "support_true": int(true_c.sum()),
            "support_pred": int(pred_c.sum()),
        }

    pixel_accuracy = float((vp == vt).mean()) if n_valid > 0 else float("nan")
    return results, pixel_accuracy, n_valid


def iou_from_confusion_matrices(cms: np.ndarray) -> np.ndarray:
    """Calcule l'IoU par classe depuis ``cms`` de forme ``(T, C, C)`` (gt, pred)."""
    num_classes = cms.shape[1]
    tp = np.array([cms[:, c, c] for c in range(num_classes)]).T
    fp = cms.sum(axis=1) - tp
    fn = cms.sum(axis=2) - tp
    denom = tp + fp + fn
    return np.where(denom > 0, tp.astype(np.float64) / denom, np.nan)


def miou_from_iou(iou: np.ndarray, exclude_bg: bool = True) -> np.ndarray:
    """Calcule la mIoU ``(T,)`` a partir de la matrice ``(T, C)``."""
    cols = iou[:, 1:] if exclude_bg else iou
    return np.nanmean(cols, axis=1)
