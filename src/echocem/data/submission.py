"""Lecture/ecriture et comparaison des CSV de soumission EchoCem / SLB."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from echocem.constants import (
    CLASS_NAMES,
    PADDING_VALUE,
    PATCH_HEIGHT,
    PATCH_VALID_WIDTHS,
)
from echocem.metrics.iou import compute_dataset_iou


def reconstruct_mask_from_row(
    row: np.ndarray,
    height: int = PATCH_HEIGHT,
    width: int | None = None,
    patch_name: str = "",
) -> np.ndarray:
    """Reconstruit un masque 2D ``(height, width)`` uint8 depuis une ligne CSV.

    Supprime les cellules de padding (``PADDING_VALUE == -1``) tout en
    conservant l'ordre row-major d'origine.
    """
    arr = np.asarray(row)
    valid = arr[arr != PADDING_VALUE]

    if width is None:
        if valid.size % height != 0:
            raise ValueError(
                f"[{patch_name}] Nombre de pixels valides ({valid.size}) non divisible "
                f"par height={height}."
            )
        inferred_w = valid.size // height
        if inferred_w not in PATCH_VALID_WIDTHS:
            raise ValueError(
                f"[{patch_name}] Largeur reconstruite inattendue : {inferred_w} "
                f"(attendu {PATCH_VALID_WIDTHS})."
            )
        width = inferred_w

    expected = height * width
    if valid.size != expected:
        raise ValueError(
            f"[{patch_name}] Incoherence de taille : {valid.size} pixels valides "
            f"dans le CSV vs height*width={expected} (h={height}, w={width})."
        )

    return valid.reshape(height, width).astype(np.uint8)


class SubmissionWriter:
    """Ecriture vectorisee et sure d'un CSV de soumission depuis un template.

    Evite le cout quadratique de ``DataFrame.loc[patch] = row`` en remplissant
    un tableau numpy pre-alloue, puis en reconstruisant le DataFrame une seule
    fois lors de la sauvegarde.
    """

    def __init__(self, template_path: Path | str):
        self.template_path = Path(template_path)
        self._template_df = pd.read_csv(self.template_path, index_col=0)
        self.patch_names: list[str] = self._template_df.index.tolist()
        self._name_to_idx: dict[str, int] = {
            name: idx for idx, name in enumerate(self.patch_names)
        }
        self.values: np.ndarray = self._template_df.to_numpy(dtype=np.int64, copy=True)
        self.valid_mask: np.ndarray = self.values != PADDING_VALUE

    @property
    def shape(self) -> tuple[int, int]:
        return self.values.shape

    def set_prediction(
        self,
        patch_name: str,
        label_map: np.ndarray,
        strict_shape: bool = True,
    ) -> None:
        """Injecte une carte de labels ``(H, W)`` dans la ligne du patch."""
        if patch_name not in self._name_to_idx:
            raise KeyError(f"Patch {patch_name!r} absent du template {self.template_path}.")

        if label_map.ndim != 2:
            raise ValueError(
                f"[{patch_name}] label_map doit etre 2D, recu shape={label_map.shape}."
            )

        h, w = label_map.shape
        if strict_shape and (h != PATCH_HEIGHT or w not in PATCH_VALID_WIDTHS):
            raise ValueError(
                f"[{patch_name}] Dimensions inattendues {label_map.shape} "
                f"(attendu H={PATCH_HEIGHT}, W in {PATCH_VALID_WIDTHS})."
            )

        row_idx = self._name_to_idx[patch_name]
        mask = self.valid_mask[row_idx]
        n_valid = int(mask.sum())
        flat_pred = label_map.reshape(-1).astype(np.int64)

        if flat_pred.size == n_valid:
            self.values[row_idx, mask] = flat_pred
        elif flat_pred.size == self.values.shape[1]:
            self.values[row_idx, mask] = flat_pred[mask]
        else:
            raise ValueError(
                f"[{patch_name}] Taille incompatible : pred={flat_pred.size} vs "
                f"n_valid={n_valid} / row_len={self.values.shape[1]} (H={h}, W={w})."
            )

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(
            self.values,
            index=self._template_df.index,
            columns=self._template_df.columns,
        )

    def save(self, output_path: Path | str) -> pd.DataFrame:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        df = self.to_dataframe()
        df.to_csv(out)
        return df


def align_dataframes(
    df1: pd.DataFrame,
    df2: pd.DataFrame,
    name1: str = "csv1",
    name2: str = "csv2",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aligne deux DataFrames de soumission sur leurs index et colonnes communs."""
    idx1, idx2 = set(df1.index), set(df2.index)
    if idx1 != idx2:
        only1 = idx1 - idx2
        only2 = idx2 - idx1
        if only1:
            print(f"[WARN] {len(only1)} patches presents dans {name1} mais pas {name2} (ignores).")
        if only2:
            print(f"[WARN] {len(only2)} patches presents dans {name2} mais pas {name1} (ignores).")

    common_index = df1.index.intersection(df2.index)
    common_columns = df1.columns.intersection(df2.columns)

    if len(common_columns) != len(df1.columns) or len(common_columns) != len(df2.columns):
        print(
            f"[WARN] Colonnes differentes ({len(df1.columns)} vs {len(df2.columns)}) "
            f"-> conservation des {len(common_columns)} colonnes communes."
        )

    return df1.loc[common_index, common_columns], df2.loc[common_index, common_columns]


def compare_submissions(
    csv1_path: Path | str,
    csv2_path: Path | str,
    classes: list[int] | None = None,
    per_patch_csv: Path | str | None = None,
) -> dict:
    """Compare deux CSV de soumission EchoCem via IoU par classe, mIoU et accuracy."""
    df1 = pd.read_csv(csv1_path, index_col=0)
    df2 = pd.read_csv(csv2_path, index_col=0)
    print(f"Shape csv1 : {df1.shape} | Shape csv2 : {df2.shape}")

    df1, df2 = align_dataframes(df1, df2, str(csv1_path), str(csv2_path))
    print(f"Shape apres alignement : {df1.shape}")

    arr1 = df1.to_numpy(dtype=np.int64, copy=False)
    arr2 = df2.to_numpy(dtype=np.int64, copy=False)

    if classes is None:
        present = np.unique(
            np.concatenate([arr1[arr1 != PADDING_VALUE], arr2[arr2 != PADDING_VALUE]])
        )
        classes = sorted(int(c) for c in present)

    results, pixel_accuracy, n_valid = compute_dataset_iou(
        arr2, arr1, class_ids=classes, ignore_value=PADDING_VALUE
    )

    print(f"Pixels valides compares : {n_valid:,} / {arr1.size:,} "
          f"({100 * n_valid / max(arr1.size, 1):.1f}%)")
    print("\n=== IoU par classe ===")
    ious = []
    for c in classes:
        r = results[c]
        label = CLASS_NAMES.get(c, f"classe_{c}")
        iou_str = f"{r['iou']:.4f}" if not np.isnan(r["iou"]) else "N/A (union vide)"
        print(
            f"  {label:12s} (id={c}) : IoU = {iou_str}  "
            f"(inter={r['intersection']:,}, union={r['union']:,}, "
            f"support csv1={r['support_true']:,}, support csv2={r['support_pred']:,})"
        )
        if not np.isnan(r["iou"]):
            ious.append(r["iou"])

    miou = float(np.mean(ious)) if ious else float("nan")
    non_bg_ious = [
        results[c]["iou"] for c in classes if c != 0 and not np.isnan(results[c]["iou"])
    ]
    miou_no_bg = float(np.mean(non_bg_ious)) if non_bg_ious else float("nan")

    print(f"\nmIoU (toutes classes)      : {miou:.4f}")
    if 0 in classes:
        print(f"mIoU (hors background)     : {miou_no_bg:.4f}")
    print(f"Pixel accuracy             : {pixel_accuracy:.4f}")
    print(f"Pixels valides compares    : {n_valid:,}")

    if per_patch_csv is not None:
        rows = []
        for i, patch_name in enumerate(df1.index):
            patch_res, patch_acc, patch_n_valid = compute_dataset_iou(
                arr2[i], arr1[i], class_ids=classes, ignore_value=PADDING_VALUE
            )
            entry = {
                "patch_name": patch_name,
                "pixel_accuracy": patch_acc,
                "n_valid": patch_n_valid,
            }
            for c in classes:
                label = CLASS_NAMES.get(c, f"classe_{c}")
                entry[f"iou_{label}"] = patch_res[c]["iou"]
            rows.append(entry)

        per_patch_df = pd.DataFrame(rows).set_index("patch_name")
        per_patch_df.to_csv(per_patch_csv)
        print(f"\nDetail par patch sauvegarde dans {per_patch_csv}")

        iou_cols = [c for c in per_patch_df.columns if c.startswith("iou_") and c != "iou_Background"]
        if iou_cols:
            worst = per_patch_df.sort_values(iou_cols[0]).head(10)
            print(f"\nPatches avec le plus faible IoU (tries sur '{iou_cols[0]}') :")
            print(worst)

    return {
        "per_class": results,
        "miou": miou,
        "miou_no_bg": miou_no_bg,
        "pixel_accuracy": pixel_accuracy,
        "n_valid": n_valid,
    }


def main_compare(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Compare deux CSV de soumission via l'IoU.")
    parser.add_argument("--csv1", type=str, required=True, help="CSV de reference.")
    parser.add_argument("--csv2", type=str, required=True, help="CSV a evaluer.")
    parser.add_argument(
        "--classes",
        type=str,
        default=None,
        help="Classes separees par des virgules (ex: '0,1,2'). Auto par defaut.",
    )
    parser.add_argument(
        "--per-patch-csv",
        type=str,
        default=None,
        help="Chemin optionnel pour sauvegarder l'IoU par patch.",
    )
    args = parser.parse_args(argv)
    classes = [int(c) for c in args.classes.split(",")] if args.classes else None
    compare_submissions(args.csv1, args.csv2, classes=classes, per_patch_csv=args.per_patch_csv)
