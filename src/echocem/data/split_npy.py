"""Split train/val des patches .npy bruts et reconstruction des masques labels."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from echocem.data.io import load_npy_shape_hw
from echocem.data.submission import reconstruct_mask_from_row


def split_npy_dataset(
    images_dir: Path | str = Path("data/X_train/images"),
    labels_csv: Path | str = Path("data/Y_train_T9NrBYo.csv"),
    output_root: Path | str = Path("npy_split"),
    val_ratio: float = 0.10,
    seed: int = 42,
    copy_mode: str = "copy",
) -> None:
    """Genere ``npy_split/X_train/{images,labels}`` et ``npy_split/X_val/{images,labels}``."""
    images_dir = Path(images_dir)
    output_root = Path(output_root)

    print(f"Chargement des labels depuis {labels_csv} ...")
    labels_df = pd.read_csv(labels_csv, index_col=0)
    print(f"Labels charges : {labels_df.shape[0]} lignes, {labels_df.shape[1]} colonnes max.")

    image_files = sorted(images_dir.glob("*.npy"))
    print(f"{len(image_files)} fichiers .npy trouves dans {images_dir}")

    patch_names: list[str] = []
    n_missing_label = 0
    for f in image_files:
        if f.stem not in labels_df.index:
            n_missing_label += 1
            continue
        patch_names.append(f.stem)

    if n_missing_label:
        print(f"  [WARN] {n_missing_label} patches sans label dans le CSV, ignores.")
    print(f"{len(patch_names)} patches avec image + label valides.")

    if not patch_names:
        raise RuntimeError("Aucun patch valide trouve : verifie --images-dir et --labels-csv.")

    train_names, val_names = train_test_split(
        patch_names, test_size=val_ratio, random_state=seed, shuffle=True
    )
    print(f"Split : {len(train_names)} train / {len(val_names)} val (val_ratio={val_ratio})")

    splits = {"X_train": train_names, "X_val": val_names}
    n_ok = 0
    n_errors = 0

    for split_name, names in splits.items():
        img_out = output_root / split_name / "images"
        lbl_out = output_root / split_name / "labels"
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        for patch_name in tqdm(names, desc=f"Ecriture {split_name}"):
            src_img_path = images_dir / f"{patch_name}.npy"
            image_np = np.load(src_img_path)
            h, w = load_npy_shape_hw(image_np)

            try:
                mask = reconstruct_mask_from_row(
                    labels_df.loc[patch_name].values,
                    height=h,
                    width=w,
                    patch_name=patch_name,
                )
            except ValueError as exc:
                print(f"  [ERROR] {exc}")
                n_errors += 1
                continue

            n_ok += 1
            dst_img_path = img_out / f"{patch_name}.npy"
            if copy_mode == "symlink":
                if dst_img_path.exists() or dst_img_path.is_symlink():
                    dst_img_path.unlink()
                dst_img_path.symlink_to(src_img_path.resolve())
            else:
                shutil.copy2(src_img_path, dst_img_path)

            np.save(lbl_out / f"{patch_name}.npy", mask)

    print(f"\nTermine. {n_ok} patches ecrits, {n_errors} en erreur (ignores).")
    print(f"Train : {output_root / 'X_train'}")
    print(f"Val   : {output_root / 'X_val'}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Split train/val des patches .npy.")
    parser.add_argument("--images-dir", type=str, default="data/X_train/images")
    parser.add_argument("--labels-csv", type=str, default="data/Y_train_T9NrBYo.csv")
    parser.add_argument("--output-root", type=str, default="npy_split")
    parser.add_argument("--val-ratio", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--copy-mode", type=str, default="copy", choices=["copy", "symlink"])
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    split_npy_dataset(
        images_dir=args.images_dir,
        labels_csv=args.labels_csv,
        output_root=args.output_root,
        val_ratio=args.val_ratio,
        seed=args.seed,
        copy_mode=args.copy_mode,
    )
