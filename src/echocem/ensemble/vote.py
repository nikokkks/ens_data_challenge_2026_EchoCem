"""Vote majoritaire pixel-par-pixel sur plusieurs CSV de soumission EchoCem."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from echocem.constants import CLASS_NAMES, PADDING_VALUE


def majority_vote_submissions(
    csv_paths: list[Path | str],
    output_csv: Path | str,
    tie_breaker_idx: int = 1,
    class_ids: tuple[int, ...] = tuple(CLASS_NAMES.keys()),
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Fusionne N soumissions par vote majoritaire vectorise pixel par pixel.

    Conserve strictement les positions paddes ``-1`` et utilise
    ``csv_paths[tie_breaker_idx]`` en cas d'egalite stricte des votes.
    """
    if len(csv_paths) < 2:
        raise ValueError("Il faut au moins 2 CSV pour effectuer un vote majoritaire.")
    if not (0 <= tie_breaker_idx < len(csv_paths)):
        raise IndexError(f"tie_breaker_idx={tie_breaker_idx} hors bornes [0, {len(csv_paths) - 1}].")

    dfs = [pd.read_csv(p, index_col=0) for p in csv_paths]
    ref = dfs[0]
    for path, df in zip(csv_paths[1:], dfs[1:]):
        if df.shape != ref.shape:
            raise ValueError(f"Shape incompatible pour {path} : {df.shape} != {ref.shape}")
        if list(df.index) != list(ref.index):
            raise ValueError(f"Index de patches different pour {path}.")

    arrays = np.stack([df.to_numpy(dtype=np.int16, copy=False) for df in dfs], axis=0)
    # arrays: (M, N_patches, N_cols)
    valid_mask = arrays[0] != PADDING_VALUE
    tie_ref = arrays[tie_breaker_idx]

    result = arrays[0].copy()
    valid_stack = arrays[:, valid_mask]  # (M, N_valid)

    # Comptage des votes pour chaque classe sur les pixels valides
    vote_counts = np.stack(
        [(valid_stack == cls_id).sum(axis=0, dtype=np.int16) for cls_id in class_ids],
        axis=0,
    )  # (C, N_valid)

    max_votes = vote_counts.max(axis=0)
    n_winners = (vote_counts == max_votes[None, :]).sum(axis=0)
    tie_pixels = n_winners > 1
    majority_pixels = ~tie_pixels

    winner_idx = vote_counts.argmax(axis=0)
    class_arr = np.asarray(class_ids, dtype=np.int16)
    voted_vals = np.where(tie_pixels, tie_ref[valid_mask], class_arr[winner_idx])
    result[valid_mask] = voted_vals

    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    voted_df = pd.DataFrame(result, index=ref.index, columns=ref.columns)
    voted_df.to_csv(out_path)

    stats = {
        "majority": int(majority_pixels.sum()),
        "tie_break": int(tie_pixels.sum()),
        "masked": int((~valid_mask).sum()),
        "total_valid": int(valid_mask.sum()),
    }
    total_valid = max(stats["total_valid"], 1)
    print(f"\n{'=' * 55}")
    print("  RESULTAT DU VOTE MAJORITAIRE")
    print(f"{'=' * 55}")
    print(
        f"  Pixels avec majorite claire : {stats['majority']:>10,} "
        f"({100 * stats['majority'] / total_valid:.1f}%)"
    )
    print(
        f"  Pixels tie-break (#{tie_breaker_idx})     : {stats['tie_break']:>10,} "
        f"({100 * stats['tie_break'] / total_valid:.1f}%)"
    )
    print(f"  Pixels masques (-1)         : {stats['masked']:>10,}")
    print(f"  Sauvegarde                  : {out_path}")
    print(f"{'=' * 55}")

    return voted_df, stats


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Vote majoritaire sur N soumissions EchoCem.")
    p.add_argument(
        "--inputs",
        nargs="+",
        required=True,
        help="Chemins des fichiers CSV de soumission a combiner.",
    )
    p.add_argument("--output", default="submission_voted.csv")
    p.add_argument(
        "--tie-breaker",
        type=int,
        default=1,
        help="Index (0-based) du CSV utilise en cas d'egalite (defaut: 1).",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    majority_vote_submissions(
        csv_paths=args.inputs,
        output_csv=args.output,
        tie_breaker_idx=args.tie_breaker,
    )
