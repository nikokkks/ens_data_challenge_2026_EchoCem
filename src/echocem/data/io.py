"""Entrees/sorties et normalisation canonique des patches .npy EchoCem."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def normalize_array_to_uint8(
    arr: np.ndarray,
    mode: str = "minmax",
    p_lo: float = 1.0,
    p_hi: float = 99.0,
) -> np.ndarray:
    """Normalise un tableau numerique vers uint8 [0, 255].

    Parameters
    ----------
    arr:
        Tableau d'entree (int16, float32, uint8, etc.).
    mode:
        ``"minmax"`` pour un min-max global par image, ou ``"percentile"`` pour
        un clipping ``[p_lo, p_hi]`` suivi d'un min-max (robuste aux pics).
    p_lo, p_hi:
        Percentiles utilises uniquement lorsque ``mode="percentile"``.
    """
    if arr.dtype == np.uint8:
        return arr

    arr_f = np.asarray(arr, dtype=np.float32)

    if mode == "minmax":
        lo = float(arr_f.min())
        hi = float(arr_f.max())
    elif mode == "percentile":
        lo, hi = np.percentile(arr_f, [p_lo, p_hi])
        arr_f = np.clip(arr_f, lo, hi)
        lo, hi = float(lo), float(hi)
    else:
        raise ValueError(f"Mode de normalisation inconnu : {mode!r}")

    if hi - lo < 1e-8:
        return np.zeros(arr_f.shape, dtype=np.uint8)

    norm = np.clip((arr_f - lo) / (hi - lo), 0.0, 1.0)
    return (norm * 255.0).astype(np.uint8)


def npy_to_uint8_rgb(
    image_np: np.ndarray,
    mode: str = "minmax",
    p_lo: float = 1.0,
    p_hi: float = 99.0,
) -> np.ndarray:
    """Convertit un array .npy brut en image numpy uint8 RGB ``(H, W, 3)``."""
    arr = np.asarray(image_np)

    if arr.ndim == 2:
        norm = normalize_array_to_uint8(arr, mode=mode, p_lo=p_lo, p_hi=p_hi)
        return np.stack([norm] * 3, axis=-1)

    if arr.ndim == 3:
        if arr.shape[0] == 1:
            norm = normalize_array_to_uint8(arr[0], mode=mode, p_lo=p_lo, p_hi=p_hi)
            return np.stack([norm] * 3, axis=-1)
        if arr.shape[0] == 3:
            hwc = np.transpose(arr, (1, 2, 0))
            return normalize_array_to_uint8(hwc, mode=mode, p_lo=p_lo, p_hi=p_hi)
        if arr.shape[2] == 1:
            norm = normalize_array_to_uint8(arr[:, :, 0], mode=mode, p_lo=p_lo, p_hi=p_hi)
            return np.stack([norm] * 3, axis=-1)
        if arr.shape[2] == 3:
            return normalize_array_to_uint8(arr, mode=mode, p_lo=p_lo, p_hi=p_hi)
        if arr.shape[0] in (2, 4):
            norm = normalize_array_to_uint8(arr[0], mode=mode, p_lo=p_lo, p_hi=p_hi)
            return np.stack([norm] * 3, axis=-1)

    squeezed = np.squeeze(arr)
    if squeezed.ndim == 2:
        norm = normalize_array_to_uint8(squeezed, mode=mode, p_lo=p_lo, p_hi=p_hi)
        return np.stack([norm] * 3, axis=-1)

    raise ValueError(f"Forme .npy non supportee : {arr.shape}")


def npy_to_pil(
    image_np: np.ndarray,
    mode: str = "minmax",
    p_lo: float = 1.0,
    p_hi: float = 99.0,
) -> Image.Image:
    """Convertit un array .npy en ``PIL.Image.Image`` RGB uint8."""
    rgb = npy_to_uint8_rgb(image_np, mode=mode, p_lo=p_lo, p_hi=p_hi)
    return Image.fromarray(rgb, mode="RGB")


def load_npy_shape_hw(arr: np.ndarray) -> tuple[int, int]:
    """Extrait ``(height, width)`` depuis un array image .npy (2D ou 3D)."""
    a = np.asarray(arr)
    if a.ndim == 2:
        return int(a.shape[0]), int(a.shape[1])
    if a.ndim == 3:
        if a.shape[0] in (1, 2, 3, 4) and a.shape[2] not in (1, 3, 4):
            return int(a.shape[1]), int(a.shape[2])
        if a.shape[2] in (1, 2, 3, 4):
            return int(a.shape[0]), int(a.shape[1])
    squeezed = np.squeeze(a)
    if squeezed.ndim == 2:
        return int(squeezed.shape[0]), int(squeezed.shape[1])
    raise ValueError(f"Impossible de deduire (H, W) depuis shape={a.shape}")


def load_image_as_pil(
    path: Path | str,
    npy_norm_mode: str = "minmax",
    mmap: bool = False,
) -> Image.Image:
    """Charge un fichier ``.npy`` ou image standard (PNG/JPG) en PIL RGB."""
    p = Path(path)
    if p.suffix.lower() == ".npy":
        arr = np.load(p, mmap_mode="r" if mmap else None, allow_pickle=False)
        return npy_to_pil(arr, mode=npy_norm_mode)
    with Image.open(p) as im:
        return im.convert("RGB")
