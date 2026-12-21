"""Illustration pedagogique de la metrique IoU sur forme geometrique complexe."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from shapely.geometry import MultiPolygon, Polygon


def generate_irregular_shape(
    scale: float,
    ox: float = 0.0,
    oy: float = 0.0,
    num_points: int = 300,
) -> Polygon:
    """Genere une forme asymetrique et irreguliere pour illustrer l'IoU."""
    theta = np.linspace(0, 2 * np.pi, num_points, endpoint=False)
    r = scale * (
        1.0
        + 0.25 * np.sin(3 * theta + 0.5)
        + 0.15 * np.cos(7 * theta - 1.2)
        + 0.08 * np.sin(13 * theta + 2.0)
    )
    x = ox + r * np.cos(theta)
    y = oy + r * np.sin(theta)
    return Polygon(np.column_stack((x, y)))


def plot_shapely_geometry(ax, geom, **kwargs) -> None:
    if geom.is_empty:
        return
    if isinstance(geom, Polygon):
        polygons = [geom]
    elif isinstance(geom, MultiPolygon):
        polygons = list(geom.geoms)
    else:
        return

    for poly in polygons:
        x, y = poly.exterior.xy
        if "alpha" in kwargs:
            ax.fill(x, y, **kwargs)
        else:
            ax.plot(x, y, **kwargs)


def illustrate_iou(
    target_iou: float = 0.974,
    output_path: Path | str | None = None,
    show: bool = True,
) -> float:
    """Trouve par dichotomie deux polygones a IoU cible et genere la figure."""
    shape_a = generate_irregular_shape(scale=1.0, ox=0.0, oy=0.0)
    low, high = 0.5, 1.5
    shape_b = shape_a
    offset = (1.0 - target_iou) * 0.1

    for _ in range(60):
        scale_b = (low + high) / 2.0
        shape_b = generate_irregular_shape(scale=scale_b, ox=offset, oy=-offset)
        current_iou = shape_a.intersection(shape_b).area / shape_a.union(shape_b).area
        if abs(current_iou - target_iou) < 1e-5:
            break
        if current_iou > target_iou:
            low = scale_b
        else:
            high = scale_b

    inter_poly = shape_a.intersection(shape_b)
    final_iou = inter_poly.area / shape_a.union(shape_b).area

    fig, ax = plt.subplots(figsize=(8, 8), dpi=100)
    plot_shapely_geometry(ax, shape_a, color="#1f77b4", linewidth=2, label="Forme A (Ground Truth)")
    plot_shapely_geometry(
        ax, shape_b, color="#ff7f0e", linewidth=2, linestyle="--", label="Forme B (Prediction)"
    )
    plot_shapely_geometry(ax, inter_poly, color="#2ca02c", alpha=0.4, label="Intersection")

    ax.set_title(
        f"Visualisation IoU sur forme complexe\n"
        f"Cible: {target_iou * 100:.1f}% | Obtenu: {final_iou * 100:.2f}%",
        fontsize=14,
        fontweight="bold",
        pad=15,
    )
    ax.legend(loc="upper right", fontsize=10)
    ax.axis("equal")
    ax.axis("off")
    plt.tight_layout()

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out, dpi=130)
    if show:
        plt.show()
    plt.close(fig)
    return float(final_iou)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Figure illustrative d'IoU sur polygones.")
    p.add_argument("--target-iou", type=float, default=0.974)
    p.add_argument("--output", default=None)
    p.add_argument("--no-show", action="store_true")
    args = p.parse_args(argv)
    illustrate_iou(target_iou=args.target_iou, output_path=args.output, show=not args.no_show)
