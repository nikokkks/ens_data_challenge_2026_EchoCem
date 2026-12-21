"""Visualization and diagnostic utilities."""

from echocem.viz.plots import (
    collect_per_image_ious,
    plot_iou_distribution,
    plot_iou_vs_threshold,
)

__all__ = [
    "collect_per_image_ious",
    "plot_iou_distribution",
    "plot_iou_vs_threshold",
]
