"""Transformations custom SAM3 adaptees a la physique EchoCem (flip vertical)."""

from __future__ import annotations

import random
import sys
import types

import torch
import torchvision.transforms.functional as F


def vflip(datapoint, index: int):
    """Flip vertical d'un Datapoint SAM3 (image + masques + boxes + points + semantic_target).

    Miroir exact de ``hflip`` de SAM3 sur l'axe Y (axe de profondeur) :
      - ``x`` inchange, ``y -> (h - y)``
      - bbox xyxy ``[x1, y1, x2, y2] -> [x1, h - y2, x2, h - y1]``
      - points ``[x, y, ...] -> [x, h - y, ...]``
    """
    datapoint.images[index].data = F.vflip(datapoint.images[index].data)
    _, h = datapoint.images[index].data.size

    for obj in datapoint.images[index].objects:
        boxes = obj.bbox.view(1, 4)
        boxes = boxes[:, [0, 3, 2, 1]] * torch.as_tensor([1, -1, 1, -1]) + torch.as_tensor(
            [0, h, 0, h]
        )
        obj.bbox = boxes
        if obj.segment is not None:
            obj.segment = F.vflip(obj.segment)

    for query in datapoint.find_queries:
        if query.semantic_target is not None:
            query.semantic_target = F.vflip(query.semantic_target)
        if query.image_id == index and query.input_bbox is not None:
            boxes = query.input_bbox
            boxes = boxes[:, [0, 3, 2, 1]] * torch.as_tensor([1, -1, 1, -1]) + torch.as_tensor(
                [0, h, 0, h]
            )
            query.input_bbox = boxes
        if query.image_id == index and query.input_points is not None:
            points = query.input_points
            points = points * torch.as_tensor([1, -1, 1]) + torch.as_tensor([0, h, 0])
            query.input_points = points

    return datapoint


class RandomVerticalFlip:
    """Flip vertical aleatoire (axe profondeur, physiquement valide pour EchoCem)."""

    def __init__(self, consistent_transform: bool, p: float = 0.5):
        self.p = p
        self.consistent_transform = consistent_transform

    def __call__(self, datapoint, **kwargs):
        if self.consistent_transform:
            if random.random() < self.p:
                for i in range(len(datapoint.images)):
                    datapoint = vflip(datapoint, i)
            return datapoint

        for i in range(len(datapoint.images)):
            if random.random() < self.p:
                datapoint = vflip(datapoint, i)
        return datapoint


def register_vflip_alias() -> None:
    """Enregistre ``sam3.train.transforms.vflip_api`` dans ``sys.modules`` si ``sam3`` existe."""
    try:
        import sam3.train.transforms  # noqa: F401
    except ImportError:
        return

    alias = "sam3.train.transforms.vflip_api"
    if alias not in sys.modules:
        mod = types.ModuleType(alias)
        mod.vflip = vflip
        mod.RandomVerticalFlip = RandomVerticalFlip
        sys.modules[alias] = mod
