"""Pipeline SegFormer-B2 (backbone MiT-B2 + tete MLP custom) sur dataset YOLO."""

from __future__ import annotations

import argparse
import csv
import sys
import warnings
from collections import defaultdict
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from albumentations.pytorch import ToTensorV2
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import SegformerModel

from echocem.constants import (
    CLASS_NAMES,
    FOREGROUND_CLASS_IDS,
    IMAGENET_MEAN,
    IMAGENET_STD,
    NUM_CLASSES,
    PATCH_FULL_WIDTH,
    PATCH_HEIGHT,
)
from echocem.data.io import npy_to_uint8_rgb
from echocem.data.submission import SubmissionWriter
from echocem.metrics.iou import compute_dataset_iou, compute_iou_binary
from echocem.viz.plots import collect_per_image_ious, plot_iou_distribution, plot_iou_vs_threshold

warnings.filterwarnings("ignore", category=UserWarning)

DEFAULT_DATASET_YAML = Path("yolo_dataset/dataset.yaml")
DEFAULT_BACKBONE = "nvidia/mit-b2"
DEFAULT_PROJECT_DIR = Path("runs/segformer_ens153")


class FocalTverskyLoss(nn.Module):
    def __init__(
        self,
        alpha: float = 0.7,
        gamma: float = 0.75,
        smooth: float = 1e-6,
        ignore_index: int = -1,
    ):
        super().__init__()
        self.alpha = alpha
        self.beta = 1.0 - alpha
        self.gamma = gamma
        self.smooth = smooth
        self.ignore = ignore_index

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits, dim=1)
        b, c, h, w = probs.shape

        if self.ignore >= 0:
            mask = (targets != self.ignore).float().unsqueeze(1)
        else:
            mask = torch.ones(b, 1, h, w, device=logits.device)

        t_oh = F.one_hot(targets.clamp(min=0), num_classes=c).permute(0, 3, 1, 2).float() * mask
        p = probs * mask

        tp = (p * t_oh).sum(dim=(0, 2, 3))
        fp = (p * (1 - t_oh)).sum(dim=(0, 2, 3))
        fn = ((1 - p) * t_oh).sum(dim=(0, 2, 3))

        tversky = (tp + self.smooth) / (tp + self.alpha * fn + self.beta * fp + self.smooth)
        focal_t = (1 - tversky) ** self.gamma
        return focal_t[1:].mean()


class FocalCELoss(nn.Module):
    def __init__(self, gamma: float = 2.0, ignore_index: int = -1):
        super().__init__()
        self.gamma = gamma
        self.ignore = ignore_index

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, targets, ignore_index=self.ignore, reduction="none")
        pt = torch.exp(-ce)
        return ((1 - pt) ** self.gamma * ce).mean()


class UnifiedFocalLoss(nn.Module):
    """Unified Focal Loss = lam * FocalTversky + (1 - lam) * FocalCE."""

    def __init__(
        self,
        alpha: float = 0.7,
        gamma: float = 0.75,
        lam: float = 0.5,
        ignore_index: int = -1,
    ):
        super().__init__()
        self.lam = lam
        self.ftversky = FocalTverskyLoss(alpha=alpha, gamma=gamma, ignore_index=ignore_index)
        self.fce = FocalCELoss(gamma=gamma, ignore_index=ignore_index)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return self.lam * self.ftversky(logits, targets) + (1 - self.lam) * self.fce(logits, targets)


class SegFormerMLPHead(nn.Module):
    """Tete MLP 4 echelles avec fusion Conv 3x3 et upsampling bilineaire."""

    def __init__(
        self,
        in_channels: tuple[int, ...] = (64, 128, 320, 512),
        embed_dim: int = 256,
        num_classes: int = NUM_CLASSES,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_scales = len(in_channels)
        self.proj = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(c, embed_dim, 1, bias=False),
                    nn.BatchNorm2d(embed_dim),
                    nn.GELU(),
                )
                for c in in_channels
            ]
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(embed_dim * self.num_scales, embed_dim, 1, bias=False),
            nn.BatchNorm2d(embed_dim),
            nn.GELU(),
            nn.Dropout2d(dropout),
            nn.Conv2d(embed_dim, embed_dim, 3, padding=1, bias=False),
            nn.BatchNorm2d(embed_dim),
            nn.GELU(),
        )
        self.classifier = nn.Conv2d(embed_dim, num_classes, 1)

    def forward(self, features: list[torch.Tensor], target_size: tuple[int, int]) -> torch.Tensor:
        h0, w0 = features[0].shape[2], features[0].shape[3]
        upsampled = []
        for i, feat in enumerate(features):
            x = self.proj[i](feat)
            if x.shape[2:] != (h0, w0):
                x = F.interpolate(x, size=(h0, w0), mode="bilinear", align_corners=False)
            upsampled.append(x)

        x = self.fuse(torch.cat(upsampled, dim=1))
        x = self.classifier(x)
        return F.interpolate(x, size=target_size, mode="bilinear", align_corners=False)


class EchoCemSegFormer(nn.Module):
    """Backbone MiT-B2 (ImageNet-1k) + tete MLP custom pour EchoCem."""

    MIT_B2_CHANNELS = (64, 128, 320, 512)

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        pretrained: str = DEFAULT_BACKBONE,
        embed_dim: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        print(f"[Model] Chargement backbone {pretrained} ...")
        self.backbone = SegformerModel.from_pretrained(pretrained, output_hidden_states=True)
        n_params = sum(p.numel() for p in self.backbone.parameters()) / 1e6
        print(f"[Model] Backbone charge ({n_params:.1f}M params)")
        self.head = SegFormerMLPHead(
            in_channels=self.MIT_B2_CHANNELS,
            embed_dim=embed_dim,
            num_classes=num_classes,
            dropout=dropout,
        )

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        h, w = pixel_values.shape[2], pixel_values.shape[3]
        out = self.backbone(pixel_values=pixel_values, output_hidden_states=True, return_dict=True)
        return self.head(list(out.hidden_states), target_size=(h, w))

    def backbone_parameters(self):
        return self.backbone.parameters()

    def head_parameters(self):
        return self.head.parameters()


def yolo_poly_to_mask(label_path: Path, height: int, width: int) -> np.ndarray:
    """Convertit un label YOLO-Seg en masque ``(H, W)`` uint8 (0=Bg, 1=Casing, 2=TIE)."""
    mask = np.zeros((height, width), dtype=np.uint8)
    if not label_path.exists():
        return mask

    with open(label_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 7:
                continue
            cls_id = int(parts[0]) + 1
            coords = np.array(parts[1:], dtype=np.float32).reshape(-1, 2)
            coords[:, 0] *= width
            coords[:, 1] *= height
            cv2.fillPoly(mask, [coords.astype(np.int32)], color=cls_id)

    return mask


def build_augmentations(train: bool = True) -> A.Compose:
    """Pipeline Albumentations pour le backbone MiT-B2."""
    if train:
        return A.Compose(
            [
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.3),
                A.ShiftScaleRotate(
                    shift_limit=0.05,
                    scale_limit=0.15,
                    rotate_limit=5,
                    border_mode=cv2.BORDER_REFLECT_101,
                    p=0.6,
                ),
                A.ElasticTransform(alpha=20, sigma=4, border_mode=cv2.BORDER_REFLECT_101, p=0.2),
                A.GridDistortion(
                    num_steps=5, distort_limit=0.15, border_mode=cv2.BORDER_REFLECT_101, p=0.2
                ),
                A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.3, p=0.5),
                A.CLAHE(clip_limit=3.0, tile_grid_size=(4, 4), p=0.4),
                A.RandomGamma(gamma_limit=(80, 120), p=0.3),
                A.GaussNoise(var_limit=(10.0, 40.0), p=0.4),
                A.OneOf(
                    [
                        A.GaussianBlur(blur_limit=(3, 5), p=1.0),
                        A.MedianBlur(blur_limit=3, p=1.0),
                    ],
                    p=0.25,
                ),
                A.CoarseDropout(
                    max_holes=4,
                    max_height=16,
                    max_width=16,
                    min_holes=1,
                    min_height=4,
                    min_width=4,
                    fill_value=0,
                    p=0.2,
                ),
                A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
                ToTensorV2(),
            ]
        )
    return A.Compose(
        [
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    )


class EchoCemYOLODataset(Dataset):
    """Dataset images/polygones YOLO pour MiT-B2."""

    def __init__(
        self,
        dataset_yaml: Path | str,
        split: str = "train",
        img_h: int = PATCH_HEIGHT,
        img_w: int = PATCH_FULL_WIDTH,
        transform: A.Compose | None = None,
    ):
        self.img_h = img_h
        self.img_w = img_w
        self.transform = transform

        yaml_path = Path(dataset_yaml)
        with open(yaml_path) as f:
            cfg = yaml.safe_load(f)

        base = Path(cfg.get("path", str(yaml_path.parent)))
        img_dir = base / cfg[split]
        label_dir = Path(str(img_dir).replace("/images/", "/labels/"))

        exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
        self.samples = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in exts)
        if not self.samples:
            raise FileNotFoundError(f"Aucune image dans {img_dir}")

        self.label_dir = label_dir
        print(f"[Dataset] split={split} -> {len(self.samples)} images depuis {img_dir}")

    def __len__(self) -> int:
        return len(self.samples)

    def _pad_to_target(self, arr: np.ndarray, fill: int = 0) -> np.ndarray:
        if arr.ndim == 2:
            h, w = arr.shape
            out = np.full((self.img_h, self.img_w), fill, dtype=arr.dtype)
            out[:h, :w] = arr
        else:
            h, w, c = arr.shape
            out = np.full((self.img_h, self.img_w, c), fill, dtype=arr.dtype)
            out[:h, :w] = arr
        return out

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        img_path = self.samples[idx]
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            img_bgr = np.zeros((self.img_h, self.img_w, 3), dtype=np.uint8)

        img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        img_rgb = np.stack([img_gray, img_gray, img_gray], axis=-1)
        if img_rgb.shape[:2] != (self.img_h, self.img_w):
            img_rgb = self._pad_to_target(img_rgb, fill=0)

        label_path = (self.label_dir / img_path.name).with_suffix(".txt")
        mask = yolo_poly_to_mask(label_path, self.img_h, self.img_w)

        if self.transform is not None:
            aug = self.transform(image=img_rgb, mask=mask)
            img_t = aug["image"]
            raw_mask = aug["mask"]
            mask_t = (
                raw_mask.long()
                if isinstance(raw_mask, torch.Tensor)
                else torch.from_numpy(raw_mask).long()
            )
        else:
            img_t = torch.from_numpy(img_rgb.transpose(2, 0, 1)).float() / 255.0
            mask_t = torch.from_numpy(mask).long()

        return img_t, mask_t


class WarmupCosineScheduler(torch.optim.lr_scheduler._LRScheduler):
    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_epochs: int,
        total_epochs: int,
        min_lr_ratio: float = 0.01,
        last_epoch: int = -1,
    ):
        self.warmup = warmup_epochs
        self.total = total_epochs
        self.min_r = min_lr_ratio
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        ep = self.last_epoch
        if ep < self.warmup:
            factor = (ep + 1) / max(self.warmup, 1)
        else:
            progress = (ep - self.warmup) / max(self.total - self.warmup, 1)
            factor = self.min_r + 0.5 * (1 - self.min_r) * (1 + np.cos(np.pi * progress))
        return [base * factor for base in self.base_lrs]


def _train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    scaler: torch.amp.GradScaler,
    device: str,
    epoch: int,
) -> float:
    model.train()
    total_loss = 0.0
    n = 0
    use_cuda = device.startswith("cuda")

    pbar = tqdm(loader, desc=f"Train ep{epoch}", leave=False, ncols=100)
    for imgs, masks in pbar:
        imgs = imgs.to(device)
        masks = masks.to(device)

        optimizer.zero_grad()
        with torch.amp.autocast("cuda", enabled=use_cuda):
            logits = model(imgs)
            loss = criterion(logits, masks)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item() * imgs.size(0)
        n += imgs.size(0)
        pbar.set_postfix(loss=f"{loss.item():.4f}")

    return total_loss / max(n, 1)


@torch.no_grad()
def _validate_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: str,
) -> dict:
    model.eval()
    total_loss = 0.0
    n = 0
    all_preds = []
    all_targets = []
    use_cuda = device.startswith("cuda")

    for imgs, masks in tqdm(loader, desc="Val", leave=False, ncols=100):
        imgs = imgs.to(device)
        masks = masks.to(device)
        with torch.amp.autocast("cuda", enabled=use_cuda):
            logits = model(imgs)
            loss = criterion(logits, masks)

        total_loss += loss.item() * imgs.size(0)
        n += imgs.size(0)
        all_preds.append(logits.argmax(dim=1).cpu().numpy())
        all_targets.append(masks.cpu().numpy())

    preds_np = np.concatenate(all_preds, axis=0)
    targets_np = np.concatenate(all_targets, axis=0)
    per_cls, _, _ = compute_dataset_iou(
        preds_np, targets_np, class_ids=FOREGROUND_CLASS_IDS, ignore_value=None
    )
    valid_ious = [v["iou"] for v in per_cls.values() if not np.isnan(v["iou"])]
    miou = float(np.mean(valid_ious)) if valid_ious else 0.0
    return {
        "loss": total_loss / max(n, 1),
        "mIoU": miou,
        "per_class": per_cls,
    }


def train(args: argparse.Namespace) -> None:
    """Entrainement complet SegFormer MiT-B2."""
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    dataset_yaml = Path(args.dataset_yaml)
    if not dataset_yaml.exists():
        print(f"[ERREUR] dataset.yaml introuvable : {dataset_yaml}")
        sys.exit(1)

    project_dir = Path(args.project_dir)
    project_dir.mkdir(parents=True, exist_ok=True)

    ds_train = EchoCemYOLODataset(
        dataset_yaml, split="train", img_h=args.imgh, img_w=args.imgw,
        transform=build_augmentations(train=True),
    )
    ds_val = EchoCemYOLODataset(
        dataset_yaml, split="val", img_h=args.imgh, img_w=args.imgw,
        transform=build_augmentations(train=False),
    )
    dl_train = DataLoader(
        ds_train, batch_size=args.batch, shuffle=True,
        num_workers=args.workers, pin_memory=True, drop_last=True,
    )
    dl_val = DataLoader(
        ds_val, batch_size=args.val_batch, shuffle=False,
        num_workers=args.workers, pin_memory=True,
    )

    model = EchoCemSegFormer(
        num_classes=NUM_CLASSES, pretrained=args.backbone, embed_dim=256, dropout=0.1
    ).to(args.device)

    optimizer = torch.optim.AdamW(
        [
            {"params": model.backbone_parameters(), "lr": args.lr * 0.1},
            {"params": model.head_parameters(), "lr": args.lr},
        ],
        weight_decay=args.weight_decay,
    )
    scheduler = WarmupCosineScheduler(
        optimizer, warmup_epochs=args.warmup_epochs, total_epochs=args.epochs, min_lr_ratio=0.01
    )
    criterion = UnifiedFocalLoss(alpha=0.7, gamma=0.75, lam=0.5, ignore_index=-1)
    scaler = torch.amp.GradScaler("cuda", enabled=(args.device.startswith("cuda") and not args.no_amp))

    start_epoch = 0
    best_miou = -1.0
    if args.resume and Path(args.resume).exists():
        ckpt = torch.load(args.resume, map_location=args.device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = ckpt.get("epoch", 0) + 1
        best_miou = ckpt.get("best_miou", -1.0)
        print(f"[Resume] Ep {start_epoch} best_mIoU={best_miou:.4f}")

    csv_path = project_dir / "miou_log.csv"
    if not csv_path.exists():
        with open(csv_path, "w", newline="") as f:
            csv.writer(f).writerow(
                ["epoch", "train_loss", "val_loss", "mIoU", "IoU_Casing", "IoU_TIE", "lr_head"]
            )

    for epoch in range(start_epoch, args.epochs):
        tr_loss = _train_one_epoch(model, dl_train, optimizer, criterion, scaler, args.device, epoch)
        vl = _validate_epoch(model, dl_val, criterion, args.device)
        scheduler.step()

        lr_head = optimizer.param_groups[1]["lr"]
        miou = vl["mIoU"]
        iou_cas = vl["per_class"][1]["iou"]
        iou_tie = vl["per_class"][2]["iou"]

        new_best = ""
        if miou > best_miou:
            best_miou = miou
            new_best = "  * NEW BEST"
            torch.save(
                {
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "best_miou": best_miou,
                },
                project_dir / "best_miou.pth",
            )

        torch.save(
            {
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "best_miou": best_miou,
            },
            project_dir / "last.pth",
        )

        print(
            f"Ep {epoch + 1:4d}/{args.epochs} | "
            f"TrLoss={tr_loss:.4f}  VlLoss={vl['loss']:.4f} | "
            f"mIoU={miou:.4f}  Casing={iou_cas:.4f}  TIE={iou_tie:.4f} | "
            f"lr={lr_head:.2e}{new_best}"
        )

        with open(csv_path, "a", newline="") as f:
            csv.writer(f).writerow(
                [epoch + 1, f"{tr_loss:.6f}", f"{vl['loss']:.6f}", f"{miou:.6f}",
                 f"{iou_cas:.6f}", f"{iou_tie:.6f}", f"{lr_head:.2e}"]
            )

        if (epoch + 1) % 25 == 0:
            torch.save(
                {"epoch": epoch, "model": model.state_dict(), "best_miou": best_miou},
                project_dir / f"checkpoint_ep{epoch + 1}.pth",
            )

    print(f"\nEntrainement termine. best_mIoU = {best_miou:.4f}")


def apply_threshold_probs(
    probs_hw_c: np.ndarray,
    threshold: float,
    casing_priority: bool = False,
) -> np.ndarray:
    """Seuille une carte softmax ``(H, W, C)`` avec priorite Casing>TIE optionnelle."""
    probs_f = probs_hw_c.astype(np.float32)
    max_prob = probs_f.max(axis=2)
    argmax = probs_f.argmax(axis=2).astype(np.uint8)
    pred = np.where(max_prob >= threshold, argmax, 0).astype(np.uint8)

    if casing_priority and probs_f.shape[2] >= 3:
        conflict = (probs_f[:, :, 1] >= threshold) & (probs_f[:, :, 2] >= threshold)
        pred = np.where(conflict, np.uint8(1), pred)

    return pred


def evaluate_threshold_sweep(args: argparse.Namespace) -> None:
    """Sweep du seuil de confiance softmax sur le jeu de validation YOLO."""
    ckpt_path = Path(args.ckpt)
    if not ckpt_path.exists():
        print(f"[ERREUR] Checkpoint introuvable : {ckpt_path}")
        sys.exit(1)

    ckpt = torch.load(ckpt_path, map_location=args.device, weights_only=False)
    model = EchoCemSegFormer(
        num_classes=NUM_CLASSES, pretrained=args.backbone, embed_dim=256, dropout=0.0
    ).to(args.device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(
        f"[INFO] Modele charge (epoch={ckpt.get('epoch', '?')}, "
        f"best_mIoU={ckpt.get('best_miou', '?')})"
    )

    ds_val = EchoCemYOLODataset(
        args.dataset_yaml, split="val", img_h=args.imgh, img_w=args.imgw,
        transform=build_augmentations(train=False),
    )
    dl_val = DataLoader(
        ds_val, batch_size=args.batch, shuffle=False, num_workers=args.workers, pin_memory=True
    )

    store: list[dict] = []
    with torch.no_grad():
        for imgs, masks in tqdm(dl_val, desc="Inference (1 passe)", ncols=100):
            probs = F.softmax(model(imgs.to(args.device)), dim=1)
            probs_cpu = probs.cpu().to(torch.float16).numpy()
            masks_cpu = masks.numpy()
            for b in range(probs_cpu.shape[0]):
                store.append(
                    {
                        "probs_np": probs_cpu[b].transpose(1, 2, 0),
                        "gt_np": masks_cpu[b].astype(np.uint8),
                    }
                )

    thr_grid = np.linspace(0.01, 0.99, args.n_thresholds, dtype=np.float32)
    results = []
    for thr in tqdm(thr_grid, desc="Sweep threshold", ncols=100):
        cat_ious: dict[int, list[float]] = defaultdict(list)
        for item in store:
            pred = apply_threshold_probs(
                item["probs_np"], float(thr), casing_priority=args.casing_priority
            )
            gt = item["gt_np"]
            for cls_id in FOREGROUND_CLASS_IDS:
                cat_ious[cls_id].append(compute_iou_binary(pred == cls_id, gt == cls_id))
        per_cat = {c: float(np.mean(v)) for c, v in cat_ious.items()}
        g_iou = float(np.mean(list(per_cat.values())))
        results.append((float(thr), g_iou, per_cat))

    results_sorted = sorted(results, key=lambda x: x[1], reverse=True)
    best_thr, best_iou, best_per_cat = results_sorted[0]

    print(f"\n{'=' * 55}")
    print(f"  RESULTAT DU SWEEP - MiT-B2 (casing_priority={args.casing_priority})")
    print(f"{'=' * 55}")
    print(f"  Meilleur seuil : {best_thr:.4f}")
    print(f"  mIoU globale   : {best_iou:.4f}")
    for cls_id, iou in best_per_cat.items():
        print(f"    {CLASS_NAMES[cls_id]:12s} : {iou:.4f}")

    out_dir = Path(args.output_dir)
    plot_iou_vs_threshold(
        results,
        FOREGROUND_CLASS_IDS,
        CLASS_NAMES,
        best_thr,
        best_iou,
        out_dir / "iou_vs_threshold.png",
        title="mIoU vs Score Threshold - SegFormer-B2 (MiT-B2) EchoCem",
        xlabel="Score threshold (proba max)",
        show=args.show,
    )
    final_ious = collect_per_image_ious(
        store,
        lambda item: apply_threshold_probs(
            item["probs_np"], best_thr, casing_priority=args.casing_priority
        ),
        FOREGROUND_CLASS_IDS,
    )
    plot_iou_distribution(
        final_ious,
        FOREGROUND_CLASS_IDS,
        CLASS_NAMES,
        out_dir / "iou_distribution_best_thr.png",
        subtitle_suffix=f"thr={best_thr:.3f}",
        show=args.show,
    )


def preprocess_for_mit_b2(image_rgb: np.ndarray, target_h: int, target_w: int) -> tuple[torch.Tensor, int, int]:
    """Prepare le tenseur ``(1, 3, H, W)`` en paddant/redimensionnant comme au train."""
    orig_h, orig_w = image_rgb.shape[:2]
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    img3 = np.stack([gray, gray, gray], axis=-1)

    pad_h = max(0, target_h - orig_h)
    pad_w = max(0, target_w - orig_w)
    if pad_h > 0 or pad_w > 0:
        img3 = np.pad(img3, ((0, pad_h), (0, pad_w), (0, 0)), mode="constant", constant_values=0)

    if img3.shape[0] > target_h or img3.shape[1] > target_w:
        img3 = cv2.resize(img3, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

    tensor = A.Compose(
        [A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD), ToTensorV2()]
    )(image=img3)["image"]
    return tensor.unsqueeze(0), orig_h, orig_w


def predict(args: argparse.Namespace) -> None:
    """Genere submission.csv depuis un checkpoint MiT-B2 sur le jeu de test."""
    ckpt_path = Path(args.ckpt)
    test_dir = Path(args.test_dir)
    template = Path(args.template)
    for p, label in [(ckpt_path, "Checkpoint"), (test_dir, "Test dir"), (template, "Template CSV")]:
        if not p.exists():
            print(f"[ERREUR] {label} introuvable : {p}")
            sys.exit(1)

    ckpt = torch.load(ckpt_path, map_location=args.device, weights_only=False)
    model = EchoCemSegFormer(
        num_classes=NUM_CLASSES, pretrained=args.backbone, embed_dim=256, dropout=0.0
    ).to(args.device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    threshold = args.thr if args.thr is not None else float(ckpt.get("best_threshold", 0.5))
    print(f"[INFO] Seuil utilise : {threshold:.4f} | casing_priority={args.casing_priority}")

    writer = SubmissionWriter(template)
    n_found = 0
    n_missing = 0

    with torch.no_grad():
        for patch_name in tqdm(writer.patch_names, desc="Prediction test MiT-B2", ncols=100):
            img_path = test_dir / f"{patch_name}.npy"
            if not img_path.exists():
                n_missing += 1
                continue
            n_found += 1

            image_rgb = npy_to_uint8_rgb(np.load(img_path), mode="minmax")
            tensor, orig_h, orig_w = preprocess_for_mit_b2(image_rgb, args.imgh, args.imgw)

            probs = F.softmax(model(tensor.to(args.device)), dim=1).squeeze(0).cpu().float().numpy()
            probs_hwc = probs[:, :orig_h, :orig_w].transpose(1, 2, 0)
            pred = apply_threshold_probs(probs_hwc, threshold, casing_priority=args.casing_priority)
            writer.set_prediction(patch_name, pred, strict_shape=False)

    df_out = writer.save(args.output)
    print(f"\n[INFO] Images traitees : {n_found} | introuvables : {n_missing}")
    print(f"Submission sauvegardee : {args.output}")
    print(df_out.head())


def parse_train_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Entrainement SegFormer MiT-B2.")
    p.add_argument("--dataset-yaml", default=str(DEFAULT_DATASET_YAML))
    p.add_argument("--project-dir", default=str(DEFAULT_PROJECT_DIR))
    p.add_argument("--backbone", default=DEFAULT_BACKBONE)
    p.add_argument("--resume", default=None)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--val-batch", type=int, default=4)
    p.add_argument("--lr", type=float, default=6e-5)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-epochs", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--imgh", type=int, default=PATCH_HEIGHT)
    p.add_argument("--imgw", type=int, default=PATCH_FULL_WIDTH)
    return p.parse_args(argv)


def parse_eval_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Sweep de seuil sur val pour SegFormer MiT-B2.")
    p.add_argument("--ckpt", default=str(DEFAULT_PROJECT_DIR / "best_miou.pth"))
    p.add_argument("--dataset-yaml", default=str(DEFAULT_DATASET_YAML))
    p.add_argument("--output-dir", default=str(DEFAULT_PROJECT_DIR / "threshold_sweep"))
    p.add_argument("--backbone", default=DEFAULT_BACKBONE)
    p.add_argument("--n-thresholds", "--n_thresholds", dest="n_thresholds", type=int, default=200)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--imgh", type=int, default=PATCH_HEIGHT)
    p.add_argument("--imgw", type=int, default=PATCH_FULL_WIDTH)
    p.add_argument(
        "--casing-priority",
        action="store_true",
        help="Donne la priorite a Casing sur TIE en cas de chevauchement au-dessus du seuil.",
    )
    p.add_argument("--show", action="store_true")
    return p.parse_args(argv)


def parse_predict_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Inference test SegFormer MiT-B2 -> submission CSV.")
    p.add_argument("--ckpt", default=str(DEFAULT_PROJECT_DIR / "best_miou.pth"))
    p.add_argument("--backbone", default=DEFAULT_BACKBONE)
    p.add_argument("--thr", type=float, default=None)
    p.add_argument("--casing-priority", action="store_true")
    p.add_argument("--test-dir", "--test_dir", dest="test_dir", default="data/X_test/images")
    p.add_argument(
        "--template", default="data/submission_csv_file_random_example_3qPSCtv(1).csv"
    )
    p.add_argument("--output", default="submission_mit_b2.csv")
    p.add_argument("--imgh", type=int, default=PATCH_HEIGHT)
    p.add_argument("--imgw", type=int, default=PATCH_FULL_WIDTH)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args(argv)


def main_train(argv: list[str] | None = None) -> None:
    train(parse_train_args(argv))


def main_eval(argv: list[str] | None = None) -> None:
    evaluate_threshold_sweep(parse_eval_args(argv))


def main_predict(argv: list[str] | None = None) -> None:
    predict(parse_predict_args(argv))
