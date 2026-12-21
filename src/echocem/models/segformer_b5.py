"""Pipeline SegFormer-B5 (HuggingFace) sur patches .npy bruts."""

from __future__ import annotations

import argparse
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import (
    SegformerForSemanticSegmentation,
    SegformerImageProcessor,
    get_cosine_schedule_with_warmup,
)

from echocem.constants import FOREGROUND_CLASS_IDS, ID2LABEL, LABEL2ID, NUM_CLASSES
from echocem.data.io import load_npy_shape_hw, npy_to_pil
from echocem.data.submission import SubmissionWriter
from echocem.metrics.iou import PerImageIoUTracker

DEFAULT_BACKBONE = "nvidia/segformer-b5-finetuned-ade-640-640"


def get_train_transform(image_size: tuple[int, int]) -> A.Compose:
    """Augmentations adaptees a la geometrie EchoCem (sans flip horizontal/rotation)."""
    return A.Compose(
        [
            A.Resize(image_size[0], image_size[1], interpolation=1),
            A.Affine(
                translate_percent={"x": 0.0, "y": (-0.08, 0.08)},
                scale=1.0,
                rotate=0.0,
                shear=0.0,
                border_mode=0,
                fill=0,
                fill_mask=0,
                p=0.5,
            ),
            A.MultiplicativeNoise(
                multiplier=(0.85, 1.15), elementwise=True, per_channel=False, p=0.4
            ),
            A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.3),
            A.RandomGamma(gamma_limit=(85, 115), p=0.2),
            A.CoarseDropout(
                num_holes_range=(1, 3),
                hole_height_range=(0.01, 0.03),
                hole_width_range=(0.6, 1.0),
                fill=0,
                fill_mask=None,
                p=0.25,
            ),
            A.ElasticTransform(alpha=10, sigma=10, p=0.1),
            A.GaussNoise(p=0.15),
        ]
    )


def get_val_transform(image_size: tuple[int, int]) -> A.Compose:
    return A.Compose([A.Resize(image_size[0], image_size[1], interpolation=1)])


class NpySegDataset(Dataset):
    """Dataset train/val lisant directement les .npy (images et labels) de ``split_npy``."""

    def __init__(
        self,
        images_dir: Path | str,
        labels_dir: Path | str,
        processor: SegformerImageProcessor,
        transform: A.Compose | None = None,
        npy_norm_mode: str = "minmax",
    ):
        self.images_dir = Path(images_dir)
        self.labels_dir = Path(labels_dir)
        self.processor = processor
        self.transform = transform
        self.npy_norm_mode = npy_norm_mode

        image_files = sorted(self.images_dir.glob("*.npy"))
        self.patch_names: list[str] = []
        n_missing = 0
        for f in image_files:
            if not (self.labels_dir / f"{f.stem}.npy").exists():
                n_missing += 1
                continue
            self.patch_names.append(f.stem)

        if n_missing:
            print(f"  [WARN] {n_missing} patches sans label dans {self.labels_dir}, ignores.")
        if not self.patch_names:
            raise RuntimeError(f"Aucun patch valide dans {self.images_dir} / {self.labels_dir}")

    def __len__(self) -> int:
        return len(self.patch_names)

    def __getitem__(self, idx: int) -> dict:
        patch_name = self.patch_names[idx]
        image_np = np.load(self.images_dir / f"{patch_name}.npy")
        mask = np.load(self.labels_dir / f"{patch_name}.npy").astype(np.uint8)
        image = np.array(npy_to_pil(image_np, mode=self.npy_norm_mode))

        if self.transform is not None:
            augmented = self.transform(image=image, mask=mask)
            image, mask = augmented["image"], augmented["mask"]

        encoded = self.processor(images=image, segmentation_maps=mask, return_tensors="pt")
        return {
            "pixel_values": encoded["pixel_values"].squeeze(0),
            "labels": encoded["labels"].squeeze(0).long(),
        }


class NpyTestDataset(Dataset):
    """Dataset d'inference test sur patches .npy bruts."""

    def __init__(
        self,
        patch_names: list[str],
        test_dir: Path | str,
        processor: SegformerImageProcessor,
        npy_norm_mode: str,
        image_size: int,
    ):
        self.patch_names = patch_names
        self.test_dir = Path(test_dir)
        self.processor = processor
        self.npy_norm_mode = npy_norm_mode
        self.image_size = image_size
        self.transform = get_val_transform((image_size, image_size))

    def __len__(self) -> int:
        return len(self.patch_names)

    def __getitem__(self, idx: int) -> dict:
        patch_name = self.patch_names[idx]
        img_path = self.test_dir / f"{patch_name}.npy"

        if not img_path.exists():
            return {
                "patch_name": patch_name,
                "pixel_values": torch.zeros(3, self.image_size, self.image_size),
                "h": -1,
                "w": -1,
                "missing": True,
            }

        image_np_raw = np.load(img_path, mmap_mode="r")
        h, w = load_npy_shape_hw(image_np_raw)

        image = np.array(npy_to_pil(image_np_raw, mode=self.npy_norm_mode))
        image = self.transform(image=image)["image"]

        encoded = self.processor(images=image, return_tensors="pt")
        return {
            "patch_name": patch_name,
            "pixel_values": encoded["pixel_values"].squeeze(0),
            "h": h,
            "w": w,
            "missing": False,
        }


def _collate_test_batch(batch: list[dict]) -> dict:
    return {
        "patch_name": [b["patch_name"] for b in batch],
        "pixel_values": torch.stack([b["pixel_values"] for b in batch], dim=0),
        "h": [b["h"] for b in batch],
        "w": [b["w"] for b in batch],
        "missing": [b["missing"] for b in batch],
    }


@torch.no_grad()
def upsample_logits_and_argmax(logits: torch.Tensor, h: int, w: int) -> np.ndarray:
    upsampled = F.interpolate(logits.float(), size=(h, w), mode="bilinear", align_corners=False)
    return upsampled.argmax(dim=1).squeeze(0).cpu().numpy().astype(np.uint8)


def train(args: argparse.Namespace) -> None:
    """Boucle d'entrainement SegFormer-B5 sur patches .npy."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device : {device}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    npy_split_root = Path(args.npy_split_root)

    processor = SegformerImageProcessor(
        do_resize=True,
        size={"height": args.image_size, "width": args.image_size},
        do_normalize=True,
        do_rescale=True,
    )

    train_ds = NpySegDataset(
        images_dir=npy_split_root / "X_train" / "images",
        labels_dir=npy_split_root / "X_train" / "labels",
        processor=processor,
        transform=get_train_transform((args.image_size, args.image_size)),
        npy_norm_mode=args.npy_norm_mode,
    )
    val_ds = NpySegDataset(
        images_dir=npy_split_root / "X_val" / "images",
        labels_dir=npy_split_root / "X_val" / "labels",
        processor=processor,
        transform=get_val_transform((args.image_size, args.image_size)),
        npy_norm_mode=args.npy_norm_mode,
    )
    print(f"Train : {len(train_ds)} patches | Val : {len(val_ds)} patches")

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    model = SegformerForSemanticSegmentation.from_pretrained(
        args.backbone,
        num_labels=NUM_CLASSES,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        ignore_mismatched_sizes=True,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = len(train_loader) * args.epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.05 * total_steps), num_training_steps=total_steps
    )
    use_amp = (device.type == "cuda") and not args.no_fp16
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_miou = -1.0
    class_names = list(ID2LABEL.values())

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for step, batch in enumerate(train_loader):
            pixel_values = batch["pixel_values"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=use_amp):
                outputs = model(pixel_values=pixel_values, labels=labels)
                loss = outputs.loss

            if torch.isnan(loss):
                print(f"  [warn] loss NaN a l'etape {step}, batch ignore")
                optimizer.zero_grad()
                continue

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            running_loss += loss.item()
            if step % args.log_every == 0:
                print(
                    f"Epoch {epoch}/{args.epochs} | step {step}/{len(train_loader)} "
                    f"| loss {loss.item():.4f} | lr {scheduler.get_last_lr()[0]:.2e}"
                )

        avg_train_loss = running_loss / max(1, len(train_loader))

        model.eval()
        iou_tracker = PerImageIoUTracker(NUM_CLASSES, ignore_index=255)
        val_loss_sum = 0.0
        with torch.no_grad():
            for batch in val_loader:
                pixel_values = batch["pixel_values"].to(device, non_blocking=True)
                labels = batch["labels"].to(device, non_blocking=True)
                outputs = model(pixel_values=pixel_values, labels=labels)
                val_loss_sum += outputs.loss.item()

                upsampled_logits = nn.functional.interpolate(
                    outputs.logits, size=labels.shape[-2:], mode="bilinear", align_corners=False
                )
                preds = upsampled_logits.argmax(dim=1)
                iou_tracker.update(preds, labels)

        miou, per_class_iou = iou_tracker.compute_miou(FOREGROUND_CLASS_IDS)
        avg_val_loss = val_loss_sum / max(1, len(val_loader))

        print(f"\n== Epoch {epoch} ==")
        print(
            f"  train_loss={avg_train_loss:.4f} | val_loss={avg_val_loss:.4f} "
            f"| mIoU officiel (Casing+TIE) = {miou:.4f}"
        )
        for name, iou in zip(class_names, per_class_iou):
            print(f"    {name:10s} IoU = {iou:.4f}")
        print()

        ckpt_path = output_dir / "last_checkpoint"
        model.save_pretrained(ckpt_path)
        processor.save_pretrained(ckpt_path)

        if miou > best_miou:
            best_miou = miou
            best_path = output_dir / "best_checkpoint"
            model.save_pretrained(best_path)
            processor.save_pretrained(best_path)
            print(f"  -> Nouveau meilleur mIoU ({best_miou:.4f}) -> {best_path}\n")

    print(f"Entrainement termine. Meilleur mIoU officiel val = {best_miou:.4f}")


def predict(args: argparse.Namespace) -> None:
    """Inference GPU batchee sur patches .npy de test et ecriture de submission.csv."""
    # Evite les deadlocks OpenCV/fork dans les workers DataLoader
    cv2.setNumThreads(0)
    cv2.ocl.setUseOpenCL(False)
    torch.backends.cudnn.benchmark = True

    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Device : {device} ({torch.cuda.get_device_name(0)})")
    else:
        device = torch.device("cpu")
        print("[WARN] Aucun GPU detecte, repli sur CPU.")

    use_fp16 = (device.type == "cuda") and not args.no_fp16
    checkpoint_dir = Path(args.checkpoint_dir)
    print(f"Chargement du modele depuis {checkpoint_dir} ...")
    processor = SegformerImageProcessor.from_pretrained(checkpoint_dir)
    model = SegformerForSemanticSegmentation.from_pretrained(checkpoint_dir).to(device)
    model.eval()
    if use_fp16:
        model = model.half()
        print("Inference en fp16.")

    proc_h = processor.size.get("height") if isinstance(processor.size, dict) else None
    proc_w = processor.size.get("width") if isinstance(processor.size, dict) else None
    if proc_h is not None and (proc_h != args.image_size or proc_w != args.image_size):
        print(
            f"[WARN] processor.size ({proc_h}x{proc_w}) differe de --image-size "
            f"({args.image_size}). Utilisation de {proc_h}x{proc_w}."
        )
        target_image_size = int(proc_h)
    else:
        target_image_size = args.image_size

    # Image deja redimensionnee par Albumentations -> evite le double resize
    processor.do_resize = False

    writer = SubmissionWriter(args.submission_template)
    print(f"Template charge : {writer.shape}")

    dataset = NpyTestDataset(
        patch_names=writer.patch_names,
        test_dir=args.test_dir,
        processor=processor,
        npy_norm_mode=args.npy_norm_mode,
        image_size=target_image_size,
    )
    loader_kwargs: dict = dict(
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=_collate_test_batch,
    )
    if args.num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 4

    loader = DataLoader(dataset, **loader_kwargs)
    n_missing = 0
    n_size_mismatch = 0

    with torch.no_grad():
        for batch in tqdm(loader, desc="Prediction SegFormer-B5"):
            pixel_values = batch["pixel_values"].to(device, non_blocking=True)
            if use_fp16:
                pixel_values = pixel_values.half()

            logits = model(pixel_values=pixel_values).logits
            for i, patch_name in enumerate(batch["patch_name"]):
                if batch["missing"][i]:
                    print(f"  [WARN] Image introuvable : {args.test_dir}/{patch_name}.npy")
                    n_missing += 1
                    continue

                h, w = batch["h"][i], batch["w"][i]
                label_map = upsample_logits_and_argmax(logits[i : i + 1], h, w)
                try:
                    writer.set_prediction(patch_name, label_map, strict_shape=False)
                except ValueError as exc:
                    print(f"  [WARN] {exc}")
                    n_size_mismatch += 1

    df_out = writer.save(args.output_csv)
    print(f"\nSubmission sauvegardee : {args.output_csv}")
    print(f"Patches manquants : {n_missing} | Erreurs taille : {n_size_mismatch}")
    print(df_out.head())


def parse_train_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Entrainement SegFormer-B5 sur patches .npy.")
    p.add_argument("--npy-split-root", "--npy_split_root", dest="npy_split_root", default="npy_split")
    p.add_argument("--output-dir", "--output_dir", dest="output_dir", default="runs/segformer_b5_1")
    p.add_argument("--backbone", default=DEFAULT_BACKBONE)
    p.add_argument("--image-size", "--image_size", dest="image_size", type=int, default=320)
    p.add_argument("--epochs", type=int, default=90)
    p.add_argument("--batch-size", "--batch_size", dest="batch_size", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", "--weight_decay", dest="weight_decay", type=float, default=0.01)
    p.add_argument("--num-workers", "--num_workers", dest="num_workers", type=int, default=2)
    p.add_argument("--log-every", "--log_every", dest="log_every", type=int, default=20)
    p.add_argument("--no-fp16", action="store_true")
    p.add_argument(
        "--npy-norm-mode", "--npy_norm_mode", dest="npy_norm_mode",
        default="minmax", choices=["minmax", "percentile"]
    )
    return p.parse_args(argv)


def parse_predict_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Inference SegFormer-B5 -> submission CSV.")
    p.add_argument(
        "--checkpoint-dir", "--checkpoint_dir", dest="checkpoint_dir",
        default="runs/segformer_b5_1/best_checkpoint"
    )
    p.add_argument("--test-dir", "--test_dir", dest="test_dir", default="data/X_test/images")
    p.add_argument(
        "--submission-template", "--submission_template", dest="submission_template",
        default="data/submission_csv_file_random_example_3qPSCtv(1).csv"
    )
    p.add_argument("--output-csv", "--output_csv", dest="output_csv", default="submission_segformer_b5.csv")
    p.add_argument(
        "--npy-norm-mode", "--npy_norm_mode", dest="npy_norm_mode",
        default="minmax", choices=["minmax", "percentile"]
    )
    p.add_argument("--image-size", "--image_size", dest="image_size", type=int, default=320)
    p.add_argument("--no-fp16", action="store_true")
    p.add_argument("--batch-size", "--batch_size", dest="batch_size", type=int, default=32)
    p.add_argument("--num-workers", "--num_workers", dest="num_workers", type=int, default=4)
    return p.parse_args(argv)


def main_train(argv: list[str] | None = None) -> None:
    train(parse_train_args(argv))


def main_predict(argv: list[str] | None = None) -> None:
    predict(parse_predict_args(argv))
