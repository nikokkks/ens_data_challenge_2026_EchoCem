"""Pipeline YOLO-Seg (Ultralytics) : entrainement, sweep de seuil, prediction test."""

from __future__ import annotations

import argparse
import csv
import logging
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from tqdm import tqdm

from echocem.constants import CLASS_NAMES, FOREGROUND_CLASS_IDS, NUM_CLASSES
from echocem.data.io import npy_to_uint8_rgb
from echocem.data.submission import SubmissionWriter
from echocem.metrics.iou import (
    compute_iou_binary,
    iou_from_confusion_matrices,
    miou_from_iou,
)
from echocem.viz.plots import collect_per_image_ious, plot_iou_distribution, plot_iou_vs_threshold

DEFAULT_DATASET_YAML = Path("yolo_dataset/dataset.yaml")
DEFAULT_MODEL_WEIGHTS = "yolo26s-seg.pt"
DEFAULT_PROJECT_DIR = Path("runs/ens153")
DEFAULT_RUN_NAME = "yolo26s_seg_echocem"

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

DEFAULT_AUGMENT_PARAMS = dict(
    fliplr=0.5,
    flipud=0.3,
    degrees=5.0,
    translate=0.1,
    scale=0.4,
    shear=2.0,
    perspective=0.0,
    hsv_h=0.0,
    hsv_s=0.0,
    hsv_v=0.3,
    mosaic=0.5,
    mixup=0.05,
    copy_paste=0.0,
    close_mosaic=20,
    erasing=0.3,
)


def _import_yolo():
    try:
        from ultralytics import YOLO

        return YOLO
    except ImportError:
        print("[ERREUR] ultralytics non installe. pip install ultralytics")
        sys.exit(1)


def build_yolo_gt_mask(label_path: Path, height: int, width: int) -> np.ndarray:
    """Convertit un label YOLO-Seg en masque plat ``(H*W,)`` int32 (0=Bg, 1=Casing, 2=TIE)."""
    gt = np.zeros((height, width), dtype=np.int32)
    if label_path.exists():
        with open(label_path) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 7:
                    continue
                cls_id = int(parts[0]) + 1
                coords = np.array(parts[1:], dtype=np.float32).reshape(-1, 2)
                coords[:, 0] *= width
                coords[:, 1] *= height
                cv2.fillPoly(gt, [coords.astype(np.int32)], color=cls_id)
    return gt.ravel()


def score_yolo_detections(result, height: int, width: int) -> tuple[np.ndarray, np.ndarray] | None:
    """Calcule ``(best_score, best_cls)`` aplatis ``(H*W,)`` via ``mask_prob * box_conf``.

    Retourne ``None`` si aucune detection n'est presente.
    """
    masks_obj = getattr(result, "masks", None)
    if masks_obj is None or masks_obj.data is None:
        return None

    masks_raw = masks_obj.data.cpu().numpy()
    n_det = masks_raw.shape[0]
    if n_det == 0:
        return None

    pred_classes = result.boxes.cls.cpu().numpy().astype(np.int32)
    box_confs = result.boxes.conf.cpu().numpy().astype(np.float32)

    n_px = height * width
    masks_flat = np.empty((n_det, n_px), dtype=np.float32)
    for i in range(n_det):
        masks_flat[i] = cv2.resize(
            masks_raw[i].astype(np.float32), (width, height), interpolation=cv2.INTER_LINEAR
        ).ravel()

    masks_flat *= box_confs[:, None]
    best_det = np.argmax(masks_flat, axis=0)
    best_score = masks_flat[best_det, np.arange(n_px)]
    best_cls = (pred_classes[best_det] + 1).astype(np.uint8)
    return best_score, best_cls


def _resolve_val_dirs(dataset_yaml: Path) -> tuple[Path, Path]:
    with open(dataset_yaml) as f:
        ds_cfg = yaml.safe_load(f)
    ds_root = Path(ds_cfg.get("path", str(dataset_yaml.parent)))
    val_img_dir = ds_root / ds_cfg["val"]
    val_lbl_dir = Path(str(val_img_dir).replace("/images/", "/labels/"))
    return val_img_dir, val_lbl_dir


def compute_miou_on_val(
    trainer,
    dataset_yaml: Path,
    iou_nms: float = 0.5,
    n_thresholds: int = 200,
) -> dict:
    """Calcule la mIoU pixel-level sur le jeu de validation avec sweep vectorise."""
    yolo_cls = _import_yolo()
    val_img_dir, val_lbl_dir = _resolve_val_dirs(dataset_yaml)

    image_paths = sorted(p for p in val_img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if not image_paths:
        print("[mIoU] WARN : aucune image val trouvee.")
        return {"mIoU": 0.0}

    last_pt = Path(trainer.save_dir) / "weights" / "last.pt"
    if not last_pt.exists():
        print("[mIoU] WARN : last.pt introuvable, skip.")
        return {"mIoU": 0.0}

    yolo_val = yolo_cls(str(last_pt))
    ul_logger = logging.getLogger("ultralytics")
    prev_level = ul_logger.level
    ul_logger.setLevel(logging.ERROR)

    thresholds = np.linspace(0.001, 0.70, n_thresholds, dtype=np.float64)
    cms = np.zeros((n_thresholds, NUM_CLASSES, NUM_CLASSES), dtype=np.int64)

    with torch.no_grad():
        for img_path in image_paths:
            img_bgr = cv2.imread(str(img_path))
            if img_bgr is None:
                continue
            h, w = img_bgr.shape[:2]
            gt_flat = build_yolo_gt_mask((val_lbl_dir / img_path.name).with_suffix(".txt"), h, w)

            res = yolo_val.predict(img_bgr, verbose=False, conf=0.001, iou=iou_nms)[0]
            scored = score_yolo_detections(res, h, w)
            if scored is None:
                for c_gt in range(NUM_CLASSES):
                    cnt = int((gt_flat == c_gt).sum())
                    if cnt > 0:
                        cms[:, c_gt, 0] += cnt
                continue

            best_score, best_cls = scored
            active = best_score[None, :] >= thresholds[:, None]
            pred_t = (best_cls[None, :].astype(np.int32) * active).astype(np.int32)
            lin_t = (gt_flat[None, :] * NUM_CLASSES + pred_t).astype(np.int32)

            for t in range(n_thresholds):
                cms[t] += np.bincount(lin_t[t], minlength=NUM_CLASSES * NUM_CLASSES).reshape(
                    NUM_CLASSES, NUM_CLASSES
                )

    ul_logger.setLevel(prev_level)

    iou_per_cls = iou_from_confusion_matrices(cms)
    miou_per_t = miou_from_iou(iou_per_cls, exclude_bg=True)
    top3_idx = np.argsort(miou_per_t)[::-1][:3]
    top3 = [
        (
            float(thresholds[i]),
            float(miou_per_t[i]),
            {CLASS_NAMES[c]: float(iou_per_cls[i, c]) for c in range(NUM_CLASSES)},
        )
        for i in top3_idx
    ]
    best_idx = top3_idx[0]
    result = {
        "mIoU": float(miou_per_t[best_idx]),
        "best_threshold": float(thresholds[best_idx]),
        "top3": top3,
        "n_images": len(image_paths),
    }
    result.update({f"IoU_{CLASS_NAMES[c]}": float(iou_per_cls[best_idx, c]) for c in range(NUM_CLASSES)})
    return result


def register_callbacks(model, dataset_yaml: Path, save_dir_ref: dict) -> None:
    state = {"best_miou": -1.0, "csv_path": None}

    def on_fit_epoch_end(trainer):
        epoch = trainer.epoch
        save_dir = Path(trainer.save_dir)

        if state["csv_path"] is None:
            state["csv_path"] = save_dir / "miou_log.csv"
            with open(state["csv_path"], "w", newline="") as f:
                csv.writer(f).writerow(
                    [
                        "epoch", "mIoU", "best_threshold",
                        "IoU_Background", "IoU_Casing", "IoU_TIE",
                        "mAP50_box", "mAP50_seg",
                        "top2_thr", "top2_miou", "top3_thr", "top3_miou",
                    ]
                )
            save_dir_ref["save_dir"] = save_dir

        res = compute_miou_on_val(trainer, dataset_yaml=dataset_yaml)
        miou = res["mIoU"]
        best_th = res["best_threshold"]
        iou_bg = res.get("IoU_Background", float("nan"))
        iou_cas = res.get("IoU_Casing", float("nan"))
        iou_tie = res.get("IoU_TIE", float("nan"))
        top3 = res["top3"]

        metrics = trainer.metrics
        map50_box = metrics.get("metrics/mAP50(B)", 0.0)
        map50_seg = metrics.get("metrics/mAP50(M)", 0.0)

        tag = ""
        if miou > state["best_miou"]:
            state["best_miou"] = miou
            tag = "  * NEW BEST"
            last_pt = save_dir / "weights" / "last.pt"
            if last_pt.exists():
                shutil.copy2(last_pt, save_dir / "weights" / "best_miou.pt")

        print(
            f"\n[mIoU] Ep {epoch:4d} | mIoU={miou:.4f} (th={best_th:.4f}) | "
            f"Bg={iou_bg:.4f} Cas={iou_cas:.4f} TIE={iou_tie:.4f} | "
            f"mAP50_box={map50_box:.4f} mAP50_seg={map50_seg:.4f}{tag}"
        )

        top2 = top3[1] if len(top3) > 1 else (float("nan"), float("nan"), {})
        top3_ = top3[2] if len(top3) > 2 else (float("nan"), float("nan"), {})
        with open(state["csv_path"], "a", newline="") as f:
            csv.writer(f).writerow(
                [
                    epoch, f"{miou:.6f}", f"{best_th:.5f}",
                    f"{iou_bg:.6f}", f"{iou_cas:.6f}", f"{iou_tie:.6f}",
                    f"{map50_box:.6f}", f"{map50_seg:.6f}",
                    f"{top2[0]:.5f}", f"{top2[1]:.6f}",
                    f"{top3_[0]:.5f}", f"{top3_[1]:.6f}",
                ]
            )

    def on_train_epoch_end(trainer):
        epoch = trainer.epoch
        save_dir = Path(trainer.save_dir)
        if epoch > 0 and epoch % 10 == 0:
            last_pt = save_dir / "weights" / "last.pt"
            if last_pt.exists():
                shutil.copy2(last_pt, save_dir / f"checkpoint_epoch{epoch}.pt")

    model.add_callback("on_fit_epoch_end", on_fit_epoch_end)
    model.add_callback("on_train_epoch_end", on_train_epoch_end)


def train(args: argparse.Namespace) -> None:
    """Entraine YOLO-Seg avec callback mIoU + export ONNX."""
    yolo_cls = _import_yolo()
    dataset_yaml = Path(args.dataset_yaml)
    if not dataset_yaml.exists():
        print(f"[ERREUR] dataset.yaml introuvable : {dataset_yaml}")
        sys.exit(1)

    project_dir = Path(args.project_dir)
    if args.resume:
        last_ckpt = project_dir / args.run_name / "weights" / "last.pt"
        if not last_ckpt.exists():
            print(f"[ERREUR] Checkpoint introuvable : {last_ckpt}")
            sys.exit(1)
        model = yolo_cls(str(last_ckpt))
    else:
        model = yolo_cls(args.weights)

    save_dir_ref: dict = {}
    register_callbacks(model, dataset_yaml, save_dir_ref)

    model.train(
        data=str(dataset_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=str(project_dir),
        name=args.run_name,
        exist_ok=args.resume,
        resume=args.resume,
        seed=args.seed,
        amp=not args.no_amp,
        patience=30,
        save_period=10,
        val=True,
        plots=True,
        optimizer="SGD",
        lr0=1e-3,
        lrf=0.01,
        momentum=0.937,
        weight_decay=5e-4,
        warmup_epochs=3,
        warmup_bias_lr=0.1,
        cos_lr=True,
        **DEFAULT_AUGMENT_PARAMS,
        overlap_mask=True,
        mask_ratio=4,
        freeze=0,
        cls=1.5,
        box=7.5,
        dfl=1.5,
    )

    run_dir = Path(save_dir_ref.get("save_dir", project_dir / args.run_name))
    best_miou_pt = run_dir / "weights" / "best_miou.pt"
    best_map_pt = run_dir / "weights" / "best.pt"
    export_pt = best_miou_pt if best_miou_pt.exists() else best_map_pt
    if export_pt.exists() and not args.no_export:
        yolo_cls(str(export_pt)).export(format="onnx", imgsz=args.imgsz, dynamic=True, simplify=True)


def _apply_yolo_threshold(item: dict, threshold: float) -> np.ndarray:
    h, w = item["shape"]
    pred = np.where(item["best_score"] >= threshold, item["best_cls"], 0).astype(np.uint8)
    return pred.reshape(h, w)


def evaluate_threshold_sweep(args: argparse.Namespace) -> None:
    """Sweep de seuil ``mask_prob * box_conf`` sur le val set YOLO."""
    yolo_cls = _import_yolo()
    ckpt_path = Path(args.ckpt)
    dataset_yaml = Path(args.dataset_yaml)
    if not ckpt_path.exists() or not dataset_yaml.exists():
        print(f"[ERREUR] Checkpoint ({ckpt_path}) ou dataset ({dataset_yaml}) introuvable.")
        sys.exit(1)

    val_img_dir, val_lbl_dir = _resolve_val_dirs(dataset_yaml)
    image_paths = sorted(p for p in val_img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)

    yolo_model = yolo_cls(str(ckpt_path))
    ul_logger = logging.getLogger("ultralytics")
    prev_level = ul_logger.level
    ul_logger.setLevel(logging.ERROR)

    store: list[dict] = []
    with torch.no_grad():
        for img_path in tqdm(image_paths, desc="Inference YOLO (1 passe)", ncols=100):
            img_bgr = cv2.imread(str(img_path))
            if img_bgr is None:
                continue
            h, w = img_bgr.shape[:2]
            gt_2d = build_yolo_gt_mask((val_lbl_dir / img_path.name).with_suffix(".txt"), h, w).reshape(h, w).astype(np.uint8)

            res = yolo_model.predict(img_bgr, verbose=False, conf=0.001, iou=args.iou_nms)[0]
            scored = score_yolo_detections(res, h, w)
            if scored is None:
                best_score = np.zeros(h * w, dtype=np.float32)
                best_cls = np.zeros(h * w, dtype=np.uint8)
            else:
                best_score, best_cls = scored
            store.append(
                {
                    "best_score": best_score,
                    "best_cls": best_cls,
                    "gt_np": gt_2d,
                    "shape": (h, w),
                }
            )
    ul_logger.setLevel(prev_level)

    thr_grid = np.linspace(0.01, 0.90, args.n_thresholds, dtype=np.float32)
    results = []
    for thr in tqdm(thr_grid, desc="Sweep threshold", ncols=100):
        cat_ious: dict[int, list[float]] = defaultdict(list)
        for item in store:
            pred = _apply_yolo_threshold(item, float(thr))
            gt = item["gt_np"]
            for cls_id in FOREGROUND_CLASS_IDS:
                cat_ious[cls_id].append(compute_iou_binary(pred == cls_id, gt == cls_id))
        per_cat = {c: float(np.mean(v)) for c, v in cat_ious.items()}
        results.append((float(thr), float(np.mean(list(per_cat.values()))), per_cat))

    results_sorted = sorted(results, key=lambda x: x[1], reverse=True)
    best_thr, best_iou, best_per_cat = results_sorted[0]

    print(f"\n{'=' * 55}")
    print("  RESULTAT DU SWEEP - YOLO-seg EchoCem")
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
        title="mIoU vs Score Threshold - YOLO-seg EchoCem",
        xlabel="Score threshold (mask x conf)",
        show=args.show,
    )
    final_ious = collect_per_image_ious(
        store, lambda item: _apply_yolo_threshold(item, best_thr), FOREGROUND_CLASS_IDS
    )
    plot_iou_distribution(
        final_ious,
        FOREGROUND_CLASS_IDS,
        CLASS_NAMES,
        out_dir / "iou_distribution_best_thr.png",
        subtitle_suffix=f"thr={best_thr:.3f}",
        show=args.show,
    )
    print(f"\n-> Utilise --thr {best_thr:.4f} pour la prediction test YOLO.")


def predict(args: argparse.Namespace) -> None:
    """Genere submission.csv a partir des predictions YOLO-Seg sur les .npy de test."""
    yolo_cls = _import_yolo()
    ckpt_path = Path(args.ckpt)
    test_dir = Path(args.test_dir)
    template = Path(args.template)
    for p, label in [(ckpt_path, "Checkpoint"), (test_dir, "Test dir"), (template, "Template CSV")]:
        if not p.exists():
            print(f"[ERREUR] {label} introuvable : {p}")
            sys.exit(1)

    model = yolo_cls(str(ckpt_path))
    ul_logger = logging.getLogger("ultralytics")
    ul_logger.setLevel(logging.ERROR)

    writer = SubmissionWriter(template)
    n_found = 0
    n_missing = 0

    with torch.no_grad():
        for patch_name in tqdm(writer.patch_names, desc="Prediction test YOLO", ncols=100):
            img_path = test_dir / f"{patch_name}.npy"
            if not img_path.exists():
                n_missing += 1
                continue
            n_found += 1

            image_rgb = npy_to_uint8_rgb(np.load(img_path), mode="minmax")
            img_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
            h, w = img_bgr.shape[:2]

            res = model.predict(img_bgr, verbose=False, conf=0.001, iou=args.iou_nms)[0]
            scored = score_yolo_detections(res, h, w)
            if scored is None:
                pred = np.zeros((h, w), dtype=np.uint8)
            else:
                best_score, best_cls = scored
                pred = np.where(best_score >= args.thr, best_cls, 0).astype(np.uint8).reshape(h, w)

            writer.set_prediction(patch_name, pred, strict_shape=False)

    df_out = writer.save(args.output)
    print(f"\n[INFO] Images traitees : {n_found} | introuvables : {n_missing}")
    print(f"Submission sauvegardee : {args.output}")
    print(df_out.head())


def parse_train_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Entrainement YOLO-Seg EchoCem.")
    p.add_argument("--dataset-yaml", default=str(DEFAULT_DATASET_YAML))
    p.add_argument("--weights", default=DEFAULT_MODEL_WEIGHTS)
    p.add_argument("--project-dir", default=str(DEFAULT_PROJECT_DIR))
    p.add_argument("--run-name", default=DEFAULT_RUN_NAME)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--no-export", action="store_true")
    p.add_argument("--device", default="0" if torch.cuda.is_available() else "cpu")
    return p.parse_args(argv)


def parse_eval_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Sweep de seuil sur val pour YOLO-Seg.")
    p.add_argument("--ckpt", default=str(DEFAULT_PROJECT_DIR / "yolo26n_seg_echocem/weights/best_miou.pt"))
    p.add_argument("--dataset-yaml", default=str(DEFAULT_DATASET_YAML))
    p.add_argument("--output-dir", default=str(DEFAULT_PROJECT_DIR / "threshold_sweep_yolo"))
    p.add_argument("--n-thresholds", "--n_thresholds", dest="n_thresholds", type=int, default=200)
    p.add_argument("--iou-nms", "--iou_nms", dest="iou_nms", type=float, default=0.5)
    p.add_argument("--show", action="store_true")
    return p.parse_args(argv)


def parse_predict_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Inference test YOLO-Seg -> submission CSV.")
    p.add_argument("--ckpt", default=str(DEFAULT_PROJECT_DIR / "yolo26n_seg_echocem/weights/best_miou.pt"))
    p.add_argument("--thr", type=float, default=0.5)
    p.add_argument("--iou-nms", "--iou_nms", dest="iou_nms", type=float, default=0.5)
    p.add_argument("--test-dir", "--test_dir", dest="test_dir", default="data/X_test/images")
    p.add_argument("--template", default="data/submission_csv_file_random_example_3qPSCtv(1).csv")
    p.add_argument("--output", default="submission_yolo.csv")
    return p.parse_args(argv)


def main_train(argv: list[str] | None = None) -> None:
    train(parse_train_args(argv))


def main_eval(argv: list[str] | None = None) -> None:
    evaluate_threshold_sweep(parse_eval_args(argv))


def main_predict(argv: list[str] | None = None) -> None:
    predict(parse_predict_args(argv))
