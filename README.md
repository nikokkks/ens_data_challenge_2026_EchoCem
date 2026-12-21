# ENS Data Challenge 2026 — EchoCem / SLB

Pipeline complet, modulaire et reproductible pour la segmentation sémantique d'images ultrasonores de puits pétroliers (**Casing** et **TIE** — *Third Interface Echo*) dans le cadre du challenge **ENS #153 (SLB / EchoCem)**.

## Vue d'ensemble

- **Classes** : `0 = Background`, `1 = Casing`, `2 = TIE`
- **Formats de patchs** : `(160, 160)` ou `(160, 272)` (aplati row-major avec padding `-1` à `43 520` colonnes pour les CSV)
- **Métrique officielle** : mIoU sur les classes foreground (`Casing`, `TIE`), avec `IoU = 1.0` lorsque prédiction et vérité terrain sont toutes deux vides.

## Structure du repository

```text
.
├── configs/
│   └── sam3/
│       ├── baseline.yaml              # Config SAM3 de référence
│       ├── vflip.yaml                 # Baseline + RandomVerticalFlip (axe profondeur)
│       └── aug_aspect_preserve.yaml   # Resize sans distorsion + pad + vflip + ColorJitter + bfloat16
├── notebooks/
│   └── sam3_colab_pipeline.ipynb      # Notebook Colab nettoyé (sans token ni outputs)
├── scripts/
│   ├── data/                          # Préparation COCO, YOLO-Seg, et split .npy
│   ├── train/                         # Entraînement SAM3, SegFormer-B5, MiT-B2, YOLO-Seg
│   ├── eval/                          # Évaluation val, sweeps de seuils, comparaison CSV
│   ├── predict/                       # Génération des soumissions + vote majoritaire
│   └── viz/                           # Visualisation labels COCO, prédictions SAM3, figures IoU
├── src/echocem/
│   ├── constants.py                   # Constantes canoniques du challenge
│   ├── data/                          # I/O .npy unifié, reconstruct_mask, SubmissionWriter
│   ├── metrics/                       # IoU par image, PerImageIoUTracker, matrices de confusion
│   ├── ensemble/                      # Vote majoritaire pixel-wise sur N soumissions CSV
│   ├── models/
│   │   ├── sam3/                      # Transforms, core, train, evaluate (sweeps/ablations), predict
│   │   ├── segformer_b5.py            # SegFormer-B5 HuggingFace sur .npy bruts
│   │   ├── mit_b2.py                  # Backbone MiT-B2 + tête MLP + UnifiedFocalLoss
│   │   └── yolo_seg.py                # YOLO-Seg + callback mIoU vectorisé
│   └── viz/                           # Courbes IoU, histogrammes, overlays COCO / SAM3
├── tests/                             # Tests unitaires
└── pyproject.toml                     # Packaging Python et entrypoints CLI
```

## Installation

```bash
pip install -e .
# Selon les modèles utilisés :
pip install -e ".[yolo]"     # YOLO-Seg (Ultralytics)
pip install -e ".[sam3]"     # SAM3 (Hydra / Submitit / iopath)
pip install -e ".[all]"      # Toutes les dépendances (inclut shapely, pytest, ruff)
```

> Pour utiliser SAM3, installer également [facebookresearch/sam3](https://github.com/facebookresearch/sam3) et se connecter à HuggingFace via `huggingface-cli login` ou la variable d'environnement `HF_TOKEN`.

## 1. Préparation des données

Placer les données du challenge dans `data/` (`X_train/images/`, `X_test/images/`, `Y_train_T9NrBYo.csv`, template de soumission) puis exécuter selon le modèle souhaité :

```bash
# Dataset COCO (pour SAM3 et conversion YOLO)
python scripts/data/prepare_coco.py \
  --images-dir data/X_train/images \
  --y-train data/Y_train_T9NrBYo.csv \
  --out-dir data/coco_dataset

# Conversion COCO -> YOLO-Seg (pour YOLO-Seg et MiT-B2)
python scripts/data/coco_to_yolo.py \
  --coco-root data/coco_dataset \
  --output-root yolo_dataset

# Split train/val .npy bruts (pour SegFormer-B5)
python scripts/data/split_npy.py \
  --images-dir data/X_train/images \
  --labels-csv data/Y_train_T9NrBYo.csv \
  --output-root npy_split \
  --val-ratio 0.10
```

## 2. Entraînement

```bash
# SAM3 (config Hydra avec flip vertical + préservation de ratio)
python scripts/train/train_sam3.py -c configs/sam3/aug_aspect_preserve.yaml

# SegFormer-B5 sur .npy bruts
python scripts/train/train_segformer_b5.py --npy-split-root npy_split --epochs 90 --batch-size 4

# SegFormer MiT-B2 (tête MLP custom + Unified Focal Loss)
python scripts/train/train_mit_b2.py --dataset-yaml yolo_dataset/dataset.yaml --epochs 200

# YOLO-Seg avec callback mIoU vectorisé
python scripts/train/train_yolo.py --dataset-yaml yolo_dataset/dataset.yaml --epochs 200
```

## 3. Évaluation & Optimisation de seuils

```bash
# SAM3 : évaluation ou sweep de seuils par classe / lissage morphologique / ablation resize
python scripts/eval/eval_sam3.py --mode sweep --ckpt path/to/checkpoint.pt
python scripts/eval/eval_sam3.py --mode smooth --ckpt path/to/checkpoint.pt
python scripts/eval/eval_sam3.py --mode ablate --ckpt path/to/checkpoint.pt

# MiT-B2 (avec ou sans priorité Casing > TIE sur les pixels en conflit)
python scripts/eval/eval_mit_b2.py --ckpt runs/segformer_ens153/best_miou.pth --casing-priority

# YOLO-Seg
python scripts/eval/eval_yolo.py --ckpt runs/ens153/yolo26n_seg_echocem/weights/best_miou.pt
```

## 4. Inférence & Ensembling

```bash
# Prédictions individuelles -> submission_*.csv
python scripts/predict/predict_sam3.py --ckpt path/to/checkpoint.pt --casing-thr 0.5 --tie-thr 0.3 --output submission_sam3.csv
python scripts/predict/predict_segformer_b5.py --checkpoint-dir runs/segformer_b5_1/best_checkpoint --output-csv submission_segformer_b5.csv
python scripts/predict/predict_mit_b2.py --ckpt runs/segformer_ens153/best_miou.pth --thr 0.5 --casing-priority --output submission_mit_b2.csv
python scripts/predict/predict_yolo.py --ckpt runs/ens153/yolo26n_seg_echocem/weights/best_miou.pt --thr 0.25 --output submission_yolo.csv

# Vote majoritaire entre plusieurs soumissions CSV
python scripts/predict/ensemble_csv.py \
  --inputs submission_1.csv submission_2.csv submission_5.csv \
  --tie-breaker 1 \
  --output submission_voted.csv

# Comparaison IoU entre deux CSV
python scripts/eval/compare_submissions.py --csv1 submission_voted.csv --csv2 submission_segformer_b5.csv
```
