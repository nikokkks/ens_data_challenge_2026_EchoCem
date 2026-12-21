<div align="center">

# ENS Data Challenge 2026 — EchoCem / SLB

**Segmentation sémantique multi-modèles d'imagerie ultrasonore de puits pétroliers (`Casing` & `TIE`)**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/HuggingFace-SegFormer-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/docs/transformers/)
[![YOLO-Seg](https://img.shields.io/badge/Ultralytics-YOLO--Seg-0055FF)](https://docs.ultralytics.com/)
[![SAM3](https://img.shields.io/badge/Meta-SAM3-0668E1)](https://github.com/facebookresearch/sam3)

[Contexte](#-contexte-du-challenge) •
[Architecture](#-architecture-du-pipeline) •
[Modèles](#-comparatif-des-modèles) •
[Installation](#-installation) •
[Guide d'utilisation](#-guide-dutilisation) •
[Structure](#-structure-du-repository) •
[Tests](#-tests--qualité)

</div>

---

## 🎯 Contexte du Challenge

Ce repository implémente un pipeline modulaire et reproductible pour le **Challenge ENS #153 — EchoCem (SLB)**. L'objectif est de segmenter avec une précision pixel-à-pixel les structures acoustiques issues de diagraphies ultrasonores de cimentation de puits :

| Classe ID | Nom | Description | Rôle dans le pipeline |
| :---: | :--- | :--- | :--- |
| `0` | **Background** | Fond / signal hors interfaces | Exclu de la moyenne mIoU officielle |
| `1` | **Casing** | Paroi interne/externe du tubage métallique | Prioritaire en cas d'ambiguïté inter-classes |
| `2` | **TIE** | *Third Interface Echo* (interface ciment / formation) | Signal fin (souvent 1–2 px), sensible aux distorsions |

### Spécificités des données & métrique

- **Entrées brutes** : patchs `.npy` 2D (`int16` / `float32`) de taille **`160 × 160`** ou **`160 × 272`**.
- **Format de soumission CSV** : chaque ligne correspond à un patch aplati en ordre row-major (`C`) sur `160 × 272 = 43 520` colonnes, avec un padding à **`-1`** pour les colonnes excédentaires des patchs `160 × 160`.
- **Métrique officielle (mIoU)** : moyenne des IoU par image sur les classes foreground **`Casing`** et **`TIE`**, avec **`IoU = 1.0`** lorsque le masque prédit et la vérité terrain sont tous deux vides.

---

## 🧭 Architecture du Pipeline

```mermaid
flowchart LR
    Raw["Patches .npy + Y_train CSV"] --> PrepCOCO["prepare_coco.py (COCO PNG + JSON)"]
    Raw --> SplitNPY["split_npy.py (X_train / X_val .npy)"]
    PrepCOCO --> PrepYOLO["coco_to_yolo.py (YOLO-Seg)"]

    PrepCOCO --> SAM3["SAM3 Fine-Tuning (configs Hydra)"]
    SplitNPY --> SegB5["SegFormer-B5 (HuggingFace)"]
    PrepYOLO --> MiTB2["MiT-B2 + MLP Head (Unified Focal)"]
    PrepYOLO --> YOLO["YOLO-Seg (Callback mIoU)"]

    SAM3 --> Sweep["Validation & Sweeps de seuils / lissage"]
    SegB5 --> SubGen["Soumissions CSV (SubmissionWriter)"]
    MiTB2 --> Sweep
    YOLO --> Sweep
    Sweep --> SubGen

    SubGen --> Vote["Vote majoritaire (ensemble_csv.py)"]
    Vote --> Compare["Comparaison inter-modèles (compare_submissions.py)"]
```

---

## 🧠 Comparatif des Modèles & Choix d'Ingénierie

| Pipeline | Backbone / Modèle | Données d'entrée | Loss & Spécificités | Post-traitement & Inférence |
| :--- | :--- | :--- | :--- | :--- |
| **SAM3** | Meta SAM 3 (`sam3`) | COCO (`1008×1008` via `Sam3Processor`) | Prompts texte `"casing"` / `"TIE"`, configs Hydra + watcher checkpoints | Sweeps de seuils par classe, lissage morphologique, vote multi-checkpoints (`D7`/`D12`/`D15`) |
| **SegFormer-B5** | `nvidia/segformer-b5-finetuned-ade-640-640` | `.npy` bruts (`npy_split/`) | `CrossEntropy` HuggingFace, resize `320×320`, `AdamW` + cosine warmup, AMP `fp16` | Inférence GPU batchée (`fp16`, fix deadlock OpenCV fork, `do_resize=False`) |
| **MiT-B2 Custom** | `nvidia/mit-b2` + `SegFormerMLPHead` | `yolo_dataset/` (`160×272` natif) | `UnifiedFocalLoss` (`FocalTversky + FocalCE`), LR différentiel `10×` backbone/head | Sweep de seuil softmax + option `--casing-priority` en zone de conflit |
| **YOLO-Seg** | `yolo26s-seg.pt` / `yolo26n-seg.pt` | `yolo_dataset/` (`imgsz=640`) | Callback `mIoU` vectorisé par matrices de confusion (`best_miou.pt`) + export ONNX | Score combiné `mask_prob × box_conf` et sweep de 200 seuils |

### Principes clés intégrés dans le code

- **Préservation physique des données** :
  - **Normalisation unifiée** via [`npy_to_pil`](src/echocem/data/io.py) (`minmax` ou `percentile [1, 99]`) partagée à l'identique entre entraînement, évaluation et soumission.
  - **Flip vertical uniquement pour SAM3** ([`RandomVerticalFlip`](src/echocem/models/sam3/transforms.py)) : le retournement selon la profondeur conserve la géométrie acoustique, contrairement au flip horizontal qui inverserait l'ordre d'arrivée `Casing → TIE`.
  - **Préservation du ratio d'aspect** ([`aug_aspect_preserve.yaml`](configs/sam3/aug_aspect_preserve.yaml)) : remplace le stretch `square: true` par `RandomResizeAPI(square: false)` + `PadToSizeAPI` et passage en `bfloat16` pour éviter l'écrasement des structures fines `TIE` et les overflows numériques.
- **Inférence & soumission sans goulot d'étranglement** :
  - [`SubmissionWriter`](src/echocem/data/submission.py) pré-alloue un tenseur NumPy en mémoire (évite la complexité quadratique de `DataFrame.loc[...]`) et gère nativement les largeurs `160` et `272` tout en vérifiant le masque de padding `-1`.

---

## ⚙️ Installation

```bash
# Cloner le repository
git clone git@github.com:nikokkks/ens_data_challenge_2026_EchoCem.git
cd ens_data_challenge_2026_EchoCem

# Installation standard (SegFormer-B5, MiT-B2, data, metrics, ensemble)
pip install -e .

# Dépendances optionnelles par pipeline
pip install -e ".[yolo]"    # Ultralytics YOLO-Seg
pip install -e ".[sam3]"    # Hydra / Submitit / iopath / fvcore
pip install -e ".[viz]"     # Shapely (figure illustrative IoU)
pip install -e ".[all]"     # Environnement complet (inclut pytest et ruff)
```

> **Note SAM3** : pour entraîner ou inférer avec SAM3, installer également [`facebookresearch/sam3`](https://github.com/facebookresearch/sam3) et configurer l'authentification HuggingFace (`huggingface-cli login` ou `export HF_TOKEN=...`).

---

## 🚀 Guide d'utilisation

Toutes les commandes peuvent être lancées soit via les scripts `python scripts/...`, soit directement via les points d'entrée CLI installés (`echocem-*`).

### 1. Préparation des données

Placer les fichiers du challenge dans `data/` (`X_train/images/`, `X_test/images/`, `Y_train_T9NrBYo.csv`, template CSV de soumission).

```bash
# A. Format COCO (train2024 / val2024 + annotations JSON) pour SAM3 et YOLO
python scripts/data/prepare_coco.py \
  --images-dir data/X_train/images \
  --y-train data/Y_train_T9NrBYo.csv \
  --out-dir data/coco_dataset \
  --train-ratio 0.95

# B. Conversion COCO -> YOLO-Seg (images + labels polygones + dataset.yaml)
python scripts/data/coco_to_yolo.py \
  --coco-root data/coco_dataset \
  --output-root yolo_dataset

# C. Split train/val brut .npy (images + masques uint8) pour SegFormer-B5
python scripts/data/split_npy.py \
  --images-dir data/X_train/images \
  --labels-csv data/Y_train_T9NrBYo.csv \
  --output-root npy_split \
  --val-ratio 0.10
```

### 2. Entraînement des modèles

<details>
<summary><strong>SAM3</strong> — Configurations Hydra disponibles dans <code>configs/sam3/</code></summary>

| Config | Description |
| :--- | :--- |
| [`configs/sam3/baseline.yaml`](configs/sam3/baseline.yaml) | Config initiale SAM3 (`float16`, resize carré) |
| [`configs/sam3/vflip.yaml`](configs/sam3/vflip.yaml) | Ajout du `RandomVerticalFlip` sur l'axe de profondeur |
| [`configs/sam3/aug_aspect_preserve.yaml`](configs/sam3/aug_aspect_preserve.yaml) | Resize sans déformation + padding + `RandomVerticalFlip` + `ColorJitter` + `bfloat16` |

```bash
python scripts/train/train_sam3.py \
  -c configs/sam3/aug_aspect_preserve.yaml \
  --use-cluster 0 \
  --num-gpus 1
# Option Colab Drive : --drive-ckpt-dir /content/drive/MyDrive
```

</details>

<details>
<summary><strong>SegFormer-B5</strong> — Fine-tuning HuggingFace sur patches <code>.npy</code></summary>

```bash
python scripts/train/train_segformer_b5.py \
  --npy-split-root npy_split \
  --output-dir runs/segformer_b5_1 \
  --image-size 320 \
  --epochs 90 \
  --batch-size 4 \
  --lr 1e-4 \
  --npy-norm-mode minmax
```

</details>

<details>
<summary><strong>MiT-B2 Custom</strong> — Backbone MiT-B2 + tête MLP + Unified Focal Loss</summary>

```bash
python scripts/train/train_mit_b2.py \
  --dataset-yaml yolo_dataset/dataset.yaml \
  --project-dir runs/segformer_ens153 \
  --epochs 200 \
  --batch 8 \
  --lr 6e-5
```

</details>

<details>
<summary><strong>YOLO-Seg</strong> — Ultralytics avec callback mIoU vectorisé</summary>

```bash
python scripts/train/train_yolo.py \
  --dataset-yaml yolo_dataset/dataset.yaml \
  --weights yolo26s-seg.pt \
  --project-dir runs/ens153 \
  --run-name yolo26s_seg_echocem \
  --epochs 200 \
  --imgsz 640
```

</details>

### 3. Évaluation & Optimisation des seuils (Validation)

```bash
# SAM3 : sweep par classe (Casing / TIE), lissage morphologique, ou ablation resize/interpolation
python scripts/eval/eval_sam3.py --mode sweep --ckpt path/to/checkpoint.pt
python scripts/eval/eval_sam3.py --mode smooth --ckpt path/to/checkpoint.pt
python scripts/eval/eval_sam3.py --mode ablate --ckpt path/to/checkpoint.pt

# MiT-B2 : sweep sur val avec résolution optionnelle des conflits Casing > TIE
python scripts/eval/eval_mit_b2.py --ckpt runs/segformer_ens153/best_miou.pth --casing-priority

# YOLO-Seg : sweep du score combiné (mask_prob * box_conf)
python scripts/eval/eval_yolo.py --ckpt runs/ens153/yolo26n_seg_echocem/weights/best_miou.pt
```

### 4. Inférence Test & Ensembling

```bash
# SAM3 (checkpoint unique)
python scripts/predict/predict_sam3.py \
  --ckpt path/to/checkpoint.pt \
  --casing-thr 0.50 \
  --tie-thr 0.30 \
  --interp NEAREST \
  --binarize-order before_resize \
  --output submission_sam3.csv

# SAM3 (ensemble multi-checkpoints via fichier JSON {nom: {ckpt, casing, TIE}})
python scripts/predict/predict_sam3.py \
  --ensemble-config ensemble_sam3.json \
  --vote-threshold 0.5 \
  --output-seg-dir images_preds_seg_test \
  --output submission_sam3_ensemble.csv

# SegFormer-B5 (inférence fp16 batchée)
python scripts/predict/predict_segformer_b5.py \
  --checkpoint-dir runs/segformer_b5_1/best_checkpoint \
  --batch-size 32 \
  --output-csv submission_segformer_b5.csv

# MiT-B2 & YOLO-Seg
python scripts/predict/predict_mit_b2.py --ckpt runs/segformer_ens153/best_miou.pth --thr 0.5 --casing-priority --output submission_mit_b2.csv
python scripts/predict/predict_yolo.py --ckpt runs/ens153/yolo26n_seg_echocem/weights/best_miou.pt --thr 0.25 --output submission_yolo.csv

# Vote majoritaire pixel-wise entre N soumissions CSV
python scripts/predict/ensemble_csv.py \
  --inputs submission_sam3_ensemble.csv submission_segformer_b5.csv submission_mit_b2.csv \
  --tie-breaker 1 \
  --output submission_voted.csv

# Comparaison IoU détaillée (globale + par patch) entre deux soumissions
python scripts/eval/compare_submissions.py \
  --csv1 submission_voted.csv \
  --csv2 submission_segformer_b5.csv \
  --per-patch-csv diff_per_patch.csv
```

### 5. Visualisation & Notebook Colab

- **Vérifier les annotations COCO** : `python scripts/viz/plot_coco_labels.py --scale 4`
- **Visualiser les prédictions SAM3 sur `.npy`** : `python scripts/viz/plot_sam3_preds.py --ckpt path/to/ckpt.pt --img-dir data/X_test/images --scale 4`
- **Notebook Colab** : [`notebooks/sam3_colab_pipeline.ipynb`](notebooks/sam3_colab_pipeline.ipynb) regroupe le workflow SAM3 complet (authentification via `HF_TOKEN`, préparation COCO, entraînement, sweeps, ensemble et vote CSV).

<details>
<summary><strong>Commandes CLI installées via <code>pyproject.toml</code></strong></summary>

`echocem-prepare-coco`, `echocem-coco-to-yolo`, `echocem-split-npy`, `echocem-train-sam3`, `echocem-eval-sam3`, `echocem-predict-sam3`, `echocem-train-segformer-b5`, `echocem-predict-segformer-b5`, `echocem-train-mit-b2`, `echocem-eval-mit-b2`, `echocem-predict-mit-b2`, `echocem-train-yolo`, `echocem-eval-yolo`, `echocem-predict-yolo`, `echocem-ensemble-csv`, `echocem-compare-csv`.

</details>

---

## 📁 Structure du Repository

```text
.
├── configs/
│   └── sam3/                          # Configurations Hydra SAM3 (baseline, vflip, aug_aspect_preserve)
├── notebooks/
│   └── sam3_colab_pipeline.ipynb      # Notebook Colab SAM3 nettoyé (sans outputs ni secrets)
├── scripts/                           # Wrappers CLI (data, train, eval, predict, viz)
│   ├── data/                          # prepare_coco.py, coco_to_yolo.py, split_npy.py
│   ├── train/                         # train_sam3.py, train_segformer_b5.py, train_mit_b2.py, train_yolo.py
│   ├── eval/                          # eval_sam3.py, eval_mit_b2.py, eval_yolo.py, compare_submissions.py
│   ├── predict/                       # predict_*.py, ensemble_csv.py
│   └── viz/                           # plot_coco_labels.py, plot_sam3_preds.py, illustrate_iou.py
├── src/echocem/                       # Code source principal du package Python
│   ├── constants.py                   # Dimensions des patchs, classes et mappings canoniques
│   ├── data/                          # io.py, submission.py, prepare_coco.py, coco_to_yolo.py, split_npy.py
│   ├── metrics/                       # iou.py (mIoU par image, dataset IoU, matrices de confusion)
│   ├── ensemble/                      # vote.py (vote majoritaire vectorisé sur N CSV)
│   ├── models/
│   │   ├── sam3/                      # core.py, transforms.py, train.py, evaluate.py, predict.py
│   │   ├── segformer_b5.py            # SegFormer-B5 HuggingFace sur .npy
│   │   ├── mit_b2.py                  # MiT-B2 + tête MLP + UnifiedFocalLoss
│   │   └── yolo_seg.py                # YOLO-Seg + callback mIoU vectorisé
│   └── viz/                           # plots.py, coco_labels.py, sam3_preds.py, iou_illustration.py
├── tests/
│   └── test_echocem.py                # Tests unitaires (constantes, I/O .npy, métriques, vote CSV)
├── .gitignore                         # Exclut data/, npy_split/, yolo_dataset/, runs/, .idea/, poids & CSV
└── pyproject.toml                     # Dépendances, extras et entrypoints CLI
```

---

## 🧪 Tests & Qualité

```bash
# Tests unitaires
PYTHONPATH=src python3 -m unittest discover -s tests -v
# ou avec pytest :
pytest

# Vérification syntaxique & lint
python3 -m compileall -q src scripts tests
ruff check src scripts tests
```

---

<div align="center">
<sub>Développé pour le challenge <strong>ENS Data Challenge 2026 — EchoCem (SLB)</strong></sub>
</div>
