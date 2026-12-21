"""Constantes canoniques du challenge ENS #153 EchoCem / SLB."""

# Dimensions des patches ultrasonores du challenge
PATCH_HEIGHT = 160
PATCH_NARROW_WIDTH = 160
PATCH_FULL_WIDTH = 272
PATCH_VALID_WIDTHS = (PATCH_NARROW_WIDTH, PATCH_FULL_WIDTH)
PATCH_FULL_FLAT_LEN = PATCH_HEIGHT * PATCH_FULL_WIDTH  # 43 520 colonnes dans le CSV
PADDING_VALUE = -1

# Mapping des classes semantiques (0 = fond, 1 = Casing, 2 = TIE)
CLASS_NAMES = {
    0: "Background",
    1: "Casing",
    2: "TIE",
}
FOREGROUND_CLASS_IDS = (1, 2)
NUM_CLASSES = len(CLASS_NAMES)
ID2LABEL = {0: "background", 1: "Casing", 2: "TIE"}
LABEL2ID = {name: idx for idx, name in ID2LABEL.items()}

# Prompts / categories utilisees par SAM3 et le dataset COCO
TARGET_CATEGORIES = ["casing", "TIE"]
COCO_CATEGORIES = [
    {"id": 1, "name": "casing", "supercategory": "well"},
    {"id": 2, "name": "TIE", "supercategory": "well"},
]

# Mapping YOLO-Seg (0-indexed -> labels challenge 1-indexed)
YOLO_CLASS_NAMES = ["Casing", "TIE"]
COCO_CAT_ID_TO_YOLO_CLASS = {
    1: 0,  # Casing
    2: 1,  # TIE
}

# Normalisation ImageNet standard (backbones MiT-B2 / SegFormer)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
