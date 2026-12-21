"""CLI wrapper for echocem.models.yolo_seg.main_predict."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from echocem.models.yolo_seg import main_predict

if __name__ == "__main__":
    main_predict()
