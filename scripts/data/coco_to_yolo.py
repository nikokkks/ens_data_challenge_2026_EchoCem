"""CLI wrapper for echocem.data.coco_to_yolo."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from echocem.data.coco_to_yolo import main

if __name__ == "__main__":
    main()
