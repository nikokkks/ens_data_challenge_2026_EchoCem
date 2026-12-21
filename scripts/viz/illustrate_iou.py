"""CLI wrapper for echocem.viz.iou_illustration."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from echocem.viz.iou_illustration import main

if __name__ == "__main__":
    main()
