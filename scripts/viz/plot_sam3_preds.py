"""CLI wrapper for echocem.viz.sam3_preds."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from echocem.viz.sam3_preds import main

if __name__ == "__main__":
    main()
