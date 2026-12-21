"""CLI wrapper for echocem.models.segformer_b5.main_train."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from echocem.models.segformer_b5 import main_train

if __name__ == "__main__":
    main_train()
