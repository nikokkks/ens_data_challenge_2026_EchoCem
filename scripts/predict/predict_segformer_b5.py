"""CLI wrapper for echocem.models.segformer_b5.main_predict."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from echocem.models.segformer_b5 import main_predict

if __name__ == "__main__":
    main_predict()
