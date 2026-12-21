"""CLI wrapper for echocem.models.mit_b2.main_eval."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from echocem.models.mit_b2 import main_eval

if __name__ == "__main__":
    main_eval()
