"""CLI wrapper for echocem.models.sam3.evaluate."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from echocem.models.sam3.evaluate import main

if __name__ == "__main__":
    main()
