"""CLI wrapper for echocem.data.submission.main_compare."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from echocem.data.submission import main_compare

if __name__ == "__main__":
    main_compare()
