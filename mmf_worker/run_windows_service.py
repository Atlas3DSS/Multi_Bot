#!/usr/bin/env python3
"""Allow the MMF service package to start directly from a Windows UNC path."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mmf_worker.service import main


if __name__ == "__main__":
    raise SystemExit(main())
