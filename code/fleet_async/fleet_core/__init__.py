"""Expose the released simulator and its experiment helpers to fleet scripts."""
from pathlib import Path
import sys

SIMULATOR = Path(__file__).resolve().parents[2] / 'simulator'
for directory in (SIMULATOR, SIMULATOR / 'experiments'):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))
