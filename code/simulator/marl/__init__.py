"""CORAL multi-bay scheduling, training, and paired evaluation."""
import json
import os
from pathlib import Path


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, allow_nan=False, separators=(",", ":"))+"\n")
    os.replace(tmp, path)
