"""Persist actual byte-level checks from separate controller processes."""
from pathlib import Path
import sys
import subprocess
import hashlib
import json

if not __debug__:
    raise RuntimeError('Run without -O to enforce the replay checks')

base=Path(__file__).resolve().parent
(base/'logs').mkdir(exist_ok=True)
validation=base/'logs'/'trace_validation.json'
validation.unlink(missing_ok=True)  # A failed replay cannot reuse an earlier verdict.
verified={}
for mode in ('record','replay1','replay2'):
    result=subprocess.check_output([sys.executable,'-B','trajectories.py',mode],cwd=base,text=True)
    print(result.strip(),flush=True)
    label,verified[mode],_=result.split(maxsplit=2)
    assert label==mode
    assert verified[mode]==hashlib.sha256((base/'exact_trajectories.json').read_bytes()).hexdigest()
assert len(set(verified.values()))==1
validation.write_text(json.dumps(verified,indent=2)+'\n')
