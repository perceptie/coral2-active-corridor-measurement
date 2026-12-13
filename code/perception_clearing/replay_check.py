"""Persist actual byte-level checks from separate controller processes."""
from pathlib import Path
import sys
import subprocess
import hashlib
import json

base=Path(__file__).resolve().parent
(base/'logs').mkdir(exist_ok=True)
verified={}
for mode in ('record','replay1','replay2'):
    result=subprocess.check_output([sys.executable,'-B','trajectories.py',mode],cwd=base,text=True)
    print(result.strip(),flush=True)
    verified[mode]=result.split()[1]
    assert verified[mode]==hashlib.sha256((base/'m1_exact_trajectories.json').read_bytes()).hexdigest()
assert len(set(verified.values()))==1
(base/'logs'/'trace_validation.json').write_text(json.dumps(verified,indent=2)+'\n')
