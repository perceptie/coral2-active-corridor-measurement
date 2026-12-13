"""Validate the released Combined and HybMatch checkpoints before CPU inference."""
from pathlib import Path
import hashlib
import json
import platform

ROOT = Path(__file__).resolve().parent
RELEASE = ROOT.parents[1]


def verify_weights(environment):
    expected = environment["weight_sha256"]
    verified = {}
    for name, checksum in expected.items():
        src = Path(name)
        if src.suffix == ".npz":
            rel = Path("coral2_models/hybmatch") / src.name
        else:
            rel = Path("baseline_policies") / src.parent.name / src.name
        digest = hashlib.sha256((RELEASE / "checkpoints" / rel).read_bytes()).hexdigest()
        if digest != checksum:
            raise ValueError(f"Checkpoint checksum mismatch for {rel}")
        verified[str(rel)] = digest
    if len(verified) != 11 or sum(k.endswith(".npz") for k in verified) != 3:
        raise ValueError("Expected eight Combined and three HybMatch checkpoints")
    return verified


def env():
    """Record local inputs for the batch aggregator without copying archived host metadata."""
    import numpy
    import torch
    import pulp
    data = json.loads((RELEASE / "data/fleet_async_scaling.json").read_bytes())
    weights = verify_weights(data["environment"])
    versions = dict(python=platform.python_version(), torch=str(torch.__version__),
                    numpy=numpy.__version__, pulp=pulp.__version__)
    sources = [*ROOT.rglob("*.py"), ROOT / "locked.json", ROOT / "calibration.json",
               ROOT / "posterior.json", ROOT / "fleet_core/assignment.cpp",
               ROOT / "fleet_core/libassign.so", *(ROOT.parent / "simulator").rglob("*.py")]
    return dict(versions=versions, platform=platform.platform(), device="cpu", weight_sha256=weights,
                source_sha256={str(p.relative_to(RELEASE)): hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in sorted(sources)})


if __name__ == "__main__":
    data = json.loads((RELEASE / "data/fleet_async_scaling.json").read_bytes())
    print("Verified checkpoints", len(verify_weights(data["environment"])))
