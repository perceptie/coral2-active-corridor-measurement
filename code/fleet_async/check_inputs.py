"""Check the frozen model identities independently of any evaluation output."""
from pathlib import Path
import hashlib
import os
import platform

ROOT = Path(__file__).resolve().parent
RELEASE = ROOT.parents[1]

# Selected Combined and HybMatch checkpoints from the 15e3d50 public release.
WEIGHTS = {
    'baseline_policies/CORAL-MARL_Combined_101/best.pt':
        '14092b99c317faaae119dd8cbaf5c87aef945a8efbc7946ee3432086800f75e2',
    'baseline_policies/CORAL-MARL_Combined_202/best.pt':
        '0784e94990ed4e569a7d8fb57037da97d2c67980182436f89af3b2b9e3990dd2',
    'baseline_policies/CORAL-MARL_Combined_303/best.pt':
        '72f7e5fb1ba10ef040a252db920893d459215f3537b935310fca9994748dd971',
    'baseline_policies/CORAL-MARL_Combined_404/best.pt':
        '4ba7f0af08b871eb8ec4f1376eb513a8bb7fc5a8e67cb48500854f5f2cee5895',
    'baseline_policies/CORAL-MARL_Combined_505/best.pt':
        '5ac5eb98b3b0e798d32b79bf8b6c9b314264dfe54b8de649165d182dd3d2c1eb',
    'baseline_policies/HeteroMRTA-RL_Combined_101/best.pt':
        '37efc74586c65e19bead62a39c9118d8ef1aaaac6180857d941a7548a5d228aa',
    'baseline_policies/HeteroMRTA-RL_Combined_202/best.pt':
        'f8bb9d43e5ab513087743489cba15947637b75065cac2e3f2872d67762c40c1f',
    'baseline_policies/HeteroMRTA-RL_Combined_303/best.pt':
        '415dfd5d9aed203e2e137e45d7929db87d66b0befdfab609d552c5c1f354d9c0',
    'coral2_models/hybmatch/hybmatch_101.npz':
        'c64639dd94ebd73b5db2d5425c6be87c1e8939c475a5caa1f0c150ba61f45e9a',
    'coral2_models/hybmatch/hybmatch_202.npz':
        '53401ceff4b351d8a5875ecd0574bf37cd4c0ca21351db6716bddc735da160e1',
    'coral2_models/hybmatch/hybmatch_303.npz':
        '4fb0ef3ae8f36305de89f3bc9ef9272ccdec68c90a60cbd9b7ae0008b3fc110f',
}
SETTINGS = {
    'locked.json': '03e307174269b45bda242b96c3f7c02df9d635eb2016506d6f8009d40c30a47e',
    'calibration.json': '19ef62f9a17861531bd515e957ce25f3f94b49e02b3e5256692d4417674d239f',
    'posterior.json': '781b8e451d447ffc9eeff2345b8bf401a6cd794a370fad26324cce39a6de9dec',
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_weights(environment=None):
    """Also check the weight manifest when invoked by the public smoke test."""
    if environment is not None:
        recorded = environment['weight_sha256']
        # The previous release used the original asset labels.
        legacy = {k.replace('baseline_policies/', 'assets/phase1_models/')
                   .replace('coral2_models/', 'assets/coral2_weights/'): v for k, v in WEIGHTS.items()}
        if recorded != WEIGHTS and recorded != legacy:
            raise ValueError('Missing, additional or mismatched checkpoint identities')
    for name, checksum in WEIGHTS.items():
        if digest(RELEASE / 'checkpoints' / name) != checksum:
            raise ValueError(f'Checkpoint checksum mismatch for {name}')
    for name, checksum in SETTINGS.items():
        if digest(ROOT / name) != checksum:
            raise ValueError(f'Configuration checksum mismatch for {name}')
    return WEIGHTS.copy()


def env():
    """These fingerprints describe aggregation, which may run on a different host."""
    import numpy
    import torch
    import pulp
    versions = dict(python=platform.python_version(), torch=str(torch.__version__),
                    numpy=numpy.__version__, pulp=pulp.__version__)
    sources = [*ROOT.glob('*.py'), *(ROOT / 'fleet_core').glob('*.py'), *(ROOT / 'e2').glob('*.py'),
               *(ROOT / name for name in SETTINGS), ROOT / 'fleet_core/assignment.cpp',
               ROOT / 'fleet_core/libassign.so', *(ROOT.parent / 'simulator').rglob('*.py')]
    threads = {k: os.environ[k] for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
               'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'OPENBLAS_CORETYPE') if k in os.environ}
    return dict(scope='Aggregation host, source tree and verified input checkpoints. '
                      'Consult the execution log for the rollout host and worker layout.',
                versions=versions, platform=platform.platform(), device='cpu', cpu_threads=threads,
                weight_sha256=verify_weights(),
                source_sha256={p.relative_to(RELEASE).as_posix(): digest(p) for p in sorted(sources)})


if __name__ == '__main__':
    print('Verified checkpoints', len(verify_weights()), 'and configurations', len(SETTINGS))
