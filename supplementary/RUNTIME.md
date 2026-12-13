# Running the simulators

[smoke_runtime.py](../smoke_runtime.py) runs a bounded CPU sample from the repository root. It tests online control, physical execution and scheduling. [verify_artifact.py](../verify_artifact.py) checks the archived artifact separately.

## Setup

Use a POSIX system with CPython 3.11 or 3.12. The single-bay check needs only NumPy. For the fleet and compound checks, install the three runtime dependencies and have a C++17 compiler on `PATH`.

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install numpy==1.26.4 torch==2.6.0 pulp==3.3.2
python smoke_runtime.py
```

[requirements.txt](../requirements.txt) also lists the archive and plotting dependencies. Use NumPy 1.26.4 for the frozen scene digests. The smoke script compiles the original rectangular assignment solver in a temporary copy using `c++` or the executable named by `CXX`. Fleet matching requires that library. There is no automatic SciPy substitution. For direct imports outside the smoke script, build it once from the repository root.

```bash
c++ -std=c++17 -O3 -fPIC -shared code/fleet_async/fleet_core/assignment.cpp \
  -o code/fleet_async/fleet_core/libassign.so
```

## Scope and exit status

Choose one suite or omit `--suite` to run all three.

```bash
python smoke_runtime.py --suite single-bay
python smoke_runtime.py --suite fleet
python smoke_runtime.py --suite compound
python smoke_runtime.py --strict
```

The script runs separate Python processes with single-threaded numerical libraries and CPU inference. It discards generated scenes, results and the compiled library when it exits. It requires the released code, data and checkpoints. It does not train models or run the complete benchmark.

| Suite | Fresh execution | Historical comparison |
| --- | --- | --- |
| Single bay | [evaluate.episode](../code/perception_clearing/evaluate.py) generates the scenes and renders new observations. The Full policy chooses actions in the matched V and B-1 cases at seed 1900009 and the B-2 chain at seed 2600000. | Compare the initial geometry, first-frame digest and SHA-256 of the complete online trace before rendering annotations against [exact trajectories](../data/exact_trajectories.json). A separate B-2 check applies the eight archived commands to fresh physics and checks frames, camera view IDs, responses and scene states. |
| Fleet | At seed 8000000 on SA-Het/Balanced/batch with 9 robots and 18 bays, run [sync.pipeline and sync.baseline](../code/fleet_async/sync.py) with PipeMatch, HybMatch, CORAL-v1 and HeteroMRTA-RL. Run [radio_episode](../code/fleet_async/radio_audit.py) for Balanced and Naive-Async with 3 s delay and 15% drops. | Verify eleven checkpoint hashes before loading. Learned runs use training seed 101. Compare retrieved and arrived counts, throughput, AWAR, revisions, decisions and makespan with the first weight and first held-out episode of [the fleet data](../data/fleet_async_scaling.json). Host timing is excluded. |
| Compound | [matrix.episode](../code/compound_stress/matrix.py) runs one complete seed, 8000000, across three fleet scenarios, three sensor/network conditions and four controller arms. | Match all 36 rows by scenario, condition and arm to [the compound data](../data/compound_stress_3fleet.json). Report full-row and completed-item agreement separately. |

The default command checks execution and invariants. It fails on a missing dependency, invalid input, failed assertion or incomplete run. It prints differences from the archived outcomes even when the execution checks pass. **Use `--strict` for an archive agreement gate.** It additionally returns exit code 1 if any selected online digest, fleet comparison or compound row differs.

## Observed portability limits

A local macOS arm64 check with CPython 3.11.16 and the versions above reproduced the two online digests at 1900009. For B-2 the initial observation matched. The controller selected view 12 first and eventually aborted after four clears. The archived Linux x86-64 run selected view 7 and retrieved after two clears. Applying the archived commands reproduced the recorded physical outcome, which tests execution under a fixed sequence. The autonomous run still differed.

On that same local run, one of six fleet samples agreed on all seven compared metrics. One of 36 compound rows matched in full and 15 of 36 matched on completed items. Both the frozen source and this distribution produced the same sampled non-timing outputs on that host. The cause of the difference from the historical run has not been isolated. The smoke sample cannot establish aggregate performance or cross-platform identity.

### Where the first B-2 decision diverged

At seed 2600000, all 17 recorded fields of the initial online frame agreed with the archived trace, including the anchor and the certified, blocked and ambiguous corridor sets. The earliest recorded difference was the first observation command, before any push. Both CPython 3.11.16 and 3.12.14 on arm64 with NumPy 1.26.4 produced the same scores and online digest for this case.

The [view score calculation](../code/simulator/coral/corridor_belief.py) uses a float32 matrix product. The [selection rule](../code/simulator/experiments/layer1_baselines.py) takes exact maxima in the first column and breaks ties with the second. Locally, views 1, 2, 3, 7, 11 and 12 had identical contributions at all 172 nonzero positions in the first column and tied at 37.61307144165039. The second column favored view 12 over view 7 by 92 (2285.819091796875 versus 2193.819091796875).

Recomputing just that product with the same local operands using macOS OpenBLAS on arm64 and translated x86-64, and Accelerate on arm64, changed some low-order digits but left view 12 first. These tests did not reproduce the original Linux numerical environment. Its trace records the selected view and omits the score operands and candidate table, so the cause of the historical difference remains unresolved. This test cannot explain fleet differences.

To inspect the first decision on another host, run this Python snippet from the repository root. It captures the original score table at function return. View 0 is the initial observation and is excluded from the printed ranking.

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path("code/perception_clearing").resolve()))
import evaluate as ev
from coral.corridor_belief import CorridorBelief

def capture(frame, event, value):
    if event == "return" and frame.f_code is CorridorBelief.view_gains.__code__:
        sys.setprofile(None)
        first.append(value.copy())

seed = 2600000
scene, sku, regime = ev.load_scene("chain", seed)
first = []
with ev.shape_physics():
    sys.setprofile(capture)
    try:
        row, trace = ev.episode("chain", scene, sku, regime, seed, "nominal", "full", "B", {}, True)
    finally:
        sys.setprofile(None)
scores = first[0]
for i in sorted(range(1, len(scores)), key=lambda j: (-scores[j, 0], -scores[j, 1], j)):
    print(i, float(scores[i, 0]), float(scores[i, 1]))
print(trace["steps"][0]["action"], row["online_sha256"])
```

## Inputs and batch scripts

The reduced [configuration](../code/perception_clearing/frozen_config.json) holds the selected alarm thresholds and baseline settings. Its digest covers this public subset. The [scene index](../code/perception_clearing/scene_index.json) retains the shape, evaluation stratum and geometry hash for 150 unfiltered and 60 chained scenes. The scene generators reconstruct the geometry from the seed. The online policy receives observations, while the evaluator checks geometry.

The batch programs assume their original intermediate files. For example, `trajectories.py` and `replay_check.py` select and verify episodes from generated rows and online logs. Fleet aggregation also needs historical solver rollouts in `code/fleet_async/historical_inputs/`. Those intermediate files and solver rollouts are outside the public smoke test and are not bundled. The released radio already includes its probes. `instrument.py` is only for comparing a separately supplied uninstrumented source. The archived single-bay aggregator checks for the historical Torch 2.6.0+cu124 build. Its batch environment differs from the CPU sample. The per-study verify scripts expect original summary files outside this release. Compound aggregation also consumes fleet batch output. Use the two top-level verification and smoke commands above for the public package. The full batch and timing protocols have not been rerun here.
