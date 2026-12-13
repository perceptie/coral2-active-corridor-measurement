# Running the CORAL-2.0 simulations

*From target localisation to grasp feasibility in multi-robot shelf retrieval*

Software and data release **3.1.0** adds post hoc geometric tests and targeted reruns to the existing simulation evidence. The policy, checkpoints and full evaluation remain those of **3.0.0** (commit `f2654a0d3bf95730e8769de0fd8827bd18cb2792`). The earlier arithmetic and results are preserved in the V2 snapshot (commit `15e3d5048900e287484a5c696d72084277d010df`). Keep code and results from the same version together.

## Check selected decisions

Start in the repository root with a fresh CPython 3.11 or 3.12 environment. Leave assertions enabled. The fleet and joint simulations need a C++17 compiler available as `c++` or specified by `CXX`. For archive checks alone, use the [smaller environment](REPRODUCIBILITY.md#check-the-archive).

```sh
python -m pip install -r requirements.txt
python -B verify_artifact.py
python -B supplementary/audit_actions.py --replay
python -B smoke_runtime.py --strict
python -B supplementary/run_matrix.py --preflight
```

1. [Archive verification](../verify_artifact.py) reconstructs statistics, geometric tests and recorded examples, with no new policy decisions.
2. [The action audit](audit_actions.py) checks [1,300 action histories](action_budget.csv) against the episode index. With `--replay` it reruns Full in 178 selected episodes, compares every projected field and checks key actions. The 36 blocked cases where only No LR declared blockage span 17 seeds. Full pushed after view 12 and observed once more. Another 42 view-resolvable cases used a budget-triggered push followed by a verification view. Under persistent mislabelling, 100 view-resolvable cases each ended after nine unsuccessful grasps. These checks use the original budgets.
3. [The controller sample](../smoke_runtime.py) uses a temporary copy and compares four fresh single-bay trajectories with their index entries. It separately applies stored commands to the two clearing chains to check the simulator. At seed 8000000 it tests 126 non-timing fields across six fleet runs and all 36 joint records. `--strict` fails on a sampled difference. To isolate a study, add `--suite single-bay`, `--suite fleet` or `--suite compound`.
4. [Preflight](run_matrix.py) checks release hashes, simulation inputs, native compilation and a small CPU sample in temporary storage. It stops before the full campaign. Some selected episodes overlap across checks. None adds independent observations to the reported sample.

## Run the full matrix

Use Linux with `taskset` and `nice`. Supply a **new directory outside the checkout**, with an existing parent. The reference evaluation used a Xeon Platinum 8280L, CPython 3.12.3, NumPy 1.26.4, PyTorch 2.6.0+cu124 on CPU, PuLP 3.3.2 and GCC 13.3.0. The launcher sets the Python hash seed to zero, disables CUDA and requests one thread per numerical library. Use `--skylakex` only on a compatible Linux x86-64 CPU with Skylake-X AVX-512 support.

```sh
python -B supplementary/run_matrix.py --run ../coral-run --skylakex
python -B supplementary/platform_check.py ../coral-run
```

Omit `--skylakex` for native OpenBLAS selection. The default allocation needs 56 logical CPUs in the process affinity mask. A smaller run can use the following command with eight allowed CPUs. It still runs the entire design.

```sh
python -B supplementary/run_matrix.py --run ../coral-run-small \
    --sync-workers 4 --early-workers 1 --bay-workers 3 --compound-workers 8
```

The allocation is the sum of the synchronous, early radio and bay workers. After the synchronous jobs finish, their workers join the radio queue. The joint study reuses the bay CPUs after the probes finish. Its pool accepts 8 or 50 workers and can share CPUs. Changing concurrency changes timing conditions.

The public launcher combines the separate launch and aggregation steps used for the Linux reference campaign. The reference run used 46 synchronous workers, two early radio workers and eight bay workers, then eight workers for the joint study. The launcher [replays the selected shelf traces twice](../code/perception_clearing/replay_check.py) before aggregation. Release 3.1.0 retains the full results of the separate runs. The combined launcher was checked with `--preflight`.

| Study | Archived executions | Raw outputs under the new run's `code/` |
|---|---:|---|
| [Single bay](../data/single_bay_metrology.json) | 37,320 across 151 cells | `perception_clearing/` holds 840 JSON shards in `rows/`, 420 in `probes/` and 260 recordings in `online/`. |
| [Fleet](../data/fleet_async_scaling.json) | 19,900 regular executions and 150 clock diagnostics | `fleet_async/` holds 700 JSON/NPY pairs in `shards/`, 4,000 logs in `updates/` and 150 traces in `traces/`. |
| [Joint disturbances](../data/compound_stress_3fleet.json) | 1,800 across three workloads, three conditions, four arms and 50 seeds | `compound_stress/rows/` holds 50 JSON shards. `compound_stress/runtime_design.json` records the launch design. |

The **59,170 executions** share seeds and configurations. The nominal B and L arms reran 300 radio cases at zero delay and zero loss using Naive-Async and Balanced, respectively. The [aggregator](../code/compound_stress/aggregate.py) matched the shared outcome fields. At 9 robots and 18 bays the scale study also repeats 50 PipeMatch and 250 CORAL-v1 main-study cases and 50 Strict radio cases. See [Section S4.1](online_supplement.pdf) for the paired design.

[Input verification](../code/fleet_async/check_inputs.py) checks three configuration files and 11 selected checkpoints. CORAL-v1 uses weight seeds 101, 202, 303, 404 and 505. HybMatch and HeteroMRTA-RL use the first three. PipeMatch uses weight index zero. The launcher evaluates frozen policies without training. The [historical solver comparison](../code/fleet_async/archive.py) retains a prior MIP summary outside the execution count. The joint study imported an earlier fleet design module through the radio harness. Its recorded source hash describes the launch version. The later price diagnostic in the released module runs separately from the joint policy.

## Derive new files without changing the run

The launcher stores configuration in `execution.json`, logs in `logs/` and a completion record in `complete.json`. Use `results/data/` for the five new JSON files. The run's top-level `data/fleet_async_scaling.json` is a copied reference input. The launcher builds the numerical summary, extracts `positions.csv`, `registration_inputs.json.gz` and `scheduler_calls.json.gz` into `results/supplementary/`, and runs the diagnostic checks. It copies `audit_pairs.py` and the archived `price_float32.json.gz` into that directory for a separate comparison.

Keep `results/`, its `SHA256SUMS` and all raw shards intact. The following Linux commands check the results manifest and create a separate analysis directory. Run them from the release root after the full run completes. Change `run` if you chose a different output name.

```sh
set -e
run="$PWD/../coral-run"
test -f "$run/complete.json"
(cd "$run/results" && sha256sum -c SHA256SUMS)
analysis=$(mktemp -d "$PWD/../coral-analysis.XXXXXX")
cp -R "$run/results/data" "$run/results/supplementary" "$analysis/"
aux="$analysis/supplementary"
rows="$run/code/perception_clearing/rows"
python -B supplementary/audit_actions.py --source "$rows" --output "$aux/action_budget.csv"
python -B supplementary/audit_actions.py --input "$aux" --source "$rows"
python -B supplementary/radial_audit.py --input "$aux" --output "$aux"
python -B supplementary/geometry_audit.py --input "$aux" --output "$aux"
python -B "$aux/audit_pairs.py" --write
python -B "$aux/audit_pairs.py" --check
mkdir "$analysis/code"
cp -R code/simulator "$analysis/code/"
export CORAL_DATA="$analysis/data" CORAL_AUDIT="$aux" CORAL_BUILD="$analysis/build"
python -B figures/scripts/tables.py
printf 'Analysis directory: %s\n' "$analysis"
```

`--source` accepts a raw rows directory or a gzip tar archive containing `code/perception_clearing/rows/held_*_[VB].json`. The public checkout contains projections. A new run supplies the raw shards. `--output` for the action audit requires a new **file**, `--source` and no `--replay`. With `--source` alone the script compares the projection byte for byte with the release and checks its index. Adding `--input "$aux"` selects the new projection and its adjacent data. For an online comparison against your copy, run `python -B supplementary/audit_actions.py --input "$aux" --replay`. For radial and geometric audits, `--output` takes an existing **directory**.

The paired audit writes beside its own script and checks the historical price sensitivity sample as well as the new data. Investigate any disagreement before interpreting the results. If rebuilding the numerical summary, use `python -B "$aux/verify_numbers.py" --write` followed by `python -B "$aux/verify_numbers.py" --check` in this copy only. The release verifier and `audit_article.py` target the distributed archive.

To [regenerate figures](REPRODUCIBILITY.md#rebuild-the-eight-figures-and-graphical-abstract) for the new data, keep the three exported variables in this shell. The simulator copy supplies the Figure 2 projection. The new tables and artwork go to `$analysis/build/`. Run `unset CORAL_DATA CORAL_AUDIT CORAL_BUILD` before returning to the release inputs.

## Interpret the clocks

[Table S11](online_supplement.pdf) pools 421,851 scheduler calls over five system sizes. At 36 robots and 96 bays the 57,824 PipeMatch calls span 50 runs and the 131,129 CORAL-v1 calls span 250 runs. PipeMatch excludes posterior updates. The CORAL-v1 timer includes the actor snapshot and inference. Both exclude simulation and communication. These host measurements depend on load and hardware and never advance simulated time.

In a separate HybMatch diagnostic with no minimum dispatch time, 24 of 150 runs reached the 20,000-decision cap, all with weight seed 202. Censored prefixes do not contribute endpoint throughput. The one-millisecond minimum applies only to the labelled controls. The simulation time in `action_budget.csv` measures actions inside a bay.

## Compare platforms and precision

[platform_check.py](platform_check.py) reads the run directory containing `code/`. It compares both the single-bay and joint digests to Linux by default. Use `--part bay` or `--part compound` to isolate one. It drops only `planner_ms`, `policy_ms` and `dep_search_ms` from the single-bay rows and hashes all 260 original online recordings separately, before display annotations. It does not compare the full fleet.

[Recorded cross-platform checks](platforms.json) used Linux x86-64 and macOS arm64. All 1,800 joint rows, all 260 recordings, all single-bay retrieval outcomes and 37,319 of 37,320 non-timing single-bay rows matched. In blocked bay 1900075 under Filter with 15% flips, a cosine differed in the last bit at yaw 0.3999141225795213. A wall clamp at substep 28 of the third push changed cumulative disturbance by one binary64 spacing. Substituting the Linux value in isolation recovered its total. All actions and the final abort agreed. **The full macOS bay digest fails the strict Linux comparison.** The macOS fleet comparison covers only the six runs above. The complete fleet, probe and timing campaigns used Linux.

A small score difference can break a tie before the secondary gain is considered. The reference implementation fixes reduction order and precision for candidate gains, lookup tables, projections, focal length, survival and the fitted posterior. [Figure 5](../figures/fig5_clearance.pdf) uses chain 2600002. The [trajectory file](../data/exact_trajectories.json) also preserves the abort after four clearing attempts at 2600000.

The separate [price audit](audit_pairs.py) uses 301 beliefs from 108 bays in six unpriced development episodes. The ordered projection reduces in binary64 and stores channels in binary32. Each product and the sum are rounded in binary32. At coverage weight 0.2, swapping prices changes no selection with this projection. The [single-precision alternative](price_float32.json.gz) uses the same paths and local gains. It changes 33 choices at zero tolerance, with a common optimum remaining in 25 cases. No switch survives a relative tolerance of `1e-6`. These probes supply no online observations and add no episodes to the evaluation.
