# From a saved decision to a new simulation

The reference estimates in experiment release 3.0.0 come from a new Linux x86-64 CPU evaluation. The policy name remains CORAL-2.0. The [prior artifact](https://github.com/perceptie/coral2-active-corridor-measurement/tree/15e3d5048900e287484a5c696d72084277d010df) retains the previous controller arithmetic, data and charts. Keep a single release together when comparing outcomes.

## Three checks with different questions

From a fresh checkout, use CPython 3.11 or 3.12 and a C++17 compiler accessible as `c++`. Run the commands at the repository root. Keep Python assertions enabled.

```sh
python -m pip install -r requirements.txt
python verify_artifact.py
python smoke_runtime.py --strict
python supplementary/run_matrix.py --preflight
```

1. The artifact check verifies the files, recomputes summaries and paired comparisons, and runs five mathematical checks. It needs only NumPy and SymPy.
2. The [controller test](../smoke_runtime.py) builds the assignment solver in temporary storage. It checks four online trajectories and their index entries, two fixed-action chain replays, six fleet runs and the 36 factorial records at one seed. A mismatch in the sampled non-timing outputs fails strict mode. A replay using saved commands checks that the simulator can follow them. A fresh run must select its own actions.
3. The [preflight](run_matrix.py) exercises simulation inputs, a small sample and native compilation in an isolated directory. It does not check all reported estimates.

## Rebuild the full experiment

Use Linux with enough CPU time and an unused output directory. The default configuration uses 56 logical CPUs. The reference host was a Xeon Platinum 8280L with Python 3.12.3, NumPy 1.26.4, Torch 2.6.0+cu124 (CPU execution), PuLP 3.3.2 and GCC 13.3.0. It used one thread per numerical library, hash seed zero and the SkylakeX OpenBLAS kernel. Only select this kernel on a compatible host.

```sh
python supplementary/run_matrix.py --run ../coral-run --skylakex
python supplementary/platform_check.py ../coral-run
```

For native CPU selection omit `--skylakex`. For example, a smaller allocation can use `--sync-workers 4 --early-workers 1 --bay-workers 3 --compound-workers 8`. The compound pool reuses the last CPU allocation. Reducing the allocation changes timing conditions. Use a fresh directory for each campaign.

The launcher writes the execution configuration, copied code, raw outputs and a separate results tree. It uses the same experiment entry points as the reference campaign. The distributed wrapper consolidates the separate launch and aggregation steps used for that campaign. Its preflight was run separately. The full reference campaign used the following sequence.

* Run 46 workers for the synchronous fleet and two for the radio queue, then add the 46 workers to the remaining radio jobs. Check 700 shard pairs, 4,000 update logs, 150 clock traces and 11 model files. The unmodified-clock diagnostic stops at 20,000 decisions. Its 24 censored prefixes are excluded from endpoint throughput. A separate one-millisecond floor applies only to labelled controls. Host times measure individual scheduler calls under concurrent load. Re-execution does not reproduce those durations.
* In parallel, use eight workers for the five single-bay cohorts and then 420 probe jobs. Run the four-arm matrix on the same eight CPUs. Compare 300 nominal baseline and lease-only rows to the fleet study. Keep the other 1,500 factorial rows in their assigned cells. The same 50 seeds recur across all nine cells.
* Replay the selected shelf traces twice, aggregate the complete records and audit the published numbers. The three datasets total 59,170 executions. The 301 local observation prefixes are a separate development diagnostic. The retained solver summary is an explicitly labelled historical reference, outside these totals. The policies use existing checkpoints and fixed parameters. There is no training step.

Raw per-run logs stay with the run directory. The distributed [data](../data/) contain the episode arrays and selected trajectories. [Projection files](REPRODUCIBILITY.md) retain individual calls and measurement inputs needed to check the paper. Simulation and analysis modules have separate provenance. The factorial run imported the earlier fleet design module through the radio harness. That module's optional stopping-policy and price diagnostic functions do not run in the factorial study. Its original hash is in the recorded runtime design. The released version of the module includes a new price diagnostic and its audit.

## Why precision matters

A view can tie another view on the primary score and have a different secondary gain. Changing the final bit of the primary score can therefore change the sequence of images. The reference code specifies reduction order and precision for candidate gains, lookup tables, projection arithmetic, camera focal length, survival and the fitted posterior. The [successful chain](../figures/fig5_remeasure.pdf) is seed 2600002. The previous illustration, 2600000, now selects camera 12 first and aborts after four clearing attempts. Both outcomes are in the [trace file](../data/exact_trajectories.json).

For the separate swap test, the two channels use an ordered binary64 projection rounded to binary32, then two individually rounded products and their sum. [The audit](audit_pairs.py) also uses the [single-precision sensitivity file](price_float32.json.gz). Unpriced local trajectories and candidate local gains agree across these two calculations. At coverage weight 0.2 the earlier calculation switches 33 choices and the ordered calculation switches none. No change in choice survives a relative tolerance of 1e-6. The stored channel vectors provide a direct check of the common-maximum condition. This intervention never supplies observations to the runtime policy.

## Comparing machines

[platform_check.py](platform_check.py) hashes the keyed raw records of a fresh run. Its reference is Linux. It excludes three wall-time arrays from the single-bay comparison. It also checks the 260 original online recordings separately. Post-run geometric display annotations are outside those digests. The two [recorded comparisons](platforms.json) document the observed limits. All 260 raw traces, all 1,800 four-arm rows and 37,319 of 37,320 non-timing single-bay rows agreed. One wall clamp at the 28th substep of the third push in blocked scene 1900075 (Filter, 15% flips) differed by one unit in the last place. The two cosine implementations disagreed in the final bit at yaw 0.3999141225795213. Replacing that value in an isolated diagnostic reproduced the Linux disturbance total. All actions and the final abort agreed. Consequently the strict full single-bay hash on that Mac **fails** the Linux check, even though the smaller controller sample passes. A digest difference is an error in strict comparison even if retrieval agrees. The fleet comparison on macOS used the controller sample. The full fleet, timing, and measurement probe campaigns were run on Linux.
