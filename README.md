# When is a grasp corridor blocked? Active measurement and revalidation for multi-robot shelf retrieval

Research software and archived simulation evidence for CORAL-2.0 by Zixi Wang and Weimin Wu.

[![Two shelf decisions and the cost of checking a command at arrival](figures/graphical_abstract.png)](figures/graphical_abstract.pdf)

## Follow one decision

Two bays yield the same first depth and class images. In [the recorded pair](figures/fig1_pair.pdf), the fourth view reveals a usable approach in one bay. Two paths in the other remain unresolved until view five. The same question recurs after [a push](figures/fig5_remeasure.pdf) and [at a robot's arrival](figures/fig6_arrival.pdf). What evidence still applies to the next action?

The [technical supplement](supplementary/online_supplement.pdf) and [claim ledger](supplementary/claim_ledger.md) connect the figures to their denominators, controls and limits. All outcomes are simulated. Retrieval requires removal of the specified target.

## Verify the archived comparisons

From the repository root with Python 3.11 or 3.12 in a fresh environment, run

```sh
python -m pip install numpy==1.26.4 sympy==1.13.1
python verify_artifact.py
```

This checks the release manifest, the datasets and recorded trajectories, [1,919 paired comparisons](supplementary/paired_results.csv), [the registration and probe calculations and 430,936 recorded scheduler calls](supplementary/audit_diagnostics.py), and five symbolic or finite-model suites. It leaves tracked files unchanged. It does not run controllers.

| Archive | Contents |
| --- | --- |
| [Single bays](data/single_bay_metrology.json) and [trajectories](data/exact_trajectories.json) | 37,320 episodes and three detailed traces |
| [Fleet](data/fleet_async_scaling.json) | 20,050 records including timing diagnostics, plus 313 development beliefs |
| [Four-arm experiment](data/compound_stress_3fleet.json) | 1,800 runs and 855 tests in 95 families |
| [Derived summaries](data/verified_numbers.json) | Archived statistics used alongside the episode arrays |
| [Analysis](supplementary/REPRODUCIBILITY.md) | Pairing, diagnostic counts, table and figure generation |
| [Theory](theory/formal_proofs.md) | Assumptions and derivations for the five arguments |

## Execute a sample

[Runtime instructions](supplementary/RUNTIME.md) cover the C++17 assignment solver, [controller sources](code/), [weights](checkpoints/) and `python smoke_runtime.py --strict`. The public sample executes controllers. It does not reconstruct the entire historical batch or its timings. On macOS arm64 the two matched bay traces agreed with the archive, but a fresh two-push decision and most sampled team outcomes differed. Replaying the saved commands reproduced the two-push outcome. Use the archived records for the reported estimates.

See [CITATION.cff](CITATION.cff) for attribution and [LICENSE](LICENSE) for the software license.
