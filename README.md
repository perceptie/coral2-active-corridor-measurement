# When is a grasp corridor blocked? Active measurement and revalidation for multi-robot shelf retrieval

Research software and simulation evidence for CORAL-2.0 by Zixi Wang and Weimin Wu. Experiment release **3.0.0** covers a complete CPU evaluation with the existing seeds, policies and checkpoints. Numerical changes can alter an online decision. The [previous release](https://github.com/perceptie/coral2-active-corridor-measurement/tree/15e3d5048900e287484a5c696d72084277d010df) retains the earlier results.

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

This checks the release manifest, the datasets and recorded trajectories, [1,919 paired comparisons](supplementary/paired_results.csv), [the registration and probe calculations and 421,851 recorded scheduler calls](supplementary/audit_diagnostics.py), and five symbolic or finite-model suites. It leaves tracked files unchanged. It does not run controllers.

| Archive | Contents |
| --- | --- |
| [Single bays](data/single_bay_metrology.json) and [trajectories](data/exact_trajectories.json) | 37,320 episodes and four detailed traces including a failed chain |
| [Fleet](data/fleet_async_scaling.json) | 20,050 records including timing diagnostics, plus 301 development beliefs |
| [Four-arm experiment](data/compound_stress_3fleet.json) | 1,800 runs and 855 tests in 95 families |
| [Derived summaries](data/verified_numbers.json) | Archived statistics used alongside the episode arrays |
| [Analysis](supplementary/REPRODUCIBILITY.md) | Pairing, diagnostic counts, table and figure generation |
| [Theory](theory/formal_proofs.md) | Assumptions and derivations for the five arguments |

## Run the controllers

Install the [full dependencies](requirements.txt) in a fresh environment with a C++17 compiler. The [runtime guide](supplementary/RUNTIME.md) distinguishes the short controller check, full Linux evaluation and [non-timing comparisons](supplementary/platforms.json).

On macOS, 37,319 of 37,320 single-bay records and all 1,800 combined records matched Linux after excluding single-bay timings. One disturbance value differed by one binary64 spacing. Every retrieval outcome agreed. For the fleet, only six controllers on one batch seed were checked across machines. The strict sample below passes on both systems. The full single-bay digest differs.

```sh
python -m pip install -r requirements.txt
python smoke_runtime.py --strict
python supplementary/run_matrix.py --preflight
```

For all 59,170 records use `python supplementary/run_matrix.py --run ../coral-run` on Linux. Its default allocation uses 56 logical CPUs. Adjust the worker counts for smaller machines. It writes a separate run directory. Wall times vary with host and load.

See [CITATION.cff](CITATION.cff) for attribution and [LICENSE](LICENSE) for the software license.
