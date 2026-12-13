# CORAL-2.0

**Active Corridor Measurement, Coupled Multi-Step Clearing, and Asynchronous Multi-Robot Coordination for Occluded Shelf Retrieval**

[Zixi Wang](https://orcid.org/0009-0005-0050-1598) and [Weimin Wu](https://orcid.org/0000-0002-1958-1920) · State Key Laboratory of Industrial Control Technology, Institute of Cyber-Systems and Control, College of Control Science and Engineering, Zhejiang University

In deep, cluttered warehouse shelves, an identical corrupted frontal depth and semantic-mask observation can match either a view-resolvable bay with an open oblique grasp corridor or a blocked bay requiring physical clearing. CORAL-2.0 formulates occluded multi-robot shelf retrieval as an active corridor measurement and state-validity problem, combining a GUM-structured horizontal registration error budget, disagreement-alarmed pose locking with fixed-lock sequential corridor testing, depth-two dependency clearing with mandatory inter-push reobservation and `< 45 mm` target rebinding, cardinality-first combinatorial fleet matching (`PipeMatch`), and atomic epoch-stamped arrival leases.

[Graphical Abstract](figures/graphical_abstract.pdf) · [System Architecture](figures/fig2_system_architecture.pdf) · [Online Technical Supplement](supplementary/online_supplement.pdf) · [Reproducibility Guide](supplementary/REPRODUCIBILITY.md) · [Claim Traceability Ledger](supplementary/claim_ledger.md)

## Headline Verified Results (`59,170` Simulation Records + `313` Fixed Beliefs)

| Benchmark Dimension | Verified Outcome in Released Datasets | Primary Sources |
|---|---|---|
| Registration bias & error budget | Under 5% and 10% pixel flips, `CORAL-2.0 Full` cuts uncompensated calibration bias **56.9×–73.8×** vs. `CORAL-v1` (`0.64/0.57 mm` vs. `36.43/42.00 mm`) and holds **0/100** held-out transient `V` false closures (95% upper bound `2.95%`). | [Single-Bay Dataset](data/single_bay_metrology.json) · [Fig. 5](figures/fig5_uncertainty_and_calibration.pdf) |
| Alarm gating under geometric noise | At 3× pure depth noise, alarm-gated `CORAL-2.0 Full` retrieves **247/300 (82.3%)** vs. **192/300 (64.0%)** for always-on `RobustPose+3×3` (**+18.33 pp**, McNemar $p=9.37\times 10^{-8}$). | [Single-Bay Dataset](data/single_bay_metrology.json) · [Fig. 6](figures/fig6_sensor_degradation_sweeps.pdf) |
| Coupled depth-two clearing | On 60 chained `B-2` bays, `Dep-DAG` with inter-push reobservation lifts retrieval from **0/60** (same perception without `Dep-DAG`) to **46/60 (76.7%)** ($p=2.84\times 10^{-14}$). | [Single-Bay Dataset](data/single_bay_metrology.json) · [Exact Trajectories](data/exact_trajectories.json) · [Fig. 3](figures/fig3_depdag_twostep_3d.pdf) |
| Fleet complementarity & scaling | `PipeMatch` leads `CORAL-v1` on dynamic `MA-Het` (**+0.912 items/min**; blind **+1.136**) while `CORAL-v1` leads on `Picker-Bottleneck` (**−1.157 items/min**); at `36×96`, `PipeMatch` scales throughput **8.18×** (`5.37 → 43.97 items/min`) at **2.33 vs. 24.46 ms** mean host latency (**10.5×** faster; P95 `4.44 vs. 69.36 ms`). | [Fleet & Async Dataset](data/fleet_async_scaling.json) · [Fig. 7](figures/fig7_fleet_complementarity_scaling.pdf) |
| Asynchronous epoch-lease safety | Across 2,250 lease-governed rollouts (3 fleets × 5 delay/drop points), atomic arrival gates record **0/100,324** stale physical starts and **0** stale-linked events (vs. `522/35,066` and `117` under `Naive-Async`), with direct opportunistic repair strictly bounded by $\kappa_{\max}=3$ across all `395,620` source updates. | [Fleet & Async Dataset](data/fleet_async_scaling.json) · [Fig. 4](figures/fig4_async_arrival_and_frontier.pdf) |
| Three-fleet compound stress | Across 1,800 paired rollouts (600 nominal synchronous + 1,200 compound degraded), `CORAL-2.0 Unified` raises degraded retrieval **+31.65 to +47.33 pp** over baseline; adding leases to upgraded perception cuts dynamic stale-linked events from **60 → 0** (`0/20,066` stale starts) at **−0.62 to −0.72 items/min** throughput cost. | [Compound Dataset](data/compound_stress_3fleet.json) · [Fig. 8](figures/fig8_compound_stress_3fleet.pdf) |

All results are generated in the deterministic 3D rigid-body shelf simulator `OccShelf-MR` and preserve explicit operational boundaries: fixed-lock clear-`V` calibration records `0/10,560` hits while online active clear-`V` LR updates had `0` eligible trials; Level-2 persistent 3D mislabeling stalls passive retrieval (`0/100` `V`/`B`); and epoch freshness eliminates stale-epoch starts without eliminating non-stale physical contact events (`7,215` all-cause events across the 9 compound cells).

## Quick Verification

From the repository root (Python $\ge 3.10$ with `numpy`, `scipy`, and `sympy`):

```bash
python3 verify_artifact.py
```

This standalone check verifies:
1. File-level SHA-256 integrity against [SHA256SUMS](SHA256SUMS);
2. Deterministic parity of [data/verified_numbers.json](data/verified_numbers.json) against all four benchmark datasets (`59,170` execution records, `313` fixed beliefs, `855` compound Holm-corrected tests, zero missing cells, zero non-finite values);
3. Exact online trajectory integrity for seeds `1900009` (`V`/`B-1`) and `2600000` (`B-2`, `+75.2 mm` and `74.6 mm` pushes, `4.69 mm` rebinding offset);
4. All five symbolic and finite-model theoretical verification suites in [theory/verify_theory.py](theory/verify_theory.py) (`40,000` Monte Carlo trajectories, `1,000` joint tables, `500` price pairs, `500` push instances, `200` asynchronous traces).

## Repository Layout

```text
coral2-active-corridor-measurement/
├── verify_artifact.py          # Single-command checksum, data, trajectory, and proof verifier
├── SHA256SUMS                  # Complete SHA-256 integrity manifest
├── code/
│   ├── simulator/              # OccShelf-MR 3D rigid-body shelf physics, ray-traced depth/mask, baselines
│   ├── perception_clearing/    # CORAL-2.0 filter/alarm/LR e-process (meas_perception.py) and Dep-DAG (dag.py)
│   ├── fleet_async/            # PipeMatch (pipe.py, assignment.cpp), asynchronous leases (radio.py), configs
│   └── compound_stress/        # Three-fleet 2x2 perception-arbitration compound harness (matrix.py)
├── checkpoints/                # Frozen baseline (CORAL-v1, HeteroMRTA-RL) and CORAL-2.0 (HybMatch) weights
├── data/                       # Four benchmark JSON datasets and verified_numbers.json
├── theory/                     # Complete formal proofs (formal_proofs.md) and executable checks (verify_theory.py)
├── figures/                    # All 8 main PDFs, Graphical Abstract, 3 editable PPTX files, and builder scripts
└── supplementary/              # Online Technical Supplement (PDF & LaTeX), REPRODUCIBILITY.md, claim_ledger.md
```

See [supplementary/REPRODUCIBILITY.md](supplementary/REPRODUCIBILITY.md) for instructions on compiling the C++ rectangular assignment solver (`code/fleet_async/fleet_core/assignment.cpp`), regenerating the figures, and replaying trajectories.

## Citation

```bibtex
@article{wang2026coral2,
  title   = {Active Corridor Measurement, Coupled Multi-Step Clearing, and Asynchronous Multi-Robot Coordination for Occluded Shelf Retrieval},
  author  = {Wang, Zixi and Wu, Weimin},
  journal = {Measurement},
  year    = {2026},
  note    = {Submitted manuscript; code and datasets openly available at \url{https://github.com/perceptie/coral2-active-corridor-measurement}}
}
```
