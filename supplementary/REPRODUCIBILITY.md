# Reproducibility and Verification Guide

**Active Corridor Measurement, Coupled Multi-Step Clearing, and Asynchronous Multi-Robot Coordination for Occluded Shelf Retrieval**  
Zixi Wang and Weimin Wu · Zhejiang University

---

## 1. Environment Setup

Install the minimal Python environment (Python 3.10–3.12 tested; CPU-only execution suffices for all verification checks and figure builds):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

To use the optional C++ rectangular linear-assignment accelerator in `code/fleet_async/fleet_core/` (falling back automatically to SciPy if absent):

```bash
cd code/fleet_async/fleet_core
g++ -O3 -fPIC -shared -std=c++17 assignment.cpp -o libassign.so
```

---

## 2. One-Command Artifact Verification

Run the standalone verification script from the repository root:

```bash
python3 verify_artifact.py
```

The verifier performs four independent checks:
1. **Manifest Integrity**: Verifies every file listed in `SHA256SUMS`.
2. **Dataset & Summary Parity**: Validates all four JSON datasets in `data/` (`37,320 + 20,050 + 1,800 = 59,170` simulation records, `313` fixed development beliefs, `855` compound Holm-adjusted tests, zero missing cells, zero non-finite entries) and cross-checks headline metrics against `data/verified_numbers.json`.
3. **Exact Online Trajectory Parity**: Verifies the byte-identical frontal depth/mask pair for seed `1900009` (`V` vs. `B-1`) and the two-step clearing sequence for seed `2600000` (`B-2`: `+75.2 mm` first push, `4.69 mm` rebinding offset, `74.6 mm` second push, Corridor 14 retrieval).
4. **Formal Proof Suite**: Executes `theory/verify_theory.py` covering all five verification suites (`40,000` Monte Carlo trajectories for Proposition 1 / Theorem 2, `1,000` joint probability tables for Theorem 3, `500` shadow-price pairs for Corollary 3.1, `500` push instances for Proposition 4, and `200` asynchronous traces for Proposition 5).

---

## 3. Mapping Paper Artifacts to Repository Files

| Manuscript Item | Data / Proof Source | Builder / Implementation |
|---|---|---|
| Fig. 1 (Matched frontal 3D scene) | `data/exact_trajectories.json` (`1900009`) | `figures/scripts/render_blender_scenes.py`, `figures/scripts/build_blender_figs.py` |
| Fig. 2 (System architecture) | — | `figures/fig2_system_architecture.pptx`, `figures/scripts/build_pptx_figs.py` |
| Fig. 3 (Two-step Dep-DAG 3D) | `data/exact_trajectories.json` (`2600000`) | `figures/scripts/render_blender_scenes.py`, `figures/scripts/build_blender_figs.py` |
| Fig. 4 (Async arrival gate & frontier) | `data/fleet_async_scaling.json` | `figures/fig4_async_arrival_and_frontier.pptx`, `figures/scripts/build_pptx_figs.py` |
| Fig. 5 & Tables 2–3 (GUM budget, risk partition, calibration) | `data/single_bay_metrology.json` | `code/perception_clearing/meas_perception.py`, `metrology.py`, `figures/scripts/build_data_figs.py` |
| Fig. 6 & Tables 4–5 (Sensitivity sweeps, ablation, Dep-DAG) | `data/single_bay_metrology.json` | `code/perception_clearing/dag.py`, `staged_planner.py`, `figures/scripts/build_data_figs.py` |
| Fig. 7 & Tables 6–7 (Complementarity, scaling, leases) | `data/fleet_async_scaling.json` | `code/fleet_async/fleet_core/pipe.py`, `radio.py`, `figures/scripts/build_data_figs.py` |
| Fig. 8 & Table 8 (Three-fleet compound matrix) | `data/compound_stress_3fleet.json` | `code/compound_stress/matrix.py`, `figures/scripts/build_data_figs.py` |
| Propositions 1, 4, 5; Theorems 2–3; Corollaries 2.1, 3.1 | `theory/formal_proofs.md`, `supplementary/online_supplement.pdf` | `theory/verify_theory.py` |

---

## 4. Regenerating Vector Data Figures

To redraw Figures 5–8 directly from the released JSON datasets in `data/`:

```bash
python3 figures/scripts/build_data_figs.py
```

The editable PowerPoint sources (`figures/graphical_abstract.pptx`, `figures/fig2_system_architecture.pptx`, `figures/fig4_async_arrival_and_frontier.pptx`) can be opened directly in Microsoft PowerPoint or LibreOffice Impress, or regenerated via `python3 figures/scripts/build_pptx_figs.py` (requires LibreOffice for PDF export). The 3D shelf renders for Figures 1 and 3 require Blender ($\ge 4.0$) via `figures/scripts/render_blender_scenes.py`.
