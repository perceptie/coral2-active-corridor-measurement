# Reproducing the analysis and figures

*Evaluating target localisation by grasp-corridor feasibility in occluded shelf retrieval*

[Software and data 3.1.0](../CITATION.cff) retain the CORAL-2.0 controller and the 3.0.0 simulation records. Start here to check the measurements and reconstruct the tables and figures. For fresh decisions, raw simulation output or a new CPU evaluation, see [Running the simulations](RUNTIME.md).

## Check the archive

Run the commands from the repository root in a fresh CPython 3.11 or 3.12 environment with assertions enabled. The archive check used CPython 3.12.14 with the following two packages.

```sh
python -m pip install numpy==1.26.4 sympy==1.13.1
python -B verify_artifact.py
```

[The verifier](../verify_artifact.py) checks [SHA256SUMS](../SHA256SUMS) first. It reads the five [data files](../data/), checks the position histories and runs the audits below. It regenerates table rows and runs the five symbolic and finite-model checks in temporary storage. A successful run ends with `ALL ARTIFACT CHECKS PASSED.` It needs no compiler, graphics software or new controller run. The [theory checks](../theory/verify_theory.py) complement the [analytical proofs](../theory/formal_proofs.md). Running that script directly replaces its adjacent report.

To investigate one part, run the corresponding command alone.

```sh
python -B supplementary/verify_numbers.py --check
python -B supplementary/audit_pairs.py --check
python -B supplementary/audit_diagnostics.py
python -B supplementary/audit_article.py --include-geometry
python -B supplementary/audit_actions.py
```

| Check | Inputs and scope |
|---|---|
| [Numerical summary](verify_numbers.py) | Rebuilds [verified_numbers.json](../data/verified_numbers.json) from the other four JSON files and verifies the link between the joint and fleet studies. |
| [Paired comparisons](audit_pairs.py) | Reconstructs [1,919 contrasts](paired_results.csv) from episode arrays and development beliefs, checks the price swaps and compares all 855 joint tests in 95 Holm families with the stored results. |
| [Measurement and timing](audit_diagnostics.py) | Recalculates 21 diagnostic radii, 48 evidence counts and pooled scheduler times for Tables 2, S8 and S11. |
| [Examples and tables](audit_article.py) | Checks the recorded views, clearing sequence, cohort definitions, repeated fleet configurations and generated tables. `--include-geometry` also recalculates the seven files described below. |
| [Action histories](audit_actions.py) | Joins [1,300 histories](action_budget.csv) to the single-bay index by sensor, class, policy and seed. The [178-episode check](RUNTIME.md#check-selected-decisions) additionally runs Full online. |

The 59,170 executions include repeated environments, methods and checkpoints. The 301 beliefs come from six development episodes. Read paired differences as `lhs` minus `rhs`. The fleet audit averages outcomes across checkpoints within each environment seed before pairing. Each checkpoint runs separately. The crossed intervals in Figure 6b also resample weights. [The supplement](online_supplement.pdf) gives the pairing and resampling rules in Section S4.1.

## Reconstruct the first-fit tests

[positions.csv](positions.csv) records Full's first accepted centre in each of 100 view-resolvable bays (V) under 14 sensor settings with clearing enabled. Join on `seed` and `sensor`. The signed horizontal errors are in mm. `first_guarded` records whether the fit used the guard. Blank `first_closed` and `clear_reasons` fields indicate no such event.

```sh
mkdir -p build/audit
python -B supplementary/radial_audit.py --input supplementary --output build/audit
python -B supplementary/geometry_audit.py --input supplementary --output build/audit
```

Both scripts read `positions.csv` from the input directory and `single_bay_metrology.json` from the adjacent `data/` directory. Without `--output` they compare against files in the input directory. With it they replace any summaries of the same name in the specified directory. Create that directory first and keep the archive intact.

- [Ordering](radial_audit.py) groups equal radii, counts reversals [by bay](radial_by_bay.csv) and computes [minimum classification errors](radial_counts.json) on the same labelled observations. Of 96 bays with both outcomes, 10 retain a path at a larger error while losing all paths at a smaller one. The fitted cutoffs describe this sample.
- [Geometry](geometry_audit.py) checks each scene hash and grid point, then evaluates the 48 library entries at each first fit. [Capture and feasibility masks](geometry_by_fit.csv) cover 67,200 entries. [Counts by condition](geometry_counts.csv) distinguish failure to capture from collision on every capturing path. [Library overlap](library_by_fit.csv) compares feasible entries at the true and estimated centres. Read bit masks as strings, with index 0 on the left.
- For errors strictly below 6 mm the same script reverses the signed displacement at fixed length, without snapping the reflected point to the grid. [Paired masks](reflection_by_fit.csv) and [counts](reflection_counts.csv) show a change in feasibility for 191 of 998 pairs, or 94 of 369 after deduplicating signed vectors within bay. These post hoc probes use evaluator geometry only. They contribute no observations to the controller.

## Interpret the diagnostic inputs

[Registration inputs](registration_inputs.json.gz) contain compressed JSON arrays keyed by sensor, scene seed and class. Calibration rows add policy and signed errors in mm. Evaluation rows add policy, projected depth variance in mm² and 13 one-camera proposals in mm. Missing proposals are `null`. Only V and blocked (B) bays contribute to the dispersion term. Fixed probes record camera, trials, hits, eligible trials and eligible hits. Online tuples give the observation index, trials, hits and whether a guarded lock was already present.

[Scheduler calls](scheduler_calls.json.gz) contain 1,500 rows with system size, method, environment seed, weight seed (zero for PipeMatch) and durations in nanoseconds. Pool individual calls within size and method before computing the mean and 95th percentile. The [runtime guide](RUNTIME.md#interpret-the-clocks) explains the timing boundaries. The [single-precision price data](price_float32.json.gz) evaluate the same development paths under a different projection.

## Generate the tables and CSV files

[The table generator](../figures/scripts/tables.py) reads the archived audits by default. To use the tests rebuilt above, prefix the first command with `CORAL_AUDIT="$PWD/build/audit"`. The example assumes the default input and output directories.

```sh
python -B figures/scripts/tables.py
for name in registration paths classes followup
do
    diff -u "supplementary/$name.csv" "build/$name.csv" || exit 1
done
```

The generator writes **20 LaTeX table bodies** to `build/`. The filenames below follow the printed order. Table 1 (simulation design) and Table S10 (team composition) are typeset directly in the text. The archive check counts all 20 generated bodies and compares the 13 distributed supplement bodies and four CSVs byte for byte. The seven main-text bodies are generated locally.

| Tables | Row files in order |
|---|---|
| 2–5 | `budget.tex`, `joint.tex`, `arms.tex`, `latetests.tex` |
| 6–8 | `chains.tex`, `radio.tex`, `matrix.tex` |
| S1–S3 | [geometry.tex](geometry.tex), [ordering.tex](ordering.tex), [retention.tex](retention.tex) |
| S4–S6 | [scan.tex](scan.tex), [blind.tex](blind.tex), [alternatives.tex](alternatives.tex) |
| S7–S9 | [operating.tex](operating.tex), [cal.tex](cal.tex), [noclear.tex](noclear.tex) |
| S11–S14 | [scale.tex](scale.tex), [exposure1.tex](exposure1.tex), [exposure2.tex](exposure2.tex), [exposure3.tex](exposure3.tex) |

[registration.csv](registration.csv) counts bays by the observation number of the first fit, with zero for a missing fit. [paths.csv](paths.csv) separates recoveries with and without a push and uses `--` for an unavailable radius. [classes.csv](classes.csv) splits Full's wins and losses against Robust by bay class. [followup.csv](followup.csv) links first-fit outcomes to retrieval and push use under all 14 settings.

To compile [the supplement source](online_supplement.tex) with the generated rows, use pdfLaTeX with `geometry`, `amsmath`, `newtxtext`, `newtxmath`, `booktabs`, `microtype` and `hyperref`. The reference build used TeX Live 2026.

```sh
cp supplementary/online_supplement.tex build/
(
    cd build || exit 1
    pdflatex -halt-on-error online_supplement.tex &&
    pdflatex -halt-on-error online_supplement.tex
)
```

## Rebuild the eight figures and graphical abstract

Use NumPy 1.26.4 and add Matplotlib and Pillow. The reference build used Matplotlib 3.11.2, Pillow 13.0.0, Blender 5.2.2 with Cycles on CPU, LibreOffice 26.8.3.1, Poppler 26.10.0 and Times New Roman. Put `blender`, `soffice`, `pdftoppm` and `git` on `PATH`. The PowerPoint writer calls the native drawing backend of CVPR-Figure at the pinned commit below. Clone it once into a new directory.

```sh
python -m pip install matplotlib==3.11.2 pillow==13.0.0
mkdir -p build
git clone https://github.com/ChizkiyahuOhayon/CVPR-Figure.git build/CVPR-Figure
git -C build/CVPR-Figure checkout --detach 8adb0d6b881ed0c8643657ccd1b2f43258d4a3d1
python -B figures/scripts/draw.py
blender -b --factory-startup --python-exit-code 1 -P figures/scripts/render_shelves.py
python -B figures/scripts/draw.py --plates
PYTHONPATH="$PWD/build/CVPR-Figure/scripts" python -B figures/scripts/diagrams.py
```

| Step | Products |
|---|---|
| [Statistical plots](../figures/scripts/draw.py) | [3. Registration](../figures/fig3_registration.pdf), [4. Recovery](../figures/fig4_recovery.pdf), [6. Fleet](../figures/fig6_fleet.pdf), [8. Joint costs](../figures/fig8_cost.pdf) |
| [Blender](../figures/scripts/render_shelves.py) | Seven cutaways in `build/renders/` from [recorded scene geometry](../data/exact_trajectories.json). Leave `CORAL_PLATE` unset to render all seven. The default is 24 samples. |
| `draw.py --plates` | Writes depth and label images from recorded observations to `build/sensors/` and combines them with the cutaways for [1. Divergence](../figures/fig1_divergence.pdf) and [5. Clearance](../figures/fig5_clearance.pdf). |
| [Editable diagrams](../figures/scripts/diagrams.py) | [2. Measurement](../figures/fig2_measurement.pptx), [7. Admission](../figures/fig7_admission.pptx) and the [graphical abstract](../figures/graphical_abstract.pptx), each as one PowerPoint slide, a PDF and a PNG. Run this last because it reads both image directories. |

Text and drawing shapes are editable. The camera images and rendered backgrounds remain raster images. Check arrow endpoints after moving shapes. The [figure PDFs](../figures/) and [graphical abstract PNG](../figures/graphical_abstract.png) provide layout references. Fonts, rendering and metadata can vary across systems.

`CORAL_DATA` selects the JSON directory, `CORAL_AUDIT` the geometric and ordering summaries, and `CORAL_BUILD` the output directory. The scripts also read `positions.csv` and `paired_results.csv` from `supplementary/` beside the selected `data/` directory. Figure 2 needs `code/simulator/` beside it. Keep these inputs together when [analysing a new run](RUNTIME.md#derive-new-files-without-changing-the-run).
