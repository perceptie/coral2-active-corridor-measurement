# Reproducing the analysis

Start at the repository root. Use a fresh environment. For the archived checks install NumPy and SymPy as shown in the [README](../README.md). For plots add Matplotlib and Pillow. For a full development environment use `python -m pip install -r requirements.txt`. The optional controller sample is separate and also requires a C++17 compiler for the team studies. See [runtime](RUNTIME.md) for exact comparisons with the archive.

## Check the reports

[verify_numbers.py](verify_numbers.py) regenerates the numeric summary from four JSON files and checks the underlying contrasts, including the link from the combined design to the fleet file. The price audit tests the common maximizers and recomputes all price swaps. The [single-precision sensitivity data](price_float32.json.gz) are the second numerical evaluation of the same development paths. They add no observations to the statistical sample.

```sh
python verify_artifact.py
python supplementary/verify_numbers.py --check
python supplementary/audit_pairs.py --check
python supplementary/audit_diagnostics.py
python figures/scripts/tables.py
diff -u supplementary/paths.csv build/paths.csv
diff -u supplementary/classes.csv build/classes.csv
diff -u supplementary/registration.csv build/registration.csv
```

The first command includes all three audits. It verifies the SHA-256 list before testing archived statistics, redoing the pair audit and running the theory code in a temporary directory. The five examples and finite checks complement the analytical [proofs](../theory/formal_proofs.md). Run `python theory/verify_theory.py` only to replace the checked-in report with a report for your local environment.

The [audit source](audit_pairs.py) specifies the estimands, block keys, tests, resampling and seeds. Use `--write` instead of `--check` only to replace [paired_results.csv](paired_results.csv). Read every row as left minus right. The paired audit uses episode arrays. In the fleet file, the reference to averaging weights in `inference.confidence` means averaging outcomes across checkpoints within each environment seed. Each checkpoint is evaluated separately. Summary statistics in the plotting and table code also use archived aggregations. The three datasets have 59,170 records in total. Triplets, repeated policies, weight sets and shared environments introduce dependence. The 301 camera-price probes concern fixed development beliefs.

[Position histories](positions.csv) are a projection of the original Full evaluation records in view-resolvable bays with clearing enabled. The first accepted estimate has signed horizontal errors dx and dy in mm. First guarded indicates that consensus was active at that fit. Empty first closure and clear reason fields denote no such event. The verifier joins the histories to all 1,400 corresponding public rows, checks radial errors and outcomes and reproduces the budget-triggered push counts. Each scene hash is shared across its 14 sensor settings.

The [first-view counts](registration.csv) retain the observation cost of registration. The last two columns of [paths.csv](paths.csv) partition recoveries by whether a push took place. A missing radius is shown as two dashes.

The [table script](../figures/scripts/tables.py) writes LaTeX rows to `build/`. The article uses budget, joint, arms, scale, radio and matrix. The supplement uses scan, blind, operating, cal and exposure1 through exposure3. Its distributed inputs are beside [online_supplement.tex](online_supplement.tex). To rebuild without changing tracked output, copy those TeX files to a temporary folder and run pdfLaTeX twice there.

## Recompute measurement and timing diagnostics

[The diagnostic audit](audit_diagnostics.py) reconstructs the statistics behind Tables 2, 6 and S4 independently of the table generator. It uses two additional files projected from the archived calibration, probe and scheduler records. These are inputs from the same simulation runs.

* [Registration inputs](registration_inputs.json.gz) is compressed JSON. Each row begins with sensor condition, scene seed and bay class. Calibration rows add the policy and two signed errors in mm. Evaluation rows add the policy, projected depth variance in squared mm and 13 one-camera proposals in mm, with missing proposals encoded as null. Only V and B contribute to the dispersion calculation. The fixed probes record camera, trial count, hits, eligible trials and eligible hits per frame. Online rows retain the trial tuples with the observation index, opportunities, hits and whether a guarded lock was already present.
* [Scheduler calls](scheduler_calls.json.gz) is a compressed JSON array with one row per recorded episode in the two Table 6 methods. Each row contains the system size, method, environment seed, weight seed (zero for PipeMatch) and an array of measured call durations in nanoseconds. Pool these arrays before computing the percentile. New timings depend on the host and load.

## Rebuild nine figures

The [figure scripts](../figures/scripts/) read `data/` and write `build/` by default. Override with `CORAL_DATA` and `CORAL_BUILD`. Use Blender 5.2, LibreOffice with `soffice` on PATH, Poppler with `pdftoppm`, and Times New Roman for the reference typography. The PowerPoint writer uses the native shape backend at [CVPR-Figure revision 8adb0d6](https://github.com/ChizkiyahuOhayon/CVPR-Figure/tree/8adb0d6b881ed0c8643657ccd1b2f43258d4a3d1).

```sh
python figures/scripts/draw.py
blender -b --factory-startup --python-exit-code 1 -P figures/scripts/render_shelves.py
python figures/scripts/draw.py --plates
git clone https://github.com/ChizkiyahuOhayon/CVPR-Figure.git build/CVPR-Figure
git -C build/CVPR-Figure checkout 8adb0d6b881ed0c8643657ccd1b2f43258d4a3d1
PYTHONPATH="$PWD/build/CVPR-Figure/scripts" python figures/scripts/diagrams.py
```

The chart command makes Figures 3, 4, 7 and 8. The shelf renderings feed Figures 1 and 5 and the graphical abstract. They use evaluator geometry solely for interpretation. The depth and class images come from recorded observations. The last command writes the graphical abstract and Figures 2 and 6 as editable single-slide PowerPoint files and exports PDFs. When moving shapes in PowerPoint, check line endpoints. Rendering, fonts and PDF metadata can vary by system. The archived PDF files are the layout references.
