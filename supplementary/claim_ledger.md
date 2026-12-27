# Claim ledger

**Evaluating target localisation by grasp-corridor feasibility in occluded shelf retrieval** · CORAL-2.0 · Software and data paper-20261227

A position estimate places the hand. A path test asks whether the motion can succeed. Retrieval requires the specified target to leave the shelf within budget. All three outcomes come from simulation. The [technical supplement](online_supplement.pdf) gives the measurement model, comparison groups and Tables S1–S14.

## Which observations count?

The analyses share 59,170 archived execution records. The same bays and seeds recur across conditions. The geometry, direction, recovery and declaration-time analyses are post hoc.

| Record source | Unit and lookup |
| --- | --- |
| [Single bays](../data/single_bay_metrology.json) | 37,320 episodes in 151 settings. Within `episode_index`, use `columns` to decode `rows_by_stage_sensor_method_protocol`. In `held/3x_depth/full/B`, the final B permits clearing. Filter the separate `regime` field for bay class. |
| [Fleet](../data/fleet_async_scaling.json) | 20,050 records including 150 clock diagnostics. Use `raw` for outcomes by policy weight and environment seed. The 301 camera-price beliefs from six development episodes are separate. |
| [Joint disturbances](../data/compound_stress_3fleet.json) | 1,800 runs. Join `episodes` by workload (`sc`), sensor condition and seed (`ep`) across four arms. All nine settings use seeds 8000000–8000049. |

The [paired audit](audit_pairs.py) reconstructs [1,919 comparisons](paired_results.csv), left minus right. Single-bay comparisons match seed, class and object. For triplets use `p_seed_flip` to swap policies jointly within seed. With one bay per seed use the exact McNemar test. These tests are unadjusted. Fleet and joint studies use exact signed ranks and Holm correction across settings for each outcome and contrast. The 95% bootstrap intervals are pointwise. See Supplement S4.1 for resampling and repeated configurations.

## Does the measured centre preserve a grasp?

**Figures [1](../figures/fig1_divergence.pdf) and [2](../figures/fig2_measurement.pdf), Table 1, Supplement S1–S2.** The evaluation set contains 100 triplets, distinct from 60 calibration and 50 previously examined replication triplets. A noise-free observer can certify a direct grasp from the front in D. The view-resolvable (V) and blocked (B) bays share a frontal image. One extra side view suffices in V. In all 100 B bays the true centre initially admits no path. A single reference push opens a route.

In [trajectory 1900009](../data/exact_trajectories.json), the first of 36 qualifying pairs under fixed 5 × 5 patches, both view-4 estimates have the same signed error of length 2.02 mm. V uses path 3. B-1 has rejected path 3 but still needs evidence on paths 43 and 45. At view 5 both cross the likelihood-ratio threshold and the robot pushes. [The example audit](audit_article.py) replays the observed frames and checks the camera tie and both score histories.

The [online estimator](../code/perception_clearing/meas_perception.py) uses observations and known task information. The controller prioritises views of unknown cells shared by unresolved paths. The [sampled insertion template](../code/simulator/coral/corridor_belief.py) can omit cells near a fingertip. A certificate permits an attempt. The [continuous evaluator](../code/simulator/coral/physics_push_grasp.py) uses full geometry to check capture, insertion, jaw closure, lift and withdrawal with the mug. Access means at least one of the 48 entries passes, including any entry newly feasible at the measured centre.

**[Figure 3](../figures/fig3_registration.pdf), Tables 2–3 and S1–S2.** Join [first positions](positions.csv) to [capture and feasible masks](geometry_by_fit.csv) and [true-centre path overlap](library_by_fit.csv) by `seed,sensor`. Full is CORAL-2.0. Its 1,400 first estimates cover the same 100 V bays under 14 conditions. The field `lock_view` records first acceptance, which may precede a frozen consensus estimate.

| Check | Observation |
| --- | --- |
| [Capture and collision](geometry_counts.csv) | Of 538 losses, 260 fail capture on all paths. In 278 every path capable of capture collides. For this upright mug and hand, error strictly below 6 mm suffices for capture on all 48 entries. Of 998 such estimates, 157 lose every path in 42 bays. |
| [Equal-length reflection](reflection_by_fit.csv) | The [geometry audit](geometry_audit.py) reverses the signed error in the same scene without rounding the reflected point. Access returns in 155 cases and disappears in 36. The [counts](reflection_counts.csv) give 191/998 changes, or 94/369 after counting each signed offset once per bay. Both span 44 bays. Reflections are offline probes. |
| [Recorded errors](radial_by_bay.csv) | In 10 of 96 bays with both outcomes a smaller error loses access while a larger error retains it. Requiring both errors below 6 mm gives 7/38. The [threshold scan](radial_audit.py) finds [169 errors](radial_counts.json) in 1,400 fits even for the best common radial cutoff chosen on these data. |
| [Error components](audit_diagnostics.py) | Under fixed 5 × 5 patches, switching from CORAL-v1 to Full lowers the median from 66.59 to 1.81 mm but raises the 95th percentile from 110.28 to 155.04 mm across 300 bays. The diagnostic radius `U95_mm` uses evaluation data and has no assigned coverage probability. |

## Can a later observation recover the target?

**[Figure 4](../figures/fig4_recovery.pdf), Tables 3–5 and S3–S9.** At [all five depth levels](retention.tex) the consensus controller Robust retains access more often at first fit and Full retrieves more targets. For the timing comparison, filter the episode index to V and read `lock_view` for `full` and `robust`. At triple depth noise Full accepts all 100 V positions at view 1. Robust accepts 89, 10 and 1 at views 2, 3 and 4 respectively.

| Triple depth noise, 100 V bays per policy | Initially retained | Retrieved after loss | Missed after retention | Retrieved |
| --- | ---: | ---: | ---: | ---: |
| Full | 17 | 61 | 2 | 76 |
| Robust | 37 | 1 | 0 | 38 |

Full [recovers](followup.csv) 24/36 capture losses and 37/47 collision losses, 60 of the 61 without pushing. Across all 300 bays Full retrieves 246 and Robust 181. Under the four transient disturbances below, [paired wins and losses](classes.csv) give Robust net gains of 15, 15, 22 and 20 targets respectively, all in B. The two policies differ in fitting, obstruction tests and planning.

**What did waiting cost?** Closure means declaring all remaining approaches blocked before clearing. [No LR](../code/perception_clearing/design.py) (`full_no_lr`) removes only Full's likelihood-ratio requirement. Each row below uses 100 V and 100 B bays per policy. Neither policy falsely declares V blocked in these four conditions. Full still makes 42 budget-triggered pushes in V, with zero retrievals in those episodes.

| Disturbance | Full budget pushes in V | Full declares later in B | Only No LR declares in B | B retrievals, Full minus No LR |
| --- | ---: | ---: | ---: | ---: |
| 5% flips | 14 | 24 | 8 | −7 |
| 10% flips | 14 | 26 | 8 | −8 |
| Variable patches | 8 | 30 | 8 | −12 |
| Fixed 5 × 5 patches | 6 | 18 | 12 | −5 |

The [1,300 action histories](action_budget.csv) include 36 pairs across 17 seeds where only No LR declares blockage. Full pushes after view 12, spends its last view checking the result and stops with 6.8 s left. No LR retrieves 18 of these targets. Under persistent mislabelling Full reports [zero false closures and zero retrievals](paths.csv) in 100 V bays, with nine failed grasps per bay. The [targeted rerun](audit_actions.py) with `--replay` checks Full's decisions in 178 episodes (36 + 42 + 100). In [replication](blind.tex), Full falsely closes 1/50 fixed-patch V bays and later retrieves that target.

Two controls use all three classes. At 5% flips, [raising the threshold](operating.tex) from 20 to 200 lowers Full's retrievals from 246 to 214 out of 300. Under nominal sensing Full retrieves 190/300 [without clearing](noclear.tex) and 270/300 [with clearing](scan.tex).

**What does the bound cover?** The [single-lock argument](../theory/formal_proofs.md) bounds false closure by δ + (1 − δ)α for a fixed initially accessible scene. Here δ is the probability of a lock that loses every path. A first-fit loss rate across bays cannot estimate this quantity. The argument requires no earlier closure, a fixed feasible witness after a retaining lock, predictable trial eligibility and, for the chosen test, a conditional hit probability at most 0.04 on that witness. Full uses α = 0.05. A triggering frame can itself select an update. Of [10,264 monitored path–frame pairs](cal.tex) on feasible V paths, only six offline trials qualified, all in one calibration bay. None qualified online. These data leave the conditional assumption unverified.

## Does planning a second push help?

**[Figure 5](../figures/fig5_clearance.pdf), Table 6, Supplement S2.6 and S4.1.** The [planner](../code/perception_clearing/staged_planner.py) predicts finite displacements. Its [policy](../code/perception_clearing/dag.py) uses a fresh observation to locate the second object. In [chain 2600002](../data/exact_trajectories.json) the boxes move 75.6 and 74.9 mm. The 2.03 mm difference is between stored and updated command points for the second push. Chain 2600000 aborts.

Single (`no_dag`) disables two-stroke search and still permits repeated pushes. In the `chain` records Full retrieves 44/60 and Single 0/60. In the unfiltered `raw` sample Full retrieves 104/150 and Single 108/150. All three discordant outcomes among the 25 bays requiring two reference pushes favour Single. The removal-model optimum assumes obstacles disappear. Simulated pushes leave them on the shelf. Fleet clearing uses one stroke per service.

## When is a service request still current?

**[Figure S1](../figures/fig6_fleet.pdf), Tables S10 and S12.** Average outcomes over the five frozen CORAL-v1 weights within each environment seed before pairing with [PipeMatch](../code/fleet_async/fleet_core/pipe.py). In balanced batches of 18 bays PipeMatch minus v1 gives +0.226 items/min for multi-ability teams and −0.893 with one picker, each over 50 seeds. All five scaling intervals include zero when both weights and environments are resampled. At 36 robots and 96 bays the mean times are 1.43 and 23.84 ms per call. The [421,851 recorded calls](scheduler_calls.json.gz) across sizes have different timer boundaries and counts. Of 150 clock diagnostics, 24 reached the decision cap and supply no final throughput estimate.

The 9-robot, 18-bay scale setting repeats 50 PipeMatch and 250 v1 cases from the main specialist batch, plus 50 Strict radio cases. In the separate [development diagnostic](../code/fleet_async/design.py), swapping prices changes zero camera choices on 301 beliefs with ordered reductions and 33 with the [single-precision projection](price_float32.json.gz). None survives a relative tolerance of 10⁻⁶.

**[Figure 6](../figures/fig7_admission.pdf), Table S11, Supplement S3.3.** A push or grasp start is obsolete if the command version differs from the bay version at admission. In the radio study each protocol has 750 runs. Naive-Async records 541 obsolete starts in 35,698 pushes or grasps. The three lease variants record zero in 101,965 starts. [Local admission](../code/fleet_async/fleet_core/radio.py) under a lease checks the stage and version, takes the lock and starts service in one transition. The guarantee assumes each relevant change receives a version. The three-robot limit applies to direct voluntary revisions of live assignments. Cascades reach eight robots.

**[Figure 7](../figures/fig8_cost.pdf), Tables S13–S16.** The [joint design](../code/compound_stress/matrix.py) crosses original sensing and push selection (B, L) or updated sensing and push selection (P, U) with unguarded admission (B, P) or Balanced leases (L, U). In archive order the keys are `baseline`, `lease_only`, `perc_only`, `unified`. Nominal B and L reran 300 radio cases with the same configurations and matched the shared outcomes. They add no independent replication.

On [replenished shelves](exposure3.tex) each disturbance combines 3 s delay and 15% packet loss with the specified label errors. Each row compares 50 paired runs of 120 s per arm. P and U share sensing and push selection. Balanced limits reassignment and checks arrival, so the throughput difference measures the whole protocol.

| Disturbance | Obsolete / all starts, P → U | Linked events, P → U | All events, P → U | U − P items/min (95% interval) |
| --- | --- | --- | --- | --- |
| 5% flips | 109/3,023 → 0/2,784 | 27 → 0 | 1,121 → 1,039 | −0.82 [−1.10, −0.55] |
| Fixed 5 × 5 patches | 122/3,321 → 0/3,051 | 22 → 0 | 996 → 919 | −0.56 [−0.80, −0.34] |

Starts count push and grasp admissions. Linked events count collisions or instabilities during services admitted under an obsolete version. Events accrue at completion. Under patches, P retrieves 1,042 of 2,122 arrivals and U retrieves 986 of 2,022. The mean of the within-run percentages changes by −0.31 percentage points (adjusted p = 1.00). Each arm contributes 100 team minutes.

Across all nine settings U records zero obsolete starts in 19,930 starts and still incurs 7,264 events. Relative to B, U gains 31.35–47.78 percentage points in retrieval in the six disturbed settings. Under nominal conditions U loses 5.11 points in [specialist batches](exposure1.tex), 0.56 in [multi-ability batches](exposure2.tex) and 1.89 under replenishment. Only the patch condition under replenishment shows a throughput interaction (U − P) − (L − B) at the adjusted 5% level. No retrieval interaction meets this threshold. The joint audit checks 855 tests in 95 families of nine.

## Recheck the evidence

Use the [archive and controller commands](../README.md) for different levels of verification. The [recorded platform comparison](platforms.json) found one single-bay disturbance differing by one binary64 spacing after excluding timings. All retrieval outcomes and 1,800 joint runs agreed. Cross-platform fleet checks cover six runs on one seed. Targeted reruns supply checks on earlier records and add no new experimental units.
