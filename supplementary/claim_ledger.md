# Linking the claims to observations

Read [the study tables](online_supplement.pdf) with [the paired audit](paired_results.csv). All fractions below use the archive. An execution, an independently sampled setting, an eligible frame, a physical start and a completed item have different denominators.

| Question | Evidence | Interpretation |
| --- | --- | --- |
| Can the frontal view settle the action? | [Figure 1](../figures/fig1_pair.pdf), `exact_trajectories.json`, V and B-1 at seed 1900009 | The first observed arrays agree. In B-1 path 3 is blocked by view four but only view five resolves the last two. |
| Does a smaller centre error preserve a grasp? | [Figure 3](../figures/fig3_tails.pdf), [joined V outcomes](paths.csv), `episode_index` | At double depth noise 57/100 V bays lose all feasible approaches at the first Full fit despite being within the diagnostic radius. At triple noise 63 of 83 failures at first fit end in retrieval. |
| What did zero false closures conceal? | [Position histories](positions.csv) for all 100 evaluation V seeds under 14 conditions, Full with clearing enabled | The four main transient perturbations lead to 11, 11, 8 and 5 budget-triggered pushes. None ends in retrieval. The same shelf seeds recur across conditions. |
| Does the sequential bound apply to every sensor? | [Proofs](../theory/formal_proofs.md), supplement Table S4 | It assumes a fixed feasible witness and a conditional mean bound. Only six clear-path opportunities qualify in the offline probe, all in the same bay. |
| Why does the order of policies change? | [Figure 4](../figures/fig4_classes.pdf), [wins and losses](classes.csv) | Full versus Robust gains 34 V and 21 B retrievals under triple depth noise. All discordant retrievals under four transient label disturbances occur in B. Several components change together. |
| Does a second push matter? | [Figure 5](../figures/fig5_remeasure.pdf), `chained` and unfiltered records | Full versus no dependency search gives 46 versus 0 out of 60 chains and 105 versus 107 out of 150 unfiltered scenes. The geometry-based D/V partition in the latter differs from view certification in matched triplets. |
| Is one dispatch rule always preferable? | [Figure 7](../figures/fig7_dispatch.pdf), `fleet_async_scaling.json` raw main and blind blocks | In balanced batches the PipeMatch minus v1 difference changes from +0.164 to −1.157 items/min when pickers are scarce. Average network weights within environment seed first. |
| What does checking the version buy? | [Figure 8](../figures/fig8_cost.pdf), `MA-Het/Balanced/dynamic`, supplement S5–S7 | Holding updated perception and push selection fixed, adding the lease protocol, including reassignment limits and local admission, removes 34 and 26 obsolete-start-linked events at costs of 0.62 and 0.72 items/min. Other contact events remain. |
| What is the total gain? | [Combined runs](../data/compound_stress_3fleet.json), unified minus baseline | Retrieval fractions improve by 31.65–47.33 percentage points across six degraded settings. Each uses the same 50 seed identifiers. This compares the full packages. |

The historical key `U95_mm` stores a diagnostic radius. The measurand is horizontal centre position. The radial error is a derived quantity. No traceable physical calibration or general collision guarantee follows from these simulations.
