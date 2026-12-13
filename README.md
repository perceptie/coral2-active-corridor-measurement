# From target localisation to grasp feasibility in multi-robot shelf retrieval

**CORAL-2.0** · Software and data **3.1.0** · Zixi Wang and Weimin Wu

If the gripper aims at the measured centre of a mug, can it still take the mug out? In [two simulated bays](figures/fig1_divergence.pdf), the first images are identical. By the fourth view the centre estimates have the same 2.02 mm error in the same direction. One bay permits a direct grasp. In the other, a cylinder blocks a finger.

[![Two bays with the same centre error lead to different actions. On replenished shelves a lease eliminates events linked to obsolete starts at a throughput cost.](figures/graphical_abstract.png)](figures/graphical_abstract.pdf)

We tested 48 paths at each of 1,400 first estimates in 100 initially accessible bays under 14 sensing conditions. Of the 998 estimates strictly within the 6 mm capture tolerance, **157 would have caused a collision on every path**. Reversing the error at fixed length changed access in 191 of the 998 offline tests.

The two controllers switched places between first registration and final retrieval at each of five depth noise levels. At three times the nominal noise, Full preserved a path in 17 bays at first registration and Robust in 37. In the end, Full retrieved 76 mugs and Robust 38.

The [claim ledger](supplementary/claim_ledger.md) traces these recoveries and shows what to check again after a push or when another robot arrives. On replenished shelves we held perception and push planning fixed in 50 paired runs per disturbance. A lease limited reassignment and checked push and grasp requests on arrival. With 3 s delay and 15% packet loss, obsolete starts fell from 109 to zero under 5% label flips and from 122 to zero under fixed patches. Throughput fell by 0.82 and 0.56 items/min, respectively.

## Verify the archive

Run from the repository root in a fresh Python 3.12 environment with assertions enabled.

```sh
python -m pip install numpy==1.26.4 sympy==1.13.1
python -B verify_artifact.py
```

The [verifier](verify_artifact.py) checks file hashes, recomputes grasp feasibility and 1,919 paired comparisons, and runs five mathematical test suites. It uses archived observations. See the [technical supplement](supplementary/online_supplement.pdf) and [analysis guide](supplementary/REPRODUCIBILITY.md) for the tables, figures and underlying records.

## Run the controllers

With the [full dependencies](requirements.txt) and a C++17 compiler, run 178 selected single-bay episodes and a separate sample that includes fleet decisions.

```sh
python -m pip install -r requirements.txt
python -B supplementary/audit_actions.py --replay
python -B smoke_runtime.py --strict
```

The [runtime guide](supplementary/RUNTIME.md) covers the full Linux run and [cross-platform comparisons](supplementary/platforms.json).

## Data history

Version 3.1.0 adds post hoc geometry checks and targeted reruns. It retains the 3.0.0 policies, weights and 59,170 simulation records, plus 301 development beliefs counted separately. All results are simulated. Retrieval requires removal of the specified target.

| Earlier archive | Git commit |
| --- | --- |
| 3.0.0 | [`f2654a0d3bf95730e8769de0fd8827bd18cb2792`](https://github.com/perceptie/coral2-active-corridor-measurement/tree/f2654a0d3bf95730e8769de0fd8827bd18cb2792) |
| V2 | [`15e3d5048900e287484a5c696d72084277d010df`](https://github.com/perceptie/coral2-active-corridor-measurement/tree/15e3d5048900e287484a5c696d72084277d010df) |

[Citation](CITATION.cff) · [MIT licence](LICENSE)
