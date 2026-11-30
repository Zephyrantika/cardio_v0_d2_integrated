# Reproducing the stable-module node contribution analysis

Run ID: `contribution_20261027_v1`.

The original disease-gene ranking and parent mechanism code remain frozen.
New files live under the corresponding `outputs/cardio_node_contribution` and
`data/processed/cardio_node_contribution` directories. The current run uses all
45 M005 genes and all 11 M008 genes, rather than selecting the previous nine
shortlisted genes as the experimental universe.

The experiment protocol is in `docs/cardio_node_contribution_plan.md` and
`configs/cardio_node_contribution.yaml`. Read the explicitly post hoc
interpretation note in `docs/cardio_node_contribution_interpretation.md`: node
contribution and module survival after deleting that node are different
questions. Failure of a survival gate must not be interpreted as low node
importance. Structural deletion and fixed-kernel blocking are also different
mathematical interventions, neither equivalent to a biological knockout.

Read `REPORT_zh.md` and the two Chinese CSV exports in the run output for
results. Parquet tables retain endpoints, memberships, raw and relative signal
changes, numerical error bounds and source connectivity. The complete base
counterfactual vectors allow checking equations for all 56 deletions.

Read-only checks for an existing complete run:

```powershell
.venv/python.exe scripts/verify_cardio_node_contribution.py
.venv/python.exe scripts/verify_cardio_evidence_review.py
.venv/python.exe scripts/verify_cardio_fusion.py
.venv/python.exe -m pytest -q -p no:cacheprovider
```

Execution stages, in a separate checkout with a fresh default run configuration:

```powershell
.venv/python.exe scripts/run_cardio_node_contribution.py prepare
.venv/python.exe scripts/run_cardio_node_contribution.py run
.venv/python.exe scripts/run_cardio_node_contribution.py summarize
.venv/python.exe scripts/report_cardio_node_contribution.py
.venv/python.exe scripts/verify_cardio_node_contribution.py
```

Completed prediction and analysis stages refuse overwrite. During an incomplete
run, existing scenario checkpoints may be reused only after checking every
recorded artifact hash. The run uses SciPy sparse matrices and the established
clamped solver and Leiden partitioning. Every canonical perturbation preserves
reverse and symmetric relations. Each scenario uses the same perturbed graph
and partition seed for unablated and all ablated fits. Changing only the Leiden
seed reuses the full baseline propagation vectors and does not count as an
additional independent graph perturbation.

No new raw biological data, external truth labels, patient measurements or
clinical calibrations are introduced. Previously frozen sources are verified
before use. New code uses the existing graph's disease/family embargo checks.
This is a computational mechanism contribution experiment, not independent
evidence of improved accuracy, causal targets or clinical utility.
