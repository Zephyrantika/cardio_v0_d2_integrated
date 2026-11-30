# Direct phenotype entry dependence: completed diagnostic

Run: `entry_20261027_v1`. Main report:
`outputs/cardio_entry_ablation/entry_20261027_v1/REPORT_zh.md`.

The predeclared intervention removes only the bidirectional association
between HP:0001677 and EPHX2, APOB or APOA2. All genes, other phenotype
associations, interactions and pathways remain. The original normalization,
clamped diffusion and weighted Leiden are refit. Individual, joint M005 and
all-three masks are evaluated in the exact parent's 51 scenarios.

## Findings

| Target | Module | Other-gene signal loss, direct-edge mask | Fixed-kernel edge mask | Prior whole-node deletion |
|---|---|---:|---:|---:|
| EPHX2 | M008 | 97.61% | 97.77% | 99.12% |
| APOB | M005 | 31.82% | 35.71% | 33.53% |
| APOA2 | M005 | 6.16% | 7.71% | 5.93% |

The EPHX2 and APOB node effects strongly depend on their existing phenotype
entries. This is a statement about this model. APOA2's edge/node ratio above
one demonstrates why the algebraic comparison is not a biological fraction.
The joint APOB/APOA2 mask reduces the other 43 M005 gene signals by 50.02%.
Remaining signals can still use other direct and indirect phenotype knowledge.

All effective graph perturbations retain the positive direction for each
single intervention's own module: edge noise 20/20 each, subsampling 19/19
for EPHX2, 16/16 for APOB and 19/19 for APOA2. Already-absent edges are
excluded from these denominators. Leiden repeats evaluate partitions only.

These are descriptive model diagnostics, not independent validation or
evidence of improved precision. Ranking is unchanged. Independent biomedical
validation records remain zero. Clinical continuous phenotypes and the draft's
mechanistic validation requirements remain incomplete.

## Review and frozen artifacts

- 1,020 structural effects, 153 paired whole-node comparisons, 20 fixed-kernel
  effects and all 280 requested explanation paths have explicit source tables.
- Protocol, prediction, analysis, human export and completion hashes preserve
  the calculation and distinguish exposed prior results from new outcomes.
- The final full test log and final verification JSON record the completed
  software and arithmetic checks. They do not measure clinical accuracy.
- Review `REPORT_zh.md`, four human CSVs and the complete processed Parquet
  tables. The delivery is an additive project increment; rerunning requires
  the existing graph and frozen parent experiment.

Verify the existing run with
`.venv/python.exe scripts/verify_cardio_entry_ablation.py`.
No stage overwrites an already frozen run. Subsequent experiments need their
own configuration, run ID and output locations.

Next priority: source-group holdout with ancestor/equivalent phenotype
information audited, followed by source-independent validation. Compare
replacement algorithms only after freezing those splits and evidence rules.
