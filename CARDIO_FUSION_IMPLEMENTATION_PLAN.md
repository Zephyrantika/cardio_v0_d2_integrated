# CAD cross-score fusion increment

User authorization: implement the next-step plan on 2026-10-27.

The prior exact-tie adapter cannot improve this frozen case's Recall@20:
the twentieth score is unique and only three development positives lie above
it. A new separate entry therefore permits cross-score equal-weight RRF.
All original HiPhive scores, historical source code and result contracts stay
available; the new workflow's primary output is the declared RRF candidate.
This is a development choice, not an independently validated global default.

1. Freeze config, parent identities and the already-exposed-label status.
2. Implement reusable tie-aware RRF and single-channel comparators. Missing
   evidence contributes no support, without being labelled a true negative.
3. Acquire official precomputed CAD PoPS/L2G when available, preserving raw
   responses, identifiers, versions, study/credible-set lineage, source
   overlap and disease-scope differences. Do not train on ST29 labels.
4. Recompute the two established solvers for the same 100 parent HPO controls
   and save per-gene background scores. Rank diagnostic excess signal and
   distinguish undefined z scores from zero support. Preserve target modules.
5. Compute mechanism paths for leading fused genes; explicitly distinguish
   graph paths, stable-module membership and genetics-only candidates.
6. Freeze all predictions before repeated ST29 evaluation. Keep all 30
   reference symbols, unresolved mappings, single-channel baselines and the
   complete fixed method comparison. No post-hoc weight search or claims
   of independent accuracy, clinical validity or biological causality.
7. Add small synthetic tests, run the entire suite, independently verify
   score arithmetic and artifact identities, document draft alignment and
   deliver the incremental source/results bundle.

RRF changes final prioritization. It does not replace the draft's continuous
phenotype constraints, module stability, node-contribution/path explanations,
clinical calibration or independent external validation requirements.
