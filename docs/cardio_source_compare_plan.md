# Source holdout and fixed algorithm comparison protocol

This incremental experiment follows the exposed entry-dependence results.
All 451 public development diseases and prior algorithm results have been
observed before. A prediction freeze prevents new outcome tuning; it does
not make this a new independent test cohort. No default algorithm changes.

Use the complete frozen 65,692 human candidates, five family splits and
seven relation budgets. Three fixed methods use the same inputs: original
clamped harmonic diffusion (continuation .7), RWR (restart .3), and directed
Markov heat diffusion (time 7/3, matching RWR's expected walk length). Clamped
symmetrization is an explicit part of that method, so operators differ.
There is no local hyperparameter search. Heat is not assumed superior.

Rebuild phenotype–gene weights from individual allowed disease assertions,
not by deleting an aggregated edge with several contributors. Preserve
outside-candidate genes in denominators. Retain other relation matrices and
all nodes. Recompute train IC from the original cardiovascular train queries
after newly blocked train diseases are removed. Verify the unmodified rebuild
against frozen IC and aggregated edges before generating new predictions.

For the coronary case compare baseline, the complete EPHX2/APOA2 source,
the APOB sources, their union, and an extended group. The extended group is
the sources' own MONDO ancestors and descendants; add sources sharing any
explicit PMID or original disease identifier with that set once. Do not take
all descendants of generic ancestors. This is a declared sensitivity scope,
not proof that every equivalent disease or shared publication is removed.
Audit associations on query HPO ancestors/descendants to the original 56
module genes before and after holdout. Other genes can still carry these
terms; no phenotype-source independence claim is allowed.

For each of five source graphs and three methods, save scores and Leiden
modules and replay 20 edge-noise, 20 subsample and 10 Leiden seeds with the
same seed per graph/method. Report all modules, stable modules, comparison
to both original modules, raw signal changes within a method, top-20 overlap,
and actual explanation paths using remaining edges. Path definitions are
method-dependent and not a common accuracy metric. No new biological claim.

For the 451-disease benchmark preserve existing family/disease embargoes.
Additionally remove entire allowed background disease sources sharing an
explicit PMID with validation/test query annotations. Missing publication
metadata is reported, not treated as proof of no overlap. PMID extraction
uses explicit PMID tokens only, not OMIM numeric identifiers. Validation
labels are not used for tuning. All five-fold predictions are frozen before
reading evaluation disease–gene rows in this increment. Reuse frozen human
identifier/history decisions; unresolved labels remain in denominators.
Report macro Recall@20 (primary), MRR, Recall@100/500, support missingness,
exact score-tie MRR bounds and exploratory paired family bootstrap intervals.

No independent CAD labels are approved and no patient measurements exist.
HiPhive/PoPS/L2G scores are not inputs to this comparison; their original
rankings stay frozen. Internal HiPhive knowledge has not been removed.
Reactome/STRING knowledge may overlap evaluation sources and is not audited
at publication level. This benchmark is a source-controlled development
comparison, not clinical or source-independent biomedical validation.

Decision: recommend a later candidate only when primary retrieval and MRR
both improve with family bootstrap lower bounds above zero, with retained
mechanism outputs and source robustness reviewed. This exploratory gate
does not authorize automatic default replacement or a clinical claim.
If no method clears the gate, retain the current ranking and mechanism
defaults, and explicitly report no supported replacement from this run.
