# Stable-module node contribution experiment

The experiment is defined before viewing its new deletion effects. It analyzes
all 45 genes in stable clamped module M005 and all 11 genes in M008, including
genes outside the previous top-100 lists. It refines mechanism interpretation
and does not replace HiPhive, the frozen fusion ranking, propagation or Leiden.

For every gene, remove every incident edge and rebuild all relation and kernel
normalizations. Hold the original positive HPO boundary unchanged. Measure the
raw potential sum over the other genes in its own original module, the other
stable module, and the complete stable-gene union. Exclude the deleted gene
from both before and after sums. Preserve signed effects: negative effects may
arise from network redistribution and are not biological inhibition.

As a normalization diagnostic, also clamp each gene to zero using the fixed
unperturbed kernel, without rebuilding degrees. This is a different mathematical
intervention, recorded separately and not treated as a real biological knockout.

Replay the parent's exact seeded perturbation stream: 20 edge-noise graphs,
20 network subsamples and 10 Leiden seeds. For each of the 50 scenarios, compare
the unablated graph with all 56 node deletions using that same graph and seed.
Reuse unperturbed scores for Leiden-seed-only scenarios, because changing
Leiden randomness cannot change propagation. These ten duplicates must not
inflate signal sign consistency. One HPO cannot support HPO dropout assessment.

Refit Leiden for every deletion. Compare matched modules with the surviving
original gene set, removing the deleted gene from the reference and both found
gene sets so deletion cannot mechanically improve Jaccard. This assesses
retention of the original mechanism, not de novo discovery of an equally good
alternative module. Reapply the parent's per-mode Jaccard threshold 0.60,
core frequency 0.80 and minimum 5 core genes to the surviving reference genes.
Measure graph connectivity on all original module genes and pathways before
and after deletion, counting components containing genes separately from
components consisting only of pathways.

The primary ordering is the relative signed signal drop within each original
module. A candidate is flagged for contribution follow-up only if its base
effect exceeds a conservative numerical bound, it is positive in at least 80%
of each graph perturbation mode, and its surviving module passes the retention
gate. This is an explicitly declared heuristic for model follow-up; it is not a
biological confidence scale or a validated target classification.

All 56 genes, failures, negative effects, numerical indeterminacy, raw per-scenario
endpoints, matched memberships and solver diagnostics are retained. Previously
measured ten-gene union effects are replayed as an implementation check.
The previous nine-candidate shortlist is annotated after measuring all targets.
No exposed development labels or external validation records enter this task.
No clinical, causal or independent accuracy improvement is claimed. This
increment addresses draft paragraphs 115–119 on module stability, node
contribution, prioritization and explanation paths; clinical calibration and
source-disjoint validation remain incomplete.
