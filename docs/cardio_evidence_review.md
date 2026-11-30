# CAD evidence review implementation and reproduction

This increment audits previously frozen predictions; it changes no ranking engine or
mechanism solver. The screening protocol records that source discovery and previous
development labels were already exposed. It is not a preregistered or blind test.

Current run: `review_20261027_v1`.

The first stage preserves both original top-100 lists and screens their union using
stable clamped modules, their stable cores, actual support paths and positive excess
over matched HPO controls. The second stage distinguishes publication reuse for the
two-channel and three-channel methods. No unlabelled gene or unassayed candidate is
made a disease-negative label. Public functional data do not become an independent
CAD causal-gene truth set.

## Existing completed run

Read `outputs/cardio_evidence_review/review_20261027_v1/REPORT_zh.md` and
`候选筛选总表.csv`. Machine-readable tables are under the corresponding
`data/processed/cardio_evidence_review` folder. Originals and request receipts are
under `data/raw/cardio_evidence_review`. Errors and unresolved identifiers are retained.

Read-only verification:

```powershell
.venv/python.exe scripts/verify_cardio_evidence_review.py
.venv/python.exe scripts/verify_cardio_fusion.py
.venv/python.exe -m pytest -q -p no:cacheprovider
```

## Reproducing in a new run

The existing run refuses overwrite after screening freeze. Create a copy of the
configuration with fresh output, processed and raw directories. Both finalization
scripts use the named default config; in a separate checkout the copy can become the
default configuration before freezing. Never edit a historical frozen config or file.

The acquisition and execution order is:

```powershell
.venv/python.exe scripts/fetch_cardio_review_sources.py
.venv/python.exe scripts/fetch_cardio_review_supplements.py
.venv/python.exe scripts/run_cardio_evidence_review.py
.venv/python.exe scripts/finalize_cardio_evidence_review.py --prepare
.venv/python.exe scripts/finalize_cardio_evidence_review.py
.venv/python.exe scripts/verify_cardio_evidence_review.py
```

The supplemental acquisition utility preserves the exact bounded public URLs used
for the two XML-discovered attachments in this run. API failure is recorded as
unavailable evidence. Neither credentials nor institutional access were used.

The parser uses cached XLSX cell values and never modifies the source workbook.
Program identifiers and pipe-separated FDR values must align one to one. Multitarget
perturbations do not contribute a single-gene significant-program attribution.
Current official human gene symbols are mapped exactly, with no case-based mouse to
human conversion or speculative alias resolution. PPI FALSE values describe assay
noninteraction only. Pair overlap with the existing graph is recorded but cannot
establish publication or pretrained-source independence.

The three selected sources cover endothelial perturbations, vascular-cell IP-MS and
SMC trajectories. The 2026 article's MVP-derived SPrediXcan table is genetic context,
not a new GTEx or cohort validation. Independent validation records remain zero.

The report's nine-gene shortlist is for mechanism follow-up. It is not a new ranking
and does not establish validated targets. Additional node contribution measurement,
source-disjoint evaluation and real clinical phenotype calibration remain required
to complete the draft's proposed research program.
