"""Independently verify source masks, sparse equations, ranks and exported evidence."""
from __future__ import annotations

import argparse
from collections import defaultdict
import importlib.util
import json
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, diags, load_npz
import yaml

from cardio_mechanism_system.io import configure_logger, file_hash, write_json

ROOT = Path(__file__).resolve().parents[1]
NAMES = ("hpo_hpo", "hpo_gene", "gene_hpo", "gene_gene", "gene_pathway", "pathway_gene", "pathway_pathway")


def read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def hashes(entries: dict[str, str]) -> bool:
    return all(file_hash(Path(path)) == expected for path, expected in entries.items())


def pmids(value: Any) -> set[str]:
    return set(re.findall(r"\bPMID\s*:\s*([0-9]+)\b", str(value), flags=re.I))


def independent_ic(train: set[str], queries: pd.DataFrame, terms: pd.DataFrame, hierarchy: pd.DataFrame) -> pd.Series:
    parents: dict[str, set[str]] = defaultdict(set)
    for row in hierarchy.itertuples(index=False):
        parents[row.child_hpo_id].add(row.parent_hpo_id)
    cache: dict[str, set[str]] = {}
    counts: dict[str, int] = defaultdict(int)
    for disease, group in queries[queries.disease_id.isin(train)].groupby("disease_id"):
        disease_terms: set[str] = set()
        for term in set(group.hpo_id):
            if term not in cache:
                expanded, pending = {term}, [term]
                while pending:
                    node = pending.pop()
                    new = parents.get(node, set()) - expanded
                    expanded.update(new)
                    pending.extend(new)
                cache[term] = expanded
            disease_terms.update(cache[term])
        for term in disease_terms:
            counts[term] += 1
    return pd.Series({term: -np.log((counts.get(term, 0) + 1) / (len(train) + 1)) for term in terms.hpo_id})


def independent_edges(p: pd.DataFrame, g: pd.DataFrame, allowed: set[str], ic: pd.DataFrame,
                      candidate_ids: set[str]) -> pd.DataFrame:
    phenotype = p[p.disease_id.isin(allowed)].groupby(["disease_id", "hpo_id"], as_index=False).frequency_weight.max()
    gene = g[g.disease_id.isin(allowed)][["disease_id", "gene_id"]].drop_duplicates()
    phenotype["phenotype_n"] = phenotype.groupby("disease_id").hpo_id.transform("nunique")
    gene["gene_n"] = gene.groupby("disease_id").gene_id.transform("nunique")
    joined = phenotype.merge(gene, on="disease_id", how="inner")
    joined["contribution"] = joined.frequency_weight * joined.hpo_id.map(ic.set_index("hpo_id").ic) / (joined.phenotype_n * joined.gene_n)
    rebuilt = joined.groupby(["hpo_id", "gene_id"], as_index=False).agg(raw_weight=("contribution", "sum"),
        contributing_disease_ids=("disease_id", lambda values: sorted(set(values))))
    transformed = np.log1p(rebuilt.raw_weight.to_numpy())
    cap = np.percentile(transformed, 99)
    transformed = np.minimum(transformed, cap)
    rebuilt["weight"] = transformed / transformed.max() if transformed.max() else transformed
    return rebuilt[rebuilt.gene_id.isin(candidate_ids)].sort_values(["hpo_id", "gene_id"]).reset_index(drop=True)


def transition(relations: dict[str, csr_matrix], budget: dict[str, Any]) -> csr_matrix:
    weights = [budget["phenotype"]["phenotype_is_a_phenotype"], budget["phenotype"]["phenotype_associated_with_gene"],
        budget["gene"]["gene_associated_with_phenotype"], budget["gene"]["gene_interacts_with_gene"], budget["gene"]["gene_participates_in_pathway"],
        budget["pathway"]["pathway_contains_gene"], budget["pathway"]["pathway_part_of_pathway"]]
    normalized, available = [], np.zeros(next(iter(relations.values())).shape[0])
    for name, weight in zip(NAMES, weights):
        matrix = relations[name]
        sums = np.asarray(matrix.sum(axis=1)).ravel()
        inv = np.divide(1., sums, out=np.zeros_like(sums), where=sums > 0)
        normalized.append((diags(inv) @ matrix, weight, sums > 0))
        available += weight * (sums > 0)
    result = csr_matrix(next(iter(relations.values())).shape)
    for matrix, weight, active in normalized:
        scale = np.divide(weight, available, out=np.zeros_like(available), where=available > 0)
        result += diags(scale * active) @ matrix
    return (result + diags((available == 0).astype(float))).tocsr()


def equations(method: str, scores: np.ndarray, seeds: np.ndarray, matrix: csr_matrix, settings: dict[str, Any]) -> bool:
    values = settings["parameters"]
    if method == "clamped":
        w = (matrix + matrix.T) / 2
        w.setdiag(0)
        w.eliminate_zeros()
        sums = np.asarray(w.sum(axis=1)).ravel()
        kernel = diags(np.divide(1., sums, out=np.zeros_like(sums), where=sums > 0)) @ w
        residual = scores - values["continuation"] * (kernel @ scores)
        residual[seeds > 0] = 0
        return bool(np.max(np.abs(residual)) < 1e-9 and np.allclose(scores[seeds > 0], seeds[seeds > 0], atol=1e-14, rtol=0))
    if method == "rwr":
        residual = scores - values["restart"] * seeds - (1 - values["restart"]) * (matrix.T @ scores)
        return bool(np.max(np.abs(residual)) < 1e-9 and abs(scores.sum() - 1) < 1e-10)
    # Independent Poisson mixture, without expm_multiply.
    t = values["heat_time"]
    power, probability = seeds.copy(), float(np.exp(-t))
    independent = probability * power
    for k in range(1, 100):
        power = matrix.T @ power
        probability *= t / k
        independent += probability * power
        if k > t and probability < 1e-16:
            break
    return bool(np.allclose(scores, independent, atol=1e-12, rtol=1e-10) and abs(scores.sum() - 1) < 1e-10)


def verify() -> dict[str, Any]:
    s = yaml.safe_load((ROOT / "configs/cardio_source_compare.yaml").read_text(encoding="utf-8"))
    config = yaml.safe_load((ROOT / s["baseline_config"]).read_text(encoding="utf-8"))
    out, data = ROOT / s["output"], ROOT / s["processed"]
    protocol, prepared, predicted, analyzed = [read(out / name) for name in ("protocol.json", "preparation_freeze.json", "prediction_freeze.json", "analysis_freeze.json")]
    checks: dict[str, bool] = {
        "protocol_inputs_unchanged": hashes(protocol["input_sha256"]), "calculation_code_unchanged": hashes(protocol["code_sha256"]),
        "prepared_sources_unchanged": hashes(prepared["artifact_sha256"]), "all_predictions_unchanged": hashes(predicted["artifact_sha256"]),
        "checkpoints_unchanged": hashes(predicted["checkpoint_sha256"]), "analysis_unchanged": hashes(analyzed["artifact_sha256"]),
        "freeze_chain_identity": prepared["protocol_sha256"] == file_hash(out / "protocol.json") and predicted["preparation_freeze_sha256"] == file_hash(out / "preparation_freeze.json") and analyzed["prediction_freeze_sha256"] == file_hash(out / "prediction_freeze.json"),
    }
    candidate = pd.read_parquet(data / "candidates.parquet")
    ids = candidate.gene_id.to_numpy()
    checks["65692_unique_human_candidates"] = len(candidate) == 65692 and not candidate.gene_id.duplicated().any() and candidate.tax_id.astype(str).eq("9606").all()
    queries = pd.read_parquet(ROOT / "data/processed/cardiovascular_disease_phenotypes.parquet")
    terms = pd.read_parquet(ROOT / "data/processed/hpo_nodes.parquet")
    hierarchy = pd.read_parquet(ROOT / "data/processed/hpo_edges.parquet")
    assignments = pd.read_parquet(data / "benchmark_assignments.parquet")
    group_inventory = pd.read_parquet(data / "source_group_inventory.parquet").set_index("source_group")
    source_ok = ic_ok = edges_ok = association_ok = split_ok = publication_ok = vector_ok = True
    modules_ok = paths_ok = signals_ok = baseline_ok = True
    source_graphs = 0
    targets = {str(g) for values in pd.read_parquet(data / "original_modules.parquet").gene_ids for g in values}
    for fold in range(5):
        original_dir = ROOT / "data/graphs/evidence_channels" / s["channel_run"] / f"fold_{fold}/human_complete"
        nodes = pd.read_parquet(original_dir / "node_map.parquet")
        base_relations = {name: load_npz(original_dir / ("A_" + name + ".npz")).tocsr() for name in NAMES}
        index = {(row.node_type, row.node_id): int(row.node_index) for row in nodes.itertuples(index=False)}
        gene_nodes = nodes[nodes.node_type.eq("gene")].node_index.to_numpy(int)
        source_dir = ROOT / "data/processed/background_scope" / s["scope_run"] / f"fold_{fold}/all_disease"
        p = pd.read_parquet(source_dir / "phenotype_sources.parquet")
        g = pd.read_parquet(ROOT / "data/processed/evidence_channels" / s["channel_run"] / f"fold_{fold}/gene_sources.parquet")
        allowed = set(pd.read_parquet(source_dir / "allowed_diseases.parquet").disease_id)
        embargo = set(pd.read_parquet(ROOT / f"data/processed/background_expansion/fold_{fold}/embargo.parquet").disease_id)
        split = {name: set((ROOT / f"data/folds/fold_{fold}/{name}_diseases.txt").read_text().split()) for name in ("train", "val", "test")}
        families = {name: set(assignments[assignments.disease_id.isin(values)].disease_family_id) for name, values in split.items()}
        split_ok &= not (split["train"] & (split["val"] | split["test"]) or split["test"] & split["val"] or allowed & embargo)
        split_ok &= not (families["train"] & (families["val"] | families["test"]) or families["test"] & families["val"])
        split_ok &= split["test"] | split["val"] <= embargo
        folders = [data / f"benchmark/fold_{fold}"] + ([data / "case" / name for name in s["source_groups"]] if fold == 0 else [])
        for folder in folders:
            source_graphs += 1
            removed = set(pd.read_parquet(folder / "blocked_sources.parquet").disease_id)
            if folder.parent.name == "benchmark":
                references = set().union(*(pmids(value) for value in queries[queries.disease_id.isin(split["val"] | split["test"])].reference))
                expected_removed = set(p.loc[p.reference.map(lambda value: bool(pmids(value) & references)), "disease_id"])
                publication_ok &= removed == expected_removed
            else:
                source_ok &= removed == set(group_inventory.loc[folder.name, "selected_disease_ids"])
            retained = allowed - removed
            edge = pd.read_parquet(folder / "phenotype_gene_edges.parquet").sort_values(["hpo_id", "gene_id"]).reset_index(drop=True)
            ic = pd.read_parquet(folder / "train_hpo_ic.parquet")
            expected_ic = independent_ic(split["train"] - embargo - removed, queries, terms, hierarchy)
            ic_ok &= np.allclose(ic.ic, expected_ic.loc[ic.hpo_id], atol=1e-14, rtol=0)
            rebuilt = independent_edges(p, g, retained, ic, set(ids))
            edges_ok &= len(rebuilt) == len(edge) and rebuilt[["hpo_id", "gene_id"]].equals(edge[["hpo_id", "gene_id"]])
            edges_ok &= np.allclose(rebuilt.raw_weight, edge.raw_weight, atol=1e-12, rtol=1e-12) and np.allclose(rebuilt.weight, edge.weight, atol=1e-12, rtol=1e-12)
            edges_ok &= all(set(a) == set(b) for a, b in zip(rebuilt.contributing_disease_ids, edge.contributing_disease_ids))
            source_ok &= all(set(values) <= retained and not set(values) & embargo for values in edge.contributing_disease_ids)
            relations = dict(base_relations)
            relations["hpo_gene"] = load_npz(folder / "A_hpo_gene.npz").tocsr()
            relations["gene_hpo"] = load_npz(folder / "A_gene_hpo.npz").tocsr()
            independent_matrix = csr_matrix((edge.weight, ([index[("phenotype", h)] for h in edge.hpo_id],
                [index[("gene", gene)] for gene in edge.gene_id])), shape=relations["hpo_gene"].shape)
            independent_matrix.eliminate_zeros()
            diff = independent_matrix - relations["hpo_gene"]
            association_ok &= (not diff.nnz or np.abs(diff.data).max() < 1e-12) and not (relations["gene_hpo"] - relations["hpo_gene"].T).nnz
            matrix = transition(relations, config["relation_budget"])
            if folder.parent.name == "benchmark":
                vectors = pd.read_parquet(folder / "verification_full_vectors.parquet")
                scores = pd.read_parquet(folder / "scores.parquet").set_index("disease_id")
                vector_ok &= set(scores.index) == split["test"]
                for row in vectors.itertuples(index=False):
                    value, seed = np.asarray(row.potentials), np.asarray(row.seeds)
                    vector_ok &= equations(row.method, value, seed, matrix, s)
                    vector_ok &= np.allclose(scores.loc[row.disease_id, row.method], value[gene_nodes], atol=1e-14, rtol=0)
            else:
                if folder.name == "baseline":
                    difference = relations["hpo_gene"] - base_relations["hpo_gene"]
                    baseline_ok &= not difference.nnz or np.abs(difference.data).max() < 1e-12
                for method in s["methods"]:
                    run = folder / method
                    values = pd.read_parquet(run / "node_potentials.parquet").potential.to_numpy()
                    seed = np.zeros(len(nodes)); seed[index[("phenotype", "HP:0001677")]] = 1.
                    vector_ok &= equations(method, values, seed, matrix, s)
                    if method == "clamped" and folder.name == "baseline":
                        old = pd.read_parquet(ROOT / "outputs/cardio_simplified/simplified_compare_20261026_final/node_potentials.parquet")
                        score_column = "potential" if "potential" in old else "clamped_potential"
                        if score_column not in old:
                            score_column = "score"
                        baseline_ok &= np.allclose(old[score_column], values, atol=1e-9, rtol=0)
                    modules = pd.read_parquet(run / "modules.parquet")
                    matches = pd.read_parquet(run / "stability_matches.parquet")
                    for module in modules.itertuples(index=False):
                        selected = matches[matches.module_id.eq(module.module_id) & matches.effective_perturbation]
                        core = set(module.gene_ids)
                        for mode in ("edge_noise", "network_subsample", "leiden_seed"):
                            subset = selected[selected["mode"].eq(mode)]
                            modules_ok &= len(subset) == (10 if mode == "leiden_seed" else 20)
                            core &= {gene for gene in core if sum(gene in values for values in subset.matched_gene_ids) / len(subset) >= .8}
                            for match in subset.itertuples(index=False):
                                other = set(match.matched_gene_ids)
                                value = len(set(module.gene_ids) & other) / len(set(module.gene_ids) | other) if other else 0.
                                modules_ok &= np.isclose(value, match.matched_gene_jaccard, atol=1e-14, rtol=0)
                        modes = selected.groupby("mode").matched_gene_jaccard.mean()
                        stable = len(core) >= config["modules"]["minimum_genes"] and modes.min() >= .6
                        modules_ok &= set(module.stable_core_gene_ids) == core and module.passes_stability_gate == stable
                    paths = pd.read_parquet(run / "paths.parquet")
                    missing = pd.read_parquet(run / "missing_paths.parquet")
                    paths_ok &= len(paths) + len(missing) == 56 and set(paths.gene_id) | set(missing.gene_id) == targets
                    for row in paths.itertuples(index=False):
                        path = list(row.node_indices)
                        paths_ok &= path[0] == index[("phenotype", "HP:0001677")] and path[-1] == index[("gene", row.gene_id)] and len(path) <= 7
                        paths_ok &= all(matrix[a, b] > 0 for a, b in zip(path, path[1:]))
                        if method == "clamped":
                            paths_ok &= all(values[a] > values[b] for a, b in zip(path, path[1:]))
                    comparisons = pd.read_parquet(run / "original_module_comparison.parquet")
                    original_modules = pd.read_parquet(data / "original_modules.parquet").set_index("module_id")
                    before_vector = pd.read_parquet(data / "case/baseline" / method / "node_potentials.parquet").potential.to_numpy()
                    for row in comparisons.itertuples(index=False):
                        indices = [index[("gene", str(gene))] for gene in original_modules.loc[row.original_module, "gene_ids"]]
                        before, after = float(before_vector[indices].sum()), float(values[indices].sum())
                        signals_ok &= np.allclose([row.raw_signal_before, row.raw_signal_after, row.relative_raw_signal_drop], [before, after, (before - after) / before], atol=1e-12, rtol=1e-12)
        configure_logger().info("stage=source_verification fold=%s source_graphs_checked=%s", fold, source_graphs)
    checks.update({"all_ten_source_graphs_rebuilt_from_assertions": edges_ok and source_graphs == 10,
        "all_source_contributors_excluded_and_groups_complete": source_ok, "all_ten_training_IC_tables_recomputed_independently": ic_ok,
        "all_association_matrices_and_reverse_directions_reconstructed": association_ok, "all_five_disease_family_splits_and_embargoes_valid": split_ok,
        "all_five_explicit_shared_PMID_source_masks_recomputed": publication_ok, "all_30_case_and_15_benchmark_sample_equations_checked": vector_ok,
        "original_case_graph_and_clamped_potentials_reproduced": baseline_ok, "all_15_case_module_stability_gates_recomputed": modules_ok,
        "all_840_case_path_requests_accounted_and_remaining_edges_checked": paths_ok, "all_30_case_original_module_signal_changes_recomputed": signals_ok})
    # Independent positive-only rank evaluation of all 1,353 disease/method records.
    label = pd.read_parquet(data / "evaluation_label_identity_audit.parquet")
    known = {d: set(g.evaluation_gene_id) for d, g in label.groupby("disease_id")}
    metrics = pd.read_parquet(data / "benchmark_metrics.parquet").set_index(["disease_id", "method"])
    positive_diagnostics = pd.read_parquet(data / "positive_gene_diagnostics.parquet").set_index(["disease_id", "method", "gene_id"])
    gene_positions = {gene: position for position, gene in enumerate(ids)}
    numbers = candidate.gene_id.astype("int64").to_numpy()
    metric_ok = tie_ok = vectors_finite = positives_ok = True
    evaluated = 0
    for fold in range(5):
        for row in pd.read_parquet(data / f"benchmark/fold_{fold}/scores.parquet").itertuples(index=False):
            truth = known[row.disease_id]
            mask = np.isin(ids, list(truth))
            for method in s["methods"]:
                values = np.asarray(getattr(row, method))
                vectors_finite &= values.shape == (65692,) and np.isfinite(values).all() and (values >= 0).all()
                order = np.lexsort((numbers, -values))
                positions = np.flatnonzero(mask[order]) + 1
                all_ranks = np.empty(len(ids), dtype=int)
                all_ranks[order] = np.arange(1, len(ids) + 1)
                for gene in truth:
                    diagnostic = positive_diagnostics.loc[(row.disease_id, method, gene)]
                    location = gene_positions.get(gene)
                    positives_ok &= diagnostic.in_candidate_universe == (location is not None)
                    if location is None:
                        positives_ok &= pd.isna(diagnostic["rank"]) and pd.isna(diagnostic.score)
                    else:
                        positives_ok &= diagnostic["rank"] == all_ranks[location] and diagnostic.score == values[location]
                stored = metrics.loc[(row.disease_id, method)]
                expected_mrr = 1. / int(positions[0]) if len(positions) else 0.
                metric_ok &= np.isclose(stored.mrr, expected_mrr, rtol=0, atol=1e-14)
                for cutoff in (20, 100, 500):
                    metric_ok &= np.isclose(stored[f"recall_at_{cutoff}"], int((positions <= cutoff).sum()) / len(truth), atol=1e-14, rtol=0)
                metric_ok &= stored.reference_positives == len(truth) and stored.candidate_positives == int(mask.sum())
                tie_ok &= stored.mrr_exact_tie_pessimistic <= expected_mrr + 1e-14 <= stored.mrr_exact_tie_optimistic + 1e-14
                evaluated += 1
    checks["all_1353_full_human_score_vectors_finite_and_nonnegative"] = vectors_finite and evaluated == 1353
    checks["all_1353_MRR_and_recall_metrics_recomputed_positive_only"] = metric_ok and len(metrics) == 1353
    checks["all_1707_positive_diagnostics_and_missing_ranks_recomputed"] = positives_ok and len(positive_diagnostics) == 1707
    checks["all_exact_tie_MRR_bounds_contain_deterministic_MRR"] = tie_ok
    summary = pd.read_parquet(data / "benchmark_summary.parquet").set_index("method")
    checks["macro_metrics_recomputed_over_all_451_diseases"] = all(np.isclose(summary.loc[method, col], metrics.xs(method, level="method")[col].mean(), atol=1e-14, rtol=0)
        for method in s["methods"] for col in ("recall_at_20", "mrr", "recall_at_100", "recall_at_500"))
    intervals = pd.read_parquet(data / "paired_family_intervals.parquet")
    checks["all_eight_paired_effects_match_disease_differences"] = len(intervals) == 8 and all(
        np.isclose(row.delta, metrics.xs(row.method, level="method")[row.metric].mean() - metrics.xs("rwr", level="method")[row.metric].mean(), atol=1e-14, rtol=0)
        and row.lower <= row.upper and row.exploratory for row in intervals.itertuples(index=False))
    bootstrap_ok = True
    flat = metrics.reset_index()
    for method in ("clamped", "heat"):
        paired = flat[flat.method.eq(method)].merge(flat[flat.method.eq("rwr")], on=["disease_id", "family", "fold"], suffixes=("_new", "_rwr"))
        grouped = [group for _, group in paired.groupby("family")]
        rng = np.random.default_rng(s["seed"])
        draws = rng.integers(0, len(grouped), size=(2000, len(grouped)))
        count = np.array([len(group) for group in grouped])
        for metric in ("recall_at_20", "mrr", "recall_at_100", "recall_at_500"):
            sums = np.array([(group[metric + "_new"] - group[metric + "_rwr"]).sum() for group in grouped])
            boot = sums[draws].sum(axis=1) / count[draws].sum(axis=1)
            limits = np.quantile(boot, [.025, .975])
            row = intervals[intervals.method.eq(method) & intervals.metric.eq(metric)].iloc[0]
            bootstrap_ok &= np.allclose([row.lower, row.upper], limits, atol=1e-14, rtol=0)
    checks["all_eight_family_bootstrap_intervals_recomputed"] = bootstrap_ok
    original_labels = pd.read_parquet(ROOT / "data/processed/cardiovascular_disease_genes.parquet")
    mapping_root = ROOT / "data/processed/cross_species_evidence/cross_species_20261023"
    mapping = pd.read_parquet(mapping_root / "gene_id_decisions.parquet")
    decisions = dict(zip(mapping[mapping.retained].original_gene_id, mapping[mapping.retained].gene_id))
    catalogue = pd.read_parquet(mapping_root / "candidates.parquet")
    decisions.update({gene: gene for gene in catalogue.gene_id})
    expected_ids = [decisions.get(str(gene), "UNRESOLVED:" + str(gene)) for gene in original_labels.gene_id]
    checks["all_evaluation_labels_preserve_frozen_identity_and_unresolved_denominators"] = (
        len(label) == len(original_labels) and label.evaluation_gene_id.tolist() == expected_ids
        and label.disease_id.tolist() == original_labels.disease_id.tolist())
    analysis = read(out / "analysis_summary.json")
    checks["development_exposure_and_zero_independent_validation_explicit"] = (analysis["cohort_previously_exposed"] and analysis["independent_validation_records"] == 0
        and not analysis["default_changed"] and not analysis["biomedical_accuracy_improvement_independently_established"] and not analysis["unlabelled_are_negatives"])
    if (out / "report_freeze.json").exists():
        report_freeze = read(out / "report_freeze.json")
        checks["report_artifacts_frozen"] = (hashes(report_freeze["artifact_sha256"])
            and report_freeze["analysis_freeze_sha256"] == file_hash(out / "analysis_freeze.json")
            and report_freeze["report_code_sha256"] == file_hash(ROOT / "scripts/report_cardio_source_compare.py"))
        visible = pd.read_csv(out / "三算法公开队列比较.csv").set_index("算法")
        names = {"clamped": "固定边界扩散", "rwr": "RWR", "heat": "热核扩散"}
        checks["human_benchmark_numbers_match_all_frozen_macro_metrics"] = len(visible) == 3 and all(
            np.isclose(visible.loc[names[method], column], summary.loc[method, source], atol=1e-14, rtol=0)
            for method in s["methods"] for column, source in (("Recall@20", "recall_at_20"), ("MRR", "mrr"),
                ("Recall@100", "recall_at_100"), ("Recall@500", "recall_at_500")))
        source_visible = pd.read_csv(out / "来源留出清单.csv")
        source_original = pd.read_parquet(data / "source_rebuild_audit.parquet")
        checks["human_source_and_stability_tables_match_original_rows"] = (source_visible.equals(source_original)
            and len(pd.read_csv(out / "十五组机制稳定性比较.csv")) == 15
            and len(pd.read_csv(out / "原两个模块来源敏感性.csv")) == 30
            and len(pd.read_csv(out / "九个候选来源敏感性.csv")) == 135)
        decision = read(out / "decision.json")
        eligible = []
        case = pd.read_parquet(data / "case_algorithm_summary.parquet")
        for method in ("clamped", "heat"):
            subset = intervals[intervals.method.eq(method) & intervals.metric.isin(["recall_at_20", "mrr"])]
            if subset.lower.gt(0).all() and subset.delta.gt(0).all() and int(case[case.method.eq(method) & case.source_group.eq("all_three_sources")].stable_module_count.iloc[0]) > 0:
                eligible.append(method)
        checks["recommendation_uses_predeclared_gate_and_preserves_defaults"] = (
            decision["exploratory_candidate_methods"] == eligible and not decision["default_changed"] and decision["independent_validation_records"] == 0)
    if (out / "completion_manifest.json").exists():
        complete = read(out / "completion_manifest.json")
        checks["complete_code_hashes"] = hashes(complete["code_sha256"])
        checks["complete_artifact_hashes"] = hashes(complete["artifact_sha256"])
    result = {"all_passed": bool(all(checks.values())), "check_count": len(checks),
        "checks": {key: bool(value) for key, value in checks.items()}, "scope": "software_source_isolation_and_computational_correctness_not_independent_biomedical_validation"}
    if not result["all_passed"]:
        raise AssertionError({key: value for key, value in result["checks"].items() if not value})
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result = verify()
    write_json(args.output, result)
    configure_logger().info("stage=source_comparison_verified checks=%s", result["check_count"])


if __name__ == "__main__":
    main()
