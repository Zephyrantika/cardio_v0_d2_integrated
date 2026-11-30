"""Source-specific background qualification and outcome-free null feasibility.

No external validation labels are used to admit data or construct null pools.
Existing development labels remain fixed. New clinical validity assertions are
background evidence under their explicit source contract, never silently
renamed MENDELIAN to pass a different label qualification function.
"""
from __future__ import annotations

from collections import defaultdict, deque
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, diags, load_npz
from scipy.sparse.csgraph import connected_components

from cardio_mechanism_system.io import file_hash, runtime_versions, write_json
from cardio_mechanism_system.next_delivery import relative_files, verify_files
from cardio_mechanism_system.node_calibrated_modules import MATCH_COLUMNS, ROLES
from cardio_mechanism_system.public_background import empirical_upper_p
from cardio_mechanism_system.shared_supervision import ancestor_sets, blocked_diseases, read_mondo_parents, query_metrics
from cardio_mechanism_system.shared_supervision_transfer import preserve_historical_scores
from phenotype_network_v0.data.fold_builder import _compute_train_ic, build_train_phenotype_gene_edges

LOGGER = logging.getLogger(__name__)


def canonical_source_decisions(
    table: pd.DataFrame, *, source: str, kind: str, candidates: set[str],
    hpo_ids: set[str], common_allowed: set[str], forbidden: set[str],
    rooted_diseases: set[str], existing_pairs: set[tuple[str, str]],
) -> pd.DataFrame:
    """Keep every raw decision and audit all source/canonical/scope exclusions."""
    key = "gene_id" if kind == "gene" else "hpo_id"
    result = table.copy().reset_index(drop=True)
    result.insert(0, "resolution_source_row", np.arange(len(result)))
    result["resolution_source"] = source
    result["source_qualification_decision"] = result["decision"].astype(str)
    result["disease_id"] = result.disease_id.fillna("").astype(str)
    result[key] = result[key].fillna("").astype(str)
    result["canonical_valid"] = result.disease_id.str.fullmatch(r"MONDO:\d{7}") & result[key].str.fullmatch(r"[1-9]\d*" if kind == "gene" else r"HP:\d{7}")
    result["source_eligible"] = result.decision.eq("eligible")
    result["candidate_or_hpo_available"] = result[key].isin(candidates if kind == "gene" else hpo_ids)
    result["common_original_five_fold_allowed"] = result.disease_id.isin(common_allowed)
    result["original_query_or_embargo"] = result.disease_id.isin(forbidden)
    result["reliable_mondo_root_path"] = result.disease_id.isin(rooted_diseases)
    result["existing_shared_pair"] = [(d, k) in existing_pairs for d, k in zip(result.disease_id, result[key], strict=True)]
    result["resolution_decision"] = np.select([
        ~result.source_eligible, ~result.canonical_valid, ~result.candidate_or_hpo_available,
        ~result.common_original_five_fold_allowed, result.original_query_or_embargo,
        ~result.reliable_mondo_root_path, result.existing_shared_pair,
    ], ["source_contract_not_eligible", "malformed_or_unresolved_identifier",
        "outside_registered_candidate_or_hpo", "not_in_all_original_five_fold_allowed",
        "original_query_or_embargo", "no_reliable_mondo_root_path", "already_in_shared_input"],
        default="qualified_shared_increment")
    result["qualified_shared_increment"] = result.resolution_decision.eq("qualified_shared_increment")
    return result


def fine_semantic_clusters(
    features: pd.DataFrame, ontology: pd.DataFrame, *, root: str, anchor_depth: int,
    observed_terms: set[str],
) -> pd.DataFrame:
    """Union overlapping fine anchors and exclude target ancestor/descendant terms.

    Whole resulting clusters, including DAG multi-inheritance, stay in one
    role. The broad metabolic family itself is not excluded from the null.
    """
    parents: dict[str, set[str]] = defaultdict(set)
    children: dict[str, set[str]] = defaultdict(set)
    for row in ontology.itertuples(index=False):
        parents[str(row.child_hpo_id)].add(str(row.parent_hpo_id))
        children[str(row.parent_hpo_id)].add(str(row.child_hpo_id))
    depth, pending = {root: 0}, deque([root])
    while pending:
        node = pending.popleft()
        for child in sorted(children[node]):
            if child not in depth:
                depth[child] = depth[node] + 1
                pending.append(child)
    ancestors = ancestor_sets(parents, set(features.hpo_id) | observed_terms)
    anchors = {h for h, d in depth.items() if d == anchor_depth}
    union = {h: h for h in anchors}

    def find(h: str) -> str:
        while union[h] != h:
            union[h] = union[union[h]]
            h = union[h]
        return h

    memberships: dict[str, list[str]] = {}
    for term in sorted(features.hpo_id.astype(str)):
        members = sorted(ancestors.get(term, {term}) & anchors)
        memberships[term] = members
        if members:
            leader = find(members[0])
            for other in members[1:]:
                union[find(other)] = leader
    rows = []
    for row in features.itertuples(index=False):
        term = str(row.hpo_id)
        related = any(term in ancestors.get(t, {t}) or t in ancestors.get(term, {term}) for t in observed_terms)
        members = memberships[term]
        reason = ("outside_conditional_semantic_root" if root not in ancestors.get(term, {term}) else
            "target_equivalent_ancestor_or_descendant" if related else
            "no_fine_anchor" if not members else
            "no_direct_gene_support" if row.direct_gene_degree <= 0 else "eligible_conditional_term")
        rows.append(dict(hpo_id=term, fine_anchor_ids=members,
            fine_cluster=find(members[0]) if members else "", relative_depth=depth.get(term, -1),
            null_qualification_reason=reason))
    return features.merge(pd.DataFrame(rows), on="hpo_id", validate="one_to_one")


def conditional_null_feasibility(
    features: pd.DataFrame, queries: list[dict[str, Any]], *, counts: dict[str, int],
    seed: int, maximum_component_sd: float, minimum_fraction_within: float,
    maximum_median_distance: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Apply fixed fine-cluster roles before evaluating outcome-free matching."""
    result = features.copy()
    sizes = result.loc[result.null_qualification_reason.eq("eligible_conditional_term")].groupby("fine_cluster").size()
    rng = np.random.default_rng(seed)
    tie = {c: float(rng.random()) for c in sorted(sizes.index)}
    assigned, roles = {r: 0 for r in ROLES}, {}
    for cluster in sorted(sizes.index, key=lambda c: (-int(sizes[c]), tie[c], c)):
        role = min(ROLES, key=lambda r: (assigned[r] / counts[r], -counts[r], r))
        roles[cluster] = role
        assigned[role] += int(sizes[cluster])
    result["conditional_role"] = result.fine_cluster.map(roles).fillna("excluded")
    result.loc[~result.null_qualification_reason.eq("eligible_conditional_term"), "conditional_role"] = "excluded"
    columns = [*MATCH_COLUMNS, "log_reachable_gene_count"]
    scale = result[columns].to_numpy(float).std(axis=0)
    scale[scale < 1e-12] = 1.
    index = result.set_index("hpo_id")
    rows, profile_rows = [], []
    for query in queries:
        for role in ROLES:
            allowed = result.loc[result.conditional_role.eq(role)]
            slot_candidates = []
            for term in query["hpo_ids"]:
                target = index.loc[term, columns].to_numpy(float)
                delta = (allowed[columns].to_numpy(float)-target)/scale
                part = allowed[["hpo_id", "fine_cluster"]].copy()
                part["distance"] = np.linalg.norm(delta, axis=1)
                part["maximum_sd"] = np.max(np.abs(delta), axis=1) if len(delta) else np.array([], float)
                slot_candidates.append(part.sort_values(["distance", "hpo_id"], kind="stable"))
            multiplicities: dict[tuple[str, ...], int] = defaultdict(int)
            draws = 0
            # Monte Carlo draws can repeat a profile. Repeated draws are not
            # misreported as independently unique biological profiles.
            for attempt in range(counts[role]*100):
                if draws >= counts[role] or any(part.empty for part in slot_candidates):
                    break
                chosen = []
                for part in slot_candidates:
                    width = min(len(part), max(counts[role], 2*counts[role]))
                    chosen.append(part.iloc[int(rng.integers(width))])
                terms = tuple(str(r.hpo_id) for r in chosen)
                if len(set(terms)) != len(terms):
                    continue
                multiplicities[terms] += 1
                profile_rows.append(dict(query=query["name"], role=role, draw=draws,
                    hpo_ids=list(terms), weights=list(query["weights"]),
                    fine_clusters=[str(r.fine_cluster) for r in chosen],
                    maximum_distance=max(float(r.distance) for r in chosen),
                    maximum_sd=max(float(r.maximum_sd) for r in chosen)))
                draws += 1
            part_rows = [p for p in profile_rows if p["query"] == query["name"] and p["role"] == role]
            within = float(np.mean([p["maximum_sd"] <= maximum_component_sd for p in part_rows])) if part_rows else 0.
            median = float(np.median([p["maximum_distance"] for p in part_rows])) if part_rows else float("inf")
            rows.append(dict(query=query["name"], role=role, requested_profiles=counts[role],
                available_terms=len(allowed), available_fine_clusters=allowed.fine_cluster.nunique(),
                generated_draws=draws, unique_profiles=len(multiplicities), repeated_profiles=draws-len(multiplicities),
                effective_sampled_profile_count=draws*draws/sum(v*v for v in multiplicities.values()) if draws else 0.,
                fraction_within_component_limit=within,
                median_distance=median, passes_matching=bool(draws == counts[role]
                    and within >= minimum_fraction_within and median <= maximum_median_distance),
                outcome_labels_used=False, formal_nulls_run=False))
    return result, pd.DataFrame(profile_rows), pd.DataFrame(rows)


def statistical_power_selfcheck(seed: int) -> pd.DataFrame:
    """Check max-selection empirical tests on injected and absent toy signals."""
    rng = np.random.default_rng(seed)
    null = rng.normal(0., 1., (999, 4, 6)).mean(axis=2)*np.sqrt(6.)
    maximum = null.max(axis=1)
    injected = float((rng.normal(0., 1., 6)+4.).sum()/np.sqrt(6.))
    equal = float(np.median(maximum))
    p_signal, p_empty = empirical_upper_p(injected, maximum), empirical_upper_p(equal, maximum)
    return pd.DataFrame([
        dict(control="injected_local_signal", statistic=injected, p_value=p_signal,
            passed=p_signal <= .05, synthetic_only=True),
        dict(control="uninformative_control", statistic=equal, p_value=p_empty,
            passed=p_empty > .05, synthetic_only=True),
    ])


def semantic_background(
    allowed: set[str], phenotypes: pd.DataFrame, genes: pd.DataFrame,
    hpo_ids: tuple[str, ...], candidate_ids: np.ndarray, hpo_parents: dict[str, set[str]],
) -> tuple[csr_matrix, csr_matrix, np.ndarray, dict[str, set[str]]]:
    """Build the fixed max-donor semantic rule without any label reclassification."""
    phenotype_sets = {str(d): set(t.hpo_id.astype(str)) for d, t in phenotypes.groupby("disease_id")}
    gene_sets = {str(d): set(t.gene_id.astype(str)) for d, t in genes.groupby("disease_id")}
    lookup = {h: i for i, h in enumerate(hpo_ids)}
    gene_lookup = {str(g): i for i, g in enumerate(candidate_ids)}
    ancestors = ancestor_sets(hpo_parents, hpo_ids)
    ic = _compute_train_ic(allowed, phenotype_sets, hpo_ids, hpo_parents).ic.to_numpy(float)
    rows, cols, gr, gc = [], [], [], []
    for index, disease in enumerate(sorted(allowed)):
        expanded = {a for h in phenotype_sets.get(disease, set()) for a in ancestors.get(h, {h}) if a in lookup}
        rows.extend([index]*len(expanded))
        cols.extend(lookup[h] for h in sorted(expanded))
        valid = sorted(g for g in gene_sets.get(disease, set()) if g in gene_lookup)
        gr.extend([index]*len(valid))
        gc.extend(gene_lookup[g] for g in valid)
    matrix = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(allowed), len(hpo_ids))).multiply(ic).tocsr()
    norms = np.sqrt(np.asarray(matrix.multiply(matrix).sum(axis=1)).ravel())
    matrix = (diags(np.divide(1., norms, out=np.zeros_like(norms), where=norms > 0))@matrix).tocsr()
    relation = csr_matrix((np.ones(len(gr)), (gr, gc)), shape=(len(allowed), len(candidate_ids)))
    return matrix, relation, ic, ancestors


def semantic_query_scores(
    query: set[str], background: tuple[csr_matrix, csr_matrix, np.ndarray, dict[str, set[str]]],
    hpo_ids: tuple[str, ...],
) -> np.ndarray:
    """Reproduce fixed IC-weighted ancestor cosine and maximal donor support."""
    matrix, relation, ic, ancestors = background
    lookup = {h: i for i, h in enumerate(hpo_ids)}
    terms = {a for h in query for a in ancestors.get(h, {h}) if a in lookup}
    q = np.zeros(len(hpo_ids))
    ix = [lookup[h] for h in sorted(terms)]
    q[ix] = ic[ix]
    norm = float(np.linalg.norm(q))
    if norm:
        q /= norm
    similarity = np.asarray(matrix@q).ravel()
    donors = relation.tocoo(copy=False)
    scores = np.zeros(relation.shape[1])
    np.maximum.at(scores, donors.col, similarity[donors.row])
    return np.clip(scores, 0., 1.)


class QualificationCycle:
    """Seal a finite qualification run without modifying historical assets."""

    def __init__(self, root: Path, config: Path) -> None:
        self.root, self.config_path = root.resolve(), config.resolve()
        self.c = json.loads(config.read_text(encoding="utf-8"))
        self.proc, self.out = [self.root/self.c[k] for k in ("processed", "output")]
        for p in (self.proc, self.out):
            if not p.resolve().is_relative_to(self.root) or p.resolve().is_relative_to(self.root/"data/raw"):
                raise ValueError("New outputs must remain in the project and outside raw")
            p.mkdir(parents=True, exist_ok=True)
        self.counts: list[dict[str, Any]] = []

    def save(self, name: str, frame: pd.DataFrame) -> Path:
        path = self.proc/(name+".parquet")
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path, index=False)
        return path

    def input_paths(self) -> list[Path]:
        paths = [self.config_path, Path(__file__).resolve(), self.root/"scripts/run_cardio_evidence_resolution_qualification.py",
            self.root/"tests/cardio_system/test_evidence_resolution_qualification.py", self.root/"AGENTS.md",
            self.root/"docs/cardio_evidence_resolution_qualification_protocol_20261124.md",
            self.root/self.c["plan"], self.root/self.c["protocol"], self.root/self.c["mondo"],
            self.root/self.c["hpo_edges"], self.root/self.c["feature_reference"], self.root/self.c["mouse"],
            self.root/self.c["functional_sources"], self.root/"src/cardio_mechanism_system/shared_supervision.py",
            self.root/"src/phenotype_network_v0/data/fold_builder.py"]
        paths += [self.root/spec["path"] for spec in self.c["sources"]]
        paths += [self.root/self.c["shared"]/name for name in ("shared_genes.parquet", "shared_phenotypes.parquet")]
        paths += [self.root/self.c["reference"]/name for name in ("family_assignments.parquet", "qualified_positive_pairs.parquet", "label_qualification.parquet", "donor_role_audit.parquet", "per_disease_metrics.parquet", "retrospective_metrics.parquet")]
        paths += [self.root/"data/folds/candidate_gene_universe.parquet",
            self.root/"data/processed/cardiovascular_disease_genes.parquet",
            self.root/"data/processed/cardiovascular_disease_phenotypes.parquet"]
        for outer in range(3):
            paths += [self.root/self.c["reference"]/f"outer_{outer}/validation_background/{name}.parquet"
                for name in ("allowed_diseases", "phenotype_gene_edges")]
        paths += [self.root/self.c["graph"]/name for name in ("node_map.parquet", "A_hpo_gene.npz", "A_gene_gene.npz", "A_gene_pathway.npz", "A_pathway_gene.npz")]
        for fold in range(5):
            paths += [self.root/f"data/processed/background_scope/scope_20261022_final/fold_{fold}/all_disease/allowed_diseases.parquet",
                      self.root/f"data/processed/background_expansion/fold_{fold}/embargo.parquet"]
        paths += [self.root/"data/folds/disease_fold_assignments.parquet"]
        return sorted(set(paths))

    def freeze(self) -> None:
        path = self.out/"input_freeze.json"
        if path.exists():
            self.inputs = json.loads(path.read_text(encoding="utf-8"))["inputs"]
            verify_files(self.root, self.inputs)
        else:
            self.inputs = relative_files(self.root, self.input_paths())
            write_json(path, dict(inputs=self.inputs, qualification_before_results=True,
                biological_outcome_labels_used=False, gate=self.c["pool"],
                source_contracts=self.c["sources"], created_utc=datetime.now(timezone.utc).isoformat()))

    def complete(self, stage: str, details: dict[str, Any]) -> None:
        self.freeze()
        paths = [p for p in self.proc.rglob("*") if p.is_file()]
        write_json(self.out/(stage+"_complete.json"), dict(inputs=self.inputs,
            outputs=relative_files(self.root, paths), details=details))

    def done(self, stage: str) -> bool:
        path = self.out/(stage+"_complete.json")
        if not path.exists():
            return False
        value = json.loads(path.read_text(encoding="utf-8"))
        verify_files(self.root, value["inputs"])
        verify_files(self.root, value["outputs"])
        return True

    def sources(self) -> None:
        if self.done("sources"):
            return
        shared = self.root/self.c["shared"]
        phenotypes = pd.read_parquet(shared/"shared_phenotypes.parquet")
        genes = pd.read_parquet(shared/"shared_genes.parquet")
        qualified = pd.read_parquet(self.root/self.c["reference"]/"qualified_positive_pairs.parquet")
        nodes = pd.read_parquet(self.root/self.c["graph"]/"node_map.parquet")
        candidates = set(nodes.loc[nodes.node_type.eq("gene"), "node_id"].astype(str))
        hpo_ids = set(nodes.loc[nodes.node_type.eq("phenotype"), "node_id"].astype(str))
        common = set.intersection(*[set(pd.read_parquet(self.root/f"data/processed/background_scope/scope_20261022_final/fold_{i}/all_disease/allowed_diseases.parquet").disease_id) for i in range(5)])
        forbidden = set.union(*[set(pd.read_parquet(self.root/f"data/processed/background_expansion/fold_{i}/embargo.parquet").disease_id) for i in range(5)])
        forbidden |= set(pd.read_parquet(self.root/"data/folds/disease_fold_assignments.parquet").disease_id)
        parents, obsolete = read_mondo_parents(self.root/self.c["mondo"])
        tables = [(spec, pd.read_parquet(self.root/spec["path"])) for spec in self.c["sources"]]
        all_diseases = set(phenotypes.disease_id) | set(genes.disease_id)
        for _, table in tables:
            all_diseases.update(table.disease_id.dropna().astype(str))
        closure = ancestor_sets(parents, all_diseases)
        rooted = {d for d in all_diseases if d in parents and d not in obsolete and "MONDO:0000001" in closure[d]}
        existing = {"gene": set(map(tuple, genes[["disease_id", "gene_id"]].astype(str).to_numpy())),
                    "phenotype": set(map(tuple, phenotypes[["disease_id", "hpo_id"]].astype(str).to_numpy()))}
        increments: dict[str, list[pd.DataFrame]] = {"gene": [], "phenotype": []}
        summaries = []
        for spec, table in tables:
            audit = canonical_source_decisions(table, source=spec["name"], kind=spec["kind"],
                candidates=candidates, hpo_ids=hpo_ids, common_allowed=common, forbidden=forbidden,
                rooted_diseases=rooted, existing_pairs=existing[spec["kind"]])
            self.save("sources/"+spec["name"], audit)
            selected = audit.loc[audit.qualified_shared_increment].copy()
            selected["background_qualification_contract"] = spec["qualification"]
            increments[spec["kind"]].append(selected)
            key = "gene_id" if spec["kind"] == "gene" else "hpo_id"
            summaries.append(dict(source=spec["name"], kind=spec["kind"], input_records=len(audit),
                source_eligible_rows=int(audit.source_eligible.sum()),
                unique_eligible_pairs=len(audit.loc[audit.source_eligible, ["disease_id", key]].drop_duplicates()),
                output_records=len(selected), output_unique_pairs=len(selected[["disease_id", key]].drop_duplicates()),
                removed_records=len(audit)-len(selected),
                unresolved_identifiers=int((~audit.canonical_valid | ~audit.reliable_mondo_root_path).sum())))
        source_genes = pd.concat(increments["gene"], ignore_index=True, sort=False)
        source_hp = pd.concat(increments["phenotype"], ignore_index=True, sort=False)
        # These are source-specific background relations, not new development
        # labels. Preserve source original association/classification columns.
        source_genes = source_genes.sort_values(["resolution_source", "resolution_source_row"], kind="stable")
        unique_genes = source_genes.drop_duplicates(["disease_id", "gene_id"])
        background_genes = pd.concat([qualified.assign(background_qualification_contract="frozen_MENDELIAN_development_source"),
                                     unique_genes], ignore_index=True, sort=False).drop_duplicates(["disease_id", "gene_id"])
        if "frequency_weight" not in source_hp:
            source_hp["frequency_weight"] = 1.
        source_hp["resolution_frequency_defaulted"] = source_hp.frequency_weight.isna()
        source_hp["frequency_weight"] = source_hp.frequency_weight.fillna(1.)
        # Missing frequency is a documented neutral weight, never a newly
        # invented measured clinical frequency; all original fields survive.
        background_hp = pd.concat([phenotypes, source_hp], ignore_index=True, sort=False)
        self.save("source_increment_summary", pd.DataFrame(summaries))
        self.save("new_background_gene_assertions", source_genes)
        self.save("new_background_phenotype_assertions", source_hp)
        self.save("qualified_background_genes", background_genes)
        self.save("background_phenotypes", background_hp)
        phenotype_sets = {str(d): set(t.hpo_id.astype(str)) for d, t in background_hp.groupby("disease_id")}
        donor_universe = (set(background_genes.disease_id) & set(phenotype_sets) & common & rooted)-forbidden
        self.save("qualified_donor_universe", pd.DataFrame({"disease_id": sorted(donor_universe)}))
        families = pd.read_parquet(self.root/self.c["reference"]/"family_assignments.parquet")
        hpo_parents: dict[str, set[str]] = defaultdict(set)
        for row in pd.read_parquet(self.root/self.c["hpo_edges"]).itertuples(index=False):
            hpo_parents[str(row.child_hpo_id)].add(str(row.parent_hpo_id))
        donor_rows, support_rows = [], []
        qpositives = {str(d): set(t.gene_id.astype(str)) for d, t in qualified.groupby("disease_id")}
        reference = self.root/self.c["reference"]
        for outer in range(3):
            queries = set(families.loc[families.eligible & families.outer_fold.eq(outer), "disease_id"])
            banned = blocked_diseases(queries, families, closure)
            allowed = donor_universe-banned
            original_allowed = set(pd.read_parquet(reference/f"outer_{outer}/validation_background/allowed_diseases.parquet").disease_id)
            if not original_allowed <= allowed or allowed & banned:
                raise ValueError("New source background changed or leaked a frozen donor scope")
            ic = _compute_train_ic(allowed, phenotype_sets, tuple(sorted(hpo_ids)), hpo_parents)
            edges = build_train_phenotype_gene_edges(allowed, background_hp, background_genes, ic, .99)
            positive_genes = set(edges.loc[edges.weight.gt(0), "gene_id"])
            old_edges = pd.read_parquet(reference/f"outer_{outer}/validation_background/phenotype_gene_edges.parquet")
            old_genes = set(old_edges.loc[old_edges.weight.gt(0), "gene_id"])
            name = f"outer_{outer}"
            self.save(name+"/allowed_diseases", pd.DataFrame({"disease_id": sorted(allowed)}))
            self.save(name+"/embargo", pd.DataFrame({"disease_id": sorted(banned)}))
            self.save(name+"/train_hpo_ic", ic)
            self.save(name+"/phenotype_gene_edges", edges)
            contributing = {str(d) for values in edges.contributing_disease_ids for d in values}
            donor_rows.append(dict(outer_fold=outer, donor_diseases=len(allowed), added_donor_diseases=len(allowed-original_allowed),
                query_overlap=len(allowed & queries), embargo_overlap=len(allowed & banned),
                contributor_outside_allowed=len(contributing-allowed), all_source_closure_diseases=len(closure),
                development_labels_changed=False))
            for disease in sorted(queries):
                positives = qpositives[disease]
                support_rows.append(dict(outer_fold=outer, disease_id=disease,
                    before_supported_positive_genes=len(positives & old_genes),
                    after_supported_positive_genes=len(positives & positive_genes),
                    before_any=bool(positives & old_genes), after_any=bool(positives & positive_genes)))
            LOGGER.info("source_qualification_projection outer=%d donors=%d added=%d edges=%d", outer, len(allowed), len(allowed-original_allowed), len(edges))
        self.save("new_source_scope_audit", pd.DataFrame(donor_rows))
        support = pd.DataFrame(support_rows)
        self.save("new_source_positive_support", support)
        details = dict(source_unique_gene_increments=len(unique_genes),
            source_unique_hpo_increments=len(source_hp[["disease_id", "hpo_id"]].drop_duplicates()),
            before_supported_diseases=int(support.before_any.sum()), after_supported_diseases=int(support.after_any.sum()),
            newly_supported_diseases=int((~support.before_any & support.after_any).sum()),
            lost_supported_diseases=int((support.before_any & ~support.after_any).sum()),
            positive_support_gate=bool(support.after_any.sum() > support.before_any.sum()),
            qualified_donor_universe=len(donor_universe), development_labels_changed=False,
            source_specific_background_evidence_not_mendelian_relabelling=True)
        write_json(self.out/"sources_decision.json", details)
        # Native mouse is already a separate source; no disease provenance
        # means these HPO-G rows cannot be relabelled as new human DG donors.
        mouse = pd.read_parquet(self.root/self.c["mouse"])
        self.save("mouse_channel_role_audit", pd.DataFrame([dict(input_records=len(mouse),
            output_records=0, removed_records=len(mouse), unresolved_identifiers=0,
            role="existing_native_mouse_separate_channel_not_human_DG_replacement",
            source_metadata_preserved=True, newly_imported=False)]))
        self.complete("sources", details)

    def source_evaluation(self) -> None:
        """Evaluate qualified source increments with the unchanged semantic rule."""
        if self.done("source_evaluation"):
            return
        gate = json.loads((self.out/"sources_decision.json").read_text(encoding="utf-8"))
        if not gate["positive_support_gate"]:
            self.complete("source_evaluation", dict(status="stopped_no_positive_support_gain", fitted_model=False))
            return
        shared, reference = self.root/self.c["shared"], self.root/self.c["reference"]
        old_hp = pd.read_parquet(shared/"shared_phenotypes.parquet")
        old_dg = pd.read_parquet(reference/"qualified_positive_pairs.parquet")
        new_hp = pd.read_parquet(self.proc/"background_phenotypes.parquet")
        new_dg = pd.read_parquet(self.proc/"qualified_background_genes.parquet")
        nodes = pd.read_parquet(self.root/self.c["graph"]/"node_map.parquet")
        genes = nodes.loc[nodes.node_type.eq("gene"), "node_id"].astype(str).to_numpy()
        hpo_ids = tuple(nodes.loc[nodes.node_type.eq("phenotype"), "node_id"].astype(str))
        parents: dict[str, set[str]] = defaultdict(set)
        for r in pd.read_parquet(self.root/self.c["hpo_edges"]).itertuples(index=False):
            parents[str(r.child_hpo_id)].add(str(r.parent_hpo_id))
        families = pd.read_parquet(reference/"family_assignments.parquet")
        audit = pd.read_parquet(reference/"label_qualification.parquet")
        valid = audit.association_type.eq("MENDELIAN") & audit.disease_id.str.fullmatch(r"MONDO:\d{7}") & audit.gene_id.str.fullmatch(r"[1-9]\d*")
        positives = {str(d): set(t.gene_id.astype(str)) for d, t in audit.loc[valid].groupby("disease_id")}
        queries = {str(d): set(t.hpo_id.astype(str)) for d, t in old_hp.groupby("disease_id")}
        old_metrics = pd.read_parquet(reference/"per_disease_metrics.parquet")
        old_metrics = old_metrics.loc[old_metrics.method.eq("semantic_max")].set_index("disease_id")
        rows, checks = [], []
        started = time.perf_counter()
        for outer in range(3):
            heldout = families.loc[families.eligible & families.outer_fold.eq(outer)]
            for version, hp, dg, folder in (("frozen_expanded", old_hp, old_dg, reference/f"outer_{outer}/validation_background"),
                                          ("qualified_source_increment", new_hp, new_dg, self.proc/f"outer_{outer}")):
                allowed = set(pd.read_parquet(folder/"allowed_diseases.parquet").disease_id)
                background = semantic_background(allowed, hp, dg, hpo_ids, genes, parents)
                for r in heldout.itertuples(index=False):
                    scores = semantic_query_scores(queries[r.disease_id], background, hpo_ids)
                    metrics = query_metrics(genes, scores, positives[r.disease_id])
                    rows.append(dict(version=version, stage="development", candidate_scope="expanded_65692",
                        method="semantic_max", disease_id=r.disease_id, family_id=r.family_id, outer_fold=outer, **metrics))
                    if version == "frozen_expanded":
                        expected = old_metrics.loc[r.disease_id]
                        for key in ("mrr", "hit_at_10", "hit_at_20", "recall_at_500", "first_positive_rank", "positive_genes"):
                            if metrics[key] != expected[key]:
                                raise ValueError("Source evaluation changed frozen semantic baseline: "+r.disease_id+"/"+key)
                LOGGER.info("source_semantic_evaluation outer=%d version=%s diseases=%d", outer, version, len(heldout))
            checks.append(dict(outer_fold=outer, baseline_metric_identity=True, development_labels_unchanged=True))
        assignments = pd.read_parquet(self.root/"data/folds/disease_fold_assignments.parquet")
        originals = pd.read_parquet(self.root/"data/folds/candidate_gene_universe.parquet").gene_id.astype(str).to_numpy()
        original_hp = pd.read_parquet(self.root/"data/processed/cardiovascular_disease_phenotypes.parquet")
        original_dg = pd.read_parquet(self.root/"data/processed/cardiovascular_disease_genes.parquet")
        benchmark_queries = {str(d): set(t.hpo_id.astype(str)) for d, t in original_hp.groupby("disease_id")}
        benchmark_positives = {str(d): set(t.gene_id.astype(str)) for d, t in original_dg.groupby("disease_id")}
        # No development query is held out in final transfer. Restore the
        # entire source-qualified donor universe, still screened against all
        # five original benchmark scopes and their union embargo.
        final_allowed = set(pd.read_parquet(self.proc/"qualified_donor_universe.parquet").disease_id)
        if final_allowed & set(assignments.disease_id):
            raise ValueError("Benchmark query entered new-source background")
        self.save("source_evaluation/final_allowed_diseases", pd.DataFrame({"disease_id": sorted(final_allowed)}))
        background = semantic_background(final_allowed, new_hp, new_dg, hpo_ids, genes, parents)
        for r in assignments.itertuples(index=False):
            scores = semantic_query_scores(benchmark_queries[r.disease_id], background, hpo_ids)
            old_scores, compatibility = preserve_historical_scores(originals, genes, scores)
            for scope, ids, values in (("original_16606", originals, old_scores), ("expanded_65692", genes, scores)):
                rows.append(dict(version="qualified_source_increment", stage="retrospective_exposed_benchmark", candidate_scope=scope,
                    method="semantic_max", disease_id=r.disease_id, family_id=r.disease_family_id, outer_fold=int(r.fold),
                    **query_metrics(ids, values, benchmark_positives[r.disease_id])))
        self.save("source_evaluation/historical_candidate_compatibility", compatibility)
        reference_retro = pd.read_parquet(reference/"retrospective_metrics.parquet")
        reference_retro = reference_retro.loc[reference_retro.method.eq("semantic_max")].assign(version="frozen_expanded")
        result = pd.concat([pd.DataFrame(rows), reference_retro], ignore_index=True, sort=False)
        self.save("source_evaluation/per_disease_metrics", result)
        summary = result.groupby(["version", "stage", "candidate_scope", "method"]).agg(
            diseases=("disease_id", "size"), positive_genes=("positive_genes", "sum"),
            outside_candidate_positives=("outside_candidate_positives", "sum"), mrr=("mrr", "mean"),
            hit_at_10=("hit_at_10", "mean"), hit_at_20=("hit_at_20", "mean"),
            recall_at_500=("recall_at_500", "mean"), median_first_positive_rank=("first_positive_rank", "median")).reset_index()
        self.save("source_evaluation/absolute_summary", summary)
        self.save("source_evaluation/baseline_identity", pd.DataFrame(checks))
        development = result.loc[result.stage.eq("development")]
        # Scientific upgrade is decided by the parent pre-registered subgroup
        # contract; qualification alone never asserts an effect improvement.
        details = dict(status="complete_fixed_semantic_single_factor", source_qualification_complete=True,
            development_diseases=int(development.disease_id.nunique()), retrospective_diseases=len(assignments),
            fixed_semantic_no_new_model=True, seconds=time.perf_counter()-started,
            baseline_reproduction_exact=True, default_changed=False, independent_validation_added=0)
        write_json(self.out/"source_evaluation_decision.json", details)
        self.complete("source_evaluation", details)

    def nulls(self) -> None:
        if self.done("nulls"):
            return
        features = pd.read_parquet(self.root/self.c["feature_reference"])
        ontology = pd.read_parquet(self.root/self.c["hpo_edges"])
        graph = self.root/self.c["graph"]
        nodes = pd.read_parquet(graph/"node_map.parquet")
        adjacency = load_npz(graph/"A_gene_gene.npz")+load_npz(graph/"A_gene_pathway.npz")+load_npz(graph/"A_pathway_gene.npz")
        _, labels = connected_components(adjacency, directed=False)
        genes = nodes.loc[nodes.node_type.eq("gene"), "node_index"].to_numpy(int)
        component_gene_counts = np.bincount(labels[genes], minlength=int(labels.max())+1)
        projection = load_npz(graph/"A_hpo_gene.npz").tocsr()
        reachable = []
        for index in features.node_index.to_numpy(int):
            cols = projection.getrow(index).indices
            reachable.append(int(component_gene_counts[np.unique(labels[cols])].sum()) if len(cols) else 0)
        features["reachable_gene_count"] = reachable
        features["log_reachable_gene_count"] = np.log1p(reachable)
        pool = self.c["pool"]
        observed = {h for q in self.c["queries"] for h in q["hpo_ids"]}
        features = fine_semantic_clusters(features, ontology, root=pool["root"],
            anchor_depth=pool["fine_anchor_depth"], observed_terms=observed)
        roles, profiles, quality = conditional_null_feasibility(features, self.c["queries"],
            counts=pool["counts"], seed=self.c["seed"], maximum_component_sd=pool["maximum_component_sd"],
            minimum_fraction_within=pool["minimum_fraction_within"], maximum_median_distance=pool["maximum_median_distance"])
        self.save("conditional_semantic_roles", roles)
        self.save("conditional_profiles", profiles)
        self.save("conditional_matching_qualification", quality)
        controls = statistical_power_selfcheck(self.c["seed"])
        self.save("statistical_power_selfcheck", controls)
        profile_gate = {q: bool(p.passes_matching.all()) for q, p in quality.groupby("query")}
        details = dict(conditional_profile_gate=profile_gate,
            statistical_selfcheck=bool(controls.passed.all()),
            input_matching_feasible=bool(any(profile_gate.values())),
            full_propagation_module_detection_control_completed=False,
            new_mechanism_fit_allowed=False,
            stop_reason="none" if any(profile_gate.values()) else "no_query_has_complete_role_separated_unique_matched_null_population",
            formal_nulls_run=0, biological_outcomes_used=False,
            zero_hypothesis="same_broad_metabolic_root_with_fine_cluster_separated_roles",
            old_new_p_values_not_comparable=True, clinical_data_required=False)
        write_json(self.out/"mechanism_decision.json", details)
        self.complete("nulls", details)

    def provenance(self) -> None:
        sources = pd.read_parquet(self.root/self.c["functional_sources"])
        self.save("functional_source_role_ledger", sources.assign(
            resolution_role="previously_exposed_development_or_recheck",
            new_independent_validation=False, used_for_source_qualification=False,
            used_for_null_matching=False))
        self.save("endpoint_contract", pd.DataFrame([
            dict(endpoint="serum_LDL_C_disease_or_GWAS", role="trait_association", equivalent_to_cell_uptake=False, equivalent_to_IVUS=False),
            dict(endpoint="cell_LDL_uptake_perturbation", role="cell_function_recheck", equivalent_to_cell_uptake=True, equivalent_to_IVUS=False),
            dict(endpoint="plaque_burden_IVUS", role="future_same_subject_clinical_validation", equivalent_to_cell_uptake=False, equivalent_to_IVUS=True),
        ]))
        self.save("interpretation_controls", pd.DataFrame([
            dict(control="node_degree_and_score_matched_deletion", role="required_for_future_mechanism_validation", implemented_in_this_qualification=False),
            dict(control="source_donor_removal_dependence", role="requires_validated_new_mechanism", implemented_in_this_qualification=False),
            dict(control="algorithm_trajectory_not_biological_time", role="interpretation_constraint", implemented_in_this_qualification=True),
        ]))

    def stage_decisions(self) -> None:
        source = json.loads((self.out/"sources_decision.json").read_text(encoding="utf-8"))
        mechanism = json.loads((self.out/"mechanism_decision.json").read_text(encoding="utf-8"))
        write_json(self.out/"stage_decisions.json", {
            "P2": dict(status="complete_qualification_and_single_factor_evaluation" if source["positive_support_gate"] else "stopped_gate",
                reason="qualified_shared_increment_fixed_semantic_evaluated_separately" if source["positive_support_gate"] else "no_increase_in_qualified_positive_support",
                qualification_complete=True, source_effect_established=False,
                evaluation_child="qualification/source_evaluation", **source),
            "P4": dict(status="complete_matching_feasibility_pending_full_controls" if mechanism["input_matching_feasible"] else "stopped_gate",
                reason=mechanism["stop_reason"], **mechanism),
            "P5": dict(status="complete", reason="existing_functional_sources_exposed_roles_and_endpoint_contract_recorded",
                new_independent_validation=0, clinical_validation=False, mechanism_success=False),
        })

    def report(self) -> None:
        source = json.loads((self.out/"sources_decision.json").read_text(encoding="utf-8"))
        mechanism = json.loads((self.out/"mechanism_decision.json").read_text(encoding="utf-8"))
        summary = pd.read_parquet(self.proc/"source_increment_summary.parquet")
        quality = pd.read_parquet(self.proc/"conditional_matching_qualification.parquet")
        lines = ["# 公开来源增量、机制对照资格与验证角色", "", "运行：`"+self.c["run_id"]+"`。", "",
            "## 来源资格", "", "已有来源的可靠断言相对当前共享输入核对，保留原分类与出处；ClinGen等合格断言仅作来源特定的背景证据，不静默改写为MENDELIAN开发标签。所谓增量是进入本轮共享背景的增量，不是新发现生物学知识或新独立验证。", "",
            "```csv", summary.to_csv(index=False).strip(), "```", "", "```json", json.dumps(source, ensure_ascii=False, indent=2), "```", "",
            "## 条件随机池可行性", "", "保持原SD2、0.95与中位距离2.5门槛，128/16/999各角色作固定有限池有放回MC抽样，分别报告draw、唯一profile、重复和有效覆盖。细分语义锚点有DAG重叠时先合并整簇再分角色；只依据本体和图描述量，不查看模块q或功能命中。保留同代谢大类，排除目标等价、祖先及后代。", "",
            "```csv", quality.to_csv(index=False).strip(), "```", "", "```json", json.dumps(mechanism, ensure_ascii=False, indent=2), "```", "",
            "有放回MC重复是合法抽样，但不能声称999个draw就是999个独立生物学profile；不以唯一数少于999单独停止，也不降低匹配门槛。新条件零假设与旧跨语义族零假设不同，不比较新旧p/q来声称算法提高。", "",
            "## 验证与解释", "", "合成注入信号及无信号控制只验证统计流程；不构成生物学验证。既有Emmer/Goedeke与其他已查看的资料仅开发复核。血清LDL-C、细胞摄取和斑块IVUS端点独立登记；无同人数据不伪造临床精度。默认不变，新增独立验证0。", ""]
        (self.out/"report_zh.md").write_text("\n".join(lines), encoding="utf-8")

    def seal(self) -> None:
        self.freeze()
        files = [p for folder in (self.proc, self.out) for p in folder.rglob("*") if p.is_file() and p.name != "completion_manifest.json"]
        write_json(self.out/"completion_manifest.json", dict(status="complete", run_id=self.c["run_id"],
            inputs=self.inputs, outputs=relative_files(self.root, files), runtime=runtime_versions(),
            default_changed=False, new_independent_validation=False))
        self.verify()

    def verify(self) -> None:
        value = json.loads((self.out/"completion_manifest.json").read_text(encoding="utf-8"))
        verify_files(self.root, value["inputs"])
        verify_files(self.root, value["outputs"])
        LOGGER.info("qualification_verified inputs=%d outputs=%d", len(value["inputs"]), len(value["outputs"]))

    def run(self, stage: str = "all") -> None:
        if stage == "verify" or (self.out/"completion_manifest.json").exists():
            self.verify()
            return
        self.freeze()
        start = time.perf_counter()
        if stage in ("all", "sources"):
            self.sources()
            self.source_evaluation()
        if stage in ("all", "nulls"):
            self.nulls()
        if stage == "all":
            self.provenance()
            self.stage_decisions()
            self.report()
            self.seal()
        LOGGER.info("qualification_stage_complete stage=%s seconds=%.3f", stage, time.perf_counter()-start)
