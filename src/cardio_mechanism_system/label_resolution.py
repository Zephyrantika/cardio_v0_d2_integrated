"""Audit raw identifier channels and author classifications without relabeling."""
from __future__ import annotations

from collections import defaultdict
from itertools import combinations
import numpy as np
import pandas as pd

from cardio_mechanism_system.data_optimization import rank_correlation


def identifier_channels(
    source: pd.DataFrame, catalog: pd.DataFrame, *, symbol: str, explicit_id: str | None = None,
    duplicate_scope: pd.Series | None = None,
) -> pd.DataFrame:
    """Resolve separate ID and symbol channels, preserving every source record.

    An explicit retired ID cannot be silently replaced with a symbol match.
    Canonical duplicates inside the declared primary scope are all rejected.
    Controls remain audited but cannot make an ordinary primary record duplicate.
    """
    if catalog.gene_id.isna().any() or catalog.gene_id.duplicated().any() or "source_record" not in source:
        raise ValueError("Invalid catalog or missing source identity")
    if source.source_record.duplicated().any():
        raise ValueError("Duplicate source record identity")
    if duplicate_scope is None:
        scope = np.ones(len(source), dtype=bool)
    else:
        if not duplicate_scope.index.equals(source.index) or duplicate_scope.isna().any():
            raise ValueError("Duplicate scope must align with every source record")
        if not duplicate_scope.isin([True, False]).all():
            raise ValueError("Duplicate scope must be boolean")
        scope = duplicate_scope.to_numpy(bool)
    known = set(catalog.gene_id.astype(str))
    official: dict[str, set[str]] = defaultdict(set)
    aliases: dict[str, set[str]] = defaultdict(set)
    for row in catalog.itertuples(index=False):
        official[str(row.gene_symbol)].add(str(row.gene_id))
        for token in str(row.Synonyms).split("|"):
            if token not in {"", "-"}:
                aliases[token].add(str(row.gene_id))
    rows = []
    for record in source.to_dict("records"):
        text = str(record.get(symbol, "")).strip()
        raw_id = str(record.get(explicit_id, "")).strip() if explicit_id else ""
        symbol_ids = official.get(text, set()) or aliases.get(text, set())
        by_id = raw_id if raw_id in known else None
        reason, gene = "", None
        if by_id and symbol_ids and symbol_ids != {by_id}:
            reason = "explicit_ID_symbol_conflict"
        elif len(symbol_ids) > 1:
            reason = "ambiguous_symbol"
        elif by_id:
            gene = by_id
        elif raw_id:
            reason = "explicit_ID_not_current_no_symbol_rescue"
        elif len(symbol_ids) == 1:
            gene = next(iter(symbol_ids))
        else:
            reason = "unresolved_symbol"
        rows.append(dict(source_record=record["source_record"], original_symbol=text, original_explicit_id=raw_id,
            explicit_id_current=by_id is not None, symbol_candidate_ids=sorted(symbol_ids),
            symbol_channel="official" if text in official else "alias" if symbol_ids else "unresolved",
            gene_id=gene, identifier_reason=reason,
            symbol_independently_agrees=bool(by_id and symbol_ids == {by_id})))
    result = pd.DataFrame(rows)
    result["in_primary_duplicate_scope"] = scope
    scoped_genes = result.gene_id.where(scope)
    result["duplicate_canonical_gene"] = scope & scoped_genes.notna() & scoped_genes.duplicated(keep=False)
    result.loc[result.duplicate_canonical_gene, "identifier_reason"] = "duplicate_canonical_all_excluded"
    result["identity_eligible"] = result.identifier_reason.eq("")
    return result


def replicate_rules(values: pd.DataFrame, author_active: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Retain source outcomes and audit written replicate thresholds separately."""
    if values.shape[1] != 3 or len(values) != len(author_active) or not author_active.isin([True, False]).all():
        raise ValueError("Three measured replicates and explicit author states required")
    array = values.apply(pd.to_numeric, errors="coerce").to_numpy(float)
    finite = np.isfinite(array).all(axis=1)
    strict_pos, strict_neg = (array > 2).sum(axis=1), (array < -2).sum(axis=1)
    inclusive_pos, inclusive_neg = (array >= 2).sum(axis=1), (array <= -2).sum(axis=1)
    strict = (strict_pos >= 2) | (strict_neg >= 2)
    inclusive = (inclusive_pos >= 2) | (inclusive_neg >= 2)
    mean = np.mean(array, axis=1)
    rows = pd.DataFrame(dict(author_active=author_active.to_numpy(bool), all_three_finite=finite,
        positive_replicates_gt2=strict_pos, negative_replicates_ltminus2=strict_neg,
        rule_two_replicates_strict=pd.array(np.where(finite, strict, None), dtype="boolean"),
        rule_two_replicates_inclusive=pd.array(np.where(finite, inclusive, None), dtype="boolean"),
        mean_robust_z=mean, any_replicate_threshold_direction_conflict=(strict_pos>0)&(strict_neg>0),
        missing_valid_cell_count_for_cytotoxicity_QC=True, source_label_overridden=False))
    rows["strict_rule_disagrees_with_author"] = rows.rule_two_replicates_strict.ne(rows.author_active)
    rows["inclusive_rule_disagrees_with_author"] = rows.rule_two_replicates_inclusive.ne(rows.author_active)
    correlations = []
    for left, right in combinations(range(3), 2):
        valid = np.isfinite(array[:,left]) & np.isfinite(array[:,right])
        correlations.append(dict(left_replicate=left+1, right_replicate=right+1, common_rows=int(valid.sum()),
            spearman=rank_correlation(pd.Series(array[:,left]), pd.Series(array[:,right])),
            replicate_unit="technical_screen_plate_replicate_not_independent_gene_study"))
    return rows, pd.DataFrame(correlations)


def endpoint_pairs(facts: pd.DataFrame, registry: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Describe all assay pairs on shared measured genes; no direction retuning."""
    if facts.duplicated(["assay_id", "gene_id"]).any() or registry.assay_id.duplicated().any():
        raise ValueError("Duplicate functional endpoint identity")
    if set(facts.assay_id) != set(registry.assay_id):
        raise ValueError("Endpoint registry coverage differs")
    meta = registry.set_index("assay_id")
    continuous, binary = [], []
    for left, right in combinations(registry.assay_id.tolist(), 2):
        a, b = meta.loc[left], meta.loc[right]
        shared = facts.loc[facts.assay_id.eq(left)].merge(facts.loc[facts.assay_id.eq(right)], on="gene_id", suffixes=("_a", "_b"), validate="one_to_one")
        common = dict(left_assay=left, right_assay=right, left_study=a.study_id, right_study=b.study_id,
            shared_measured_genes=len(shared), same_study=bool(a.study_id==b.study_id),
            same_cell_context=bool(a.cell_context==b.cell_context), same_perturbation=bool(a.perturbation==b.perturbation),
            left_effect_scale=a.effect_scale, right_effect_scale=b.effect_scale,
            independently_validated=False, direction_flipped_to_improve_correlation=False)
        x, y = pd.to_numeric(shared.effect_a), pd.to_numeric(shared.effect_b)
        continuous.append({**common, "common_finite_effects":int((np.isfinite(x)&np.isfinite(y)).sum()),
            "signed_effect_spearman":rank_correlation(x,y), "absolute_effect_spearman":rank_correlation(x.abs(),y.abs()),
            "Emmer_negative_selection_LFC_proxy_involved":a.study_id=="Emmer2021" or b.study_id=="Emmer2021"})
        if a.binary_kind == "none" or b.binary_kind == "none":
            continue
        for direction in ["any", "increase", "decrease"]:
            if direction=="any":
                hits_a = (shared.detected_increase_a | shared.detected_decrease_a).to_numpy(bool)
                hits_b = (shared.detected_increase_b | shared.detected_decrease_b).to_numpy(bool)
            else:
                hits_a = shared["detected_"+direction+"_a"].to_numpy(bool)
                hits_b = shared["detected_"+direction+"_b"].to_numpy(bool)
            n, ka, kb = len(shared), int(hits_a.sum()), int(hits_b.sum())
            overlap = int((hits_a & hits_b).sum())
            union = int((hits_a | hits_b).sum())
            binary.append({**common,"direction":direction,"left_author_hits":ka,"right_author_hits":kb,
                "overlap_author_hits":overlap,"independence_expected_hits":ka*kb/n if n else np.nan,
                "hit_Jaccard":overlap/union if union else np.nan,
                "shared_gene_opposite_direction_hits":int(((shared.detected_increase_a & shared.detected_decrease_b)
                    | (shared.detected_decrease_a & shared.detected_increase_b)).sum()),
                "left_hits_recovered_by_right":overlap/ka if ka else np.nan,
                "right_hits_recovered_by_left":overlap/kb if kb else np.nan})
    return pd.DataFrame(continuous), pd.DataFrame(binary)


def study_hit_pairs(facts: pd.DataFrame, registry: pd.DataFrame) -> pd.DataFrame:
    """Describe author-hit unions by paper, without calling them matched repeats."""
    binary_registry = registry.loc[registry.binary_kind.ne("none")]
    measured = facts.loc[facts.assay_id.isin(binary_registry.assay_id)]
    grouped = measured.groupby(["study_id", "gene_id"], as_index=False)[
        ["detected_increase", "detected_decrease"]].max()
    rows = []
    for left, right in combinations(sorted(grouped.study_id.unique()), 2):
        shared = grouped.loc[grouped.study_id.eq(left)].merge(
            grouped.loc[grouped.study_id.eq(right)], on="gene_id", suffixes=("_a", "_b"), validate="one_to_one")
        n = len(shared)
        for direction in ["any", "increase", "decrease"]:
            if direction == "any":
                a = shared.detected_increase_a | shared.detected_decrease_a
                b = shared.detected_increase_b | shared.detected_decrease_b
            else:
                a, b = shared["detected_"+direction+"_a"], shared["detected_"+direction+"_b"]
            ka, kb, overlap, union = int(a.sum()), int(b.sum()), int((a&b).sum()), int((a|b).sum())
            rows.append(dict(left_study=left, right_study=right, direction=direction,
                shared_measured_genes=n, left_author_hits=ka, right_author_hits=kb,
                overlap_author_hits=overlap, independence_expected_hits=ka*kb/n if n else np.nan,
                hit_Jaccard=overlap/union if union else np.nan,
                shared_gene_opposite_direction_hits=int(((shared.detected_increase_a & shared.detected_decrease_b)
                    | (shared.detected_decrease_a & shared.detected_increase_b)).sum()),
                union_of_paper_conditions=True, matched_condition_replication=False))
    return pd.DataFrame(rows)


def source_use_contract(registry: pd.DataFrame, *, rule_disagreements: int) -> pd.DataFrame:
    """Give each study an explicit role without deleting inconvenient endpoints."""
    result = registry.copy()
    result["current_C0_input"] = False
    result["retrospective_endpoint_eligible"] = True
    result["unconditional_pooled_binary_training_eligible"] = False
    result["heldout_entire_study_if_used_as_validation"] = True
    result["author_classification_preserved"] = True
    result["new_independent_validation"] = False
    result["reason"] = "condition_specific_evidence_not_interchangeable_global_labels"
    result["rule_disagreements_requiring_source_clarification"] = 0
    goedeke = result.study_id.eq("Goedeke2021")
    result.loc[goedeke, "reason"] = "author_Active_retained_written_rule_disagreement_and_missing_cell_count_QC"
    result.loc[goedeke, "rule_disagreements_requiring_source_clarification"] = rule_disagreements
    result.loc[result.study_id.eq("Hamilton2023"), "reason"] = "GWAS_nearby_or_TF_selected_library_keep_auxiliary_do_not_infer_genomewide_transfer"
    result.loc[result.binary_kind.eq("none"), "reason"] = "continuous_endpoint_only_no_new_binary_threshold"
    result["binary_definition_eligible"] = result.binary_kind.ne("none")
    return result
