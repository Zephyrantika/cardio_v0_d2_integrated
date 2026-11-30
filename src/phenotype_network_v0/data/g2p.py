"""G2P LGMDE-scoped evidence, conservative identity gates and support audits."""

from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PAIR = ["disease_id", "gene_id"]
TRIPLE = ["disease_id", "gene_id", "hpo_id"]
POSITIVE = frozenset({"definitive", "strong", "moderate"})
ADVERSE = frozenset({"disputed", "refuted"})
REQUIRED = {
    "g2p id", "hgnc id", "disease MONDO", "disease mim", "confidence",
    "allelic requirement", "molecular mechanism", "phenotypes", "publications",
    "date of last review", "panel",
}
# Exact export terms, not heuristic phenotype-to-inheritance inference.
ALLELIC_REQUIREMENTS = frozenset({
    "monoallelic_autosomal", "biallelic_autosomal", "monoallelic_X_hemizygous",
    "monoallelic_X_heterozygous", "biallelic_PAR", "monoallelic_Y_hemizygous",
    "mitochondrial", "monoallelic", "biallelic", "digenic",
})


def read_cardiac(path: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Read every source column; preserve malformed and empty records in an audit."""
    records, bad = [], []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        header = next(reader)
        if not REQUIRED <= set(header) or len(header) != len(set(header)):
            raise ValueError("Missing or duplicate G2P columns")
        # A CSV syntax error fails the snapshot, rather than guessing a repair.
        for row in reader:
            if len(row) != len(header):
                bad.append({"source_row": reader.line_num, "decision": "malformed_column_count",
                            "raw_record": json.dumps(row), "source_table": path.name})
                continue
            records.append({**dict(zip(header, row)), "source_row": reader.line_num,
                            "source_table": path.name})
    frame = pd.DataFrame(records, columns=[*header, "source_row", "source_table"])
    frame["assertion_key"] = "g2p:" + frame.source_row.astype(str)
    frame["source_database"] = "Gene2Phenotype"
    frame["source_family"] = "g2p"  # Not a claim of independent literature.
    malformed = pd.DataFrame(bad, columns=["source_row", "decision", "raw_record", "source_table"])
    return frame, malformed, {
        "input_records": len(frame) + len(bad), "output_records": len(frame),
        "removed_records": len(bad), "unresolved_identifiers": 0,
        "columns": header, "column_count": len(header), "unaccounted_records": 0,
    }


def disease_identifiers(mondo: str, mim: str) -> tuple[list[str], str]:
    """Validate supplied identities; never fall back through a conflicting alias."""
    identifiers = []
    for raw, pattern, prefix in (
        (mondo, r"MONDO:\d{7}", ""), (mim, r"(?:OMIM:)?[1-9]\d{5}", "OMIM:"),
    ):
        if not raw.strip():
            continue
        values = [part.strip() for part in raw.split(";")]
        if any(not re.fullmatch(pattern, part) for part in values):
            return [], "malformed_disease_identifier"
        identifiers.extend(prefix + part.removeprefix(prefix) if prefix else part for part in values)
    return sorted(set(identifiers)), "" if identifiers else "unresolved_disease"


def canonicalize_assertions(
    frame: pd.DataFrame, mapping: pd.DataFrame, hgnc: pd.DataFrame,
    adverse_clingen: set[tuple[str, str]],
) -> pd.DataFrame:
    """Keep assertion mechanisms/MOI; quarantine adverse pairs across all MOIs."""
    frame = frame.copy()
    disease_lookup = mapping.set_index("original_disease_id").disease_id.to_dict()
    gene_lookup = hgnc.set_index("hgnc_id").gene_id.to_dict()
    canonical, identity_decisions, inputs = [], [], []
    for mondo, mim in frame[["disease MONDO", "disease mim"]].itertuples(index=False, name=None):
        ids, reason = disease_identifiers(mondo, mim)
        resolved = {disease_lookup[x] for x in ids if pd.notna(disease_lookup.get(x))}
        if not reason:
            if len(resolved) > 1:
                reason = "conflicting_disease_identifiers"
            elif any(pd.isna(disease_lookup.get(x)) for x in ids):
                reason = "unresolved_or_ambiguous_disease"
        canonical.append(next(iter(resolved)) if not reason and len(resolved) == 1 else None)
        identity_decisions.append(reason)
        inputs.append("|".join(ids))
    frame["disease_id"] = canonical
    frame["disease_mapping_inputs"] = inputs
    frame["disease_mapping_reason"] = identity_decisions
    frame["original_gene_id"] = frame["hgnc id"].str.strip().map(
        lambda value: "HGNC:" + value if re.fullmatch(r"[1-9]\d*", value) else value,
    )
    frame["gene_id"] = frame.original_gene_id.map(gene_lookup)
    frame["confidence_normalized"] = frame.confidence.str.strip().str.casefold()
    frame["decision"] = np.select([
        ~frame["g2p id"].str.fullmatch(r"G2P\d+"),
        frame.disease_mapping_reason.ne(""), frame.gene_id.isna(),
        ~frame.panel.map(lambda value: "Cardiac" in [x.strip() for x in value.split(";")]),
        ~frame["allelic requirement"].isin(ALLELIC_REQUIREMENTS),
    ], [
        "malformed_assertion_id", frame.disease_mapping_reason, "unresolved_gene",
        "not_cardiac_panel", "unresolved_allelic_requirement",
    ], default="")
    # Repeated stable IDs with different contents are not independently usable.
    compare = [c for c in frame.columns if c not in {
        "assertion_key", "source_row", "decision",
    }]
    unique = frame.drop_duplicates(compare)
    conflicting_ids = set(unique.loc[unique["g2p id"].duplicated(False), "g2p id"])
    frame.loc[frame.decision.eq("") & frame["g2p id"].isin(conflicting_ids),
              "decision"] = "conflicting_stable_assertion_id"
    mapped = frame.loc[frame.disease_id.notna() & frame.gene_id.notna()]
    adverse = adverse_clingen | set(mapped.loc[
        mapped.confidence_normalized.isin(ADVERSE), PAIR,
    ].itertuples(index=False, name=None))
    frame["adverse_pair"] = [key in adverse for key in frame[PAIR].itertuples(index=False, name=None)]
    frame.loc[frame.decision.eq("") & frame.adverse_pair
              & frame.confidence_normalized.isin(POSITIVE),
              "decision"] = "conflicting_adverse_pair"
    frame.loc[frame.decision.eq("") & ~frame.confidence_normalized.isin(POSITIVE),
              "decision"] = "confidence_not_prespecified_positive"
    frame.loc[frame.decision.eq(""), "decision"] = "eligible"
    duplicate = frame.loc[frame.decision.eq("eligible")].duplicated(["g2p id"])
    frame.loc[duplicate.index[duplicate], "decision"] = "duplicate_source_assertion"
    return frame


def assertion_phenotypes(
    assertions: pd.DataFrame, nodes: pd.DataFrame, obsolete: pd.DataFrame,
    phenotype_ids: set[str], frozen_veto: set[tuple[str, str]],
) -> pd.DataFrame:
    """Explode HPO without transferring one assertion's terms to another gene."""
    replacements = dict(zip(obsolete.original_hpo_id, obsolete.replacement_hpo_id))
    active = set(nodes.hpo_id)
    records = []
    for row in assertions.to_dict("records"):
        values = row["phenotypes"].split(";") if row["phenotypes"].strip() else [""]
        seen = set()
        for ordinal, value in enumerate(values):
            original = value.strip()
            hpo = replacements.get(original, original)
            reason = (
                "parent_assertion_ineligible" if row["decision"] != "eligible" else
                "empty_phenotype_list" if not original else
                "malformed_hpo" if not re.fullmatch(r"HP:\d{7}", original) else
                "unresolved_hpo" if hpo not in active else
                "not_phenotypic_abnormality" if hpo not in phenotype_ids else
                "conflicting_frozen_parent" if (row["disease_id"], hpo) in frozen_veto else
                "duplicate_assertion_phenotype" if hpo in seen else "eligible"
            )
            records.append({
                "assertion_key": row["assertion_key"], "g2p_id": row["g2p id"],
                "source_row": row["source_row"], "phenotype_ordinal": ordinal,
                "disease_id": row["disease_id"], "gene_id": row["gene_id"],
                "original_hpo_id": original, "hpo_id": hpo, "decision": reason,
                "hpo_mapping": "unique_obsolete_replacement" if original != hpo else "unchanged",
                "allelic_requirement": row["allelic requirement"],
                "molecular_mechanism": row["molecular mechanism"],
                "mechanism_support": row.get("molecular mechanism support", ""),
                "publications": row["publications"], "parent_decision": row["decision"],
            })
            seen.add(hpo)
    return pd.DataFrame(records)


def project_assertion_support(
    phenotypes: pd.DataFrame, ic: pd.DataFrame, candidates: set[str],
    comparisons: dict[str, pd.DataFrame],
    assertions: pd.DataFrame | None = None, existing_profiles: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Use direct G2P terms or pre-existing qualified same-disease profiles.

    G2P's own terms never become a profile assigned to other genes. An existing
    disease-level HPOA/Orphadata profile may support a new same-disease G2P gene
    assertion; its mechanism and MOI remain metadata of that exact assertion.
    """
    frame = phenotypes.copy()
    frame["origin"] = "g2p_assertion_phenotype"
    frame["profile_identity"] = frame.assertion_key
    if assertions is not None and existing_profiles is not None:
        joined = assertions[[
            "assertion_key", "g2p id", "source_row", *PAIR, "allelic requirement",
            "molecular mechanism", "publications",
        ]].merge(existing_profiles[[
            "disease_id", "hpo_id", "profile_identity", "profile_origin",
        ]].drop_duplicates(), on="disease_id", how="inner")
        joined = joined.rename(columns={
            "g2p id": "g2p_id", "allelic requirement": "allelic_requirement",
            "molecular mechanism": "molecular_mechanism", "profile_origin": "origin",
        })
        # Preserve each source profile identity even where canonical triples overlap.
        frame = pd.concat([frame, joined], ignore_index=True, sort=False)
    frame["training_ic"] = frame.hpo_id.map(ic.set_index("hpo_id").ic)
    frame["decision"] = np.select([
        ~frame.gene_id.isin(candidates), ~frame.training_ic.gt(0),
    ], ["outside_fixed_candidates", "nonpositive_or_missing_training_ic"], default="eligible")
    usable = frame.loc[frame.decision.eq("eligible")]
    keys = set(usable[["hpo_id", "gene_id"]].itertuples(index=False, name=None))
    result: dict[str, Any] = {
        "input_records": len(frame), "output_records": len(usable),
        "removed_records": len(frame) - len(usable), "unresolved_identifiers": 0,
        "unaccounted_records": 0,
        "decisions": {str(k): int(v) for k, v in frame.decision.value_counts().items()},
        "unique_positive_triples": len(usable[TRIPLE].drop_duplicates()),
        "unique_positive_support_pairs": len(keys),
        "origins": {str(k): int(v) for k, v in frame.origin.value_counts().items()},
    }
    for name, edges in comparisons.items():
        old = set(edges[["hpo_id", "gene_id"]].itertuples(index=False, name=None))
        frame["existing_" + name] = [
            key in old for key in frame[["hpo_id", "gene_id"]].itertuples(index=False, name=None)
        ]
        novel = keys - old
        result["new_support_vs_" + name] = len(novel)
        result["new_annotated_candidates_vs_" + name] = len(
            {gene for _, gene in novel} - {gene for _, gene in old},
        )
    return frame, result


def gap_recovery(
    gaps: pd.DataFrame, phenotypes: pd.DataFrame,
) -> pd.DataFrame:
    """Distinguish same-disease listings from evidence for the exact missing pair."""
    result = gaps.copy()
    direct: dict[tuple[str, str], set[str]] = defaultdict(set)
    listed: dict[str, set[str]] = defaultdict(set)
    for d, g, h in phenotypes[TRIPLE].itertuples(index=False, name=None):
        direct[(d, g)].add(h)
        listed[d].add(h)
    result["same_disease_listed_hpo_count"] = [len(listed[d]) for d in result.disease_id]
    result["exact_assertion_hpo_count"] = [
        len(direct[key]) for key in result[PAIR].itertuples(index=False, name=None)
    ]
    result["recovered_exact_pair"] = result.exact_assertion_hpo_count.gt(0)
    return result
