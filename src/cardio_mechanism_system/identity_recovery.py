"""Source-preserving human identifier recovery with no outcome-based decisions."""
from __future__ import annotations

from collections import defaultdict

import pandas as pd


def recover_identities(source: pd.DataFrame, catalog: pd.DataFrame, history: pd.DataFrame,
                       hgnc: pd.DataFrame) -> pd.DataFrame:
    """Resolve official history and explicit-ID aliases, retaining all source rows.

    The input is a previous raw audit. Its author labels are never inspected.
    Every primary record in a newly duplicated canonical group is excluded.
    """
    required = {"source_record", "original_symbol", "original_explicit_id", "eligible_audit", "numeric_valid"}
    if not required <= set(source) or source.source_record.isna().any() or source.source_record.duplicated().any():
        raise ValueError("Missing or duplicate source identity")
    if catalog.gene_id.duplicated().any() or not history.tax_id.eq("9606").all():
        raise ValueError("Current catalog and human-only history required")
    known = set(catalog.gene_id.astype(str))
    official, aliases, previous = (defaultdict(set) for _ in range(3))
    for row in catalog.itertuples(index=False):
        official[str(row.gene_symbol)].add(str(row.gene_id))
        for token in str(row.Synonyms).split("|"):
            if token not in {"", "-"}:
                aliases[token].add(str(row.gene_id))
    for row in hgnc.itertuples(index=False):
        if str(row.entrez_id) in known:
            for token in str(row.prev_symbol).split("|"):
                if token not in {"", "-"}:
                    previous[token].add(str(row.entrez_id))
    transitions, historical_names = defaultdict(set), defaultdict(set)
    for row in history.itertuples(index=False):
        transitions[str(row.Discontinued_GeneID)].add(str(row.GeneID))
        historical_names[str(row.Discontinued_GeneID)].add(str(row.Discontinued_Symbol))

    def trace(identifier: str) -> tuple[str | None, str, list[str]]:
        current, chain = identifier, []
        while current not in known:
            if not current.isdecimal() or int(current) < 1:
                return None, "invalid_explicit_identifier", chain
            if current in chain:
                return None, "history_cycle", chain
            chain.append(current)
            options = transitions.get(current, set())
            if not options:
                return None, "no_current_or_history_replacement", chain
            if len(options) != 1:
                return None, "multiple_history_replacements", chain
            current = next(iter(options))
            if current == "-":
                return None, "withdrawn_without_replacement", chain
        return current, "explicit_current" if not chain else "unique_official_history", [*chain, current]

    rows = []
    for row in source.itertuples(index=False):
        symbol, explicit = str(row.original_symbol).strip(), str(row.original_explicit_id).strip()
        candidates = official.get(symbol, set()) or aliases.get(symbol, set())
        all_name_ids = official.get(symbol, set()) | aliases.get(symbol, set()) | previous.get(symbol, set())
        gene, reason, chain = None, "", []
        if explicit:
            gene, reason, chain = trace(explicit)
            if gene is not None:
                if len(chain) > 1:
                    history_agrees = any(symbol in historical_names.get(v, set()) for v in chain[:-1])
                    if not history_agrees and gene not in all_name_ids:
                        gene, reason = None, "history_replacement_source_symbol_unconfirmed"
                elif all_name_ids and gene not in all_name_ids:
                    gene, reason = None, "explicit_ID_true_symbol_conflict"
                elif len(candidates) > 1 or (candidates and gene not in candidates):
                    reason = "explicit_current_disambiguates_supported_alias"
        elif len(official.get(symbol, set())) == 1:
            gene, reason = next(iter(official[symbol])), "unique_current_symbol"
        elif len(official.get(symbol, set())) > 1:
            reason = "ambiguous_current_symbol"
        elif len(aliases.get(symbol, set())) == 1:
            gene, reason = next(iter(aliases[symbol])), "unique_NCBI_alias"
        elif len(previous.get(symbol, set())) == 1:
            gene, reason = next(iter(previous[symbol])), "unique_HGNC_previous_symbol"
        else:
            reason = "ambiguous_or_unresolved_symbol"
        rows.append(dict(source_record=row.source_record, recovered_gene_id=gene, identity_decision=reason,
            official_history_chain=chain, all_symbol_candidates=sorted(all_name_ids),
            source_original_symbol=symbol, source_original_explicit_id=explicit))
    audit = source.copy().merge(pd.DataFrame(rows), on="source_record", validate="one_to_one")
    audit["legacy_gene_id"] = audit.gene_id
    audit["legacy_eligible"] = audit.eligible_audit
    audit["gene_id"] = audit.recovered_gene_id
    primary = audit.classified_noncontrol.astype(bool) if "classified_noncontrol" in audit else pd.Series(True, index=audit.index)
    scoped = audit.gene_id.where(primary)
    duplicate = primary & scoped.notna() & scoped.duplicated(keep=False)
    audit["new_duplicate_canonical"] = duplicate
    audit["recovered_eligible"] = primary & audit.numeric_valid.astype(bool) & audit.gene_id.notna() & ~duplicate
    audit["recovery_exclusion"] = ""
    audit.loc[audit.gene_id.isna(), "recovery_exclusion"] = audit.identity_decision
    audit.loc[duplicate, "recovery_exclusion"] = "duplicate_after_recovery_all_excluded"
    audit.loc[~audit.numeric_valid.astype(bool), "recovery_exclusion"] = "invalid_numeric"
    audit.loc[~primary, "recovery_exclusion"] = "source_control_or_unclassified"
    audit["newly_eligible_record"] = audit.recovered_eligible & ~audit.legacy_eligible
    audit["lost_legacy_record"] = audit.legacy_eligible & ~audit.recovered_eligible
    return audit
