"""Offline OBO named-class hierarchy extraction, without executing OWL reasoning."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

PHENOTYPE_ID = re.compile(r"(?:HP|MP|UPHENO):\d+")


@dataclass(frozen=True)
class PhenotypeOntology:
    """Active nodes, named-class edges, safe replacements and exclusions."""

    nodes: pd.DataFrame
    edges: pd.DataFrame
    replacements: dict[str, str]
    audit: pd.DataFrame
    qc: dict[str, Any]


def parse_phenotype_obo(path: Path, *, prefixes: tuple[str, ...]) -> PhenotypeOntology:
    """Read named is_a/equivalent_to axioms; audit rather than guess other axioms."""
    terms: dict[str, dict[str, Any]] = {}
    audits: list[dict[str, Any]] = []
    metadata: dict[str, str] = {}
    current: dict[str, Any] | None = None
    stanza = ""
    term_count = 0

    def flush() -> None:
        nonlocal current, term_count
        if current is None:
            return
        term_count += 1
        identifier = current.get("id", "")
        if not PHENOTYPE_ID.fullmatch(identifier) or not identifier.startswith(prefixes):
            audits.append({
                "term_id": identifier, "source_row": current["source_row"],
                "reason": "outside_selected_phenotype_namespace", "axiom": "",
            })
        elif identifier in terms:
            raise ValueError(f"Duplicate ontology term: {identifier}")
        else:
            terms[identifier] = current
        current = None

    with path.open(encoding="utf-8") as stream:
        for line_number, raw in enumerate(stream, start=1):
            line = raw.strip()
            if line.startswith("[") and line.endswith("]"):
                flush()
                stanza = line
                if stanza == "[Term]":
                    current = {
                        "source_row": line_number, "parents": [], "equivalents": [],
                        "replaced_by": [], "projections": [],
                    }
                continue
            if not line or line.startswith("!"):
                continue
            if ": " not in line:
                audits.append({
                    "term_id": current.get("id", "") if current else "",
                    "source_row": line_number, "reason": "unparsed_nonempty_line", "axiom": line,
                })
                continue
            tag, value = line.split(": ", 1)
            if not stanza and tag in {"data-version", "ontology"}:
                metadata[tag] = value
            if current is None:
                continue
            if tag in {"id", "name", "is_obsolete"}:
                current[tag] = value
            elif tag in {"is_a", "equivalent_to", "replaced_by"}:
                target = value.split()[0]
                field = {"is_a": "parents", "equivalent_to": "equivalents", "replaced_by": "replaced_by"}[tag]
                current[field].append((target, line_number))
            elif tag in {"intersection_of", "relationship", "union_of", "disjoint_from"}:
                audits.append({
                    "term_id": current.get("id", ""), "source_row": line_number,
                    "reason": "logical_or_non_subclass_axiom_not_interpreted", "axiom": line,
                })
            elif tag == "property_value" and "crossSpecies" in value:
                fields = value.split()
                if (len(fields) >= 2 and fields[0] == "vocab:crossSpeciesExactMatch"
                        and re.fullmatch(r"UPHENO:\d+", fields[1])
                        and ('mapping_justification="vocab:LogicalReasoning"' in value
                             or 'mapping_justification="vocab:ManualMappingCuration"' in value)):
                    current["projections"].append((fields[1], line_number, line))
                else:
                    audits.append({
                        "term_id": current.get("id", ""), "source_row": line_number,
                        "reason": "unsupported_cross_species_mapping", "axiom": line,
                    })
        flush()
    active = {key: value for key, value in terms.items() if value.get("is_obsolete") != "true"}
    replacements: dict[str, str] = {}
    for key in terms.keys() - active.keys():
        current_id, seen = key, set()
        while current_id not in active:
            if current_id in seen or current_id not in terms:
                break
            seen.add(current_id)
            targets = {target for target, _ in terms[current_id]["replaced_by"]}
            if len(targets) != 1:
                break
            current_id = next(iter(targets))
        if current_id in active:
            replacements[key] = current_id
        audits.append({
            "term_id": key, "source_row": terms[key]["source_row"], "axiom": current_id,
            "reason": "obsolete_unique_replacement" if key in replacements else "unresolved_obsolete_term",
        })
    edges = []
    input_named_edges = sum(
        len(term["parents"]) + len(term["equivalents"]) + len(term["projections"])
        for term in active.values()
    )
    for identifier, term in sorted(active.items()):
        for field, relation in (("parents", "is_a"), ("equivalents", "equivalent_to"),
                                ("projections", "cross_species_exact_projection")):
            for entry in term[field]:
                original, line_number = entry[:2]
                target = replacements.get(original, original)
                if target not in active:
                    audits.append({
                        "term_id": identifier, "source_row": line_number,
                        "reason": "non_selected_or_unresolved_named_target", "axiom": f"{relation} {original}",
                    })
                elif identifier == target:
                    audits.append({
                        "term_id": identifier, "source_row": line_number,
                        "reason": "self_named_axiom", "axiom": f"{relation} {original}",
                    })
                else:
                    edges.append({
                        "child_id": identifier, "parent_id": target, "relation": relation,
                        "source_row": line_number, "original_target_id": original,
                        "original_axiom": entry[2] if len(entry) == 3 else f"{relation}: {original}",
                    })
    raw_edges = pd.DataFrame(edges, columns=[
        "child_id", "parent_id", "relation", "source_row", "original_target_id", "original_axiom",
    ])
    duplicates = raw_edges.duplicated(["child_id", "parent_id", "relation"])
    if duplicates.any():
        duplicate_audit = raw_edges.loc[duplicates].rename(columns={"child_id": "term_id"})
        duplicate_audit["reason"], duplicate_audit["axiom"] = "duplicate_named_axiom", ""
        audits.extend(duplicate_audit.to_dict("records"))
    edge_table = raw_edges.loc[~duplicates].reset_index(drop=True)
    nodes = pd.DataFrame([{
        "term_id": identifier, "name": term.get("name", ""), "source_row": term["source_row"],
    } for identifier, term in sorted(active.items())], columns=["term_id", "name", "source_row"])
    audit = pd.DataFrame(audits)
    return PhenotypeOntology(nodes, edge_table, replacements, audit, {
        "input_records": term_count, "output_records": len(nodes),
        "removed_records": term_count - len(nodes), "replaced_records": len(replacements),
        "unresolved_identifiers": int(audit.reason.eq("unresolved_obsolete_term").sum()) if len(audit) else 0,
        "input_named_edges": input_named_edges, "output_named_edges": len(edge_table),
        "removed_named_edges": input_named_edges - len(edge_table),
        "duplicate_edges": int(duplicates.sum()), "metadata": metadata,
        "reasoning": (
            "preclassified named-class axioms plus justified crossSpeciesExactMatch projection "
            "to UPHENO; projections are directed semantic links, not biological equivalence"
        ),
    })
