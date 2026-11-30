"""Small independent fixtures for public evidence and matching safeguards."""
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from phenotype_network_v0.evaluation.cardio_optimization import (
    gene_lookups, map_published_pops, matched_hpo_controls, module_connectivity,
    ontology_neighborhood, read_xlsx_sheet, resolve_published_gene, sheet_table,
)
from phenotype_network_v0.evaluation.cardio_optimization_v2 import rerank_scored_exact_ties


def catalogue() -> pd.DataFrame:
    return pd.DataFrame({"gene_id": ["1", "2", "3"], "tax_id": ["9606"] * 3,
        "gene_symbol": ["A", "B", "C"], "dbXrefs": ["Ensembl:ENSG001", "Ensembl:ENSG002", ""]})


def test_current_identifier_conflict_and_ambiguity_rejected() -> None:
    ens, symbols = gene_lookups(catalogue())
    assert resolve_published_gene("ENSG001.2", "A", ens, symbols) == ("1", "unique_current_ensembl")
    assert resolve_published_gene("ENSG001", "B", ens, symbols)[0] is None
    assert resolve_published_gene("", "old_alias", ens, symbols)[0] is None
    assert resolve_published_gene("", "A", ens, {"A": {"1", "2"}})[0] is None
    with pytest.raises(ValueError, match="human"):
        gene_lookups(catalogue().assign(tax_id="10090"))


def test_pops_repeated_loci_accounting_and_conflicting_scores() -> None:
    rows = [("A", "ENSG001", "1.0"), ("A", "ENSG001", "1.0"),
            ("B", "ENSG002", "2.0"), ("B", "ENSG002", "3.0"),
            ("C", "", "nan"), ("unknown", "", "1.0")]
    table = pd.DataFrame([{"Gene": symbol, "ENSGID": ens, "Score": score,
        "Association_ID": str(i), "rsID": "rs1", "source_excel_row": i + 4}
        for i, (symbol, ens, score) in enumerate(rows)])
    evidence, audit, lineage, qc = map_published_pops(table, catalogue())
    assert evidence.gene_id.tolist() == ["1"]
    assert evidence.iloc[0].source_excel_rows == [4, 5]
    assert len(audit) == 4 and len(lineage) == 6
    assert qc["collapsed_duplicate_locus_rows"] == 1 and qc["row_accounting_passed"]
    assert set(audit.reason) == {"conflicting_published_global_score", "invalid_pops_score", "unresolved_current_identifier"}


def test_exact_ties_only_and_unscored_tail_fixed() -> None:
    primary = pd.DataFrame({"gene_id": ["1", "2", "3", "4", "5"],
        "score": [1., 1., .9, 0., 0.], "scored": [True, True, True, False, False], "rank": [1, 2, 3, 4, 5]})
    evidence = pd.DataFrame({"gene_id": ["2", "3", "5"], "pops_score": [1., 100., 1000.]})
    result = rerank_scored_exact_ties(primary, evidence)
    assert result.gene_id.tolist() == ["2", "1", "3", "4", "5"]
    assert np.array_equal(result.set_index("gene_id").loc[primary.gene_id, "score"], primary.score)
    assert result.loc[~result.scored, "rank_delta"].eq(0).all()
    with pytest.raises(ValueError, match="Duplicate"):
        rerank_scored_exact_ties(primary, pd.concat([evidence, evidence]))


def test_unscored_interleaving_rejected() -> None:
    primary = pd.DataFrame({"gene_id": ["1", "2"], "score": [0., 1.], "scored": [False, True], "rank": [1, 2]})
    with pytest.raises(ValueError, match="precede"):
        rerank_scored_exact_ties(primary, pd.DataFrame({"gene_id": [], "pops_score": []}))


def test_xlsx_sheet_and_explicit_headers(tmp_path: Path) -> None:
    path = tmp_path / "public.xlsx"
    ns = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("xl/workbook.xml", f'<workbook {ns} xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets><sheet name="ST24" r:id="rId1"/></sheets></workbook>')
        archive.writestr("xl/_rels/workbook.xml.rels", '<Relationships><Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>')
        archive.writestr("xl/sharedStrings.xml", f'<sst {ns}><si><t>Gene</t></si><si><r><t>AB</t></r><r><t>C</t></r></si></sst>')
        archive.writestr("xl/worksheets/sheet1.xml", f'<worksheet {ns}><sheetData><row r="3"><c r="A3" t="s"><v>0</v></c></row><row r="4"><c r="A4" t="s"><v>1</v></c></row></sheetData></worksheet>')
    table = sheet_table(read_xlsx_sheet(path, "ST24"), {"Gene"})
    assert table.to_dict("records") == [{"source_excel_row": 4, "Gene": "ABC"}]
    with pytest.raises(ValueError, match="sheet"):
        read_xlsx_sheet(path, "ST29")
    with pytest.raises(ValueError, match="header"):
        sheet_table(read_xlsx_sheet(path, "ST24"), {"Score"})
    with zipfile.ZipFile(path, "a") as archive:
        with pytest.warns(UserWarning, match="Duplicate name"):
            archive.writestr("xl/worksheets/sheet1.xml", f'<worksheet {ns}><sheetData><row r="1"><c r="A1"><f>1+1</f></c></row></sheetData></worksheet>')
    with pytest.raises(ValueError, match="Uncached formula"):
        read_xlsx_sheet(path, "ST24")


def test_directed_ontology_exclusions_and_matching_determinism() -> None:
    edges = pd.DataFrame({"child_hpo_id": ["target", "sibling", "desc", "cardiac_child"],
                          "parent_hpo_id": ["root", "root", "target", "cardiac"]})
    assert ontology_neighborhood(edges, "target", descendants=False) == {"root", "target"}
    assert ontology_neighborhood(edges, "target", descendants=True) == {"target", "desc"}
    terms = ["target", "root", "desc", "cardiac", "cardiac_child", "sibling", "other", "obsolete"]
    nodes = pd.DataFrame({"node_index": range(8), "node_id": terms, "node_type": "phenotype"})
    hpo = pd.DataFrame({"hpo_id": terms, "hpo_name": terms, "is_obsolete": [False] * 7 + [True]})
    ic = pd.DataFrame({"hpo_id": terms, "ic": [3.] * 8})
    matrix = csr_matrix((np.ones(8), (range(8), [0] * 8)), shape=(8, 8))
    settings = {"cardiac_branch_root": "cardiac", "maximum_ic_difference": .5,
        "maximum_degree_ratio": 2., "minimum_controls": 2, "requested_controls": 2}
    a, audit, qc = matched_hpo_controls(nodes, hpo, ic, edges, matrix, "target", settings, seed=42)
    b, _, _ = matched_hpo_controls(nodes, hpo, ic, edges, matrix, "target", settings, seed=42)
    assert a.equals(b) and set(a.hpo_id) == {"sibling", "other"}
    assert qc["input_hpo_nodes"] == 8 and qc["eligible_pool"] == 2
    with pytest.raises(ValueError, match="no adaptive"):
        matched_hpo_controls(nodes, hpo, ic, edges, matrix, "target", {**settings, "minimum_controls": 3}, seed=42)


def test_pathway_connectivity_distinct_from_core_ppi() -> None:
    nodes = pd.DataFrame({"node_index": range(3), "node_type": ["gene", "gene", "pathway"], "node_id": ["1", "2", "P"]})
    zero = csr_matrix((3, 3))
    gp = csr_matrix(([1., 1.], ([0, 1], [2, 2])), shape=(3, 3))
    modules = pd.DataFrame([{"module_id": "M1", "node_indices": [0, 1, 2], "stable_core_gene_ids": ["1", "2"], "passes_stability_gate": True}])
    result = module_connectivity(modules, {"gene_gene": zero, "gene_pathway": gp, "pathway_gene": gp.T, "pathway_pathway": zero}, nodes)
    assert result.iloc[0].module_components_with_pathways == 1
    assert result.iloc[0].core_gene_ppi_components == 2
    assert not result.iloc[0].core_is_independently_connected_ppi_module
