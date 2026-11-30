"""Protect genome orientation, effect alleles and complete row accounting."""
import pandas as pd
import pytest

from cardio_mechanism_system.data_chain_genetics import harmonize_regional_snps, read_chain_blocks


def _tables():
    blocks = read_chain_blocks("chain 1 chr19 1000 + 100 110 chr19 2000 + 300 310 1\n10\n", "19", 101, 110)
    g = pd.DataFrame([dict(rsID="rs1", CHROM="19", POS_b37="101", REF="A", ALT="C", N="1000",
        POOLED_ALT_AF=".2", EFFECT_SIZE=".1", SE=".02")])
    q = pd.DataFrame([dict(molecular_trait_id="GENE", chromosome="19", position="301", ref="A", alt="C",
        maf=".2", beta=".5", se=".1", an="400", variant="chr19_301_A_C")])
    return blocks, g, q


def test_unique_coordinate_conversion_and_effect_allele_reversal():
    blocks, g, q = _tables()
    result, ga, qa, summary = harmonize_regional_snps(g, q, blocks, target_ensembl="GENE")
    assert result.position_GRCh38.tolist() == [301] and result.QTL_beta_aligned.tolist() == [.5]
    assert len(ga) == len(g) and len(qa) == len(q)
    assert not summary["colocalization_computed"]
    q["ref"], q["alt"] = "C", "A"
    result, *_ = harmonize_regional_snps(g, q, blocks, target_ensembl="GENE")
    assert result.QTL_beta_aligned.iloc[0] == -.5 and result.QTL_beta_flip.iloc[0]


def test_reverse_chain_uses_reverse_coordinate_and_complemented_alleles():
    blocks, g, q = _tables()
    blocks = read_chain_blocks("chain 1 chr19 1000 + 100 110 chr19 2000 - 300 310 1\n10\n", "19", 101, 110)
    q["position"], q["ref"], q["alt"] = "1700", "T", "G"
    result, *_ = harmonize_regional_snps(g, q, blocks, target_ensembl="GENE")
    assert result.position_GRCh38.iloc[0] == 1700 and result.liftover_strand.iloc[0] == "-"


@pytest.mark.parametrize("mode,reason", [("duplicate", "no_unique_allele_matched_liver_QTL"),
    ("other_gene", "no_unique_allele_matched_liver_QTL"), ("palindromic", "palindromic"),
    ("rare", "not_common_valid"), ("unmapped", "nonunique_or_unmapped")])
def test_harmonization_preserves_rejected_records_without_fabricating_matches(mode, reason):
    blocks, g, q = _tables()
    if mode == "duplicate": q = pd.concat([q, q], ignore_index=True)
    elif mode == "other_gene": q["molecular_trait_id"] = "OTHER"
    elif mode == "palindromic": g["ALT"] = "T"
    elif mode == "rare": g["POOLED_ALT_AF"] = ".001"
    elif mode == "unmapped": g["POS_b37"] = "500"
    result, ga, qa, _ = harmonize_regional_snps(g, q, blocks, target_ensembl="GENE")
    assert result.empty and len(ga) == len(g) and len(qa) == len(q)
    assert reason in ga.reason.iloc[0]
