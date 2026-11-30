"""Audited coordinate and allele alignment; never infer colocalization from overlap."""
from __future__ import annotations

from typing import Any
import re

import numpy as np
import pandas as pd


def read_chain_blocks(text: str, chromosome: str, start: int, end: int) -> pd.DataFrame:
    """Read UCSC chain blocks intersecting a 1-based closed input region."""
    records = []
    chain: list[str] | None = None
    target_pos = query_pos = 0
    for line in text.splitlines():
        fields = line.split()
        if not fields:
            chain = None
            continue
        if fields[0] == "chain":
            if len(fields) != 13 or fields[4] != "+":
                raise ValueError("Unsupported chain header or target strand")
            chain = fields
            target_pos, query_pos = int(fields[5]), int(fields[10])
            continue
        if chain is None or len(fields) not in {1, 3}:
            raise ValueError("Malformed chain block")
        size = int(fields[0])
        if size <= 0:
            raise ValueError("Invalid chain block size")
        if chain[2].removeprefix("chr") == chromosome.removeprefix("chr") and target_pos < end and target_pos + size >= start:
            records.append(dict(old_chromosome=chain[2].removeprefix("chr"), old_start0=target_pos,
                old_end0=target_pos + size, new_chromosome=chain[7].removeprefix("chr"),
                query_start0=query_pos, query_size=int(chain[8]), strand=chain[9], chain_id=chain[12]))
        if len(fields) == 3:
            target_pos += size + int(fields[1]); query_pos += size + int(fields[2])
        else:
            chain = None
    return pd.DataFrame(records, columns=["old_chromosome", "old_start0", "old_end0", "new_chromosome", "query_start0", "query_size", "strand", "chain_id"])


def harmonize_regional_snps(
    gwas: pd.DataFrame, qtl: pd.DataFrame, blocks: pd.DataFrame, *, target_ensembl: str,
    minimum_maf: float = .05,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Match uniquely lifted common SNPs, audit all original rows and align effects."""
    if not 0 < minimum_maf < .5:
        raise ValueError("Invalid common-variant MAF rule")
    q = qtl.copy()
    q["original_row"] = np.arange(len(q))
    q["qtl_rejection_reason"] = np.where(q.molecular_trait_id.str.split(".", regex=False).str[0].eq(target_ensembl), "", "other_molecular_trait")
    ref = q.ref.astype(str).str.upper(); alt = q.alt.astype(str).str.upper()
    snp = ref.str.fullmatch("[ACGT]") & alt.str.fullmatch("[ACGT]") & ref.ne(alt)
    maf = pd.to_numeric(q.maf, errors="coerce")
    beta, se = pd.to_numeric(q.beta, errors="coerce"), pd.to_numeric(q.se, errors="coerce")
    alleles = pd.to_numeric(q.an, errors="coerce")
    valid = snp & maf.between(minimum_maf, .5) & np.isfinite(beta) & np.isfinite(se) & se.gt(0) & alleles.gt(0)
    q.loc[q.qtl_rejection_reason.eq("") & ~valid, "qtl_rejection_reason"] = "not_common_valid_biallelic_SNP"
    q["variant_key"] = q.chromosome.str.removeprefix("chr") + ":" + q.position.astype(str) + ":" + ref + ":" + alt
    selected = q.loc[q.qtl_rejection_reason.eq("")]
    duplicate = set(selected.loc[selected.variant_key.duplicated(keep=False), "variant_key"])
    q.loc[q.variant_key.isin(duplicate) & q.qtl_rejection_reason.eq(""), "qtl_rejection_reason"] = "duplicate_molecular_variant_identity"
    selected = q.loc[q.qtl_rejection_reason.eq("")].set_index("variant_key")
    complement = str.maketrans("ACGT", "TGCA")
    accepted, audits = [], []
    for source_row, row in enumerate(gwas.itertuples(index=False)):
        audit = dict(source_row=source_row, source_variant_id=row.rsID, position_GRCh37=row.POS_b37,
            included=False, reason="", position_GRCh38=None, chain_id=None)
        r, a = str(row.REF).upper(), str(row.ALT).upper()
        try:
            position, freq = int(row.POS_b37), float(row.POOLED_ALT_AF)
            effect, error, sample_size = float(row.EFFECT_SIZE), float(row.SE), float(row.N)
        except (ValueError, TypeError):
            audit["reason"] = "invalid_numeric_GWAS_statistics"; audits.append(audit); continue
        if not re.fullmatch("[ACGT]", r) or not re.fullmatch("[ACGT]", a) or r == a:
            audit["reason"] = "not_biallelic_SNP"; audits.append(audit); continue
        if not np.isfinite([freq, effect, error, sample_size]).all() or error <= 0 or sample_size <= 0 or not minimum_maf <= freq <= 1 - minimum_maf:
            audit["reason"] = "not_common_valid_GWAS_SNP"; audits.append(audit); continue
        if {r, a} in ({"A", "T"}, {"C", "G"}):
            audit["reason"] = "palindromic_SNP_conservatively_excluded"; audits.append(audit); continue
        matching = blocks.loc[blocks.old_chromosome.eq(str(row.CHROM)) & blocks.old_start0.le(position - 1) & blocks.old_end0.gt(position - 1)]
        locations = []
        for block in matching.itertuples(index=False):
            query_position = block.query_start0 + (position - 1 - block.old_start0)
            new_position = query_position + 1 if block.strand == "+" else block.query_size - query_position
            locations.append((block.new_chromosome, new_position, block.strand, block.chain_id))
        if len(locations) != 1:
            audit["reason"] = "nonunique_or_unmapped_liftover"; audits.append(audit); continue
        chromosome, lifted, strand, chain_id = locations[0]
        audit.update(position_GRCh38=lifted, chain_id=chain_id)
        if strand == "-":
            r, a = r.translate(complement), a.translate(complement)
        forward, reverse = f"{chromosome}:{lifted}:{r}:{a}", f"{chromosome}:{lifted}:{a}:{r}"
        if forward in selected.index:
            match, sign = selected.loc[forward], 1
        elif reverse in selected.index:
            match, sign = selected.loc[reverse], -1
        else:
            audit["reason"] = "no_unique_allele_matched_liver_QTL"; audits.append(audit); continue
        audit.update(included=True, reason="unique_lifted_allele_match")
        accepted.append(dict(chromosome_GRCh38=chromosome, position_GRCh38=lifted, position_GRCh37=position,
            effect_allele_GRCh38=a, other_allele_GRCh38=r, source_GWAS_variant=row.rsID,
            source_QTL_variant=match.variant, gene_ensembl=target_ensembl,
            GWAS_beta=effect, GWAS_se=error, GWAS_N=sample_size, GWAS_MAF=min(freq, 1-freq),
            QTL_beta_aligned=float(match.beta) * sign, QTL_se=float(match.se), QTL_MAF=float(match.maf),
            QTL_N=float(match.an) / 2, QTL_beta_flip=sign == -1, liftover_strand=strand,
            source_GWAS_row=source_row, source_QTL_row=int(match.original_row),
            reference_genome_sequence_independently_validated=False, colocalization_computed=False))
        audits.append(audit)
    result, audit = pd.DataFrame(accepted), pd.DataFrame(audits)
    summary = dict(GWAS_input_rows=len(gwas), QTL_region_input_rows=len(qtl),
        QTL_eligible_target_common_SNPS=len(selected), harmonized_SNPs=len(result),
        GWAS_reason_counts=audit.reason.value_counts().to_dict(),
        QTL_reason_counts=q.qtl_rejection_reason.value_counts().to_dict(),
        minimum_MAF=minimum_maf, palindromic_policy="conservative_exclusion",
        original_builds_preserved=True, colocalization_computed=False,
        ancestry_match_verified=False, effects_share_same_phenotype_scale=False)
    return result, audit, q, summary
