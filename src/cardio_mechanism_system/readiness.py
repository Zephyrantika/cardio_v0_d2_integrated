"""Audited core-disease inputs without inventing patients or benchmark labels."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any

import pandas as pd
import yaml

from cardio_mechanism_system.io import file_hash, write_json
from cardio_mechanism_system.pipeline import _safe_destination

CORE_CASES = (
    ("MONDO:0021661", "冠状动脉粥样硬化", "HP:0001677", "Coronary atherosclerosis (PheCode 411.4)"),
    ("MONDO:0005068", "心肌梗死", "HP:0001658", "Myocardial infarction"),
    ("MONDO:0005252", "心力衰竭", "HP:0001635", "Heart failure"),
)


def prepare_core_inputs(config: dict[str, Any], *, run_id: str, fold: int = 0) -> Path:
    """Create minimum disease-defining HPO queries and quarantined trait proposals.

    A defining ontology feature is not a complete clinical phenotype profile.
    Candidate trait mappings remain unreviewed and are NOT connected to evidence
    evaluation. Benchmark labels are inspected only in this readiness audit.
    """
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,100}", run_id) or run_id in {".", ".."} or fold < 0:
        raise ValueError("Unsafe core input run identifier or fold")
    paths = config["resolved_paths"]
    folder = paths["output_root"] / run_id / "core_inputs"
    _safe_destination(folder, paths)
    folder.mkdir(parents=True, exist_ok=False)
    hpo_path = paths["processed"] / "hpo_nodes.parquet"
    hpo = pd.read_parquet(hpo_path).set_index("hpo_id")
    phenotypes = pd.read_parquet(paths["processed"] / "cardiovascular_disease_phenotypes.parquet")
    labels = pd.read_parquet(paths["processed"] / "cardiovascular_disease_genes.parquet")
    train = set((paths["folds"] / f"fold_{fold}" / "train_diseases.txt").read_text(encoding="utf-8").splitlines())
    gwas_path = paths["processed"] / "gwas_gene_support.parquet"
    gwas = pd.read_parquet(gwas_path, columns=["trait", "mapping_method"]) if gwas_path.exists() else pd.DataFrame(columns=["trait", "mapping_method"])
    readiness, proposals, audit = [], [], []
    for disease, name, term, trait in CORE_CASES:
        valid = term in hpo.index and not bool(hpo.loc[term, "is_obsolete"])
        if valid and disease not in train:
            payload = {
                "query_id": disease.replace(":", "_") + "_minimal", "disease_id": disease, "fold": fold,
                "phenotypes": [{"id": term, "weight": 1.,
                                "source": f"HPO ontology defining feature; https://hpo.jax.org/browse/term/{term}; not a patient"}],
                "clinical_measurements": [],
            }
            (folder / f"{disease.replace(':', '_')}.yaml").write_text(
                yaml.safe_dump(payload, allow_unicode=True, sort_keys=False), encoding="utf-8",
            )
        else:
            audit.append({"disease_id": disease, "original_id": term,
                          "reason": "missing_or_obsolete_hpo" if not valid else "disease_in_training_split"})
        existing = phenotypes.loc[phenotypes.disease_id.eq(disease)]
        known = labels.loc[labels.disease_id.eq(disease)].gene_id.nunique()
        readiness.append({
            "disease_id": disease, "disease_name": name, "defining_hpo_id": term,
            "hpo_name": str(hpo.loc[term, "hpo_name"]) if valid else "",
            "existing_phenotype_count": len(existing), "known_gene_count": known,
            "query_status": "minimal_ontology_query_not_clinical_profile" if valid and disease not in train else "not_ready",
            "gene_recovery_evaluable": known > 0, "human_profile_review": "required",
        })
        selected = gwas.loc[gwas.trait.eq(trait)]
        proposals.append({
            "disease_id": disease, "trait": trait, "mapping_method": "exact_label_candidate_requires_review",
            "review_status": "pending", "matching_input_records": len(selected),
            "gene_mapping_methods": sorted(set(selected.mapping_method.astype(str))),
            "used_in_training": False, "usable_as_independent_evidence": False,
            "review_note": "Review disease/trait scope AND original GWAS variant-to-gene mapping; symbol resolution alone is not gene causality.",
        })
    pd.DataFrame(readiness).to_parquet(folder / "core_readiness.parquet", index=False)
    pd.DataFrame(proposals).to_parquet(folder / "gwas_mapping_proposals.parquet", index=False)
    pd.DataFrame(audit, columns=["disease_id", "original_id", "reason"]).to_parquet(folder / "input_audit.parquet", index=False)
    write_json(folder / "manifest.json", {
        "status": "prepared_with_explicit_review_requirements", "hpo_sha256": file_hash(hpo_path),
        "gwas_sha256": file_hash(gwas_path) if gwas_path.exists() else None,
        "input_disease_count": len(CORE_CASES), "output_query_count": len(list(folder.glob("*.yaml"))),
        "removed_query_count": len(audit), "unresolved_count": len(audit), "fold": fold,
        "mapping_proposals_are_not_active_evidence": True, "patient_data_used": False,
        "hpo_input_scope": "minimal_disease_defining_ontology_features",
    })
    from cardio_mechanism_system.report import _markdown_table
    (folder / "README.md").write_text(
        "# 核心疾病输入准备\n\n" + _markdown_table(pd.DataFrame(readiness))
        + "\n\n查询只含疾病定义性 HPO，不是完整表型谱，也不是患者数据。默认使用 `--engine rwr`；"
        "现有 HiPhive 冻结库不含这些查询，不能套用其他疾病分数。\n"
        "缺少阳性标签时不执行 `--evaluate`。不要把单个背景 fold 的结果称为核心疾病五折性能。\n"
        "心衰查询使用 HP:0001635（Congestive heart failure），范围窄于所有心衰，"
        "只作最小演示输入，仍需专家补充并审定完整表型谱。\n"
        "GWAS 映射建议被隔离，未经人工核验不得连接证据配置；"
        "既有 GWAS symbol 映射不代表已验证 variant-to-gene 关系。\n",
        encoding="utf-8",
    )
    return folder
