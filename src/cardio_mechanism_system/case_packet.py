"""Prepare an audited coronary research case, without changing models or labels."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

import pandas as pd
import yaml

from cardio_mechanism_system.io import configure_logger, file_hash, write_json
from cardio_mechanism_system.report import _markdown_table

ROLES = {
    "defining", "conditional_imaging", "conditional_symptom", "risk_factor",
    "complication", "subtype", "nonspecific", "intervention_outcome",
    "alternative_mechanism",
}
AUDIT_COLUMNS = ["table", "row", "original_id", "resolved_id", "reason", "record_count"]


def _json_api(url: str) -> dict[str, Any]:
    request = Request(url, headers={"User-Agent": "CardioCasePacket/1.0 (metadata verification)"})
    try:
        with urlopen(request, timeout=30) as response:
            return json.load(response)
    except OSError as error:
        # Use the system TLS transport if Python's TLS connection is reset.
        # Keep HTTPS verification; use argument arrays, never a shell.
        executable = shutil.which("curl.exe" if os.name == "nt" else "curl")
        if executable is None:
            raise
        configure_logger().warning("metadata_tls_transport_fallback error=%s", error)
        result = subprocess.run(
            [executable, "--fail", "--silent", "--show-error", "--max-time", "30",
             "--proto", "=https", url],
            capture_output=True, text=True, encoding="utf-8", timeout=35, check=False,
        )
        if result.returncode:
            raise OSError(f"HTTPS metadata fetch failed: {result.stderr.strip()}") from error
        return json.loads(result.stdout)


def fetch_source_metadata(sources: list[dict[str, Any]], folder: Path) -> None:
    """Save new DOI/PMID API snapshots; do not fetch full texts or overwrite caches."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    logger = configure_logger()
    for source in sources:
        if not source.get("doi"):
            continue
        identifier = source["id"]
        if not re.fullmatch(r"[A-Za-z0-9_-]+", identifier):
            raise ValueError("Unsafe source identifier")
        doi = str(source["doi"]).lower().strip()
        endpoints = {
            "crossref": "https://api.crossref.org/works/" + quote(doi, safe=""),
            "europepmc": "https://www.ebi.ac.uk/europepmc/webservices/rest/search?" + urlencode({
                "query": f'DOI:"{doi}" AND SRC:MED', "format": "json",
                "resultType": "core", "pageSize": 5,
            }),
        }
        for provider, url in endpoints.items():
            envelope: dict[str, Any] = {
                "source_id": identifier, "provider": provider, "url": url,
                "retrieved_at": datetime.now(timezone.utc).isoformat(),
            }
            try:
                envelope["response"] = _json_api(url)
                envelope["status"] = "retrieved"
            except (OSError, ValueError, subprocess.TimeoutExpired) as error:
                envelope.update(status="failed", error=str(error))
                logger.warning("source_metadata_failed source=%s provider=%s error=%s", identifier, provider, error)
            write_json(folder / f"{identifier}.{provider}.json", envelope)
    logger.info("source_metadata_saved folder=%s", folder)


def _source_table(
    sources: list[dict[str, Any]], paths: dict[str, Path], cache: Path | None,
    local_pmids: set[str],
) -> tuple[pd.DataFrame, dict[str, str], list[dict[str, Any]]]:
    rows, hashes, audits = [], {}, []
    for index, source in enumerate(sources):
        row = dict(source)
        row.update(
            bibliographic_status="not_fetched", independent_validation_approved=False,
            local_gwas_publication_overlap=False,
        )
        if source["kind"] == "local_ontology":
            path = paths[source["path_key"]]
            hashes[str(path)] = file_hash(path)
            row["bibliographic_status"] = "local_frozen_file"
            row["sha256"] = hashes[str(path)]
        else:
            evidence = {}
            for provider in ("crossref", "europepmc"):
                path = cache / f"{source['id']}.{provider}.json" if cache else None
                if path is not None and path.is_file():
                    hashes[str(path)] = file_hash(path)
                    evidence[provider] = json.loads(path.read_text(encoding="utf-8"))
            cr = evidence.get("crossref", {}).get("response", {}).get("message", {})
            ep = evidence.get("europepmc", {}).get("response", {}).get("resultList", {}).get("result", [])
            doi = str(source["doi"]).strip().lower()
            match = [
                item for item in ep if str(item.get("doi", "")).lower() == doi
                and str(item.get("id")) == str(source["pmid"]) and item.get("source") == "MED"
            ]
            verified = str(cr.get("DOI", "")).lower() == doi and len(match) == 1
            row["bibliographic_status"] = "doi_pmid_cross_verified" if verified else "not_verified"
            row["local_gwas_publication_overlap"] = str(source["pmid"]) in local_pmids
            row["independence_status"] = (
                "publication_already_in_local_gwas_not_held_out"
                if row["local_gwas_publication_overlap"] else "ranker_graph_and_sample_overlap_not_reviewed"
            )
            if verified:
                item = match[0]
                row.update(
                    title=item["title"], year=str(item["pubYear"]), pmcid=item.get("pmcid", ""),
                    journal="; ".join(cr.get("container-title", [])),
                    verified_doi=doi, verified_pmid=str(item["id"]),
                    verification_scope="bibliography_and_abstract_only_not_clinician_approval",
                )
            else:
                audits.append({
                    "table": "sources", "row": index, "original_id": source["id"],
                    "resolved_id": doi, "reason": "bibliography_not_cross_verified", "record_count": 1,
                })
        rows.append(row)
    return pd.DataFrame(rows), hashes, audits


def curate_phenotypes(
    candidates: list[Any], hpo: pd.DataFrame, obsolete: pd.DataFrame, source_ids: set[str],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Resolve HPO IDs, quarantine nondefining roles, and preserve every rejection."""
    if hpo.hpo_id.duplicated().any():
        raise ValueError("Duplicate ontology identifiers")
    ontology = hpo.set_index("hpo_id").to_dict("index")
    replacements = {}
    if not obsolete.empty:
        for original, group in obsolete.groupby("original_hpo_id"):
            values = set(group.replacement_hpo_id.dropna().astype(str))
            replacements[str(original)] = next(iter(values)) if len(values) == 1 else ""
    records, audits, seen = [], [], set()
    unresolved = 0
    for index, item in enumerate(candidates):
        original = str(item.get("id", "")) if isinstance(item, dict) else str(item)
        term = original

        def audit(reason: str) -> None:
            audits.append({
                "table": "phenotypes", "row": index, "original_id": original,
                "resolved_id": term, "reason": reason, "record_count": 1,
            })

        if (
            not isinstance(item, dict) or not re.fullmatch(r"HP:[0-9]{7}", original)
            or not isinstance(item.get("role"), str) or item["role"] not in ROLES
            or not isinstance(item.get("references"), list) or not item["references"]
            or not all(isinstance(value, str) for value in item["references"])
            or not set(item["references"]) <= source_ids
            or not str(item.get("location", "")).strip() or not str(item.get("note", "")).strip()
        ):
            audit("malformed_or_missing_provenance")
            unresolved += 1
            continue
        visited = set()
        while term not in ontology or bool(ontology[term].get("is_obsolete", False)):
            if term in visited:
                term = ""
                break
            visited.add(term)
            replacement = replacements.get(term)
            if replacement is None and term in ontology:
                replacement = ontology[term].get("replaced_by")
            if not isinstance(replacement, str) or not re.fullmatch(r"HP:[0-9]{7}", replacement):
                break
            term = replacement
        if term not in ontology or bool(ontology[term].get("is_obsolete", False)):
            audit("unknown_or_unresolved_obsolete_hpo")
            unresolved += 1
            continue
        if term != original:
            audit("obsolete_replaced")
        if term in seen:
            audit("duplicate_hpo_excluded")
            continue
        seen.add(term)
        active = item["role"] == "defining"
        record = {
            "original_hpo_id": original, "hpo_id": term, "hpo_name": ontology[term]["hpo_name"],
            "definition": str(ontology[term].get("definition", "")),
            "label_zh": str(item.get("label_zh", "")), "role": item["role"],
            "reference_ids": list(item["references"]), "statement_location": item["location"],
            "note": item["note"], "active_in_minimal_query": active,
            "review_status": "ontology_defining_research_only" if active else "not_approved_for_query",
            "patient_observed": False, "disease_frequency_estimated": False,
        }
        records.append(record)
        if not active:
            audit("quarantined_not_observed_or_approved")
    columns = [
        "original_hpo_id", "hpo_id", "hpo_name", "definition", "label_zh", "role",
        "reference_ids", "statement_location", "note", "active_in_minimal_query",
        "review_status", "patient_observed", "disease_frequency_estimated",
    ]
    frame = pd.DataFrame(records, columns=columns)
    audit_frame = pd.DataFrame(audits, columns=AUDIT_COLUMNS)
    return frame, audit_frame, {
        "input_count": len(candidates), "output_count": len(frame),
        "removed_count": len(candidates) - len(frame), "unresolved_count": unresolved,
        "active_query_count": int(frame.active_in_minimal_query.sum()) if len(frame) else 0,
        "quarantined_count": int((~frame.active_in_minimal_query).sum()) if len(frame) else 0,
    }


def _mondo_scope(path: Path, disease_id: str) -> dict[str, Any]:
    """Read just one OBO stanza, retaining exact original xrefs and parent IDs."""
    stanza: list[str] = []
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if line.strip() == "[Term]":
                if f"id: {disease_id}" in stanza:
                    break
                stanza = []
            else:
                stanza.append(line.rstrip("\n\r"))
    if f"id: {disease_id}" not in stanza:
        raise ValueError(f"Target MONDO term not found: {disease_id}")
    name = next((line.removeprefix("name: ") for line in stanza if line.startswith("name: ")), "")
    return {
        "disease_id": disease_id, "name": name,
        "definition": next((line[5:] for line in stanza if line.startswith("def: ")), ""),
        "xrefs": [line[6:] for line in stanza if line.startswith("xref: ")],
        "parents": [line[6:] for line in stanza if line.startswith("is_a: ")],
        "original_stanza": stanza,
    }


def prepare_coronary_case_packet(
    config_path: Path, *, run_id: str, fold: int = 0, data_root: Path | None = None,
    fetch_sources: bool = False, source_cache: Path | None = None,
) -> Path:
    """Create new processed/audit/report directories; never run ranking or approve evidence."""
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", run_id) or run_id in {".", ".."}:
        raise ValueError("Unsafe run_id")
    if isinstance(fold, bool) or not isinstance(fold, int) or fold < 0:
        raise ValueError("fold must be a nonnegative integer")
    if fetch_sources and source_cache is not None:
        raise ValueError("Choose fetch_sources or source_cache, not both")
    config_path = Path(config_path).resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or config.get("schema_version") != 1:
        raise ValueError("Expected case packet schema_version: 1")
    root = Path(data_root).resolve() if data_root else (config_path.parent / config["project_root"]).resolve()
    paths = {key: (root / value).resolve() for key, value in config["paths"].items()}
    raw = (root / "data/raw").resolve()
    # Reserve only explicitly separated new run directories, before any network call.
    destinations = {
        key: paths[key] / run_id for key in ("processed_root", "source_root", "output_root")
    }
    for key, folder in destinations.items():
        expected = root / {"processed_root": "data/processed", "source_root": "data/interim",
                           "output_root": "outputs"}[key]
        if not folder.is_relative_to(expected.resolve()) or folder.is_relative_to(raw):
            raise ValueError(f"Unsafe output path: {folder}")
        if folder.exists():
            raise FileExistsError(folder)
    if any(a.is_relative_to(b) or b.is_relative_to(a)
           for i, a in enumerate(destinations.values()) for b in list(destinations.values())[i + 1:]):
        raise ValueError("Output directories must be separate")
    disease = config["disease"]
    if not re.fullmatch(r"MONDO:[0-9]{7}", str(disease["id"])):
        raise ValueError("Invalid MONDO ID")
    source_ids = [source["id"] for source in config["sources"]]
    if len(source_ids) != len(set(source_ids)) or any(
        not re.fullmatch(r"[A-Za-z0-9_-]+", value) for value in source_ids
    ):
        raise ValueError("Source identifiers must be unique and safe")
    dois = [str(source["doi"]).strip().lower() for source in config["sources"] if source.get("doi")]
    if len(dois) != len(set(dois)):
        raise ValueError("Duplicate source DOI; keep one version-of-record registry entry")
    scope = _mondo_scope(paths["mondo_obo"], disease["id"])
    if scope["name"] != disease["name"]:
        raise ValueError("Configured disease name does not match frozen MONDO")
    hpo = pd.read_parquet(paths["hpo_nodes"])
    obsolete = pd.read_parquet(paths["obsolete_mapping"])
    phenotypes, audits, phenotype_qc = curate_phenotypes(
        config["phenotypes"], hpo, obsolete, set(source_ids),
    )
    active = phenotypes.loc[phenotypes.active_in_minimal_query]
    if len(active) != 1 or active.iloc[0].hpo_id != disease["defining_hpo"]:
        raise ValueError("Only the single configured disease-defining HPO may be active")
    train_path = paths["folds"] / f"fold_{fold}" / "train_diseases.txt"
    if disease["id"] in set(train_path.read_text(encoding="utf-8").splitlines()):
        raise ValueError("Target disease belongs to training split")
    gwas = pd.read_parquet(paths["gwas"])
    required = {"trait", "pubmed_id", "gene_id", "mapping_method", "p_value"}
    if required - set(gwas):
        raise ValueError("GWAS table missing required fields")
    sources_folder = destinations["source_root"]
    if fetch_sources:
        fetch_source_metadata(config["sources"], sources_folder)
        source_cache = sources_folder
    elif source_cache is not None:
        source_cache = Path(source_cache).resolve()
        if not source_cache.is_dir():
            raise FileNotFoundError(source_cache)
    sources, source_hashes, source_audits = _source_table(
        config["sources"], paths, source_cache, set(gwas.pubmed_id.astype(str)),
    )
    audits = pd.concat([audits, pd.DataFrame(source_audits, columns=AUDIT_COLUMNS)], ignore_index=True)
    trait_rows, selected_traits = [], set()
    for proposal in config["gwas_traits"]:
        trait = str(proposal["trait"])
        if trait in selected_traits:
            raise ValueError("Duplicate proposed GWAS trait")
        selected_traits.add(trait)
        subset = gwas.loc[gwas.trait.eq(trait)]
        trait_rows.append({
            **proposal, "disease_id": disease["id"], "matching_records": len(subset),
            "unique_gene_count": int(subset.gene_id.astype(str).nunique()),
            "significant_records": int(subset.p_value.le(5e-8).sum()),
            "publication_ids": sorted(set(subset.pubmed_id.astype(str))),
            "gene_mapping_methods": sorted(set(subset.mapping_method.astype(str))),
            "review_status": "pending", "used_in_training": False,
            "usable_as_independent_evidence": False,
            "review_note": "Symbol resolution is not variant-to-gene evidence; review phenotype definitions and knowledge-source overlap.",
        })
    proposals = pd.DataFrame(trait_rows)
    selected = gwas.loc[gwas.trait.isin(selected_traits)].copy()
    selected["review_status"] = "quarantined_not_active_evidence"
    selected["usable_as_independent_evidence"] = False
    malformed_genes = ~selected.gene_id.astype(str).str.fullmatch(r"[1-9][0-9]*")
    gene_audits = [{
        "table": "gwas", "row": int(index), "original_id": str(gene),
        "resolved_id": "", "reason": "malformed_gene_id_retained_in_quarantine", "record_count": 1,
    } for index, gene in selected.loc[malformed_genes, "gene_id"].items()]
    outside = int((~gwas.trait.isin(selected_traits)).sum())
    audits = pd.concat([audits, pd.DataFrame(gene_audits + [{
        "table": "gwas", "row": -1, "original_id": "", "resolved_id": "",
        "reason": "outside_exact_candidate_traits", "record_count": outside,
    }], columns=AUDIT_COLUMNS)], ignore_index=True)
    scenarios = pd.DataFrame(config.get("scenarios", []))
    valid_terms = set(phenotypes.hpo_id)
    allowed_scenario_terms = set(phenotypes.loc[phenotypes.role.isin({
        "defining", "conditional_imaging", "conditional_symptom",
    }), "hpo_id"])
    if scenarios.empty or scenarios.id.duplicated().any() or any(
        not isinstance(terms, list) or not terms or not set(terms) <= valid_terms
        or not set(terms) <= allowed_scenario_terms
        for terms in scenarios.hpo_ids
    ):
        raise ValueError("Scenario IDs and HPO references must be valid; risks and outcomes cannot be activated")
    scenarios["review_status"] = "not_approved_do_not_run"
    scenarios["patient_data_used"] = False
    scenarios["used_in_models"] = False
    unmapped = pd.DataFrame(config.get("unmapped_features", []), columns=[
        "original_label", "source_id", "location", "reason", "used_in_models",
    ])
    if len(unmapped) and (
        not unmapped.source_id.isin(source_ids).all()
        or not unmapped.used_in_models.map(lambda value: value is False).all()
        or unmapped[["original_label", "location", "reason"]].isna().any().any()
    ):
        raise ValueError("Unmapped features must retain provenance and stay inactive")
    audits = pd.concat([audits, pd.DataFrame([{
        "table": "unmapped_features", "row": index, "original_id": row.original_label,
        "resolved_id": "", "reason": "no_reliable_hpo_mapping", "record_count": 1,
    } for index, row in enumerate(unmapped.itertuples(index=False))], columns=AUDIT_COLUMNS)], ignore_index=True)
    # Readiness counts only; these labels are never exported as case truth or training data.
    existing_ph = pd.read_parquet(paths["disease_phenotypes"], columns=["disease_id", "hpo_id"])
    existing_dg = pd.read_parquet(paths["disease_genes"], columns=["disease_id", "gene_id"])
    known_count = int(existing_dg.loc[existing_dg.disease_id.eq(disease["id"]), "gene_id"].nunique())
    processed, output = destinations["processed_root"], destinations["output_root"]
    processed.mkdir(parents=True, exist_ok=False)
    output.mkdir(parents=True, exist_ok=False)
    tables = {
        "phenotypes": phenotypes, "source_registry": sources, "input_audit": audits,
        "gwas_mapping_proposals": proposals, "quarantined_gwas_records": selected,
        "review_scenarios": scenarios, "unmapped_features": unmapped,
    }
    for name, table in tables.items():
        table.to_parquet(processed / f"{name}.parquet", index=False)
    payload = {
        "query_id": "coronary_ontology_defining_only", "disease_id": disease["id"], "fold": fold,
        "phenotypes": [{
            "id": str(active.iloc[0].hpo_id), "weight": 1.0,
            "source": "Frozen HPO/MONDO disease-defining ontology; research only, not a patient or complete profile",
        }], "clinical_measurements": [],
    }
    query_path = output / "minimal_query.yaml"
    query_path.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8")
    write_json(output / "disease_scope.json", scope)
    inputs = {str(path): file_hash(path) for key, path in paths.items()
              if key not in {"processed_root", "source_root", "output_root", "folds"}}
    inputs.update({str(config_path): file_hash(config_path), str(train_path): file_hash(train_path)})
    inputs.update(source_hashes)
    manifest = {
        "status": "prepared_pending_expert_review", "case_id": config["case_id"],
        "curated_on": config["curated_on"], "disease_id": disease["id"], "fold": fold,
        "input_sha256": inputs, "builder_sha256": file_hash(Path(__file__)),
        "phenotype_curation": phenotype_qc,
        "source_verification": {
            "input_count": len(sources), "output_count": len(sources), "removed_count": 0,
            "unresolved_count": len(source_audits),
            "cross_verified_article_count": int(sources.bibliographic_status.eq("doi_pmid_cross_verified").sum()),
            "local_gwas_overlapping_publication_count": int(sources.local_gwas_publication_overlap.sum()),
        },
        "gwas_selection": {
            "input_count": len(gwas), "output_count": len(selected), "removed_count": outside,
            "unresolved_count": int(malformed_genes.sum()),
            "disease_scope_and_variant_to_gene_review_pending_count": len(selected),
            "active_evidence_count": 0,
        },
        "scenarios": {
            "input_count": len(scenarios), "output_count": len(scenarios),
            "removed_count": 0, "unresolved_count": 0, "active_count": 0,
        },
        "unmapped_features": {
            "input_count": len(unmapped), "output_count": 0, "removed_count": len(unmapped),
            "unresolved_count": len(unmapped), "quarantined_count": len(unmapped),
        },
        "existing_exact_disease_phenotype_count": int(existing_ph.disease_id.eq(disease["id"]).sum()),
        "existing_exact_disease_known_gene_count": known_count,
        "gene_recovery_evaluation_enabled": False,
        "independent_validation_approved_count": 0,
        "clinical_profile_approved": False, "patient_data_used": False,
        "model_ranking_run": False, "training_graph_modified": False,
        "readiness_label_counts_only_not_used_by_models": True,
        "output_sha256": {
            path.relative_to(root).as_posix(): file_hash(path)
            for path in sorted(processed.glob("*")) + [query_path, output / "disease_scope.json"]
        },
    }
    role_view = phenotypes[["hpo_id", "label_zh", "role", "review_status", "note"]]
    source_view = sources[["id", "kind", "bibliographic_status", "local_gwas_publication_overlap"]]
    questions = "\n".join(f"- [ ] {question}" for question in config["review_questions"])
    references = "\n".join(
        f"- {row['id']}: {row.get('title', row['id'])}; DOI `{row.get('doi', '')}`; PMID `{row.get('pmid', '')}`. "
        f"位置：{row.get('location', '本地冻结本体')}。{row.get('claim', '')}"
        for row in sources.to_dict("records") if isinstance(row.get("doi"), str)
    )
    report = (
        "# 冠状动脉粥样硬化：表型与证据准备包\n\n"
        f"整理日期：{config['curated_on']}。对象：{disease['id']}（{scope['name']}）。\n\n"
        f"{disease['scope']} 上位 {disease['broader_disease_id']} "
        f"是 {disease['broader_disease_name']}，不能自动等同。\n\n"
        "## 本次实际完成\n\n"
        f"审查 {len(config['phenotypes'])} 项候选 HPO，解析保留 {len(phenotypes)} 项；"
        f"只导出 {len(active)} 项疾病定义性研究输入，另外 {phenotype_qc['quarantined_count']} 项隔离。"
        f"保留 {len(scenarios)} 个未批准场景；独立验证证据批准数为 0。\n\n"
        f"另有 {len(unmapped)} 项精细影像特征未建立可靠 HPO 映射，原文、出处和理由留在"
        " unmapped_features.parquet，不用近似术语代替。\n\n"
        f"本地该精确疾病现有表型记录 {manifest['existing_exact_disease_phenotype_count']} 条、"
        f"已知基因 {known_count} 个。没有把亚型数据迁移过来，也没有编造阳性标签。\n\n"
        "## 表型角色与使用边界\n\n" + _markdown_table(role_view) +
        "\n\n本体术语有效只说明 ID 和定义可用，不说明该表型对所有病例成立。"
        "定义性单 HPO 查询仍是最小演示，不是多表型画像，也不能证明机制发现能力。\n\n"
        "## 来源核验\n\n" + _markdown_table(source_view) + "\n\n" + references +
        "\n\n文献仅核对 DOI/PMID、元数据及摘要；未据此声称审读全部补充材料。"
        "CAD-RADS 是共识，CTT 是荟萃分析，不能都称作原始独立队列。"
        "SCOT-HEART 与低衰减斑块分析共享队列，不算两次独立验证。\n\n"
        "## GWAS 候选证据（全部隔离）\n\n" +
        _markdown_table(proposals[["trait", "matching_records", "unique_gene_count", "scope", "review_status"]]) +
        "\n\n完整候选记录保存在 quarantined_gwas_records.parquet；其余记录按总数写入审计。"
        "official_symbol 映射只解析基因名称，不证明 variant-to-gene 或因果关系。"
        "已在本地 GWAS 出现的论文不是新留出证据；仅未匹配到 PMID 也不能证明与 HiPhive 独立。"
        "本包不生成可直接接入系统的 approved GWAS 映射或独立证据表。\n\n"
        "## 启动实验前逐项确认\n\n" + questions +
        "\n\n## 后续实验合同\n\n"
        "范围和输入审定后，再用相同输入比较 HiPhive、HiPhive 加普通通路分析、"
        "表型约束网络；固定候选全集、证据版本和参数。先冻结预测、模块和参数，"
        "再读保留的验证证据；已读或调参所用文献只能作背景/探索证据。"
        "HiPhive 的公开知识与评价标签重叠未排除时，只能称知识辅助协议。"
        "没有患者数据时，不声称临床验证、IVUS 验证或患者级泛化。\n\n"
        "## 文件使用\n\n"
        f"机器表位于 `{processed.relative_to(root).as_posix()}`。"
        "`minimal_query.yaml` 可供既有查询接口读取，但本轮未运行模型。"
        "`review_scenarios.parquet` 不是可执行查询，未审定不得转换后直接跑。"
        "新 HPO 查询不能复用其他查询的冻结 HiPhive 分数，需要显式重算。"
        "缺少阳性标签不运行 gene-recovery evaluate，也不把单折背景图结果称作五折性能。\n"
    )
    (output / "README.md").write_text(report, encoding="utf-8")
    manifest["output_sha256"][(output / "README.md").relative_to(root).as_posix()] = file_hash(output / "README.md")
    write_json(output / "manifest.json", manifest)
    configure_logger().info(
        "coronary_case_prepared run_id=%s phenotype_count=%d active_count=%d gwas_candidates=%d output=%s",
        run_id, len(phenotypes), len(active), len(selected), output,
    )
    return output
