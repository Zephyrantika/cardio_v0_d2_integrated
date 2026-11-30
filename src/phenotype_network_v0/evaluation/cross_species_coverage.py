"""Coverage-first immutable experiment; disease-gene answers are never opened."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import re
from typing import Any

import pandas as pd

from phenotype_network_v0.data.background_expansion import source_fingerprint
from phenotype_network_v0.data.gene_catalog import build_gene_catalogue, read_human_gene_table
from phenotype_network_v0.data.mouse_native import build_native_mouse_evidence
from phenotype_network_v0.data.mouse_phenotypes import ORTHOLOG_COLUMNS, clean_alignments, read_source_table
from phenotype_network_v0.data.phenotype_ontology import PhenotypeOntology, parse_phenotype_obo
from phenotype_network_v0.models.cross_species import CrossSpeciesIndex

CODE_ROOT = Path(__file__).resolve().parents[3]
CODE_FILES = (
    "scripts/prepare_cross_species_evidence.py",
    "src/phenotype_network_v0/data/evidence_acquisition.py",
    "src/phenotype_network_v0/data/gene_catalog.py",
    "src/phenotype_network_v0/data/phenotype_ontology.py",
    "src/phenotype_network_v0/data/mouse_native.py",
    "src/phenotype_network_v0/data/mouse_phenotypes.py",
    "src/phenotype_network_v0/models/cross_species.py",
    "src/phenotype_network_v0/evaluation/cross_species_coverage.py",
)


def _json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, value: Any) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def _run_id(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value):
        raise ValueError("Unsafe experiment run identifier")
    return value


def _safe(root: Path, value: str | Path) -> Path:
    value = str(value).replace("\\", "/")
    path = (root / value).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Input or artifact path escapes data root")
    return path


def _roots(root: Path, run_id: str) -> tuple[Path, Path]:
    _run_id(run_id)
    return root / "data/processed/cross_species_evidence" / run_id, root / "outputs/cross_species_evidence" / run_id


def _policy(config: dict[str, Any], root: Path) -> dict[str, Any]:
    settings = dict(config["cross_species_evidence"])
    for key in ("raw_dir", "mouse_raw_dir"):
        settings[key] = Path(settings[key]).resolve().relative_to(root.resolve()).as_posix()
    return {
        **settings, "version": 1, "evaluation_labels": "never_opened",
        "external_validation": "never_opened", "default_graph_modified": False,
        "ranking_computed": False, "training_ic": "per_fold_allowed_positive_disease_HPO_only",
        "semantic_gate": "neutral_UPHENO_common_ancestor_positive_IC_and_fixed_maximum_prevalence",
        "root_match": "excluded", "ontology_projection": "not_experimental_human_HPO_gene",
        "candidate_definition": "all_valid_current_human_NCBI_GeneIDs_all_gene_types",
        "zero_statistical_p": "exclude_unverified_zero; supplied_zero_is_binary_not_p",
    }


def _inputs(config: dict[str, Any], root: Path) -> dict[str, Path]:
    settings = config["cross_species_evidence"]
    source = _run_id(settings["source_run"])
    out = root / "outputs/background_scope" / source
    data = root / "data/processed/background_scope" / source
    contract = _json(out / "contract.json")
    folds = int(contract["policy"]["fold_count"])
    raw, mouse = Path(settings["raw_dir"]), Path(settings["mouse_raw_dir"])
    paths = {
        "parent_contract": out / "contract.json", "parent_manifest": out / "manifest.json",
        "parent_preparation": out / "preparation.json",
        "candidates": root / "data/folds/candidate_gene_universe.parquet",
        "queries": root / "data/processed/cardiovascular_disease_phenotypes.parquet",
        "mouse_manifest": mouse / "download_manifest.json",
        "assertions": mouse / "genotype-phenotype-assertions-IMPC.release-24.0.csv.gz",
        "orthologs": mouse / "HOM_ProteinCoding.2026-10-19.rpt",
        "alignments": mouse / "mp_hp_mgi_all.2026-10-19.sssom.tsv",
    }
    for name, spec in settings["sources"].items():
        filename = spec["filename"]
        if Path(filename).name != filename or filename in {".", ".."}:
            raise ValueError("Unsafe source filename")
        paths[name] = raw / filename
        paths[f"{name}_receipt"] = raw / f"{filename}.receipt.json"
    for fold in range(folds):
        for part in ("train", "val", "test"):
            paths[f"fold_{fold}_{part}"] = root / f"data/folds/fold_{fold}/{part}_diseases.txt"
        paths[f"fold_{fold}_blocked"] = root / f"data/processed/background_expansion/fold_{fold}/embargo.parquet"
        for name, filename in (("profiles", "phenotype_sources.parquet"), ("edges", "phenotype_gene_edges.parquet")):
            paths[f"fold_{fold}_{name}"] = data / f"fold_{fold}/all_disease" / filename
    for path in paths.values():
        _safe(root, path)
    return paths


def _verify_parent(config: dict[str, Any], root: Path, paths: dict[str, Path]) -> int:
    parent = _json(paths["parent_contract"])
    if _json(paths["parent_manifest"])["status"] != "complete":
        raise ValueError("Frozen source experiment is incomplete")
    parent_manifest = _json(paths["parent_manifest"])
    for key in ("contract.json", "preparation.json"):
        if source_fingerprint(paths["parent_contract"].parent / key) != parent_manifest["artifacts"][key]:
            raise ValueError("Parent metadata changed")
    for key in ("candidates", "queries"):
        if source_fingerprint(paths[key]) != parent["inputs"][key]:
            raise ValueError(f"Parent input changed: {key}")
    prep = _json(paths["parent_preparation"])["artifacts"]
    data = root / "data/processed/background_scope" / config["cross_species_evidence"]["source_run"]
    folds = int(parent["policy"]["fold_count"])
    for fold in range(folds):
        for kind in ("train", "val", "test", "blocked"):
            key = f"fold_{fold}_{kind}"
            if source_fingerprint(paths[key]) != parent["inputs"][key]:
                raise ValueError(f"Frozen isolation changed: {key}")
        for kind in ("profiles", "edges"):
            path = paths[f"fold_{fold}_{kind}"]
            if source_fingerprint(path) != prep[path.relative_to(data).as_posix()]:
                raise ValueError(f"Frozen training evidence changed: {path}")
    mouse = _json(paths["mouse_manifest"])["sources"]
    for key in ("assertions", "orthologs", "alignments"):
        if source_fingerprint(paths[key]) != mouse[key]["fingerprint"]:
            raise ValueError(f"Frozen mouse source changed: {key}")
    for key, specification in config["cross_species_evidence"]["sources"].items():
        receipt = _json(paths[f"{key}_receipt"])
        actual = source_fingerprint(paths[key])
        if receipt["specification"] != specification or receipt["fingerprint"] != actual:
            raise ValueError(f"Frozen acquired source changed: {key}")
        if specification.get("sha256") and actual["sha256"] != specification["sha256"]:
            raise ValueError(f"Official release digest mismatch: {key}")
    return folds


def _write_table(data: Path, name: str, frame: pd.DataFrame) -> None:
    path = data / f"{name}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    frame.to_parquet(path, index=False)


def fold_profiles(
    profiles: pd.DataFrame, blocked: set[str], validation: set[str], test: set[str],
) -> pd.DataFrame:
    """Enforce a source embargo before estimating IC; reject, never silently trim."""
    if not {"disease_id", "hpo_id", "evidence_decision"} <= set(profiles):
        raise ValueError("Missing approved source provenance")
    if set(profiles.disease_id) & (blocked | validation | test):
        raise ValueError("Held-out or family-embargo disease entered training profiles")
    if not profiles.evidence_decision.eq("eligible_positive_parent").all():
        raise ValueError("Nonpositive or unresolved parent assertion entered training profiles")
    return profiles[["disease_id", "hpo_id"]].drop_duplicates().reset_index(drop=True)


def query_coverage(
    queries: pd.DataFrame, matches: pd.DataFrame, mouse_edges: pd.DataFrame,
    human_genes: set[str], exact: pd.DataFrame,
) -> pd.DataFrame:
    """Count reachable experimental supports, not correct or predicted genes."""
    by_mp = {mp: set(group.gene_id) for mp, group in mouse_edges.groupby("mp_id")}
    by_hpo: dict[str, set[str]] = {}
    for hpo, group in matches.groupby("hpo_id"):
        by_hpo[hpo] = set().union(*(by_mp.get(mp, set()) for mp in group.mp_id))
    exact_by_hpo: dict[str, set[str]] = {}
    for hpo, group in exact.groupby("hpo_id"):
        exact_by_hpo[hpo] = set().union(*(by_mp.get(mp, set()) for mp in group.subject_id))
    records = []
    for disease, group in queries.groupby("disease_id", sort=True):
        terms = set(group.hpo_id)
        semantic_genes = set().union(*(by_hpo.get(term, set()) for term in terms))
        exact_genes = set().union(*(exact_by_hpo.get(term, set()) for term in terms))
        records.append({
            "disease_id": disease, "query_hpo_count": len(terms),
            "semantic_matched_hpo_count": sum(bool(by_hpo.get(term)) for term in terms),
            "manual_exact_matched_hpo_count": sum(bool(exact_by_hpo.get(term)) for term in terms),
            "semantic_supported_genes": len(semantic_genes),
            "manual_exact_supported_genes": len(exact_genes),
            "semantic_genes_without_human_annotation": len(semantic_genes - human_genes),
            "semantic_genes_not_supported_by_manual_exact": len(semantic_genes - exact_genes),
        })
    return pd.DataFrame(records)


def prepare(config: dict[str, Any], root: Path, run_id: str, *, logger: logging.Logger) -> Path:
    """Prepare only new directories, sources, matches and five-fold coverage."""
    root = root.resolve()
    data, output = _roots(root, run_id)
    if data.exists() or output.exists():
        raise FileExistsError("Experiment exists; verify it or use a new run ID")
    paths = _inputs(config, root)
    folds = _verify_parent(config, root, paths)
    data.mkdir(parents=True)
    output.mkdir(parents=True)
    contract = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "policy": _policy(config, root),
        "inputs": {path.relative_to(root).as_posix(): source_fingerprint(path) for path in paths.values()},
        "code": {name: source_fingerprint(CODE_ROOT / name) for name in CODE_FILES},
    }
    _write_json(output / "contract.json", contract)
    settings = config["cross_species_evidence"]
    logger.info("cross_species_stage=gene_catalogue")
    info, info_audit, info_qc = read_human_gene_table(
        paths["gene_info"], required={"tax_id", "GeneID", "Symbol", "type_of_gene"},
    )
    history, history_audit, history_qc = read_human_gene_table(
        paths["gene_history"], required={"tax_id", "GeneID", "Discontinued_GeneID"},
    )
    legacy = pd.read_parquet(paths["candidates"]).gene_id.astype(str).tolist()
    orth, orth_format_audit, orth_count = read_source_table(
        paths["orthologs"], source="orthologs", columns=ORTHOLOG_COLUMNS,
    )
    catalogue = build_gene_catalogue(info, history, legacy, additional_ids=orth.gene_id.tolist())
    for name, frame in (
        ("candidates", catalogue.candidates), ("gene_id_decisions", catalogue.legacy_mapping),
        ("gene_catalogue_audit", catalogue.audit), ("gene_info_stream_audit", info_audit),
        ("gene_history_stream_audit", history_audit),
    ):
        _write_table(data, name, frame)
    logger.info("cross_species_stage=phenotype_ontologies")
    mp = parse_phenotype_obo(paths["mp"], prefixes=("MP:",))
    upheno = parse_phenotype_obo(paths["upheno"], prefixes=("HP:", "MP:", "UPHENO:"))
    for prefix, ontology in (("mp", mp), ("upheno", upheno)):
        _write_table(data, f"{prefix}_nodes", ontology.nodes)
        _write_table(data, f"{prefix}_edges", ontology.edges)
        _write_table(data, f"{prefix}_audit", ontology.audit)
        _write_table(data, f"{prefix}_replacements", pd.DataFrame(
            sorted(ontology.replacements.items()), columns=["original_id", "replacement_id"],
        ))
    assertions, assertion_format_audit, assertion_count = read_source_table(paths["assertions"], source="assertions")
    native = build_native_mouse_evidence(
        assertions, orth, catalogue.legacy_mapping, mp, set(catalogue.candidates.gene_id),
        maximum_p_value=float(settings["maximum_p_value"]), supplied_policy=settings["supplied_policy"],
    )
    alignments, alignment_format_audit, alignment_count = read_source_table(
        paths["alignments"], source="alignments", repair_trailing_optional=True,
    )
    obsolete = pd.DataFrame([{
        "original_hpo_id": key, "replacement_hpo_id": value, "mapping_method": "unique_replaced_by",
    } for key, value in upheno.replacements.items() if key.startswith("HP:")], columns=[
        "original_hpo_id", "replacement_hpo_id", "mapping_method",
    ])
    exact, exact_audit = clean_alignments(
        alignments, set(upheno.nodes.term_id), obsolete,
        minimum_confidence=float(settings["minimum_mapping_confidence"]),
    )
    for name, frame in (
        ("mouse_evidence", native.evidence), ("mouse_mp_gene_edges", native.edges),
        ("mouse_orthologs", native.orthologs), ("mouse_audit", native.audit),
        ("mouse_format_audit", pd.concat([orth_format_audit, assertion_format_audit, alignment_format_audit],
                                       ignore_index=True, sort=False)),
        ("manual_exact_alignments", exact), ("manual_alignment_audit", exact_audit),
    ):
        _write_table(data, name, frame)
    index = CrossSpeciesIndex(upheno)
    queries = pd.read_parquet(paths["queries"])[["disease_id", "hpo_id"]].drop_duplicates()
    unresolved = []
    for namespace, column, values in (
        ("query_hpo", "hpo_id", set(queries.hpo_id)), ("native_mp", "mp_id", set(native.edges.mp_id)),
    ):
        for term in sorted(values - set(index.component)):
            unresolved.append({"source": namespace, "term_id": term, "reason": "absent_from_upheno"})
    _write_table(data, "semantic_unresolved_terms", pd.DataFrame(
        unresolved, columns=["source", "term_id", "reason"],
    ))
    fold_summaries = []
    paths_needed: set[tuple[str, str]] = set()
    for fold in range(folds):
        logger.info("cross_species_stage=fold_coverage fold=%d", fold)
        split = {
            part: set(paths[f"fold_{fold}_{part}"].read_text(encoding="utf-8").split())
            for part in ("train", "val", "test")
        }
        if any(split[a] & split[b] for a, b in (("train", "val"), ("train", "test"), ("val", "test"))):
            raise ValueError("Disease splits overlap")
        blocked = set(pd.read_parquet(paths[f"fold_{fold}_blocked"]).disease_id)
        profiles_raw = pd.read_parquet(paths[f"fold_{fold}_profiles"])
        profiles = fold_profiles(profiles_raw, blocked, split["val"], split["test"])
        missing_profiles = profiles.loc[~profiles.hpo_id.isin(index.component)].copy()
        missing_profiles["reason"] = "training_hpo_absent_from_upheno"
        _write_table(data, f"fold_{fold}/unresolved_training_hpo", missing_profiles)
        ic = index.information_content(
            profiles, minimum_diseases=int(settings["minimum_training_disease_count"]),
            maximum_prevalence=float(settings["maximum_training_prevalence"]),
        )
        matches = index.match(sorted(set(queries.hpo_id)), sorted(set(native.edges.mp_id)), ic)
        for row in matches.itertuples(index=False):
            paths_needed.add((row.hpo_id, row.common_ancestor_id))
            paths_needed.add((row.mp_id, row.common_ancestor_id))
        human = pd.read_parquet(paths[f"fold_{fold}_edges"])
        if any(set(values) & (blocked | split["val"] | split["test"])
               for values in human.contributing_disease_ids):
            raise ValueError("Parent human edge provenance violates isolation")
        human_genes = set(human.gene_id)
        test_queries = queries.loc[queries.disease_id.isin(split["test"])]
        coverage = query_coverage(test_queries, matches, native.edges, human_genes, exact)
        for name, frame in (("train_profiles", profiles), ("neutral_ic", ic),
                            ("hpo_mp_matches", matches), ("query_coverage", coverage)):
            _write_table(data, f"fold_{fold}/{name}", frame)
        supported = set(matches.mp_id)
        mouse_supported = set(native.edges.loc[native.edges.mp_id.isin(supported), "gene_id"])
        fold_summaries.append({
            "fold": fold, "test_diseases": len(coverage), "training_diseases": int(profiles.disease_id.nunique()),
            "ic_input_records": len(profiles_raw), "ic_output_unique_pairs": len(profiles),
            "ic_removed_duplicates": len(profiles_raw) - len(profiles),
            "ic_unresolved_input_pairs": len(missing_profiles),
            "semantic_hpo_mp_pairs": len(matches), "matched_query_hpo": int(matches.hpo_id.nunique()),
            "semantic_connected_genes": len(mouse_supported),
            "semantic_genes_without_human_annotation": len(mouse_supported - human_genes),
            "test_diseases_with_semantic_support": int(coverage.semantic_supported_genes.gt(0).sum()),
            "test_diseases_with_manual_exact_support": int(coverage.manual_exact_supported_genes.gt(0).sum()),
            "test_diseases_with_new_gene_support": int(coverage.semantic_genes_without_human_annotation.gt(0).sum()),
            "held_out_diseases_in_ic": 0, "held_out_diseases_in_human_edge_provenance": 0,
        })
    logger.info("cross_species_stage=explanation_paths count=%d", len(paths_needed))
    _write_table(data, "semantic_paths", pd.DataFrame([{
        "term_id": term, "common_ancestor_id": ancestor,
        "condensed_named_path": index.path(term, ancestor),
        "path_policy": "SCC representatives; original axioms and source rows in upheno_edges",
    } for term, ancestor in sorted(paths_needed)]))
    _write_table(data, "fold_coverage", pd.DataFrame(fold_summaries))
    summary = {
        "status": "coverage_complete_not_ranked", "ranking_computed": False,
        "catalogue": catalogue.qc, "gene_info_stream": info_qc, "gene_history_stream": history_qc,
        "native_mouse": native.qc, "mp": mp.qc, "upheno": upheno.qc, "semantic_index": index.qc,
        "raw_table_counts": {"assertions": assertion_count, "orthologs": orth_count, "alignments": alignment_count},
        "manual_alignment_input": len(alignments), "manual_alignment_output": len(exact),
        "manual_alignment_removed": len(exact_audit),
        "semantic_unresolved_identifiers": len(unresolved), "folds": fold_summaries,
        "decision": "Inspect nontrivial coverage; no claim of ranking gain or independent validation",
        "test_labels_read": False, "external_validation_read": False, "default_modified": False,
    }
    _write_json(output / "summary.json", summary)
    _write_json(output / "manifest.json", {
        "status": "complete", "artifacts": {
            path.relative_to(root).as_posix(): source_fingerprint(path)
            for folder in (data, output) for path in sorted(folder.rglob("*"))
            if path.is_file() and path.name != "manifest.json"
        },
    })
    logger.info("cross_species_verification=%s", verify(config, root, run_id))
    return output


def verify(config: dict[str, Any], root: Path, run_id: str) -> dict[str, Any]:
    """Reject input/code/policy/output drift and independently check the gates."""
    root = root.resolve()
    data, output = _roots(root, run_id)
    contract, manifest = _json(output / "contract.json"), _json(output / "manifest.json")
    if manifest["status"] != "complete" or contract["policy"] != _policy(config, root):
        raise ValueError("Incomplete run or policy drift")
    if set(contract["code"]) != set(CODE_FILES):
        raise ValueError("Frozen code allowlist changed")
    for name, expected in contract["code"].items():
        if name not in CODE_FILES or source_fingerprint(_safe(CODE_ROOT, name)) != expected:
            raise ValueError(f"Code identity changed: {name}")
    current_paths = _inputs(config, root)
    expected_inputs = {path.relative_to(root).as_posix(): source_fingerprint(path) for path in current_paths.values()}
    if contract["inputs"] != expected_inputs:
        raise ValueError("Input allowlist or content changed")
    folds = _verify_parent(config, root, current_paths)
    if not manifest["artifacts"]:
        raise ValueError("Empty artifact manifest")
    for name, expected in manifest["artifacts"].items():
        path = _safe(root, name)
        if not (path.is_relative_to(data) or path.is_relative_to(output)) or source_fingerprint(path) != expected:
            raise ValueError(f"Output artifact changed: {name}")
    actual = {
        path.relative_to(root).as_posix() for folder in (data, output)
        for path in folder.rglob("*") if path.is_file() and path.name != "manifest.json"
    }
    if actual != set(manifest["artifacts"]):
        raise ValueError("Unexpected or missing experiment artifacts")
    candidate = pd.read_parquet(data / "candidates.parquet")
    if candidate.gene_id.duplicated().any() or not candidate.tax_id.eq("9606").all():
        raise ValueError("Invalid global human catalogue")
    edges = pd.read_parquet(data / "mouse_mp_gene_edges.parquet")
    if edges.duplicated(["mp_id", "gene_id"]).any() or not edges.weight.eq(1).all():
        raise ValueError("Nonbinary or duplicated experimental edges")
    if not set(edges.gene_id) <= set(candidate.gene_id):
        raise ValueError("Mouse gene outside catalogue")
    info, _, _ = read_human_gene_table(current_paths["gene_info"], required={"tax_id", "GeneID"})
    expected_genes = set(info.loc[info.GeneID.str.fullmatch(r"[1-9]\d*"), "GeneID"])
    if set(candidate.gene_id) != expected_genes:
        raise ValueError("Candidate catalogue is not the complete current human gene_info universe")
    nodes = pd.read_parquet(data / "upheno_nodes.parquet")
    named_edges = pd.read_parquet(data / "upheno_edges.parquet")
    index = CrossSpeciesIndex(PhenotypeOntology(nodes, named_edges, {}, pd.DataFrame(), {}))
    queries = pd.read_parquet(current_paths["queries"])[["disease_id", "hpo_id"]].drop_duplicates()
    exact = pd.read_parquet(data / "manual_exact_alignments.parquet")
    for fold in range(folds):
        profiles = pd.read_parquet(data / f"fold_{fold}/train_profiles.parquet")
        blocked = set(pd.read_parquet(current_paths[f"fold_{fold}_blocked"]).disease_id)
        validation = set(current_paths[f"fold_{fold}_val"].read_text(encoding="utf-8").split())
        test = set(current_paths[f"fold_{fold}_test"].read_text(encoding="utf-8").split())
        blocked.update(validation | test)
        if set(profiles.disease_id) & blocked:
            raise ValueError("Forbidden disease used for IC")
        ic = pd.read_parquet(data / f"fold_{fold}/neutral_ic.parquet")
        matches = pd.read_parquet(data / f"fold_{fold}/hpo_mp_matches.parquet")
        eligible = ic.loc[ic.eligible & ic.ic.gt(0)].set_index("ancestor_id").ic
        if (matches.duplicated(["hpo_id", "mp_id"]).any()
                or not matches.common_ancestor_id.isin(eligible.index).all()
                or not matches.resnik_ic.gt(0).all()):
            raise ValueError("Trivial or duplicated semantic support")
        if len(matches) and not matches.resnik_ic.eq(matches.common_ancestor_id.map(eligible)).all():
            raise ValueError("Semantic score is not training-derived IC")
        source_profiles = pd.read_parquet(current_paths[f"fold_{fold}_profiles"])
        expected_profiles = fold_profiles(source_profiles, blocked, validation, test)
        pd.testing.assert_frame_equal(profiles, expected_profiles)
        expected_ic = index.information_content(
            expected_profiles, minimum_diseases=int(config["cross_species_evidence"]["minimum_training_disease_count"]),
            maximum_prevalence=float(config["cross_species_evidence"]["maximum_training_prevalence"]),
        )
        pd.testing.assert_frame_equal(ic, expected_ic)
        expected_matches = index.match(sorted(set(queries.hpo_id)), sorted(set(edges.mp_id)), expected_ic)
        pd.testing.assert_frame_equal(matches, expected_matches)
        human = pd.read_parquet(current_paths[f"fold_{fold}_edges"])
        expected_coverage = query_coverage(
            queries.loc[queries.disease_id.isin(test)], expected_matches, edges, set(human.gene_id), exact,
        )
        coverage = pd.read_parquet(data / f"fold_{fold}/query_coverage.parquet")
        pd.testing.assert_frame_equal(coverage, expected_coverage)
    return {
        "status": "passed", "folds": folds, "candidates": len(candidate),
        "binary_mp_gene_edges": len(edges), "ranking_computed": False,
        "evaluation_labels_read": False, "external_validation_read": False,
    }
