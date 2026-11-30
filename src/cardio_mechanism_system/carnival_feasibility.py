"""Audited CARNIVAL input preparation; never substitute a different solver/model."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import StringIO
import json
import logging
from pathlib import Path
import shutil
import subprocess
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

from cardio_mechanism_system.bridge_cycle import resolve_symbols
from cardio_mechanism_system.modular_pilot import score_regulatory_ulm

LOGGER = logging.getLogger(__name__)
RUN_ID = "model_feasibility_20261125_v1"


def file_digest(path: Path) -> str:
    """Return a streaming SHA256 without loading potentially large data twice."""
    h = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, value: object) -> None:
    """Write a new receipt without replacing an existing scientific result."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def acquire_official(url: str, destination: Path, *, timeout: int = 25,
                     maximum_bytes: int = 20_000_000) -> dict:
    """Record successful and failed official responses with bounded, single requests."""
    receipt = destination.with_name(destination.name + ".receipt.json")
    if receipt.exists():
        old = json.loads(receipt.read_text(encoding="utf-8"))
        if old["url"] != url or (destination.exists() and file_digest(destination) != old["sha256"]):
            raise ValueError("Official resource receipt mismatch")
        return old
    if destination.exists():
        raise FileExistsError("Unreceipted raw object: " + str(destination))
    destination.parent.mkdir(parents=True, exist_ok=True)
    record = {"url": url, "attempts": 1, "status": "failed", "http_status": None,
              "content_type": None, "bytes": 0, "sha256": None, "error": None}
    payload: bytes | None = None
    try:
        request = Request(url, headers={"User-Agent": "CardioMechanism-Feasibility/1.0"})
        with urlopen(request, timeout=timeout) as response:
            record["http_status"] = response.status
            record["content_type"] = response.headers.get("Content-Type", "")
            declared = int(response.headers.get("Content-Length", "0"))
            if declared > maximum_bytes:
                raise ValueError("Resource exceeds frozen download limit")
            payload = response.read(maximum_bytes + 1)
            if len(payload) > maximum_bytes:
                raise ValueError("Resource exceeds frozen download limit")
            record["status"] = "downloaded"
    except HTTPError as error:
        record.update(http_status=error.code, error=str(error),
                      content_type=error.headers.get("Content-Type", ""))
        payload = error.read(min(maximum_bytes, 200_000))
    except (OSError, ValueError) as error:
        record["error"] = f"{type(error).__name__}: {error}"
    if payload is not None:
        with destination.open("xb") as stream:
            stream.write(payload)
        record.update(bytes=len(payload), sha256=file_digest(destination))
    write_json(receipt, record)
    return record


def split_response_roles(gene_ids: list[str], *, perturbed_gene_id: str,
                         seed: int = 20261125) -> pd.DataFrame:
    """Select a fixed 20% response holdout without reading response values or labels."""
    if len(gene_ids) != len(set(gene_ids)) or not gene_ids:
        raise ValueError("Response genes must be nonempty and unique")
    rows = []
    for gene in gene_ids:
        value = int.from_bytes(sha256(f"{seed}:{gene}".encode()).digest()[:8], "big")
        role = "target_self_QC_excluded" if gene == perturbed_gene_id else (
            "heldout_response_not_used_for_activity" if value % 5 == 0 else "activity_input")
        rows.append({"gene_id": gene, "role": role, "split_seed": seed})
    return pd.DataFrame(rows)


def prepare_expression_inputs(expression: pd.DataFrame, samples: pd.DataFrame,
                              network: pd.DataFrame, *, target: str,
                              target_gene_id: str, seed: int = 20261125) -> dict[str, pd.DataFrame]:
    """Build target-v-control ULM using only nonheldout, nontarget response genes."""
    if "gene_id" not in expression or expression.gene_id.astype(str).duplicated().any():
        raise ValueError("Unique canonical expression genes are required")
    selected = samples.loc[samples.target.eq(target) | samples.role.eq("control")].copy()
    if "primary_analysis" in selected and not selected.primary_analysis.all():
        raise ValueError("Excluded samples cannot enter a primary calibration contrast")
    if selected.sample_id.duplicated().any():
        raise ValueError("Duplicate sample identity")
    control = selected.loc[selected.role.eq("control"), "sample_id"].tolist()
    treatment = selected.loc[selected.target.eq(target), "sample_id"].tolist()
    if len(control) < 2 or len(treatment) < 2 or set(control) & set(treatment):
        raise ValueError("Separate controls and treatment repeats are required")
    matrix = expression.set_index("gene_id").copy()
    matrix.index = matrix.index.astype(str)
    values = matrix[control + treatment].to_numpy(float)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite expression cannot be silently dropped")
    roles = split_response_roles(matrix.index.tolist(), perturbed_gene_id=target_gene_id, seed=seed)
    measured = matrix[control + treatment]
    responses = roles.copy()
    responses["control_mean_author_RMA_log2"] = measured[control].mean(axis=1).to_numpy()
    responses["KO_mean_author_RMA_log2"] = measured[treatment].mean(axis=1).to_numpy()
    responses["delta_author_RMA_log2"] = responses.KO_mean_author_RMA_log2 - responses.control_mean_author_RMA_log2
    train_genes = roles.loc[roles.role.eq("activity_input"), "gene_id"].tolist()
    activity_expression = measured.loc[train_genes].T
    network_audit = network.copy().reset_index(drop=True)
    network_audit["source_row"] = np.arange(1, len(network_audit) + 1)
    network_audit["response_role"] = network_audit.target.astype(str).map(roles.set_index("gene_id").role).fillna("unmeasured_response")
    network_audit["used_for_activity"] = network_audit.response_role.eq("activity_input")
    masked = network.loc[network.target.astype(str).isin(train_genes)].copy()
    scores, coverage = score_regulatory_ulm(activity_expression, masked, minimum_targets=5)
    contrast = pd.DataFrame({"source": scores.columns,
                             "activity_delta_KO_minus_control": (scores.loc[treatment].mean() - scores.loc[control].mean()).to_numpy()})
    scores.index.name = "sample_id"
    return {"response_roles": responses, "sample_design": selected,
            "activity_network": masked, "activity_network_audit": network_audit,
            "TF_activity_samples": scores.reset_index(),
            "TF_activity_contrast": contrast, "TF_target_coverage": coverage}


def qualify_signed_pkn(frame: pd.DataFrame, catalog: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Retain only explicitly directed, unambiguous signed, mapped OmniPath edges."""
    required = {"source", "target", "source_genesymbol", "target_genesymbol", "is_directed",
                "is_stimulation", "is_inhibition"}
    if not required <= set(frame):
        raise ValueError("Official PKN lacks direction/sign/symbol fields")
    audit = frame.copy().reset_index(drop=True)
    audit["source_row"] = np.arange(1, len(audit) + 1)
    for field in ["is_directed", "is_stimulation", "is_inhibition"]:
        raw = audit[field].astype(str).str.lower()
        if not raw.isin(["0", "1", "true", "false"]).all():
            raise ValueError("Malformed PKN boolean field " + field)
        audit[field] = raw.isin(["1", "true"])
    for side in ["source", "target"]:
        mapping = resolve_symbols(audit[side + "_genesymbol"], catalog)
        audit[side + "_gene_id"] = mapping.gene_id.to_numpy()
        audit[side + "_mapping_status"] = mapping.mapping_status.to_numpy()
    audit["sign"] = np.where(audit.is_stimulation & ~audit.is_inhibition, 1,
                             np.where(audit.is_inhibition & ~audit.is_stimulation, -1, 0))
    audit["exclusion_reason"] = np.select([
        ~audit.is_directed, audit.sign.eq(0), audit.source_gene_id.isna() | audit.target_gene_id.isna(),
        audit.source_gene_id.eq(audit.target_gene_id)],
        ["not_directed", "unknown_or_conflicting_sign", "unresolved_or_ambiguous_identifier", "self_edge"], default="")
    eligible = audit.exclusion_reason.eq("")
    conflicts = audit.loc[eligible].groupby(["source_gene_id", "target_gene_id"]).sign.nunique()
    conflicts = set(conflicts.index[conflicts.gt(1)])
    conflicting_pair = pd.Series([(a, b) in conflicts for a, b in
        zip(audit.source_gene_id, audit.target_gene_id, strict=True)], index=audit.index)
    audit.loc[eligible & conflicting_pair, "exclusion_reason"] = "opposing_signs_same_directed_pair"
    audit["used"] = audit.exclusion_reason.eq("")
    edges = audit.loc[audit.used].copy()
    # Ambiguous directed pairs are excluded with all original rows retained in audit.
    edges = edges.drop_duplicates(["source_gene_id", "sign", "target_gene_id"])
    return edges, audit


def probe_runtime(root: Path) -> dict:
    """Query an existing isolated R installation without editing any environment."""
    candidates = [root / ".external_envs/cardio_author_R/bin/Rscript.exe",
                  root / ".external_envs/cardio_author_R_openblas/bin/Rscript.exe"]
    found = shutil.which("Rscript")
    if found:
        candidates.insert(0, Path(found))
    rscript = next((p for p in candidates if p.is_file()), None)
    result = {"Rscript": str(rscript.relative_to(root)) if rscript and rscript.is_relative_to(root) else str(rscript) if rscript else None,
              "carnival_installed": False, "solvers_on_path": {name: shutil.which(name) for name in ["cplex", "cbc", "gurobi_cl"]}}
    if rscript:
        code = 'cat(R.version.string,"\\n");for(p in c("CARNIVAL","igraph","dplyr","data.table"))cat(p,requireNamespace(p,quietly=TRUE),"\\n");print(Sys.which(c("cplex","cbc","gurobi_cl")))'
        completed = subprocess.run([str(rscript), "--vanilla", "-e", code], cwd=root, text=True,
                                   capture_output=True, timeout=45, encoding="utf-8", errors="replace")
        result.update(exit_code=completed.returncode, stdout=completed.stdout, stderr=completed.stderr,
                      carnival_installed="CARNIVAL TRUE" in completed.stdout)
    return result


def run_feasibility(root: Path) -> dict:
    """Execute bounded real input preparation and explicitly gated official execution."""
    relative = Path("cardio_model_feasibility") / RUN_ID / "carnival"
    raw, processed, output = [root / area / relative for area in ["data/raw", "data/processed", "outputs"]]
    if (output / "summary.json").exists():
        return json.loads((output / "summary.json").read_text(encoding="utf-8"))
    for directory in [raw, processed, output]:
        directory.mkdir(parents=True, exist_ok=True)
    protocol = {"target": "DHCR24", "target_gene_id": "1718", "source": "GSE221582", "seed": 20261125,
                "role": "previously_exposed_development_calibration", "cell": "HepG2_not_HuH7",
                "holdout": "SHA256(seed:NCBI_ID) modulo5=0; target gene excluded from activity and holdout",
                "outcome_fit": False, "official_model_required": True,
                "no_inferred_signs_from_STRING_or_Reactome": True, "independent_validation": False}
    if not (output / "protocol.json").exists():
        write_json(output / "protocol.json", protocol)
    runtime = probe_runtime(root)
    write_json(output / "runtime.json", runtime)
    assets = [
        ("CARNIVAL_README.md", "https://raw.githubusercontent.com/saezlab/CARNIVAL/master/README.md"),
        ("CARNIVAL_DESCRIPTION.txt", "https://raw.githubusercontent.com/saezlab/CARNIVAL/master/DESCRIPTION"),
        ("omnipath_signed.tsv", "https://omnipathdb.org/interactions?datasets=omnipath&fields=sources,references&genesymbols=true&license=academic&format=tsv")]
    def fetch(asset: tuple[str, str]) -> tuple[str, dict]:
        name, url = asset
        return name, acquire_official(url, raw / name)
    with ThreadPoolExecutor(max_workers=3) as pool:
        receipts = dict(pool.map(fetch, assets))
    # One additional bounded request for transport errors; preserve attempt1 bytes/receipt.
    retries = [(name, url) for name, url in assets if receipts[name]["status"] == "failed"
               and receipts[name]["http_status"] is None]
    def fetch_retry(asset: tuple[str, str]) -> tuple[str, dict]:
        name, url = asset
        return name, acquire_official(url, raw / (Path(name).stem + "_attempt2" + Path(name).suffix))
    if retries:
        with ThreadPoolExecutor(max_workers=3) as pool:
            retry_receipts = dict(pool.map(fetch_retry, retries))
        for name, receipt in retry_receipts.items():
            receipts[name]["second_attempt"] = receipt
    write_json(output / "acquisition.json", receipts)
    base = root / "data/processed/cardio_perturbation_transcriptome/perturbation_transcriptome_20261106_v1"
    network_path = root / "data/processed/cardio_modular/modular_pilot_20261031_v1/networks/collectri_mapped.parquet"
    catalogue_path = root / "data/processed/cardio_data_line/data_line_20261030_v1/candidate_dimension.parquet"
    inputs = [base / "gene_expression_author_RMA.parquet", base / "sample_design.parquet", network_path, catalogue_path]
    expression, samples, activity_network, catalog = [pd.read_parquet(p) for p in inputs]
    tables = prepare_expression_inputs(expression, samples, activity_network, target="DHCR24", target_gene_id="1718")
    qualification = []
    for name, table in tables.items():
        table.to_parquet(processed / (name + ".parquet"), index=False)
    roles = tables["response_roles"].role.value_counts().to_dict()
    pkn_ready = False
    pkn_counts = {"input_rows": 0, "qualified_rows_before_dedup": 0, "output_edges": 0,
                  "removed_rows": 0, "unresolved_identifier_rows": 0}
    pkn_receipt = receipts["omnipath_signed.tsv"]
    pkn_path = raw / "omnipath_signed.tsv"
    if pkn_receipt["status"] != "downloaded" and pkn_receipt.get("second_attempt", {}).get("status") == "downloaded":
        pkn_receipt = pkn_receipt["second_attempt"]
        pkn_path = raw / "omnipath_signed_attempt2.tsv"
    if pkn_receipt["status"] == "downloaded":
        content = pkn_path.read_text(encoding="utf-8")
        try:
            pkn = pd.read_csv(StringIO(content), sep="\t")
            edges, audit = qualify_signed_pkn(pkn, catalog)
            edges.to_parquet(processed / "signed_pkn_edges.parquet", index=False)
            audit.to_parquet(processed / "signed_pkn_audit.parquet", index=False)
            pkn_ready = len(edges) > 0
            pkn_counts = {"input_rows": len(pkn), "qualified_rows_before_dedup": int(audit.used.sum()),
                          "output_edges": len(edges), "removed_rows": len(pkn) - len(edges),
                          "unresolved_identifier_rows": int((audit.source_gene_id.isna() | audit.target_gene_id.isna()).sum())}
        except (ValueError, pd.errors.ParserError) as error:
            write_json(output / "pkn_parse_failure.json", {"error": str(error), "response_preserved": True})
    solvers = [k for k, value in runtime["solvers_on_path"].items() if value]
    checks = [("expression_contrast_available", True, "DHCR24_KO_vs_Native_3_wells_each;descriptive_only"),
              ("TF_activity_nonoverlapping_holdout", len(tables["TF_activity_contrast"]) > 0,
               f"{roles};heldout_genes_excluded_from_entire_activity_background"),
              ("directed_signed_PKN", pkn_ready, "official_OmniPath_academic_query;per_resource_terms_apply"),
              ("official_CARNIVAL_package", runtime["carnival_installed"], "existing_isolated_R_only"),
              ("official_supported_external_solver", bool(solvers), "CPLEX_CBC_Gurobi_not_SciPy_substitution"),
              ("matched_HuH7_functional_endpoint", False, "HepG2_RNA_not_same_sample_HuH7_LDL_uptake"),
              ("independent_mechanism_validation", False, "existing_exposed_data;culture_wells_not_independent_donors"),
              ("HPO_persistent_constraint_native", False, "CARNIVAL_is_downstream_candidate_not_whole_draft_system")]
    qualification = pd.DataFrame(checks, columns=["requirement", "qualified", "reason"])
    qualification.to_parquet(processed / "qualification.parquet", index=False)
    stop_reasons = []
    if not runtime["carnival_installed"]:
        stop_reasons.append("official_CARNIVAL_R_package_not_installed_in_existing_isolated_runtime")
    if not solvers:
        stop_reasons.append("no_official_supported_CPLEX_CBC_or_Gurobi_executable_available")
    if not pkn_ready:
        stop_reasons.append("qualified_directed_signed_PKN_not_acquired")
    if not stop_reasons:
        # Installing/running an unreviewed package stack is deliberately outside this audit.
        stop_reasons.append("official_execution_adapter_not_qualified_no_model_result_generated")
    summary = {"status": "input_prepared_official_execution_stopped", "stop_reasons": stop_reasons,
               "trained": False, "rankings_generated": False, "calibration_executed": False,
               "activity_input_preparation_executed": True, "mechanism_independently_validated": False,
               "target": "DHCR24", "gene_id": "1718", "source": "GSE221582", "cell": "HepG2",
               "qualification_path": (processed / "qualification.parquet").relative_to(root).as_posix(),
               "input_counts": {"expression_genes": len(expression), "expression_samples": len(samples),
                                "contrast_samples": len(tables["sample_design"]), "collectri_edges": len(activity_network)},
               "output_counts": {"response_roles": roles, "TF_activity_contrasts": len(tables["TF_activity_contrast"]),
                                 "TF_activity_network_edges": len(tables["activity_network"]), "PKN": pkn_counts,
                                 "official_mechanism_networks": 0, "validated_mechanisms": 0},
               "scope": "real_input_readiness_not_CARNIVAL_execution_or_new_functional_discovery"}
    write_json(output / "transformation_counts.json", {"expression_input_rows": len(expression),
        "expression_output_rows": len(tables["response_roles"]), "expression_removed_rows": 0,
        "response_role_counts": roles, "activity_edges_input": len(activity_network),
        "activity_edges_output": len(tables["activity_network"]),
        "activity_edges_removed_holdout_unmeasured_target": len(activity_network) - len(tables["activity_network"]),
        "PKN": pkn_counts})
    write_json(output / "input_manifest.json", {p.relative_to(root).as_posix(): file_digest(p) for p in inputs})
    write_json(output / "summary.json", summary)
    LOGGER.info("carnival_feasibility_completed", extra={"status": summary["status"], "TFs": len(tables["TF_activity_contrast"])})
    return summary
