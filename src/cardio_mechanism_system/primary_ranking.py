"""Official all-source HiPhive ranking beside an unchanged C0 mechanism arm.

No disease labels, functional outcomes or learned fusion weights enter this
module. A failed official call is an explicit failure, never a C0 primary rank.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import io
import json
import logging
import os
from pathlib import Path
import shutil
import socket
import subprocess
import time
from typing import Any, Callable, Iterator, Sequence
from urllib.request import urlopen

import numpy as np
import pandas as pd

from cardio_mechanism_system.inference_assets import InferenceAssets, asset_path, write_query_result
from cardio_mechanism_system.integrated import PhenotypeInputError
from cardio_mechanism_system.io import file_hash, write_json
from cardio_mechanism_system.joint_model import phenotype_boundary
from cardio_mechanism_system.query import PhenotypeQuery
from cardio_mechanism_system.ranking import live_hiphive

LOGGER = logging.getLogger(__name__)


def load_primary_config(root: Path, path: Path) -> dict[str, Any]:
    """Require official all-source ranking, with a separate frozen C0 config."""
    config = json.loads((path if path.is_absolute() else root / path).read_text(encoding="utf-8"))
    r = config.get("ranking", {})
    if (config.get("schema_version") != 1
            or config.get("default_method") != "official_HiPhive_all_with_independent_C0"
            or r.get("engine") != "official_hiphive" or r.get("protocol") != "knowledge_assisted"
            or r.get("prioritiser_params") != ""):
        raise ValueError("Primary ranking requires official all-source HiPhive without blending")
    asset_path(root, config["c0_config"])
    if config["service"].get("host") != "127.0.0.1":
        raise ValueError("Managed service must bind to loopback")
    return config


def primary_query(
    records: Sequence[dict[str, Any]], assets: InferenceAssets,
) -> tuple[PhenotypeQuery, pd.DataFrame, dict[str, int]]:
    """Use the same accepted, ancestor-pruned HPO set as the C0 boundary."""
    vector, audit, counts = phenotype_boundary(records, assets.nodes, assets.ontology)
    if counts["unresolved_count"] or vector.sum() <= 0:
        raise PhenotypeInputError(audit, counts)
    selected = assets.nodes.loc[vector > 0, ["node_id"]].rename(columns={"node_id": "hpo_id"}).copy()
    selected["weight"] = vector[vector > 0]
    selected = selected.sort_values("hpo_id").reset_index(drop=True)
    query = PhenotypeQuery("primary_query", None, 0, selected, pd.DataFrame())
    return query, audit, counts


def score_primary(
    query: PhenotypeQuery, candidates: Sequence[str], config: dict[str, Any],
    *, opener: Callable[..., Any] = urlopen,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Keep exact official scores and ID tie ordering, without network fusion."""
    if (config.get("prioritiser_params") != "" or config.get("engine") != "official_hiphive"
            or config.get("protocol") != "knowledge_assisted"):
        raise ValueError("Primary query must use the official all-source knowledge protocol")
    ranking, audit, metadata = live_hiphive(query, candidates, config, opener=opener)
    if set(metadata["returned_hpo_ids"]) != set(query.hpo_ids):
        raise ValueError("Official HiPhive did not confirm the exact current HPO set")
    if not ranking.scored.any():
        raise ValueError("Official HiPhive returned no mapped candidates")
    return ranking, audit, metadata


def _available(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=.5):
            return True
    except OSError:
        return False


@dataclass(frozen=True)
class OfficialService:
    """A service owned by this invocation and bound to verified local assets."""
    ranking: dict[str, Any]
    resource_hashes: dict[str, str]
    identity: str = "owned_local_process_with_pinned_resources"


@contextmanager
def managed_hiphive(
    config: dict[str, Any], resource_root: Path, logs: Path, *, java: Path | None = None,
) -> Iterator[OfficialService]:
    """Verify local assets, start one private CPU service, and always stop it.

    The root is explicit (or supplied by the CLI environment variable). It is
    not written to the portable configuration. Existing unknown listeners are
    rejected; the function never attaches to another user's service.
    """
    settings = config["service"]
    port = int(settings["port"])
    if not 1024 <= port <= 65535 or _available(port):
        raise ValueError("HiPhive port invalid or occupied; select an unused service port")
    root = resource_root.resolve()
    hashes = {}
    for name, expected in settings["resource_hashes"].items():
        actual = file_hash(asset_path(root, name))
        if actual != expected:
            raise ValueError("Official resource hash mismatch: " + name)
        hashes[name] = actual
        LOGGER.info("official_resource_verified file=%s", name)
    if java is None:
        choices = sorted((root / "java").glob("*/bin/java.exe")) if os.name == "nt" else []
        found = shutil.which("java")
        java = choices[0] if choices else Path(found) if found else None
    if java is None or not java.is_file():
        raise FileNotFoundError("Java 21 required: provide --java or put java on PATH")
    logs.mkdir(parents=True, exist_ok=True)
    owned = None
    with (logs / "service.stdout.log").open("x", encoding="utf-8") as stdout, (logs / "service.stderr.log").open("x", encoding="utf-8") as stderr:
        command = [str(java), "-Xmx" + settings["heap"], "-jar", str(asset_path(root, settings["jar"])),
            "--server.address=127.0.0.1", f"--server.port={port}",
            "--exomiser.data-directory=" + str(root / settings["database_directory"]),
            "--exomiser.phenotype.data-version=" + config["ranking"]["resource_versions"]["phenotype_database"],
            "--exomiser.phenotype.random-walk-preload=false"]
        try:
            owned = subprocess.Popen(command, cwd=logs, stdout=stdout, stderr=stderr,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
            deadline = time.monotonic() + float(settings["startup_timeout"])
            while not _available(port):
                if owned.poll() is not None:
                    raise RuntimeError("Official service exited; inspect service logs")
                if time.monotonic() >= deadline:
                    raise TimeoutError("Official HiPhive service startup timed out")
                time.sleep(.5)
            service = OfficialService({**config["ranking"],
                "endpoint": f"http://127.0.0.1:{port}/exomiser-prioritiser/api/v1/prioritise/gene"}, hashes)
            write_json(logs / "service_identity.json", dict(identity=service.identity,
                resource_hashes=hashes, java_sha256=file_hash(java), resource_versions=service.ranking["resource_versions"]))
            LOGGER.info("official_service_ready port=%d pid=%d", port, owned.pid)
            yield service
        finally:
            if owned is not None and owned.poll() is None:
                owned.terminate()
                try:
                    owned.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    owned.kill()
                    owned.wait(timeout=10)


def write_primary_query(
    assets: InferenceAssets, records: list[dict[str, Any]], source: Path, output: Path,
    service: OfficialService, *, opener: Callable[..., Any] = urlopen,
) -> dict[str, Any]:
    """Publish HiPhive primary ranks and an unchanged, separately named C0 arm."""
    output = output.resolve()
    if output.is_relative_to((assets.root / "data/raw").resolve()):
        raise ValueError("Primary output cannot be inside data/raw")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError("Primary output must be a new or empty directory")
    output.mkdir(parents=True, exist_ok=True)
    try:
        try:
            query, audit, counts = primary_query(records, assets)
        except PhenotypeInputError as error:
            error.audit.to_parquet(output / "input_audit.parquet", index=False)
            write_json(output / "input_counts.json", error.counts)
            raise
        audit.to_parquet(output / "input_audit.parquet", index=False)
        write_json(output / "input_counts.json", counts)
        query.phenotypes.to_parquet(output / "accepted_phenotypes.parquet", index=False)
        candidates = assets.nodes.loc[assets.nodes.node_type.eq("gene"), "node_id"].astype(str).tolist()
        def capture(request: Any, timeout: float) -> io.BytesIO:
            with opener(request, timeout=timeout) as response:
                data = response.read()
            # Exact bytes are bound to this invocation, never a different query.
            (output / "official_response.json").write_bytes(data)
            write_json(output / "official_request.json", json.loads(request.data))
            return io.BytesIO(data)
        ranking, mapping_audit, meta = score_primary(query, candidates, service.ranking, opener=capture)
        mapping_audit.to_parquet(output / "ranking_audit.parquet", index=False)
        write_json(output / "ranking_metadata.json", {**meta, "resource_identity": service.identity,
            "resource_hashes": service.resource_hashes})
        # C0 does not consume HiPhive scores or top-k selections.
        mechanism = write_query_result(assets, records, source, output / "mechanism")
        network = pd.read_parquet(output / "mechanism/gene_rankings.parquet")
        annotations = network[["gene_id", "score", "rank"]].rename(columns={"score": "C0_score", "rank": "C0_rank"})
        concordance = ranking.merge(annotations, on="gene_id", how="left", validate="one_to_one", sort=False)
        if concordance.C0_rank.isna().any():
            raise ValueError("Primary and mechanism candidate universes differ")
        concordance.to_parquet(output / "ranking_concordance.parquet", index=False)
        ranking.to_parquet(output / "gene_rankings.parquet", index=False)
        ranking.head(100).to_csv(output / "top100_genes.csv", index=False)
        (output / "report_zh.md").write_text(
            "# HiPhive主排序与C0机制分析\n\n"
            f"完整候选{len(ranking)}，官方已评分{int(ranking.scored.sum())}，未映射{int((~ranking.scored).sum())}；"
            f"C0候选模块{mechanism['modules']}。\n\n"
            "gene_rankings.parquet是官方HiPhive完整模式主排名，未融合C0或重排；权重只用于C0，HiPhive使用相同有效HPO集合。"
            "未映射基因保留尾部及审计，同分按数值NCBI ID。分数不是概率。\n\n"
            "mechanism/为独立C0排名、Leiden候选和实际网络支持路径，不是HiPhive内部评分解释。"
            "新查询没有继承历史显著性、删除贡献或验证结论。\n", encoding="utf-8")
        outputs = {str(p.relative_to(output)).replace("\\", "/"): file_hash(p)
            for p in output.rglob("*") if p.is_file()}
        manifest = dict(status="complete", primary_ranker="official_HiPhive_all", mechanism_method="C0_clamped_Leiden",
            protocol="knowledge_assisted", source_sha256=file_hash(source), query_hpo_ids=list(query.hpo_ids),
            candidates=len(candidates), scored_candidates=int(ranking.scored.sum()), input_counts=counts,
            resources=service.resource_hashes, C0_assets=assets.hashes, C0_config=assets.config,
            service_identity=service.identity, primary_scores_blended=False, strict_discovery_allowed=False,
            query_weights_used_by_HiPhive=False, local_paths_explain_HiPhive=False, labels_used=False,
            module_significance_tested=False, independent_validation=False, clinical_validation=False, outputs=outputs)
        write_json(output / "query_manifest.json", manifest)
        LOGGER.info("primary_query_complete candidates=%d scored=%d modules=%d", len(ranking), ranking.scored.sum(), mechanism["modules"])
        return manifest
    except Exception as error:
        write_json(output / "failure.json", dict(status="failed_no_primary_fallback", error=str(error),
            primary_ranker="official_HiPhive_all"))
        raise
