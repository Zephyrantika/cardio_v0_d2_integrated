"""Read-only, relocatable assets for the frozen C0 inference core.

No research cycle, functional labels, null pools, Java process or historical
output directory is needed to load these assets.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import logging
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, load_npz

from cardio_mechanism_system.integrated import IntegratedResult, infer_integrated
from cardio_mechanism_system.io import file_hash, write_json
from cardio_mechanism_system.joint_model import phenotype_boundary
from cardio_mechanism_system.simplified import ClampedResult, current_paths

LOGGER = logging.getLogger(__name__)
RELATIONS = ("hpo_hpo", "hpo_gene", "gene_hpo", "gene_gene", "gene_pathway", "pathway_gene", "pathway_pathway")


def asset_path(root: Path, name: str) -> Path:
    """Accept portable relative asset names and reject traversal/symlink escape."""
    value = Path(name)
    target = (root / value).resolve()
    if value.is_absolute() or not target.is_relative_to(root.resolve()):
        raise ValueError("Asset must be a relative path inside the asset root: " + name)
    if not target.is_file():
        raise FileNotFoundError("Required inference asset missing: " + name)
    return target


@dataclass(frozen=True)
class InferenceAssets:
    """The exact graph, ontology and parameters required for one C0 query."""

    root: Path
    config: dict[str, Any]
    nodes: pd.DataFrame
    relations: dict[str, csr_matrix]
    ontology: pd.DataFrame
    hashes: dict[str, str]

    @classmethod
    def load(cls, root: Path, config_path: Path) -> InferenceAssets:
        """Validate asset identity and dimensions without creating directories."""
        root = root.resolve()
        path = config_path if config_path.is_absolute() else root / config_path
        c = json.loads(path.read_text(encoding="utf-8"))
        if c.get("schema_version") != 1 or c.get("default_method") != "C0_clamped_Leiden":
            raise ValueError("Expected C0 inference asset schema 1")
        if not isinstance(c.get("seed"), int) or isinstance(c["seed"], bool) or c["seed"] < 0:
            raise ValueError("A nonnegative integer seed is required")
        required = {"nodes", "ontology", *RELATIONS}
        if set(c["assets"]) != required:
            raise ValueError("Expected nodes, ontology and exactly seven graph relations")
        hashes = {}
        for name in c["assets"].values():
            hashes[name] = file_hash(asset_path(root, name))
        expected = c.get("asset_hashes")
        if expected is not None and hashes != expected:
            raise ValueError("Inference asset hashes differ from the frozen configuration")
        nodes = pd.read_parquet(asset_path(root, c["assets"]["nodes"]))
        if (not {"node_index", "node_id", "node_type"}.issubset(nodes.columns)
                or nodes.node_index.tolist() != list(range(len(nodes)))
                or nodes.duplicated(["node_type", "node_id"]).any()
                or not nodes.node_type.isin(["phenotype", "gene", "pathway"]).all()):
            raise ValueError("Invalid canonical node map")
        genes = nodes.loc[nodes.node_type.eq("gene"), "node_id"].astype(str)
        if genes.empty or not genes.str.fullmatch(r"[1-9][0-9]*").all():
            raise ValueError("Canonical positive NCBI Gene IDs are required")
        relations = {}
        for name in RELATIONS:
            matrix = load_npz(asset_path(root, c["assets"][name])).tocsr()
            if (matrix.shape != (len(nodes), len(nodes))
                    or not np.isfinite(matrix.data).all() or (matrix.data < 0).any()):
                raise ValueError("Invalid sparse relation dimensions or weights: " + name)
            relations[name] = matrix
        ontology = pd.read_parquet(asset_path(root, c["assets"]["ontology"]))
        if not {"child_hpo_id", "parent_hpo_id"}.issubset(ontology.columns):
            raise ValueError("Canonical child/parent HPO ontology columns required")
        LOGGER.info("inference_assets_loaded nodes=%d genes=%d relations=%d", len(nodes), len(genes), len(relations))
        return cls(root, c, nodes, relations, ontology, hashes)

    def infer(self, records: Sequence[dict[str, Any]]) -> tuple[IntegratedResult, pd.DataFrame, dict[str, int]]:
        """Run the unchanged zero-feedback C0 algorithm on source-tagged HPOs."""
        return infer_integrated(records, self.relations, self.nodes, self.ontology,
            self.config["relation_budget"], self.config["modules"], self.config["solver"], seed=self.config["seed"])


def write_query_result(
    assets: InferenceAssets, records: list[dict[str, Any]], source: Path, output: Path,
) -> dict[str, Any]:
    """Persist complete rankings and actual-edge paths for an audited query.

    Reject reuse of a populated destination. Clinical values are preserved in
    the input audit and never silently converted to HPO or used as assay labels.
    """
    output = output.resolve()
    if output.is_relative_to((assets.root / "data/raw").resolve()):
        raise ValueError("Query output cannot be inside data/raw")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError("Query output must be a new or empty directory")
    output.mkdir(parents=True, exist_ok=True)
    from cardio_mechanism_system.integrated import PhenotypeInputError
    try:
        value, audit, counts = assets.infer(records)
    except PhenotypeInputError as error:
        error.audit.to_parquet(output / "input_audit.parquet", index=False)
        write_json(output / "input_counts.json", error.counts)
        raise
    audit.to_parquet(output / "input_audit.parquet", index=False)
    write_json(output / "input_counts.json", counts)
    ranking = assets.nodes.loc[assets.nodes.node_type.eq("gene"), ["node_index", "node_id"]].rename(columns={"node_id": "gene_id"}).copy()
    ix = ranking.node_index.to_numpy(int)
    ranking["score"] = value.result.scores[ix]
    ranking["trajectory_support"] = value.result.trajectory_support[ix]
    ranking["numeric_id"] = ranking.gene_id.astype(np.int64)
    ranking = ranking.sort_values(["score", "numeric_id"], ascending=[False, True]).drop(columns="numeric_id")
    ranking["rank"] = np.arange(1, len(ranking) + 1)
    ranking.to_parquet(output / "gene_rankings.parquet", index=False)
    for name, table in {"modules": value.modules, "component_audit": value.component_audit,
            "selection_audit": value.selection_audit, "feedback_rounds": value.rounds}.items():
        table.to_parquet(output / f"{name}.parquet", index=False)
    boundary, _, _ = phenotype_boundary(records, assets.nodes, assets.ontology)
    wrapper = ClampedResult(value.result.scores, value.result.trajectory_support,
        value.operator.affinity, value.operator.kernel, {"continuation": assets.config["solver"]["continuation"]})
    paths, path_audit = current_paths(wrapper, assets.nodes, boundary, ranking.head(10).gene_id.tolist(),
        maximum_edges=assets.config["maximum_path_edges"])
    paths.to_parquet(output / "explanation_paths.parquet", index=False)
    path_audit.to_parquet(output / "explanation_path_audit.parquet", index=False)
    (output / "report_zh.md").write_text(
        "# C0表型查询结果\n\n"
        f"完整候选基因：{len(ranking)}；模块候选：{len(value.modules)}。\n\n"
        "方法：持续HPO边界扩散＋Leiden；未调用官方HiPhive。\n\n"
        "本次为推理输出；未运行新查询的显著性检验、删除贡献或独立生物学/临床验证。"
        "数值轨迹与支持路径不代表因果机制。\n", encoding="utf-8")
    result = dict(status="inference_complete_not_research_validation", default_method="C0_clamped_Leiden",
        input_sha256=file_hash(source), input_name=source.name, input_counts=counts,
        assets=assets.hashes, config=assets.config, diagnostics=value.result.diagnostics,
        outputs={p.name: file_hash(p) for p in output.iterdir() if p.is_file()},
        genes=len(ranking), modules=len(value.modules), HiPhive="optional_legacy_component_not_called",
        numerical_trajectory_is_biological_time=False, module_significance_tested=False,
        deletion_contribution_tested=False, independent_validation=False, clinical_validation=False)
    write_json(output / "query_manifest.json", result)
    LOGGER.info("query_complete genes=%d modules=%d output=%s", len(ranking), len(value.modules), output)
    return result


def write_rejected_input(root: Path, source: Path, output: Path, original: str, reason: str) -> None:
    """Retain malformed JSON inputs in a safe, new audit destination."""
    output = output.resolve()
    if output.is_relative_to((root.resolve() / "data/raw").resolve()):
        raise ValueError("Query output cannot be inside data/raw")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError("Rejected-input audit needs a new or empty directory")
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([dict(input_row=0, original_record=original, reason=reason, included=False)]).to_parquet(
        output / "input_audit.parquet", index=False)
    write_json(output / "input_counts.json", dict(input_count=1, output_count=0, removed_count=1,
        unresolved_count=1, scope="malformed_JSON_document"))
    write_json(output / "rejected_input.json", dict(reason=reason, original_input=original, input_sha256=file_hash(source)))
