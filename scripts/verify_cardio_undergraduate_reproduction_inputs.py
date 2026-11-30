"""Recompute author query scores without disease-gene evaluation labels."""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import logging
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.sparse import load_npz
import yaml

ROOT = Path(__file__).resolve().parents[1]
LOGGER = logging.getLogger(__name__)


def verify(root: Path, config: dict) -> dict:
    """Check original cached scores and complete rankings against fresh CPU RWR."""
    v0 = root/config["workspace"]/"phenotype-network-v0"
    sys.path.insert(0,str(v0/"src"))
    rwr = importlib.import_module("phenotype_network_v0.models.rwr")
    phenotypes = pd.read_parquet(v0/"data/processed/cardiovascular_disease_phenotypes.parquet")
    solver = yaml.safe_load((v0/"configs/graph.yaml").read_text(encoding="utf-8"))["rwr"]
    rows = []
    for fold in config["folds"]:
        nodes = pd.read_parquet(v0/f"data/graphs/fold_{fold}/node_map.parquet")
        ic = pd.read_parquet(v0/f"data/folds/fold_{fold}/train_hpo_ic.parquet")
        matrix = load_npz(v0/f"data/graphs/fold_{fold}/transition_matrix.npz").tocsr()
        saved_path = root/config["workspace"]/f"direction2/outputs/scores/fold_{fold}/score_matrix.npz"
        saved = np.load(saved_path,allow_pickle=True)
        diseases = tuple(map(str,saved["disease_ids"]))
        genes = nodes.loc[nodes.node_type.eq("gene")]
        if list(genes.node_id.astype(str)) != list(map(str,saved["gene_ids"])):
            raise ValueError("Author score gene order differs from graph nodes")
        qc = json.loads((v0/f"outputs/rankings/fold_{fold}/rwr/rwr_qc.json").read_text(encoding="utf-8"))
        seeds,_ = rwr.build_seed_matrix(diseases,phenotypes,ic,nodes)
        result = rwr.run_rwr(matrix,seeds,alpha=float(qc["selected_alpha"]),
            tolerance=float(solver["tolerance"]),max_iterations=int(solver["max_iterations"]))
        if not result.converged:
            raise ValueError("Author score verification did not converge")
        computed = result.scores[genes.node_index.to_numpy(dtype=int)].T
        expected = saved["scores"].astype(float)
        rank_differences = 0
        for i in range(len(diseases)):
            order = np.lexsort((genes.node_id.astype(np.int64).to_numpy(),-computed[i]))
            ranks = np.empty(len(order),dtype=np.int32)
            ranks[order] = np.arange(1,len(order)+1,dtype=np.int32)
            rank_differences += int(np.count_nonzero(ranks != saved["ranks"][i]))
        row = dict(fold=fold,queries=len(diseases),genes=len(genes),iterations=result.iterations,
            max_iterations=int(solver["max_iterations"]),tolerance=float(solver["tolerance"]),
            max_abs_score_difference=float(np.abs(computed-expected).max()),
            float32_scores_identical=bool(np.array_equal(computed.astype(np.float32),saved["scores"])),
            rank_differences=rank_differences,
            score_input_sha256=hashlib.sha256(saved_path.read_bytes()).hexdigest())
        if not np.allclose(computed,expected,rtol=1e-6,atol=1e-12):
            raise ValueError("Recomputed scores differ from original cached input: "+str(row))
        rows.append(row)
        LOGGER.info("event=author_scores_checked fold=%d queries=%d rank_differences=%d",fold,len(diseases),rank_differences)
    return dict(folds=rows,total_queries=sum(r["queries"] for r in rows),
        disease_gene_labels_opened=False,all_scores_match_float32=all(r["float32_scores_identical"] for r in rows),
        all_ranks_identical=all(r["rank_differences"]==0 for r in rows))


def verify_baselines(root: Path, config: dict) -> dict:
    """Regenerate original top-200 Leiden members without evaluation labels."""
    import importlib.util

    work = root/config["workspace"]
    v0 = work/"phenotype-network-v0"
    sys.path.insert(0,str(v0/"src"))
    sys.path.insert(0,str(work/"direction2/src"))
    modules = importlib.import_module("phenotype_network_v0.models.modules")
    baseline = importlib.import_module("phenotype_modules_v0.discovery.baseline")
    provider = importlib.import_module("phenotype_modules_v0.scores.provider")
    # Reuse the validated order-preserving induced-subgraph accelerator.
    spec = importlib.util.spec_from_file_location("author_reproduction_cache",root/"scripts/run_cardio_undergraduate_reproduction.py")
    runner = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(runner)
    runner.install_caches(work)
    ppi = pd.read_parquet(v0/"data/processed/string_gene_edges_700.parquet",columns=["gene_a","gene_b","weight"])
    original = pd.read_parquet(v0/"outputs/modules/module_members.parquet")
    original.gene_id = original.gene_id.astype(str)
    rows = []
    for fold in config["folds"]:
        saved = provider.load_saved_scores(work/f"direction2/outputs/scores/fold_{fold}/score_matrix.npz")
        source = pd.read_parquet(work/f"direction2/outputs/modules_doc/fold_{fold}/members.parquet")
        source.gene_id = source.gene_id.astype(str)
        source_modules = pd.read_parquet(work/f"direction2/outputs/modules_doc/fold_{fold}/modules.parquet")
        source = source.merge(source_modules[["module_id","disease_id"]],on="module_id",validate="many_to_one")
        source_sets = {str(d):set(g.groupby("module_id").gene_id.apply(frozenset)) for d,g in source.groupby("disease_id")}
        for disease in saved.disease_ids:
            top = saved.top_k(disease,200)
            detected = modules.detect_leiden_modules(top,ppi,seed=baseline.stable_seed(42,fold,disease,"base"))
            induced = ppi.loc[ppi.gene_a.astype(str).isin(top)&ppi.gene_b.astype(str).isin(top)]
            kept = {frozenset(m) for m in detected if not modules.module_topology(m,induced)["single_hub_dominated"]}
            ref = original.loc[original.disease_id.eq(disease)]
            reference = set(ref.groupby("module_id").gene_id.apply(frozenset))
            rows.append(dict(fold=fold,disease_id=disease,recomputed_modules=len(kept),
                v0_modules=len(reference),v0_members_identical=kept==reference,
                modules_doc_members_identical=kept==source_sets.get(disease,set())))
        LOGGER.info("event=original_baseline_checked fold=%d",fold)
    return dict(diseases=len(rows),disease_gene_labels_opened=False,
        v0_identical=sum(r["v0_members_identical"] for r in rows),
        modules_doc_identical=sum(r["modules_doc_members_identical"] for r in rows),rows=rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=ROOT/"configs/cardio_undergraduate_reproduction.json")
    parser.add_argument("--baseline-only",action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s %(message)s")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    result = verify_baselines(ROOT,config) if args.baseline_only else verify(ROOT,config)
    name = "recomputed_baseline_verification.json" if args.baseline_only else "recomputed_score_verification.json"
    target = ROOT/(config["output"]+"_acceptance")/name
    target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()
