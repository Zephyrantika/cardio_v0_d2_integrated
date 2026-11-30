"""Recover and rerun the author's full D2 module mainline in an isolated workspace."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import importlib.util
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from cardio_mechanism_system.io import file_hash, write_json

LOGGER = logging.getLogger(__name__)


def prepare(root: Path, c: dict) -> None:
    """Copy CRC-checked original inputs and source into a separate runtime tree."""
    raw,work,out = root/c["raw"],root/c["workspace"],root/c["output"]
    receipt = json.loads((raw/"foundation_receipt.json").read_text(encoding="utf-8"))
    inputs = {}
    for item in receipt["entries"]:
        name = item["name"]
        source = raw/"v1_entries"/name
        if file_hash(source) != item["sha256"]:
            raise ValueError("Downloaded input changed")
        parts = Path(name).parts
        if parts[0].startswith("04_"):
            target = work/"phenotype-network-v0"/"data"/Path(*parts[1:])
        elif parts[0].startswith("05_") and parts[1] == "v0":
            target = work/"phenotype-network-v0"/"outputs"/Path(*parts[2:])
        elif parts[0].startswith("05_") and parts[1] == "direction2":
            if parts[2] not in {"scores","modules_doc","audit"}:
                continue
            target = work/"direction2"/"outputs"/Path(*parts[2:])
        else:
            continue
        target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists(): shutil.copyfile(source,target)
        inputs[source.relative_to(root).as_posix()] = item["sha256"]
    for source in (raw/"runtime_v1").rglob("*"):
        if source.is_file():
            relative = source.relative_to(raw/"runtime_v1")
            relative = Path("phenotype-network-v0",*relative.parts[1:]) if relative.parts[0] == "v0" else relative
            target = work/relative
            target.parent.mkdir(parents=True,exist_ok=True)
            if not target.exists(): shutil.copyfile(source,target)
            inputs[source.relative_to(root).as_posix()] = file_hash(source)
    # Updated scientific scripts are copied verbatim, with only their sibling V0 path satisfied.
    for source in (root/c["source_root"]/"code").glob("*.py"):
        target = work/"direction2"/"scripts"/source.name
        target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists(): shutil.copyfile(source,target)
        inputs[source.relative_to(root).as_posix()] = file_hash(source)
    paths = work/"direction2"/"configs"/"paths.yaml"
    # This is runtime configuration, not a change to the archived source or scientific rule.
    paths.write_text("v0_root: ../phenotype-network-v0\noutputs_root: outputs\n",encoding="utf-8")
    out.mkdir(parents=True,exist_ok=True)
    inputs[c["plan"]] = file_hash(root/c["plan"])
    inputs["configs/cardio_undergraduate_reproduction.json"] = file_hash(root/"configs/cardio_undergraduate_reproduction.json")
    inputs["scripts/run_cardio_undergraduate_reproduction.py"] = file_hash(root/"scripts/run_cardio_undergraduate_reproduction.py")
    for p in c["protected_defaults"]: inputs[p] = file_hash(root/p)
    frozen_path = out/"inputs_frozen.json"
    if frozen_path.exists():
        previous = json.loads(frozen_path.read_text(encoding="utf-8"))
        for path,digest in previous["inputs"].items():
            if file_hash(root/path) == digest:
                continue
            amendment_path = out/"runner_amendment.json"
            if path != "scripts/run_cardio_undergraduate_reproduction.py" or not amendment_path.exists():
                raise ValueError("Resume input differs from frozen receipt: "+path)
            amendment = json.loads(amendment_path.read_text(encoding="utf-8"))
            if (amendment["original_sha256"] != digest
                    or amendment["current_sha256"] != file_hash(root/path)
                    or file_hash(root/amendment["original_snapshot"]) != digest):
                raise ValueError("Resume runner amendment failed verification")
        LOGGER.info("event=reproduction_resume_verified inputs=%d",len(previous["inputs"]))
        return
    write_json(frozen_path,dict(inputs=inputs,config=c,python=sys.version,
        original_source_modified=False,recomputed_stages=c["stages"],whole_archive_digest_verified=False))
    LOGGER.info("event=reproduction_prepared inputs=%d workspace=%s",len(inputs),work)


def install_caches(work: Path) -> dict:
    """Memoize only exact-content calls, and prefilter PPI while preserving edge order."""
    from collections import OrderedDict
    from scipy.sparse import csr_matrix
    import phenotype_network_v0.models.rwr as rwr
    import phenotype_network_v0.models.modules as modules

    counts = dict(rwr_calls=0,rwr_cache_hits=0,leiden_calls=0,leiden_cache_hits=0,
        convergence_failures=0,detector_prefilter_checks=0,convergence_audit=[])
    rwr_original,detect_original = rwr.run_rwr,modules.detect_leiden_modules
    cache: OrderedDict = OrderedDict()
    cache_bytes = 0
    matrix_hashes = {}
    detection_cache = {}
    edge_index = {}
    ppi_hashes = {}

    def fingerprint(matrix):
        key = id(matrix)
        if key not in matrix_hashes or matrix_hashes[key][0] is not matrix:
            value = hashlib.sha256()
            for a in (matrix.data,matrix.indices,matrix.indptr): value.update(a.tobytes())
            matrix_hashes[key] = (matrix,value.digest())
        return matrix_hashes[key][1]

    def run_rwr(matrix, seeds, **kwargs):
        nonlocal cache_bytes
        counts["rwr_calls"] += 1
        x = np.asarray(seeds,float)
        key = (fingerprint(matrix),x.shape,hashlib.sha256(x.tobytes()).digest(),tuple(sorted(kwargs.items())))
        if key in cache:
            counts["rwr_cache_hits"] += 1
            cache.move_to_end(key)
            return cache[key]
        result = rwr_original(matrix,seeds,**kwargs)
        if not result.converged:
            counts["convergence_failures"] += 1
            # The author consumes the 200-iteration result without inspecting the flag.
            # Preserve that exact computation for reproduction and expose every failure.
            audit = dict(matrix_sha256=key[0].hex(),seeds_sha256=key[2].hex(),
                parameters=kwargs,iterations=result.iterations,
                maximum_final_difference=float(np.max(result.final_differences)))
            counts["convergence_audit"].append(audit)
            if counts["convergence_failures"] == 1:
                LOGGER.warning("event=author_nonconvergence_preserved fold_run=true iterations=%d maximum_diff=%.3g",result.iterations,audit["maximum_final_difference"])
        cache[key] = result
        cache_bytes += result.scores.nbytes
        while cache_bytes > 8*1024**3 and len(cache)>1:
            _,evicted = cache.popitem(last=False)
            cache_bytes -= evicted.scores.nbytes
        return result

    def detect(genes, ppi, *, seed, minimum_size=5, maximum_size=100):
        counts["leiden_calls"] += 1
        identifier = id(ppi)
        if identifier not in ppi_hashes or ppi_hashes[identifier][0] is not ppi:
            digest = hashlib.sha256(pd.util.hash_pandas_object(ppi[["gene_a","gene_b","weight"]],index=False).to_numpy().tobytes()).digest()
            ppi_hashes[identifier] = (ppi,digest)
        key = (ppi_hashes[identifier][1],tuple(genes),int(seed),minimum_size,maximum_size)
        if key in detection_cache:
            counts["leiden_cache_hits"] += 1
            return detection_cache[key]
        if identifier not in edge_index or edge_index[identifier][0] is not ppi:
            by_gene = {}
            for i,a in enumerate(ppi.gene_a.astype(str)):
                by_gene.setdefault(a,[]).append(i)
            edge_index[identifier] = (ppi,by_gene)
        by_gene = edge_index[identifier][1]
        selected = sorted(i for g in set(map(str,genes)) for i in by_gene.get(g,[]))
        small = ppi.iloc[selected]
        small = small.loc[small.gene_b.astype(str).isin(set(map(str,genes)))]
        result = detect_original(genes,small,seed=seed,minimum_size=minimum_size,maximum_size=maximum_size)
        if counts["detector_prefilter_checks"] < 3:
            expected = detect_original(genes,ppi,seed=seed,minimum_size=minimum_size,maximum_size=maximum_size)
            if result != expected: raise ValueError("PPI prefilter changed original Leiden partition")
            counts["detector_prefilter_checks"] += 1
        detection_cache[key] = result
        return result
    rwr.run_rwr,modules.detect_leiden_modules = run_rwr,detect
    return counts


def worker(root: Path, c: dict, fold: int) -> None:
    """Execute original author mains with content caches and resumable stage receipts."""
    completed = root/c["output"]/f"stages/fold_{fold}_complete.json"
    if completed.exists():
        LOGGER.info("event=author_fold_already_complete fold=%d",fold)
        return
    from scipy.sparse import load_npz
    work,out = root/c["workspace"],root/c["output"]
    package = work/"direction2"
    v0 = work/"phenotype-network-v0"
    sys.path.insert(0,str(package/"src")); sys.path.insert(0,str(v0/"src"))
    os.environ["MODULES_V0_ROOT"] = str(v0)
    nodes = pd.read_parquet(v0/f"data/graphs/fold_{fold}/node_map.parquet")
    scores = np.load(package/f"outputs/scores/fold_{fold}/score_matrix.npz",allow_pickle=True)
    if list(nodes.loc[nodes.node_type.eq("gene"),"node_id"].astype(str)) != list(map(str,scores["gene_ids"])):
        raise ValueError("Author gene-order mismatch; cannot grade positional null scores")
    transition = load_npz(v0/f"data/graphs/fold_{fold}/transition_matrix.npz").tocsr()
    if transition.shape != (len(nodes),len(nodes)) or not np.allclose(np.asarray(transition.sum(axis=1)).ravel(),1.):
        raise ValueError("Author graph shape or normalization mismatch")
    leakage = json.loads((v0/f"data/folds/fold_{fold}/leakage_report.json").read_text(encoding="utf-8"))
    if not leakage.get("checks") or not all(x is True for x in leakage["checks"].values()):
        raise ValueError("Author leakage receipt did not pass")
    counts = install_caches(work)
    logdir = out/"logs"; logdir.mkdir(parents=True,exist_ok=True)
    statusdir = out/"stages"; statusdir.mkdir(parents=True,exist_ok=True)

    def call(name: str, arguments: list[str], marker: str) -> None:
        receipt = statusdir/f"fold_{fold}_{marker}.json"
        if receipt.exists(): return
        script = package/"scripts"/name
        spec = importlib.util.spec_from_file_location("author_"+marker,script)
        module = importlib.util.module_from_spec(spec)
        assert spec and spec.loader
        with (logdir/f"fold_{fold}_{marker}.log").open("w",encoding="utf-8") as stream:
            with redirect_stdout(stream),redirect_stderr(stream):
                spec.loader.exec_module(module)
                sys.argv = [str(script),*arguments]
                began = time.perf_counter()
                code = module.main()
                if code not in (None,0): raise ValueError(f"Author main returned {code}")
        write_json(receipt,dict(script=name,args=arguments,seconds=time.perf_counter()-began,cache_counts=counts.copy()))
        LOGGER.info("event=author_stage_complete fold=%d stage=%s seconds=%.2f",fold,marker,time.perf_counter()-began)

    f = ["--fold",str(fold)]
    call("34_consensus_100.py",[*f,"--all","--runs","100","--seed","42"],"consensus")
    grid = [(lam,mu,25) for lam in c["grid"]["lambdas"] for mu in c["grid"]["mus"]]
    grid += [(1.,1.,size) for size in c["grid"]["sizes"] if size != 25]
    grid += [(1.,2.,25)]
    for lam,mu,size in grid:
        call("60_lam_refine.py",[*f,"--lam",str(lam),"--mu",str(mu),"--size",str(size),"--steps","10","--runs",str(c["selection_runs"])],
            f"candidate_lam{lam}_mu{mu}_size{size}")
    # Original selection script expects these legacy names; aliases are copies with equal hashes.
    for lam,mu in [(0.5,1.),(0.7,1.),(1.,0.),(1.,1.),(1.,2.)]:
        source = package/f"outputs/lam_refine/fold_{fold}_lam{lam}_mu{mu}_size25"
        tag = f"fold_{fold}_lam{lam}"+(f"_mu{mu}" if mu else "")
        target = package/"outputs/lam_refine"/tag
        if not target.exists(): shutil.copytree(source,target)
    call("91_prep_base.py",f,"prepare_baseline")
    call("85_pareto_r1.py",f,"select")
    pareto = package/"outputs/pareto"
    selected = package/"outputs/pareto_r1"
    call("73_refined_grading.py",[*f,"--draws",str(c["draws"]),"--members",str(pareto/f"base_members_fold{fold}.parquet"),
        "--rep-source",str(pareto/f"base_rep_fold{fold}.parquet"),"--tag","base_same"],"grade_baseline")
    call("73_refined_grading.py",[*f,"--draws",str(c["draws"]),"--members",str(selected/f"members_fold{fold}.parquet"),
        "--rep-source",str(selected/f"selected_fold{fold}.parquet"),"--tag","r1"],"grade_r1")
    call("93_replication_reseed.py",[*f,"--runs",str(c["evaluation_runs"]),"--seed",str(c["evaluation_seed"])],"reseed")
    call("65_crossfit.py",[*f,"--steps","8"],"crossfit")
    call("87_save_partitions.py",[*f,"--runs","100"],"core_partitions")
    call("107_core_jaccard.py",[*f,"--splits","30","--seed","42"],"core_jaccard")
    call("94_baseline_variants.py",f,"fair_baseline")
    fair = package/f"outputs/fair_baseline/fold_{fold}"
    call("73_refined_grading.py",[*f,"--draws",str(c["draws"]),"--members",str(fair/"fair_members.parquet"),
        "--rep-source",str(fair/"fair_selected.parquet"),"--tag","base_fair"],"grade_fair")
    write_json(statusdir/f"fold_{fold}_complete.json",dict(status="complete",fold=fold,cache_counts=counts))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=ROOT/"configs/cardio_undergraduate_reproduction.json")
    parser.add_argument("--stage",choices=["prepare","run","worker"],default="run")
    parser.add_argument("--fold",type=int)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s %(message)s")
    config = args.config if args.config.is_absolute() else ROOT/args.config
    c = json.loads(config.read_text(encoding="utf-8"))
    if args.stage == "prepare": prepare(ROOT,c); return
    if args.stage == "worker": worker(ROOT,c,args.fold); return
    prepare(ROOT,c)
    environment = dict(os.environ,PYTHONHASHSEED=str(c["hash_seed"]),OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
    def launch(fold):
        command = [sys.executable,str(Path(__file__).resolve()),"--config",str(config),"--stage","worker","--fold",str(fold)]
        subprocess.run(command,cwd=ROOT,env=environment,check=True)
    with ThreadPoolExecutor(max_workers=c["workers"]) as pool:
        list(pool.map(launch,c["folds"]))
    LOGGER.info("event=all_author_folds_complete")


if __name__ == "__main__":
    main()
