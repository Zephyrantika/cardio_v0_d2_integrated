"""Independent verification of nested graphs, full partitions and consensus gates."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import igraph as ig
import leidenalg
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.sparse import csr_matrix, diags, eye, load_npz, triu
from scipy.sparse.linalg import bicgstab
from scipy.spatial.distance import squareform
import yaml

from cardio_mechanism_system.graph import matrix_hash
from cardio_mechanism_system.io import configure_logger, file_hash, write_json
from verify_cardio_branch_modules import metric, projection
from verify_cardio_diagnostics import kernel_for

ROOT = Path(__file__).resolve().parents[1]
RELATIONS = ("hpo_hpo","hpo_gene","gene_hpo","gene_gene","gene_pathway","pathway_gene","pathway_pathway")
METHODS = ("weighted_leiden","ensemble_consensus")


def reference_perturb(relations: dict, seed: int, mode: str, fraction: float, sigma: float) -> dict:
    """Regenerate actual canonical edge masks/noise without the production helper."""
    result, rng = {},np.random.default_rng(seed)
    for forward,reverse in [("hpo_hpo","hpo_hpo"),("hpo_gene","gene_hpo"),("gene_gene","gene_gene"),
                            ("gene_pathway","pathway_gene"),("pathway_pathway","pathway_pathway")]:
        source=(triu(relations[forward],k=0) if forward==reverse else relations[forward]).tocoo()
        data=source.data.copy()
        if mode=="edge_noise":
            data*=np.exp(rng.normal(0,sigma,size=len(data)))
        else:
            data*=rng.random(len(data))>=fraction
        a=csr_matrix((data,(source.row,source.col)),shape=source.shape);a.eliminate_zeros()
        if forward==reverse:
            result[forward]=(a+a.T-diags(a.diagonal())).tocsr()
        else:
            result[forward],result[reverse]=a,a.T.tocsr()
    return result


def direct_labels(vertices: np.ndarray,graph: csr_matrix,resolution: float,seed: int) -> np.ndarray:
    """Call external Leiden directly on independently reconstructed weights."""
    edges=triu(graph,k=1).tocoo()
    if not edges.nnz:
        return np.arange(len(vertices))
    g=ig.Graph(n=len(vertices),edges=list(zip(edges.row.tolist(),edges.col.tolist())),directed=False)
    part=leidenalg.find_partition(g,leidenalg.RBConfigurationVertexPartition,weights=edges.data.tolist(),
        resolution_parameter=resolution,seed=seed)
    return np.asarray(part.membership,dtype=int)


def ordered_members(labels: np.ndarray,vertices: np.ndarray,scores: np.ndarray,nodes: pd.DataFrame) -> list[list[int]]:
    """Reconstruct the original size filtering and signal-mass module order."""
    groups=[]
    for label in sorted(set(labels)):
        selected=sorted(int(x) for x in vertices[labels==label])
        genes=tuple(sorted(int(nodes.iloc[i].node_id) for i in selected if nodes.iloc[i].node_type=="gene"))
        if 5<=len(genes)<=150:
            groups.append((float(scores[selected].sum()),genes,selected))
    return [r[2] for r in sorted(groups,key=lambda r:(-r[0],r[1]))]


def verify(sealed: bool=False) -> dict:
    """Independently check every nested propagation, consensus count and match."""
    config=yaml.safe_load((ROOT/"configs/cardio_consensus.yaml").read_text(encoding="utf-8"))
    baseline=yaml.safe_load((ROOT/config["baseline_config"]).read_text(encoding="utf-8"))
    data,out=[ROOT/config[k] for k in ["processed","output"]]
    read=lambda p:json.loads(p.read_text(encoding="utf-8"))
    protocol=read(out/"protocol.json");checks=[]

    def check(name: str,condition: bool) -> None:
        if not bool(condition):
            raise AssertionError(name)
        checks.append({"name":name,"passed":True})

    for kind in ["input_sha256","source_sha256","schedule_sha256"]:
        for path,digest in protocol[kind].items():
            check(kind+path,file_hash(Path(path))==digest)
    for filename in ["base_prediction_freeze.json","prediction_freeze.json"]:
        for path,digest in read(out/filename)["files"].items():
            check(filename+path,file_hash(Path(path))==digest)
    check("no_functional_claim",not protocol["functional_outcomes_opened"] and not protocol["new_biological_holdout"] and
          not read(out/"prediction_freeze.json")["functional_outcomes_opened"])
    construction=pd.read_parquet(out/"construction_schedule.parquet")
    evaluation=pd.read_parquet(out/"evaluation_schedule.parquet")
    all_graph_seeds=construction.graph_seed.tolist()+evaluation.loc[evaluation.graph_seed.ge(0),"graph_seed"].tolist()
    check("disjoint_seed_schedules",len(construction)==220 and len(evaluation)==50 and len(all_graph_seeds)==len(set(all_graph_seeds)) and
          construction.groupby("batch").size().eq(20).all() and evaluation.groupby("mode").size().to_dict()==
          {"algorithm_seed":10,"edge_noise":20,"network_subsample":20})
    graph_dir=ROOT/baseline["graph_dir"]
    nodes=pd.read_parquet(graph_dir/"node_map.parquet")
    genes=nodes.loc[nodes.node_type.eq("gene")]
    relations={r:load_npz(graph_dir/("A_"+r+".npz")).tocsr() for r in RELATIONS}
    anchor=int(nodes.loc[nodes.node_type.eq("phenotype")&nodes.node_id.eq(config["hpo_id"]),"node_index"].iloc[0])
    free=np.delete(np.arange(len(nodes)),anchor)
    lineage=pd.read_parquet(ROOT/baseline["lineage_edges"])
    allowed=set(pd.read_parquet(ROOT/baseline["allowed_sources"]).disease_id)
    embargo=set(pd.read_parquet(ROOT/baseline["case_embargo"]).disease_id)
    check("source_disease_embargo",allowed.isdisjoint(embargo) and all(set(x)<=allowed for x in lineage.contributing_disease_ids))
    hpo=pd.read_parquet(ROOT/baseline["hpo_nodes"]).set_index("hpo_id")
    check("HPO_mapping",config["hpo_id"] in hpo.index and not bool(hpo.loc[config["hpo_id"],"is_obsolete"]))
    inner_attempts=pd.read_parquet(data/"inner_attempts.parquet")
    outer_attempts=pd.read_parquet(data/"outer_attempts.parquet")
    check("actual_trial_accounting",len(inner_attempts)==1020 and len(outer_attempts)==50 and
          not inner_attempts[["center","inner_trial"]].duplicated().any() and inner_attempts.groupby("center").size().eq(20).all())
    matches={m:pd.read_parquet(out/m/"stability_matches.parquet") for m in METHODS}
    base={m:pd.read_parquet(out/"centers/base"/(m+"_modules.parquet")) for m in METHODS}
    base_scores=pd.read_parquet(out/"centers/base/node_potentials.parquet").potential.to_numpy()
    parent=ROOT/config["parent_branch"]/"branches"/config["branch"]
    old=pd.read_parquet(parent/"weighted_leiden/all_modules.parquet")
    check("historical_score_and_Leiden_identity",np.array_equal(base_scores,pd.read_parquet(parent/"node_potentials.parquet").potential) and
          [tuple(x) for x in old.node_indices]==[tuple(x) for x in base["weighted_leiden"].node_indices])
    original_recovery=pd.read_parquet(data/"historical_M001_recovery.parquet")
    check("recovery_accounting",len(original_recovery)==100 and not original_recovery[["method","mode","run"]].duplicated().any())
    schedule=[{"center":"base","mode":"base","run":-1,"graph_seed":-1,"construction_batch":-1,"partition_seed":config["partition_seed"]}]
    schedule += [{"center":f"{r.mode}_{r.run:02d}",**r._asdict()} for r in evaluation.itertuples(index=False)]
    for number,center_row in enumerate(schedule):
        label=center_row["center"];folder=out/"centers"/label
        center=(relations if center_row["graph_seed"]<0 else reference_perturb(relations,center_row["graph_seed"],center_row["mode"],
            baseline["stability"]["drop_fraction"],baseline["stability"]["edge_noise_sigma"]))
        score=pd.read_parquet(folder/"node_potentials.parquet").potential.to_numpy()
        q=kernel_for(center,baseline["relation_budget"])
        residual=score-.7*(q@score);residual[anchor]=0
        check("center_boundary_equation_"+label,score[anchor]==1 and np.max(np.abs(residual))<2e-10 and np.isfinite(score).all())
        if center_row["mode"]=="base":
            matrix=eye(len(free),format="csr")-.7*q[free][:,free]
            solution,flag=bicgstab(matrix,.7*q[free][:,[anchor]].toarray().ravel(),rtol=1e-10,atol=1e-13,maxiter=1000)
            check("independent_sparse_base_solution",flag==0 and np.max(np.abs(solution-score[free]))<1e-9)
        else:
            actual=outer_attempts.loc[outer_attempts["mode"].eq(center_row["mode"])&outer_attempts.run.eq(center_row["run"])].iloc[0]
            check("outer_graph_digest_"+label,{k:matrix_hash(a) for k,a in center.items()}==json.loads(actual.relation_sha256_json))
        vertices,weighted=projection(score,center,nodes,baseline["modules"])
        check("center_candidates_"+label,np.array_equal(vertices,pd.read_parquet(folder/"center_candidates.parquet").node_index))
        base_labels=direct_labels(vertices,weighted,1.,center_row["partition_seed"])
        leiden=pd.read_parquet(folder/"weighted_leiden_modules.parquet")
        check("center_Leiden_direct_"+label,[list(x) for x in leiden.node_indices]==ordered_members(base_labels,vertices,score,nodes))
        full_scores=pd.read_parquet(folder/"inner_node_potentials.parquet")
        full_labels=pd.read_parquet(folder/"inner_complete_partitions.parquet")
        selected_rows=construction.loc[construction.batch.eq(center_row["construction_batch"])]
        check("inner_nodes_accounted_"+label,np.array_equal(full_scores.node_index,np.arange(len(nodes))) and len(full_labels)==20*380 and
              full_labels.groupby("inner_trial").size().eq(380).all())
        same=np.zeros((len(vertices),len(vertices)),dtype=int);joint=np.zeros_like(same)
        lookup={int(v):i for i,v in enumerate(vertices)}
        for inner,trial in enumerate(selected_rows.itertuples(index=False)):
            name=label+":"+str(inner)
            graph=reference_perturb(center,trial.graph_seed,trial.mode,baseline["stability"]["drop_fraction"],baseline["stability"]["edge_noise_sigma"])
            attempt=inner_attempts.loc[inner_attempts.center.eq(label)&inner_attempts.inner_trial.eq(inner)].iloc[0]
            check("inner_graph_digest_"+name,{k:matrix_hash(a) for k,a in graph.items()}==json.loads(attempt.relation_sha256_json) and
                  attempt.graph_seed==trial.graph_seed and attempt.partition_seed==center_row["partition_seed"])
            potential=full_scores[f"trial_{inner:02d}"].to_numpy()
            kernel=kernel_for(graph,baseline["relation_budget"])
            equation=potential-.7*(kernel@potential);equation[anchor]=0
            check("inner_harmonic_equation_"+name,potential[anchor]==1 and np.max(np.abs(equation))<2e-10 and np.isfinite(potential).all() and
                  np.isclose(attempt.free_residual,float(np.max(np.abs(equation))),atol=1e-15))
            selected,projected=projection(potential,graph,nodes,baseline["modules"])
            expected=direct_labels(selected,projected,1.,center_row["partition_seed"])
            labels=full_labels.loc[full_labels.inner_trial.eq(inner)].sort_values("node_index")
            # Community numbering can be arbitrary. Verify pairwise identity rather
            # than requiring a particular external solver label permutation.
            observed=labels.community.to_numpy(int)
            check("inner_full_partition_"+name,np.array_equal(labels.node_index,selected) and
                  np.array_equal(observed[:,None]==observed[None,:],expected[:,None]==expected[None,:]) and
                  matrix_hash(projected)==attempt.candidate_graph_sha256)
            available=[lookup[int(v)] for v in selected if int(v) in lookup]
            joint[np.ix_(available,available)]+=1
            for _,group in labels.groupby("community"):
                members=[lookup[int(v)] for v in group.node_index if int(v) in lookup]
                same[np.ix_(members,members)]+=1
        count_table=pd.read_parquet(folder/"coassignment_counts.parquet")
        a,b=np.triu_indices(len(vertices))
        check("coassignment_all_pairs_"+label,np.array_equal(count_table.left,vertices[a]) and np.array_equal(count_table.right,vertices[b]) and
              np.array_equal(count_table.coassigned_count,same[a,b]) and np.array_equal(count_table.jointly_present_count,joint[a,b]) and
              count_table.total_runs.eq(20).all() and (same<=joint).all())
        distance=1-same/20;np.fill_diagonal(distance,0)
        clustered=fcluster(linkage(squareform(distance),method="complete"),t=.2+1e-12,criterion="distance")
        groups=[]
        for community in sorted(set(clustered)):
            pending=set(np.flatnonzero(clustered==community).tolist())
            while pending:
                stack=[min(pending)];members=set()
                while stack:
                    i=stack.pop()
                    if i in members:
                        continue
                    members.add(i)
                    neighbors=weighted.indices[weighted.indptr[i]:weighted.indptr[i+1]]
                    stack.extend(int(j) for j in neighbors if int(j) in pending and int(j) not in members)
                pending-=members
                indices=sorted(int(vertices[i]) for i in members)
                gene_ids=tuple(sorted(int(nodes.iloc[i].node_id) for i in indices if nodes.iloc[i].node_type=="gene"))
                groups.append((float(score[indices].sum()),gene_ids,indices))
        audit=pd.read_parquet(folder/"consensus_component_audit.parquet")
        expected_sets={tuple(r[2]) for r in groups}
        check("all_component_exclusions_"+label,{tuple(x) for x in audit.node_indices}==expected_sets and
              sorted(int(i) for x in audit.node_indices for i in x)==vertices.tolist())
        for row in audit.itertuples(index=False):
            indices=[lookup[int(i)] for i in row.node_indices]
            n=int(nodes.iloc[list(row.node_indices)].node_type.eq("gene").sum())
            support=same[np.ix_(indices,indices)]/20
            minimum=float(support[np.triu_indices(len(indices),1)].min()) if len(indices)>1 else None
            check("cluster_gate_"+label+":"+str(row.cluster_label)+":"+str(row.component),n==row.gene_count and row.included==(5<=n<=150) and
                  (minimum is None or np.isclose(row.minimum_pair_coassignment,minimum)) and (minimum is None or minimum>=.8-1e-12))
        groups=[r for r in groups if 5<=len(r[1])<=150];groups.sort(key=lambda r:(-r[0],r[1]))
        consensus=pd.read_parquet(folder/"ensemble_consensus_modules.parquet")
        check("ordered_consensus_modules_"+label,[list(x) for x in consensus.node_indices]==[r[2] for r in groups] and
              [tuple(map(int,x)) for x in consensus.gene_ids]==[r[1] for r in groups])
        if center_row["mode"]!="base":
            for method,table in [("weighted_leiden",leiden),("ensemble_consensus",consensus)]:
                options=[set(map(str,x)) for x in table.gene_ids]
                selected_matches=matches[method].loc[matches[method]["mode"].eq(center_row["mode"])&matches[method].run.eq(center_row["run"])]
                check("match_row_accounting_"+label+method,len(selected_matches)==len(base[method]))
                for original in base[method].itertuples(index=False):
                    geneset=set(map(str,original.gene_ids));values=[len(geneset&s)/len(geneset|s) for s in options]
                    best=int(np.argmax(values)) if options else None
                    record=selected_matches.loc[selected_matches.module_id.eq(original.module_id)].iloc[0]
                    check("best_matching_"+label+method+original.module_id,np.isclose(record.matched_gene_jaccard,values[best] if best is not None else 0) and
                          set(map(str,record.matched_gene_ids))==(options[best] if best is not None else set()) and
                          np.isclose(record.primary_gene_jaccard,values[0] if options else 0) and record.effective_perturbation)
                oldgenes=set(map(str,base["weighted_leiden"].iloc[0].gene_ids))
                values=[len(oldgenes&s)/len(oldgenes|s) for s in options]
                record=original_recovery.loc[original_recovery.method.eq(method)&original_recovery["mode"].eq(center_row["mode"])&original_recovery.run.eq(center_row["run"])].iloc[0]
                check("historical_identity_recovery_"+label+method,np.isclose(record.matched_gene_jaccard,max(values,default=0.)) and
                      np.isclose(record.primary_gene_jaccard,values[0] if options else 0))
        if number%5==0:
            configure_logger().info("stage=consensus_verification centers=%s total=51 checks=%s",number+1,len(checks))
    quality=pd.read_parquet(data/"base_module_quality.parquet")
    _,full_graph=projection(base_scores,relations,nodes,baseline["modules"],full=True)
    vertices,small=projection(base_scores,relations,nodes,baseline["modules"])
    graph_kernel=kernel_for(relations,baseline["relation_budget"])
    p=compose_affinity(relations,baseline["relation_budget"])
    for method in METHODS:
        modules=pd.read_parquet(out/method/"all_modules.parquet")
        membership=pd.read_parquet(out/method/"membership_consensus.parquet")
        for row in modules.itertuples(index=False):
            subset=matches[method].loc[matches[method].module_id.eq(row.module_id)]
            geneset=set(map(str,row.gene_ids));means={};cores={}
            for mode,group in subset.groupby("mode"):
                means[mode]=float(group.matched_gene_jaccard.mean());core=set()
                for gene in geneset:
                    frequency=sum(gene in set(map(str,x)) for x in group.matched_gene_ids)/len(group)
                    if frequency>=.8:
                        core.add(gene)
                    actual=membership.loc[membership.module_id.eq(row.module_id)&membership["mode"].eq(mode)&membership.gene_id.eq(gene)].iloc[0]
                    check("membership_"+method+row.module_id+mode+gene,actual.frequency==frequency and actual.effective_runs==len(group))
                cores[mode]=core
                check("mode_mean_"+method+row.module_id+mode,np.isclose(getattr(row,mode+"_mean_jaccard"),means[mode]))
            core=cores["edge_noise"]&cores["network_subsample"]
            passed=len(core)>=5 and min(means[m] for m in ["edge_noise","network_subsample"])>=.6
            extra=passed and means["algorithm_seed"]>=.6 and len(core&cores["algorithm_seed"])>=5
            check("independent_stability_gate_"+method+row.module_id,set(map(str,row.stable_core_gene_ids))==core and row.stable_core_gene_count==len(core) and
                  row.passes_graph_gate==passed and row.passes_graph_and_seed_gate==extra and not row.hpo_dropout_evaluable and
                  not row.algorithm_seed_is_determinism_only and row.effective_graph_runs==40)
            record=quality.loc[quality.method.eq(method)&quality.module_id.eq(row.module_id)].iloc[0]
            oldgenes=set(map(str,base["weighted_leiden"].iloc[0].gene_ids));shared=geneset&oldgenes
            check("original_member_retention_"+method+row.module_id,record.original_M001_shared_gene_count==len(shared) and np.isclose(record.original_M001_retained_fraction,len(shared)/len(oldgenes)))
            for scope,graph,indices in [("candidate",small,np.searchsorted(vertices,row.node_indices)),("full",full_graph,row.node_indices)]:
                values=metric(graph,indices)
                check("base_quality_"+method+row.module_id+scope,all(np.isclose(record[scope+"_"+k],v,atol=1e-10) if v is not None else pd.isna(record[scope+"_"+k]) for k,v in values.items()))
        accepted=modules.loc[modules.passes_graph_and_seed_gate]
        check("accepted_structural_modules_"+method,pd.read_parquet(out/method/"accepted_structural_modules.parquet").equals(accepted.reset_index(drop=True)))
        sensitivity=pd.read_parquet(out/method/"node_sensitivity.parquet")
        target_indices={int(i) for x in accepted.node_indices for i in x if nodes.iloc[int(i)].node_type=="gene"}
        expected=sorted(target_indices,key=lambda i:(-base_scores[i],i))[:10]
        check("sensitivity_targets_"+method,sensitivity.node_index.tolist()==expected)
        for row in sensitivity.itertuples(index=False):
            keep=np.ones(len(nodes));keep[row.node_index]=0;mask=diags(keep)
            changed={k:(mask@a@mask).tocsr() for k,a in relations.items()}
            q=kernel_for(changed,baseline["relation_budget"])
            matrix=eye(len(free),format="csr")-.7*q[free][:,free];rhs=.7*q[free][:,[anchor]].toarray().ravel()
            x,flag=bicgstab(matrix,rhs,rtol=1e-10,atol=1e-13,maxiter=1000)
            values=np.zeros(len(nodes));values[anchor]=1;values[free]=x
            other=list(target_indices-{row.node_index});before=float(base_scores[other].sum());after=float(values[other].sum())
            tolerance=len(other)*(.7*baseline["diffusion"]["tolerance"]+float(np.max(np.abs(matrix@x-rhs))))/.3
            check("independent_node_deletion_"+method+row.gene_id,flag==0 and np.isclose(before,row.other_module_gene_support_before) and
                  abs(after-row.other_module_gene_support_after)<=tolerance and abs(before-after-row.signed_support_delta)<=tolerance)
        paths=pd.read_parquet(out/method/"explanation_paths.parquet");audit=pd.read_parquet(out/method/"path_audit.parquet")
        old_rank=pd.read_parquet(parent/"mechanism_support_ranking.parquet")
        expected_ids=set(old_rank.head(10).gene_id)|set(sensitivity.gene_id)
        check("path_request_accounting_"+method,set(paths.gene_id).isdisjoint(set(audit.gene_id)) and set(paths.gene_id)|set(audit.gene_id)==expected_ids)
        for row in paths.itertuples(index=False):
            indices=list(row.node_indices);conductances=[float(p[a,b]) for a,b in zip(indices,indices[1:])]
            current=[c*(base_scores[a]-base_scores[b]) for c,a,b in zip(conductances,indices,indices[1:])]
            check("actual_current_paths_"+method+row.gene_id,indices[0]==anchor and nodes.iloc[indices[-1]].node_id==row.gene_id and
                  all(c>0 for c in current) and np.allclose(current,row.edge_currents) and np.allclose(conductances,row.edge_conductances))
    if (out/"decision.json").exists():
        decision=read(out/"decision.json")
        for method in METHODS:
            table=pd.read_parquet(out/method/"all_modules.parquet")
            record=decision["methods"][method]
            check("decision_module_counts_"+method,record["modules"]==len(table) and record["accepted_structural_modules"]==int(table.passes_graph_and_seed_gate.sum()) and
                  record["primary_graph_pass"]==(bool(table.iloc[0].passes_graph_gate) if len(table) else False))
        original=set(map(str,base["weighted_leiden"].iloc[0].gene_ids))
        options=[set(map(str,x)) for x in base["ensemble_consensus"].gene_ids]
        best=max((len(original&x)/len(original|x) for x in options),default=0.)
        recovery=original_recovery.loc[original_recovery.method.eq("ensemble_consensus")].groupby("mode").matched_gene_jaccard.mean()
        rescued=best>=.6 and recovery["edge_noise"]>=.6 and recovery["network_subsample"]>=.6
        check("decision_original_identity_not_redefined",decision["historical_M001_rescued"]==bool(rescued) and np.isclose(decision["base_original_M001_best_jaccard"],best) and
              not decision["functional_accuracy_improvement_established"] and not decision["default_promoted"] and not decision["clinical_prediction"])
    if sealed:
        manifest=read(out/"completion_manifest.json")
        for record in manifest["files"]:
            path=ROOT/record["path"]
            check("sealed_"+record["path"],path.stat().st_size==record["bytes"] and file_hash(path)==record["sha256"])
        tests=read(out/"pytest_receipt.json")
        check("full_project_tests",tests["exit_code"]==0 and tests["tests_passed"]>=927)
    return {"status":"passed","verified_utc":datetime.now(timezone.utc).isoformat(),"checks_passed":len(checks),"checks":checks,
        "sealed_hashes_checked":sealed,"scope":"nested_computational_stability_not_independent_biological_validation"}


def compose_affinity(relations: dict,budget: dict) -> csr_matrix:
    """Rebuild actual explanation conductances from relation budgets."""
    from phenotype_network_v0.graph.graph_builder import compose_transition_matrix
    p=compose_transition_matrix(relations,budget)
    affinity=((p+p.T)/2).tocsr();affinity.setdiag(0);affinity.eliminate_zeros()
    return affinity


def verify_sealed() -> dict:
    """Check the reviewed analysis and every sealed byte without repeating 1020 solves."""
    config=yaml.safe_load((ROOT/"configs/cardio_consensus.yaml").read_text(encoding="utf-8"))
    out=ROOT/config["output"]
    read=lambda p:json.loads(p.read_text(encoding="utf-8"))
    manifest=read(out/"completion_manifest.json")
    analysis=read(out/"verification_analysis.json")
    if manifest["status"]!="complete" or analysis["status"]!="passed" or manifest["analysis_checks_passed"]!=analysis["checks_passed"]:
        raise AssertionError("Independent analysis prerequisite")
    checks=[]
    for row in manifest["files"]:
        path=ROOT/row["path"]
        if path.stat().st_size!=row["bytes"] or file_hash(path)!=row["sha256"]:
            raise AssertionError("Sealed file changed: "+row["path"])
        checks.append({"name":"sealed_"+row["path"],"passed":True})
    tests=read(out/"pytest_receipt.json")
    if tests["exit_code"]!=0 or tests["tests_passed"]<927:
        raise AssertionError("Full tests missing")
    checks.append({"name":"full_project_tests","passed":True})
    for filename in ["protocol.json","base_prediction_freeze.json","prediction_freeze.json"]:
        receipt=read(out/filename)
        keys=["files"] if "files" in receipt else ["input_sha256","source_sha256","schedule_sha256"]
        for key in keys:
            for path,digest in receipt[key].items():
                if file_hash(Path(path))!=digest:
                    raise AssertionError("Frozen input/prediction changed: "+path)
                checks.append({"name":"frozen_"+filename+path,"passed":True})
    return {"status":"passed","verified_utc":datetime.now(timezone.utc).isoformat(),"checks_passed":len(checks),
        "checks":checks,"sealed_hashes_checked":True,"independent_analysis_checks_preserved":analysis["checks_passed"],
        "scope":"sealed_bytes_and_frozen_provenance_of_previously_verified_nested_analysis"}


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--sealed",action="store_true")
    args=parser.parse_args();result=verify_sealed() if args.sealed else verify(False)
    config=yaml.safe_load((ROOT/"configs/cardio_consensus.yaml").read_text(encoding="utf-8"))
    write_json(ROOT/config["output"]/("verification_sealed.json" if args.sealed else "verification_analysis.json"),result)
    configure_logger().info("stage=consensus_verified checks=%s sealed=%s",result["checks_passed"],args.sealed)


if __name__=="__main__":
    main()
