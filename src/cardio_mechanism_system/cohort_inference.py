"""Mechanism-only inference for locally validated research cohort episodes."""
from __future__ import annotations
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
from scipy.sparse import load_npz
import yaml
from cardio_mechanism_system.io import file_hash,write_json
from cardio_mechanism_system.public_research_signal import FEATURES,HPO,seed_from_profile
from cardio_mechanism_system.ranking import rank_scores
from cardio_mechanism_system.simplified import clamped_diffusion,partition_potentials,current_paths

RELATIONS=('hpo_hpo','hpo_gene','gene_hpo','gene_gene','gene_pathway','pathway_gene','pathway_pathway')

def infer_episodes(episodes: pd.DataFrame,root: Path,output: Path,*,maximum_episodes: int=10) -> dict[str,Any]:
    """Infer all eligible requested episodes, refusing silent truncation or score reuse."""
    selected=episodes.loc[episodes.network_evaluable].copy()
    if maximum_episodes<1 or len(selected)>maximum_episodes:raise ValueError('Inference exceeds explicit maximum; select episodes or increase maximum')
    config=yaml.safe_load((root/'configs/cardio_simplified.yaml').read_text(encoding='utf-8'))
    graph=root/config['graph_dir'];nodes=pd.read_parquet(graph/'node_map.parquet')
    if not np.array_equal(nodes.node_index,np.arange(len(nodes))):raise ValueError('Noncontiguous graph nodes')
    hpo=pd.read_parquet(root/config['hpo_nodes']).set_index('hpo_id')
    indices=[]
    for term in HPO:
        found=nodes.loc[nodes.node_type.eq('phenotype') & nodes.node_id.eq(term)]
        if len(found)!=1 or term not in hpo.index or bool(hpo.loc[term,'is_obsolete']):raise ValueError('Unknown/obsolete graph HPO')
        indices.append(int(found.node_index.iloc[0]))
    relations={r:load_npz(graph/('A_'+r+'.npz')).tocsr() for r in RELATIONS}
    gene_nodes=nodes.loc[nodes.node_type.eq('gene')]
    candidates=pd.read_parquet(root/config['candidate_file'])
    if gene_nodes.node_id.astype(str).tolist()!=candidates.gene_id.astype(str).tolist():raise ValueError('Candidate/graph disagreement')
    import json
    parent=json.loads((root/'outputs/evidence_channels/channels_20261023/manifest.json').read_text(encoding='utf-8'))
    for f in [graph/'node_map.parquet',*[graph/('A_'+r+'.npz') for r in RELATIONS]]:
        if file_hash(f)!=parent['artifacts'][f.relative_to(root).as_posix()]['sha256']:raise ValueError('Frozen graph input changed')
    rows=[];output.mkdir(parents=True,exist_ok=True)
    for ordinal,row in enumerate(selected.itertuples(index=False)):
        folder=output/f'episode_{ordinal:06d}';folder.mkdir(exist_ok=False)
        weights=np.array([getattr(row,f+'_proportion') for f in FEATURES])
        seed=seed_from_profile(weights,indices,len(nodes));solved=clamped_diffusion(relations,seed,config['relation_budget'],**config['diffusion'])
        ranking=rank_scores(gene_nodes.node_id.astype(str).tolist(),solved.scores[gene_nodes.node_index.to_numpy(int)])
        ranking.to_parquet(folder/'mechanism_support_ranking.parquet',index=False)
        modules=partition_potentials(solved.scores,relations,nodes,config['modules'],seed=42)
        modules['stability_evaluated']=False;modules['biological_validation_established']=False
        modules.to_parquet(folder/'modules_unvalidated.parquet',index=False)
        paths,audit=current_paths(solved,nodes,seed,ranking.head(10).gene_id.tolist())
        paths.to_parquet(folder/'explanation_paths.parquet',index=False);audit.to_parquet(folder/'path_audit.parquet',index=False)
        write_json(folder/'solver.json',solved.diagnostics)
        rows.append({'subject_id':row.subject_id,'site_id':row.site_id,'visit_id':row.visit_id,'folder':folder.name,
            'ranking_genes':len(ranking),'modules':len(modules),'signal_total':float(row.signal_total),'active_pattern':row.active_pattern,
            'clinical_prediction':False,'HiPhive_scores_reused':False,'stability_evaluated':False})
    pd.DataFrame(rows,columns=['subject_id','site_id','visit_id','folder','ranking_genes','modules','signal_total','active_pattern','clinical_prediction','HiPhive_scores_reused','stability_evaluated']).to_parquet(output/'inference_registry.parquet',index=False)
    result={'eligible_episodes':len(selected),'inferred_episodes':len(rows),'mechanism_only':True,'clinical_prediction':False,
        'HiPhive_recomputed':False,'frozen_HiPhive_reused_across_changed_query':False,'automatic_ranking_fusion':False,
        'reason':'New HPO term sets need an official HiPhive call before any HiPhive/PoPS fusion; local mechanism inference remains available'}
    write_json(output/'inference_receipt.json',result);return result
