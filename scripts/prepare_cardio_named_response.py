"""Use named raw cells to form same-lane target-versus-control program contrasts."""
from __future__ import annotations
import json
import logging
import os
from pathlib import Path
import re
import sys
ROOT=Path(__file__).resolve().parents[1]
os.environ['PATH']=str(ROOT/'.venv/Library/bin')+os.pathsep+os.environ.get('PATH','')
sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'scripts'))
import numpy as np
import pandas as pd
from scipy import sparse
from threadpoolctl import threadpool_limits
from cardio_mechanism_system.cell_identity import parse_cell_name,identity_eligible,log_normalize_counts,remove_target_contribution,control_embedding,hash_controls
from cardio_mechanism_system.modular_pilot import save_json,digest_file
from cardio_mechanism_system.full_program import lane_responses
from learn_cardio_full_program import maps,map_one
from run_cardio_trait_cells_mechanism import check_receipt
C=json.loads((ROOT/'configs/cardio_cell_identity.json').read_text(encoding='utf8'))
P,O=ROOT/C['processed'],ROOT/C['output']
LOGGER=logging.getLogger(__name__)


def save(name: str,frame: pd.DataFrame) -> Path:
    path=P/(name+'.parquet');path.parent.mkdir(parents=True,exist_ok=True);frame.to_parquet(path,index=False);return path


def main() -> None:
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s')
    if check_receipt(O/'response_preparation_complete.json'):return
    inputs=[Path(__file__),ROOT/'src/cardio_mechanism_system/cell_identity.py',ROOT/'configs/cardio_cell_identity.json',ROOT/C['plan'],
        ROOT/C['parent_seal'],P/'counts/gene_names.parquet',P/'counts/cell_names.parquet',P/'counts/indices.int32',P/'counts/counts.float32',P/'counts/indptr.npy',
        ROOT/C['parent_processed']/'full_gene_weights.parquet',ROOT/C['prior_raw']/'GSE210681_Dialout_guides_per_CBC.txt.gz',
        ROOT/'data/processed/candidate_scope/candidate_scope_20261023/candidates.parquet',ROOT/'scripts/learn_cardio_full_program.py',
        ROOT/'src/cardio_mechanism_system/full_program.py']
    record={'inputs':{str(f.resolve()):digest_file(f) for f in inputs},'config':C,'labels_used_for_feature_fit':False}
    protocol=O/'response_protocol.json'
    if protocol.exists() and json.loads(protocol.read_text(encoding='utf8'))!=record:raise ValueError('Frozen preparation inputs changed')
    if not protocol.exists():save_json(protocol,record)
    catalog=pd.read_parquet(ROOT/'data/processed/candidate_scope/candidate_scope_20261023/candidates.parquet');primary,aliases=maps(catalog)
    ens={}
    for row in catalog.itertuples():
        for name in re.findall(r'Ensembl:(ENSG\d+)',str(row.dbXrefs)):ens.setdefault(name,set()).add(str(row.gene_id))
    names=pd.read_parquet(P/'counts/gene_names.parquet').source_gene
    mapped=[]
    for i,name in enumerate(names):
        e=re.search(r'ENSG\d+',name);symbol=name.split(':')[0]
        options=ens.get(e.group(),set()) if e else set()
        gene,status=(next(iter(options)),'unique_Ensembl') if len(options)==1 else map_one(symbol,primary,aliases)
        mapped.append({'source_gene_index':i,'source_gene':name,'gene_id':gene,'mapping_status':status,'included':gene is not None})
    mapping=pd.DataFrame(mapped);files=[save('gene_mapping_audit',mapping)]
    geneids=sorted(mapping.loc[mapping.included,'gene_id'].unique(),key=int);lookup={g:i for i,g in enumerate(geneids)}
    valid=mapping.loc[mapping.included]
    collapse=sparse.csr_matrix((np.ones(len(valid),np.float32),(valid.source_gene_index.to_numpy(),valid.gene_id.map(lookup).to_numpy())),shape=(len(names),len(geneids)))
    cells=pd.DataFrame([parse_cell_name(s) for s in pd.read_parquet(P/'counts/cell_names.parquet').cell_id])
    guides=pd.read_csv(ROOT/C['prior_raw']/'GSE210681_Dialout_guides_per_CBC.txt.gz',sep='\t')
    cells=identity_eligible(cells,guides,controls=C['controls'])
    cells['source_cell_index']=np.arange(len(cells))
    targetmap={s:map_one(str(s).removesuffix('-TSS2'),primary,aliases) for s in cells.source_target.dropna().unique()}
    cells['gene_id']=cells.source_target.map(lambda s:targetmap.get(s,(None,'unparsed'))[0])
    cells['target_mapping_status']=cells.source_target.map(lambda s:targetmap.get(s,(None,'unparsed'))[1])
    cells['target_in_count_matrix']=cells.gene_id.isin(lookup)
    cells['included']=cells.included_identity&(cells.is_control|cells.target_in_count_matrix)
    cells['exclusion_reason']=np.where(~cells.included_identity,cells.identity_reason,np.where(~cells.is_control&~cells.target_in_count_matrix,'unmapped_or_unmeasured_target','included'))
    files +=[save('cell_identity_audit',cells)]
    if cells.included_identity.mean()<.9:raise ValueError('Less than90% of named cells have confirmed target/guide identity; inspect audit')
    weights=pd.read_parquet(ROOT/C['parent_processed']/'full_gene_weights.parquet');programs=sorted(weights.program_id.unique())
    w=weights.pivot(index='gene_id',columns='program_id',values='weight').reindex(index=geneids,columns=programs).fillna(0)
    rawfeature=weights.pivot(index='gene_id',columns='program_id',values='raw_program_score').reindex(index=geneids,columns=programs).fillna(0)
    eligibleweights=weights.gene_id.isin(lookup);waudit=weights.copy();waudit['measured_in_named_counts']=eligibleweights
    files +=[save('program_weight_coverage_audit',waudit),save('plaque_target_features',rawfeature.rename_axis('gene_id').reset_index())]
    data=np.memmap(P/'counts/counts.float32',mode='r',dtype=np.float32)
    indices=np.memmap(P/'counts/indices.int32',mode='r',dtype=np.int32);indptr=np.load(P/'counts/indptr.npy')
    raw=sparse.csr_matrix((data,indices,indptr),shape=(len(cells),len(names)),copy=False)
    values=np.zeros((len(cells),len(programs)),np.float64);own=np.zeros(len(cells));totals=np.zeros(len(cells));control_sum=np.zeros((21,len(geneids)))
    selected=hash_controls(cells,per_lane=150,maximum=C['control_embedding_maximum_cells'],seed=C['seed']);chosen=set(selected);control_blocks=[];control_names=[]
    for first in range(0,len(cells),512):
        stop=min(first+512,len(cells));block=raw[first:stop];total=np.asarray(block.sum(axis=1)).ravel();totals[first:stop]=total
        if (total<=0).any():raise ValueError('Named cell has zero all-gene count')
        normalized=log_normalize_counts((block@collapse).tocsr(),total)
        values[first:stop]=normalized@w.to_numpy(np.float64)
        local=cells.iloc[first:stop]
        owncol=local.gene_id.map(lookup);has=owncol.notna().to_numpy();rows=np.flatnonzero(has)
        if len(rows):own[first+rows]=np.asarray(normalized[rows,owncol[has].to_numpy(int)]).ravel()
        for lane,g in local.loc[local.included&local.is_control].groupby('lane'):
            control_sum[int(lane)]+=np.asarray(normalized[g.index.to_numpy()-first].sum(axis=0)).ravel()
        take=[i for i in range(first,stop) if i in chosen]
        if take:control_blocks.append(normalized[np.array(take)-first]);control_names+=take
        if first%16384==0:LOGGER.info('named_cell_program_readouts %d/%d',stop,len(cells))
    scores=pd.DataFrame(values,columns=programs);scores['source_cell_index']=np.arange(len(cells));scores['target_own_log_expression']=own;scores['all_gene_UMI']=totals
    files +=[save('cell_program_scores',scores)]
    embedding,diagnostics=control_embedding(sparse.vstack(control_blocks,format='csr'),components=C['control_embedding_components'])
    feats=pd.DataFrame(embedding,index=geneids,columns=[f'control_axis_{i+1}' for i in range(embedding.shape[1])]).rename_axis('gene_id')
    files +=[save('control_target_features',feats.reset_index()),save('control_feature_cells',cells.loc[control_names,['cell_id','lane','collection','is_control','source_cell_index']])]
    diagnostics.update({'control_cells_only_confirmed':bool(cells.loc[control_names,'is_control'].all()),'source_cell_rows':len(cells),
        'all_count_genes':len(names),'mapped_count_genes':len(valid),'unique_canonical_count_genes':len(geneids),
        'excluded_unmapped_count_gene_rows':int((~mapping.included).sum()),'included_named_cells':int(cells.included.sum()),
        'cell_exclusion_counts':cells.exclusion_reason.value_counts().to_dict(),'program_weight_coverage':w.sum().to_dict(),
        'released_usage_joined':False,'features_use_all_collection_controls':'transductive_control_adaptation_not_unseen_environment'})
    diagfile=O/'named_response_audit.json';save_json(diagfile,diagnostics);files.append(diagfile)
    table=cells[['lane','collection','gene_id','is_control','included']].copy();table['target']=np.where(table.is_control,'explicit_control',table.gene_id)
    table[programs]=values;table['target_own_log_expression']=own;table['all_gene_UMI']=totals;table=table.loc[table.included]
    sums=table.groupby(['lane','collection','target','is_control'],as_index=False,dropna=False)[programs+['target_own_log_expression','all_gene_UMI']].sum()
    sizes=table.groupby(['lane','collection','target','is_control'],dropna=False).size().rename('n_cells').reset_index()
    sums=sums.merge(sizes,on=['lane','collection','target','is_control'],validate='one_to_one')
    responses=[];audits=[]
    for collection,g in sums.groupby('collection'):
        response,audit=lane_responses(g,programs,minimum_target_cells=C['minimum_target_cells_per_lane'],minimum_control_cells=C['minimum_controls_per_lane'],minimum_lanes=C['minimum_lanes_per_target'])
        _,strict=lane_responses(g,programs,minimum_target_cells=C['strict_target_cells_per_lane_for_audit'],minimum_control_cells=C['minimum_controls_per_lane'],minimum_lanes=C['minimum_lanes_per_target'])
        strict['collection']=collection
        files +=[save('strict20_eligibility/'+collection,strict)]
        total=response.groupby('target').n_cells.sum()
        good=set(total.index[total.ge(C['minimum_total_cells_per_target_collection'])])
        audit['total_cells_in_eligible_lanes']=audit.target.map(total).fillna(0).astype(int)
        low=audit.included&~audit.target.isin(good);audit.loc[low,'reason']='insufficient_total_target_collection_cells';audit.loc[low,'included']=False
        response=response.loc[response.target.isin(good)]
        audit['collection']=collection;audits.append(audit)
        ownlookup=g.loc[~g.is_control].set_index(['lane','target'])
        ctrln=g.loc[g.is_control].set_index('lane').n_cells
        ctrlUMI=g.loc[g.is_control].set_index('lane').all_gene_UMI/ctrln
        for _,row in response.iterrows():
            gene=row.target;lane=int(row.lane);target=ownlookup.loc[(lane,gene)]
            before=row[programs].to_numpy(float)
            control_mean=control_sum[lane,lookup[gene]]/ctrln[lane]
            after=remove_target_contribution(before,target_mean=target.target_own_log_expression/target.n_cells,control_mean=control_mean,weights=w.loc[gene].to_numpy())
            record={'lane':lane,'collection':collection,'gene_id':gene,'n_cells':int(row.n_cells),'target_own_mean':float(target.target_own_log_expression/target.n_cells),'control_own_mean':float(control_mean)}
            record['target_mean_total_UMI']=float(target.all_gene_UMI/target.n_cells);record['control_mean_total_UMI']=float(ctrlUMI[lane])
            record.update(dict(zip(programs,after)));record.update({'unremoved_'+k:v for k,v in zip(programs,before)});responses.append(record)
    files +=[save('lane_response_eligibility',pd.concat(audits,ignore_index=True)),save('lane_target_responses',pd.DataFrame(responses)),save('raw_lane_aggregate_sums',sums)]
    controlmeans=pd.DataFrame(control_sum.T,index=geneids,columns=[f'lane_{i}' for i in range(21)]).rename_axis('gene_id')
    files +=[save('control_gene_expression_sums',controlmeans.reset_index())]
    save_json(O/'response_preparation_complete.json',{'status':'complete','outputs':{str(f.resolve()):digest_file(f) for f in files},'positional_identity_join':False})


if __name__=='__main__':
    with threadpool_limits(limits=2):main()
