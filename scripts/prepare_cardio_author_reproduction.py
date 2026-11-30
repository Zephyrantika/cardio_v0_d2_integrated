"""Rebuild named author program usages from previously verified raw counts."""
from __future__ import annotations
import json
import logging
import os
from pathlib import Path
import sys
import warnings
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits
from cardio_mechanism_system.author_reproduction import (
    project_fixed_spectra, source_memberships, normalize_author_programs, control_half)
from cardio_mechanism_system.modular_pilot import save_json, digest_file

LOG = logging.getLogger(__name__)

def main() -> None:
    c = json.loads((ROOT/'configs/cardio_author_reproduction.json').read_text(encoding='utf8'))
    p, o, named, prior = [ROOT/c[k] for k in ['processed','output','named_processed','prior_raw']]
    p.mkdir(parents=True, exist_ok=True); o.mkdir(parents=True, exist_ok=True)
    counts_dir = named/'counts'
    cells = pd.read_parquet(named/'cell_identity_audit.parquet').sort_values('source_cell_index').reset_index(drop=True)
    if not cells.included_identity.all() or not np.array_equal(cells.source_cell_index, np.arange(len(cells))):
        raise ValueError('Actual count identities not all validated')
    genes = pd.read_parquet(counts_dir/'gene_names.parquet').source_gene
    h = pd.read_csv(ROOT/c['raw']/c['spectrum'], sep='\t', index_col=0)
    loc = pd.Index(genes).get_indexer(h.columns)
    gene_audit = pd.DataFrame({'source_gene': h.columns, 'count_row': loc})
    gene_audit.to_parquet(p/'spectrum_gene_audit.parquet', index=False)
    if (loc < 0).any() or not np.allclose(h.sum(axis=1), 1, atol=1e-10):
        raise ValueError('Incomplete spectrum match or nonprobability H')
    ptr = np.load(counts_dir/'indptr.npy')
    x = csr_matrix((np.memmap(counts_dir/'counts.float32',dtype='float32',mode='r'),
                    np.memmap(counts_dir/'indices.int32',dtype='int32',mode='r'),ptr),
                   shape=(len(cells),len(genes)), copy=False)
    batch = c['batch_cells']; sdfile = p/'raw_count_gene_sd.npy'
    if not sdfile.exists():
        total=np.zeros(len(loc)); sq=np.zeros(len(loc))
        for start in range(0,len(cells),batch):
            xx=x[start:start+batch,loc].astype(np.float64)
            total += np.asarray(xx.sum(axis=0)).ravel()
            sq += np.asarray(xx.multiply(xx).sum(axis=0)).ravel()
        sd=np.sqrt(np.maximum(0,(sq-total*total/len(cells))/(len(cells)-1)))
        np.save(sdfile,sd)
    sd=np.load(sdfile); gene_audit['raw_count_sd']=sd
    gene_audit.to_parquet(p/'spectrum_gene_audit.parquet',index=False)
    if not np.all(sd>0):raise ValueError('Zero variance spectrum genes; inspect audit')
    fractions_path=p/'named_usages.npy'
    if not fractions_path.exists():
        np.lib.format.open_memmap(fractions_path,mode='w+',dtype='float64',shape=(len(cells),len(h))).flush()
    w=np.lib.format.open_memmap(fractions_path,mode='r+')
    chunk_dir=p/'projection_chunks';chunk_dir.mkdir(exist_ok=True)
    with threadpool_limits(limits=c['threads']):
        for start in range(0,len(cells),batch):
            end=min(start+batch,len(cells)); receipt=chunk_dir/f'{start:06d}.json'
            if receipt.exists():continue
            with warnings.catch_warnings(record=True) as caught:
                ww,it,kkt=project_fixed_spectra(x[start:end,loc],sd,h.to_numpy(),c['solver_tolerance'],c['solver_max_iterations'])
            w[start:end]=ww;w.flush()
            save_json(receipt,{'start':start,'end':end,'iterations':it,'relative_KKT':kkt,'warnings':[str(v.message) for v in caught]})
            LOG.info('Named fixed-H projection %d/%d; iterations=%d KKT=%g',end,len(cells),it,kkt)
    programs=['K60_'+str(v) for v in h.index]
    sample=np.unique(np.linspace(0,len(cells)-1,c['published_usage_identity_sample']).astype(int))
    published=pd.read_csv(prior/'GSE210681_2kG.library.usages.k_60.dt_0_2.consensus.txt.gz',sep='\t',index_col=0)
    if published.shape!=w.shape:raise ValueError('Published usage dimensions differ')
    u=published.iloc[sample].to_numpy();v=w[sample]
    cosine=np.sum(u*v,axis=1)/(np.linalg.norm(u,axis=1)*np.linalg.norm(v,axis=1))
    rel=np.linalg.norm(u-v,axis=1)/np.linalg.norm(u,axis=1)
    perm=np.random.default_rng(c['seed']).permutation(len(cells))[:len(sample)]
    null=published.iloc[perm].to_numpy()
    nullcos=np.sum(null*v,axis=1)/(np.linalg.norm(null,axis=1)*np.linalg.norm(v,axis=1))
    a=pd.DataFrame({'source_cell_index':sample,'cell_id':cells.iloc[sample].cell_id.to_numpy(),
                    'candidate_same_position_cosine':cosine,'relative_L2_error':rel,'permuted_cosine':nullcos})
    a.to_parquet(p/'published_usage_numerical_alignment.parquet',index=False)
    supported=bool(np.median(cosine)>=c['numerical_alignment_median_cosine_min'] and cosine.min()>=c['numerical_alignment_min_cosine_min'] and rel.max()<=c['numerical_alignment_relative_error_max'])
    save_json(o/'usage_alignment_audit.json',{'sample_cells':len(sample),'median_cosine':float(np.median(cosine)),
        'minimum_cosine':float(cosine.min()),'maximum_relative_L2_error':float(rel.max()),
        'permuted_median_cosine':float(np.median(nullcos)),'sample_numerical_support_for_row_order':supported,
        'formal_analysis_uses_reconstructed_named_usages':True,'complete_published_row_identity_proven':False})
    original_member=source_memberships(cells,reject_duplicate_cells=False)
    original_member['repeated_origin_within_target']=original_member.duplicated(['source_cell_index','target'])
    original_member.to_parquet(p/'author_original_expansion_audit.parquet',index=False)
    expanded_y=normalize_author_programs(np.asarray(w[original_member.source_cell_index.to_numpy()]))
    keep=~original_member.repeated_origin_within_target
    member=original_member.loc[keep].copy()
    member=member.merge(cells[['source_cell_index','cell_id','lane','collection','gene_id']],on='source_cell_index',how='left',validate='many_to_one')
    member['control_hash_half']=[control_half(v,c['seed']) for v in member.cell_id]
    member['is_control']=member.target.eq('negative-control')
    member.to_parquet(p/'author_memberships.parquet',index=False)
    # Full expanded denominator is intentionally fixed before splitting lanes.
    y=expanded_y[keep.to_numpy()]
    np.ascontiguousarray(y,dtype='<f8').tofile(p/'author_log2_programs.float64')
    meta=member[['source_cell_index','target','lane','collection','control_hash_half','membership_role']]
    meta.to_csv(p/'mast_metadata.tsv',sep='\t',index=False)
    pd.Series(programs).to_csv(p/'program_ids.txt',header=False,index=False)
    groups=member.loc[~member.is_control].groupby('target').agg(n_cells=('source_cell_index','size'),n_unique_cells=('source_cell_index','nunique'),n_lanes=('lane','nunique'))
    groups['eligible']=groups.n_unique_cells.ge(c['mast_minimum_target_cells'])&groups.n_lanes.ge(c['mast_minimum_target_lanes'])
    groups['reason']=np.where(groups.eligible,'eligible_total20_lanes3_no_per_lane_cell_filter','insufficient_total_cells_or_lanes')
    groups.reset_index().to_parquet(p/'target_eligibility.parquet',index=False)
    groups.loc[groups.eligible].reset_index()[['target']].to_csv(p/'mast_targets.tsv',sep='\t',index=False)
    save_json(o/'named_projection_audit.json',{'source_cells':len(cells),'source_genes':len(genes),'matched_spectrum_genes':len(h.columns),
        'programs':len(programs),'expanded_analysis_rows':len(member),'source_expanded_rows_before_deduplication':len(original_member),
        'repeated_origin_rows_excluded':int((~keep).sum()),'unique_physical_cells':member.source_cell_index.nunique(),
        'memberships':member.membership_role.value_counts().to_dict(),'eligible_targets':int(groups.eligible.sum()),
        'excluded_targets':int((~groups.eligible).sum()),'controls_unique':int(member.loc[member.is_control,'source_cell_index'].nunique()),
        'within_target_duplicate_origins':0,'source_gene_sd_ddof':1,'projection_loss':'frobenius_CLI_default',
        'denominator':'author_expanded_cell_fraction_program_column_sum','independent_patient_replicates':False})
    save_json(o/'prepare_complete.json',{'status':'complete','outputs':{str(f.resolve()):digest_file(f) for f in [p/'named_usages.npy',p/'author_memberships.parquet',p/'author_log2_programs.float64',p/'mast_targets.tsv',p/'mast_metadata.tsv',p/'program_ids.txt',o/'named_projection_audit.json',o/'usage_alignment_audit.json']}})

if __name__=='__main__':
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s')
    main()
