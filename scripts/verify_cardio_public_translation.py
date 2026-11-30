"""Independent reconstruction of mapping, assay statistics and public input signals."""
from __future__ import annotations
from collections import defaultdict
from datetime import datetime,timezone
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact,false_discovery_control,rankdata,norm
from phenotype_network_v0.evaluation.cardio_optimization import read_xlsx_sheet,sheet_table
from cardio_mechanism_system.io import write_json,file_hash,configure_logger
ROOT=Path(__file__).resolve().parents[1]

def verify(*,write_receipt: bool=True) -> dict:
    """Use Fisher probabilities, explicit U normal approximation and SciPy BH."""
    c=json.loads((ROOT/'configs/cardio_public_translation.json').read_text(encoding='utf-8'));out,data,raw=[ROOT/c[k] for k in ['output','processed','raw']]
    protocol=json.loads((out/'protocol.json').read_text(encoding='utf-8'));checks=[]
    def check(name: str,condition: bool) -> None:
        if not condition:raise AssertionError(name)
        checks.append(name)
    for item in protocol['inputs']:check('input:'+item['path'],file_hash(ROOT/item['path'])==item['sha256'])
    frozen=json.loads((out/'endpoint_protocol.json').read_text(encoding='utf-8'))
    check('endpoint_protocol_hash',file_hash(ROOT/frozen['path'])==frozen['sha256'])
    for path in raw.glob('*.receipt.json'):
        receipt=json.loads(path.read_text(encoding='utf-8'));original=path.with_name(path.name.removesuffix('.receipt.json'))
        check('raw:'+original.name,file_hash(original)==receipt['sha256'])
    catalogue=pd.read_parquet(ROOT/protocol['candidates']);official,aliases=defaultdict(set),defaultdict(set)
    known=set(catalogue.gene_id.astype(str))
    for r in catalogue.itertuples(index=False):
        official[str(r.gene_symbol)].add(str(r.gene_id))
        for token in str(r.Synonyms).split('|'):
            if token not in {'','-'}:aliases[token].add(str(r.gene_id))
    def mapping(frame: pd.DataFrame,symbol: str,ncbi: str | None=None) -> pd.Series:
        values=[]
        for row in frame.to_dict('records'):
            key=str(row.get(symbol,'')).strip();sy=official.get(key,set()) or aliases.get(key,set())
            ident=str(row.get(ncbi,'')).strip() if ncbi else '';ids={ident} if ident in known else set()
            if (ids and sy and ids!=sy) or len(sy)>1:gene=None
            elif ids:gene=ident
            elif ncbi and ident:gene=None
            elif len(sy)==1:gene=next(iter(sy))
            else:gene=None
            values.append(gene)
        return pd.Series(values,index=frame.index)
    source=sheet_table(read_xlsx_sheet(raw/'hamilton_table_S2.xlsx','data'),{'type','id','17K library'})
    maps=mapping(source,'id');assays={}
    for library in ['17K','7k_hTF']:
        for condition in ['SER','SS']:
            for bins in ['b37_t37','b12_t12']:
                prefix='_'.join([library,condition,bins]);name='hamilton_'+prefix
                effect=pd.to_numeric(source[prefix+'_lfc'],errors='coerce');fdr=pd.to_numeric(source[prefix+'_min_FDR'],errors='coerce')
                valid=maps.notna() & ~maps.duplicated(keep=False) & np.isfinite(effect) & np.isfinite(fdr) & fdr.between(0,1)
                expected=pd.DataFrame({'gene_id':maps.loc[valid],'effect':effect.loc[valid],'author_hit':fdr.loc[valid].lt(.1)})
                actual=pd.read_parquet(data/'assays'/(name+'_measured.parquet'))
                check(name+':mapped_ids',actual.gene_id.tolist()==expected.gene_id.tolist())
                check(name+':numeric_values',np.array_equal(actual.effect,expected.effect))
                check(name+':author_hits',np.array_equal(actual.author_hit.astype(bool),expected.author_hit))
                full=pd.read_parquet(data/'assays'/(name+'_all_rows.parquet'))
                check(name+':all_source_rows_audited',len(full)==len(source) and np.array_equal(full.eligible_assay,valid))
                assays[name]=actual
    source=sheet_table(read_xlsx_sheet(raw/'kraehling_primary.xlsx','GW siRNA screen'),{'Gene Symbol','Entrez Gene ID','RZ Spot Intensity 1'})
    maps=mapping(source,'Gene Symbol','Entrez Gene ID');values=source[['RZ Spot Intensity '+str(i) for i in [1,2,3]]].apply(pd.to_numeric,errors='coerce')
    valid=maps.notna() & ~maps.duplicated(keep=False) & np.isfinite(values).all(axis=1)
    actual=pd.read_parquet(data/'assays/kraehling_endothelial_primary_measured.parquet');assays['kraehling_endothelial_primary']=actual
    check('endothelial_ids',actual.gene_id.tolist()==maps.loc[valid].tolist())
    check('endothelial_mean',np.array_equal(actual.effect,values.mean(axis=1,skipna=False).loc[valid]))
    check('endothelial_universe',len(source)==18119 and len(actual)==17720)
    rankings={k:pd.read_parquet(ROOT/v).sort_values('rank') for k,v in protocol['rankings'].items()}
    tests=pd.read_parquet(data/'external_tests.parquet');pvalues=[];members=set(protocol['module_gene_ids'])
    for ordinal,row in enumerate(tests.itertuples(index=False)):
        a=assays[row.endpoint];ids=set(a.gene_id);N=len(a)
        inside=a.gene_id.isin(members)
        if row.test_type=='module_continuous':
            n=int(inside.sum())
            if n<2 or n==N:
                p=np.nan;check('unevaluable:'+str(ordinal),not row.evaluable and pd.isna(row.p_nominal))
            else:
                x=a.loc[inside,'effect'].to_numpy(float);y=a.loc[~inside,'effect'].to_numpy(float)
                together=np.r_[x,y];ranks=rankdata(together,method='average')
                U=ranks[:len(x)].sum()-len(x)*(len(x)+1)/2
                _,ties=np.unique(together,return_counts=True)
                variance=len(x)*len(y)/12*((N+1)-np.sum(ties**3-ties)/(N*(N-1)))
                oriented=U if row.direction=='KO_increases_uptake' else len(x)*len(y)-U
                p=float(norm.sf((oriented-len(x)*len(y)/2-.5)/np.sqrt(variance))) if variance>0 else 1.
                check('continuous_effect:'+str(ordinal),np.isclose(np.median(x),row.module_median_effect))
        else:
            sign=a.effect.lt(0) if row.direction=='KO_decreases_uptake' else a.effect.gt(0)
            positive=set(a.loc[a.author_hit.astype(bool)&sign,'gene_id']);K=len(positive)
            if row.test_type=='module_binary':selected=members&ids
            else:selected=set(rankings[row.method].loc[rankings[row.method].gene_id.isin(ids)].head(int(row.k)).gene_id)
            n=len(selected);hit=len(selected&positive)
            p=float(fisher_exact([[hit,n-hit],[K-hit,N-K-n+hit]],alternative='greater').pvalue) if n else np.nan
            check('selected_hits:'+str(ordinal),n==row.measured_selected and hit==row.assay_hits_selected)
        check('p:'+str(ordinal),bool((np.isnan(p) and pd.isna(row.p_nominal)) or np.isclose(p,row.p_nominal,rtol=1e-9,atol=1e-14)))
        pvalues.append(p)
    pvalues=np.asarray(pvalues);finite=np.isfinite(pvalues)
    check('multiplicity_178',int(finite.sum())==178 and len(tests)==194)
    check('BH_independently_reconstructed',np.allclose(false_discovery_control(pvalues[finite],method='bh'),tests.loc[finite,'q_joint'],rtol=1e-10,atol=1e-14))
    reference=pd.read_parquet(ROOT/c['reference_knots']);people=pd.read_parquet(data/'public_gateway_episodes.parquet').set_index('subject_id')
    public=ROOT/'data/processed/nhanes_feasibility/nhanes_2015_2018_20261027_v1/common_support_measurements.parquet'
    source=pd.read_parquet(public)
    for feature in ['ldl_c','uric_acid','hs_crp']:
        g=source.loc[source.feature.eq(feature)].set_index('participant_id');ref=reference.loc[reference.feature.eq(feature)]
        expected=np.maximum(0,2*np.interp(g.value_2017_scale,ref.value,ref.cdf,left=0,right=1)-1);expected[expected<=1e-12]=0
        check('public_signal:'+feature,np.array_equal(people.reindex(g.index)[feature].to_numpy(float),expected))
    check('public_counts',len(people)==4289 and int(people.network_evaluable.sum())==3602)
    check('no_clinical_assertion',not people.clinical_HPO_assertion.any() and not people.clinical_prediction_validated.any())
    split=pd.read_parquet(data/'public_gateway_subject_partitions.parquet')
    check('subject_split',split.groupby('subject_id').partition.nunique().eq(1).all())
    registry=pd.read_parquet(out/'public_gateway_inference/inference_registry.parquet')
    profiles=pd.read_parquet(ROOT/'data/processed/nhanes_network_research/nhanes_network_20261027_v1/research_profiles.parquet')
    for row in registry.itertuples(index=False):
        profile=profiles.loc[profiles.source_participant_id.eq(row.subject_id)].iloc[0]
        new=pd.read_parquet(out/'public_gateway_inference'/row.folder/'mechanism_support_ranking.parquet')
        old=pd.read_parquet(ROOT/'outputs/nhanes_network_research/nhanes_network_20261027_v1/profiles'/profile.profile_id/'mechanism_support_ranking.parquet')
        check('actual_inference:'+profile.profile_id,new.gene_id.equals(old.gene_id) and np.allclose(new.score,old.score,rtol=0,atol=1e-12))
    for r in registry.itertuples(index=False):
        diagnostics=json.loads((out/'public_gateway_inference'/r.folder/'solver.json').read_text(encoding='utf-8'))
        check('solver:'+r.folder,diagnostics['maximum_boundary_error_all_iterations']==0 and diagnostics['free_equation_max_residual']<=1e-10)
    decision=json.loads((out/'functional_evaluation.json').read_text(encoding='utf-8'))
    check('no_retuning_or_clinical_claim',not decision['default_replaced'] and not decision['new_outcomes_used_for_training'] and not decision['clinical_effect_established'])
    target=out/'completion_manifest.json'
    if target.exists():
        manifest=json.loads(target.read_text(encoding='utf-8'))
        for item in manifest['files']:check('sealed:'+item['path'],file_hash(ROOT/item['path'])==item['sha256'])
    receipt={'utc':datetime.now(timezone.utc).isoformat(),'status':'passed','checks_passed':len(checks),'checks':checks,
        'new_raw_tables_reextracted':2,'statistical_formula':'Fisher_exact_and_explicit_Mann_Whitney_normal_tie_correction_and_SciPy_BH',
        'software_tests_are_not_clinical_evidence':True,'private_patient_data_used':False}
    if write_receipt and not target.exists():write_json(out/'independent_verification.json',receipt)
    configure_logger().info('stage=translation_independent_verification status=passed checks=%s',len(checks));return receipt

def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--read-only',action='store_true');args=parser.parse_args()
    verify(write_receipt=not args.read_only)

if __name__=='__main__':main()
