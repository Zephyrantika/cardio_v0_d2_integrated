"""Re-extract both sources independently; reconstruct statistics and frozen fit."""
from __future__ import annotations
import argparse
from collections import defaultdict
from datetime import datetime,timezone
import json
from pathlib import Path
import numpy as np
import pandas as pd
from pypdf import PdfReader
from scipy.stats import fisher_exact,false_discovery_control,rankdata,norm
from sklearn.linear_model import LogisticRegression
from cardio_mechanism_system.io import file_hash,write_json,configure_logger
ROOT=Path(__file__).resolve().parents[1]


def verify(*,write_receipt: bool=True) -> dict:
    """Do not import the production extraction, mapping, fitting or test helpers."""
    c=json.loads((ROOT/'configs/cardio_holdout_round2.json').read_text(encoding='utf-8'))
    out,raw,data=[ROOT/c[k] for k in ['output','raw','processed']];checks=[]
    def check(name: str,condition: bool) -> None:
        if not condition:raise AssertionError(name)
        checks.append(name)
    p=json.loads((out/'protocol.json').read_text(encoding='utf-8'))
    for protocol in [p,json.loads((out/'linear_comparator_protocol.json').read_text(encoding='utf-8')),
            json.loads((out/'linear_prediction_freeze.json').read_text(encoding='utf-8'))]:
        for r in protocol.get('inputs',protocol.get('files',[])):
            check('frozen:'+r['path'],file_hash(ROOT/r['path'])==r['sha256'])
    parent_manifest=json.loads((ROOT/c['parent_completion_manifest']).read_text(encoding='utf-8'))
    for r in parent_manifest['files']:check('parent_sealed:'+r['path'],file_hash(ROOT/r['path'])==r['sha256'])
    for receipt in raw.glob('*.receipt.json'):
        f=receipt.with_name(receipt.name.removesuffix('.receipt.json'))
        check('raw:'+f.name,file_hash(f)==json.loads(receipt.read_text(encoding='utf-8'))['sha256'])
    catalogue=pd.read_parquet(ROOT/p['candidates']);official,aliases=defaultdict(set),defaultdict(set);known=set(catalogue.gene_id.astype(str))
    for r in catalogue.itertuples(index=False):
        official[str(r.gene_symbol)].add(str(r.gene_id))
        for token in str(r.Synonyms).split('|'):
            if token not in {'','-'}:aliases[token].add(str(r.gene_id))
    def map_ids(frame: pd.DataFrame,symbol: str,ncbi: str | None=None) -> pd.Series:
        ids=[]
        for row in frame.to_dict('records'):
            key=str(row[symbol]).strip();by_symbol=official.get(key,set()) or aliases.get(key,set())
            explicit=str(row.get(ncbi,'')).strip() if ncbi else ''
            if explicit in known:
                gene=explicit if len(by_symbol)<=1 and (not by_symbol or by_symbol=={explicit}) else None
            elif ncbi and explicit:gene=None
            else:gene=next(iter(by_symbol)) if len(by_symbol)==1 else None
            ids.append(gene)
        return pd.Series(ids,index=frame.index)
    source=pd.concat([pd.read_csv(raw/f'pubchem_1671195_page_{i:02d}.csv',dtype=str,keep_default_na=False) for i in range(5)],ignore_index=True)
    metadata_rows=int(source.PUBCHEM_RESULT_TAG.eq('RESULT_TYPE').sum())
    source=source.loc[source.PUBCHEM_RESULT_TAG.ne('RESULT_TYPE')].reset_index(drop=True)
    sids=json.loads((raw/'pubchem_all_sids.json').read_text(encoding='utf-8'))['InformationList']['Information'][0]['SID']
    check('all_21690_distinct_sids',len(source)==len(sids)==21690 and source.PUBCHEM_SID.nunique()==21690 and set(source.PUBCHEM_SID.astype(int))==set(sids))
    check('five_metadata_rows_accounted',metadata_rows==5)
    control=~source.PUBCHEM_ACTIVITY_OUTCOME.isin(['Active','Inactive'])
    noncontrol=source.loc[~control];ids=map_ids(noncontrol,'Gene Symbol','PUBCHEM_NCBI_GENE_ID')
    z=noncontrol[['Robust Z-Score '+str(i) for i in [1,2,3]]].apply(pd.to_numeric,errors='coerce')
    valid=ids.notna()&~ids.duplicated(keep=False)&np.isfinite(z).all(axis=1)
    expected=pd.DataFrame({'gene_id':ids.loc[valid],'effect':z.mean(axis=1,skipna=False).loc[valid],
        'author_hit':noncontrol.loc[valid,'PUBCHEM_ACTIVITY_OUTCOME'].eq('Active')})
    assays={};a=pd.read_parquet(data/'assays/goedeke2021_measured.parquet');assays['goedeke2021']=a
    check('pubchem_mapping',a.gene_id.tolist()==expected.gene_id.tolist())
    check('pubchem_means',np.array_equal(a.effect,expected.effect))
    check('pubchem_author_labels',np.array_equal(a.author_hit,expected.author_hit))
    full=pd.read_parquet(data/'assays/goedeke2021_all_rows.parquet');eligible=pd.Series(False,index=source.index);eligible.loc[valid.index]=valid
    check('pubchem_full_row_accounting',len(full)==21690 and np.array_equal(full.eligible_assay,eligible))
    check('pubchem_controls_never_resolve_gene_duplicates',int(control.sum())==3 and not full.loc[control,'eligible_assay'].any())
    recalc=(z.gt(2).sum(axis=1)>=2)|(z.lt(-2).sum(axis=1)>=2)
    disagreements=np.isfinite(z).all(axis=1)&recalc.ne(noncontrol.PUBCHEM_ACTIVITY_OUTCOME.eq('Active'))
    check('209_depositor_rule_disagreements_audited',int(disagreements.sum())==209 and len(pd.read_parquet(data/'pubchem_author_rule_disagreements.parquet'))==209)
    # A different PDF engine and line text parser reconstruct every primary row.
    pdf=PdfReader(raw/'lucero_tables.pdf');rows=[];guides=[];rank=1
    for page_no,page in enumerate(pdf.pages):
        if rank>19114:break
        for line in page.extract_text().splitlines():
            t=line.replace('\u2212','-').split()
            if not t or not t[0].isdigit():continue
            if rank>19114:break
            check_rank=int(t[0])
            if check_rank!=rank:raise AssertionError('Independent PDF rank sequence '+str(rank))
            values=np.asarray([float(v) for v in t[2:]],float)
            if not 2<=len(values)<=5 or not np.isfinite(values).all():raise AssertionError('Independent PDF numeric row '+str(rank))
            rows.append({'source_rank':rank,'published_symbol':t[1],'source_page':page_no+1,'effect':-values[-1]})
            guides.append(values[:-1]);rank+=1
    independent=pd.DataFrame(rows);parsed=pd.read_parquet(data/'lucero_source_table.parquet')
    check('pypdf_all_19114_primary_ranks',rank==19115 and len(parsed)==19114 and np.array_equal(parsed.source_rank,independent.source_rank))
    if not np.array_equal(parsed.published_symbol,independent.published_symbol):
        bad=parsed.published_symbol.ne(independent.published_symbol)
        raise AssertionError('PDF symbol mismatch '+str(pd.concat([parsed.loc[bad,['source_rank','published_symbol']],independent.loc[bad,['published_symbol']].rename(columns={'published_symbol':'independent_symbol'})],axis=1).head(15).to_dict('records')))
    check('pypdf_all_symbols',True)
    check('pypdf_all_summary_values',np.array_equal(parsed.effect,independent.effect))
    check('pypdf_all_source_pages',np.array_equal(parsed.source_page,independent.source_page))
    actual_guides=parsed[['guide_'+str(i)+'_lfc' for i in range(1,5)]].to_numpy(float)
    check('pypdf_all_available_guide_values',all(np.array_equal(v[np.isfinite(v)],g) for v,g in zip(actual_guides,guides)))
    check('published_averages_match_available_first3',all(abs(np.mean(g[:3])+e)<=.0051 for g,e in zip(guides,independent.effect)))
    ids=map_ids(independent,'published_symbol');valid=ids.notna()&~ids.duplicated(keep=False)
    a=pd.read_parquet(data/'assays/lucero2022_measured.parquet');assays['lucero2022']=a
    check('lucero_mapping',a.gene_id.tolist()==ids.loc[valid].tolist())
    check('lucero_signed_outcomes',np.array_equal(a.effect,independent.loc[valid,'effect']))
    full=pd.read_parquet(data/'assays/lucero2022_all_rows.parquet')
    check('lucero_all_exclusions_accounted',len(full)==19114 and np.array_equal(full.eligible_assay,valid))
    rankings={k:pd.read_parquet(ROOT/v).sort_values('rank') for k,v in p['rankings'].items()}
    cc=json.loads((ROOT/'configs/cardio_round2_linear_comparator.json').read_text(encoding='utf-8'))
    features=pd.read_parquet(data/'legacy_linear_fusion_features.parquet')
    for name in cc['features']:
        base=rankings[name].set_index('gene_id').reindex(features.gene_id)
        expected=1-(base.score.rank(method='average',ascending=False).to_numpy()-1)/(len(base)-1)
        check('independent_average_rank_feature:'+name,np.array_equal(features[name],expected))
    train=pd.read_parquet(ROOT/cc['training_assay']).merge(features,on='gene_id',how='left',validate='one_to_one')
    labels=pd.to_numeric(train['neg|fdr'],errors='raise').lt(.05).astype(int);kwargs=dict(cc['model']);kwargs.pop('algorithm')
    model=LogisticRegression(**kwargs).fit(train[cc['features']].to_numpy(float),labels)
    coefficients=pd.read_parquet(data/'legacy_linear_fusion_coefficients.parquet')
    receipt=json.loads((out/'linear_training_receipt.json').read_text(encoding='utf-8'))
    check('legacy_only_19314_genes_75_positives',len(train)==19314 and int(labels.sum())==75 and not receipt['new_test_study_outcomes_used'])
    check('independent_legacy_fit_coefficients',np.allclose(model.coef_[0],coefficients.coefficient,rtol=0,atol=1e-12))
    check('independent_legacy_fit_intercept',abs(model.intercept_[0]-receipt['intercept'])<1e-12)
    prediction=features[cc['features']].to_numpy()@coefficients.coefficient.to_numpy()+receipt['intercept']
    learned=pd.read_parquet(data/'legacy_linear_fusion_ranking.parquet');rankings['legacy_linear_fusion']=learned
    check('all_65692_linear_scores_recomputed',len(learned)==65692 and np.allclose(learned.set_index('gene_id').reindex(features.gene_id).score,prediction,rtol=0,atol=1e-12))
    check('linear_descending_ranks',np.all(np.diff(learned.score)<=0) and np.array_equal(learned['rank'],np.arange(1,65693)))
    def u_p(x: np.ndarray,y: np.ndarray,direction: str) -> float:
        together=np.r_[x,y];N=len(together);n=len(x);m=len(y)
        U=rankdata(together,method='average')[:n].sum()-n*(n+1)/2
        _,t=np.unique(together,return_counts=True)
        variance=n*m/12*(N+1-np.sum(t**3-t)/(N*(N-1)))
        oriented=U if direction=='KO_increases_uptake' else n*m-U
        return float(norm.sf((oriented-n*m/2-.5)/np.sqrt(variance))) if variance>0 else 1.
    tests=pd.read_parquet(data/'external_tests.parquet');members=set(p['module_gene_ids']);pvalues=[];worst_ps=[]
    for i,row in enumerate(tests.to_dict('records')):
        a=assays[row['endpoint']];N=len(a)
        if row['test_type'].startswith('module_'):selected=set(a.loc[a.gene_id.isin(members),'gene_id'])
        else:
            ordered=rankings[row['method']].loc[lambda d:d.gene_id.isin(a.gene_id)]
            selected=set(ordered.head(int(row['k'])).gene_id)
        inside=a.gene_id.isin(selected);n=int(inside.sum())
        if row['test_type'].endswith('continuous'):
            prob=u_p(a.loc[inside,'effect'].to_numpy(),a.loc[~inside,'effect'].to_numpy(),row['direction'])
            best=worst=prob
        else:
            sign=a.effect.lt(0) if row['direction']=='KO_decreases_uptake' else a.effect.gt(0)
            hits=a.author_hit.astype(bool)&sign;K=int(hits.sum());x=int(hits.loc[inside].sum())
            prob=float(fisher_exact([[x,n-x],[K-x,N-K-n+x]],alternative='greater').pvalue);best=worst=prob
            check('selected_hits:'+str(i),x==row['assay_hits_selected'])
        if row['test_type'].startswith('ranking_'):
            cutoff=ordered.score.iloc[n-1];above=set(ordered.loc[ordered.score.gt(cutoff),'gene_id']);tied=set(ordered.loc[ordered.score.eq(cutoff),'gene_id']);slots=n-len(above)
            check('tie_count:'+str(i),len(tied)==row['boundary_tie_size'] and slots==row['boundary_tie_selected'])
            if row['test_type'].endswith('binary'):
                hit_ids=set(a.loc[hits,'gene_id']);h=len(above&hit_ids);t=len(tied&hit_ids)
                low=h+max(0,slots-len(tied)+t);high=h+min(slots,t)
                def f(x):return float(fisher_exact([[x,n-x],[K-x,N-K-n+x]],alternative='greater').pvalue)
                best,worst=f(high),f(low)
            else:
                values=[]
                for ascending in [True,False]:
                    boundary=set(a.loc[a.gene_id.isin(tied)].sort_values('effect',ascending=ascending).head(slots).gene_id)
                    mask=a.gene_id.isin(above|boundary)
                    values.append(u_p(a.loc[mask,'effect'].to_numpy(),a.loc[~mask,'effect'].to_numpy(),row['direction']))
                best,worst=min(values),max(values)
        check('selected_count:'+str(i),n==row['measured_selected'])
        check('p:'+str(i),np.isclose(prob,row['p_nominal'],rtol=1e-9,atol=1e-14))
        check('tie_best:'+str(i),np.isclose(best,row['p_tie_best'],rtol=1e-9,atol=1e-14))
        check('tie_worst:'+str(i),np.isclose(worst,row['p_tie_worst'],rtol=1e-9,atol=1e-14))
        pvalues.append(prob);worst_ps.append(worst)
    check('54_performed_new_tests',len(tests)==54 and np.isfinite(pvalues).all())
    check('joint_BH',np.allclose(false_discovery_control(pvalues),tests.q_joint,rtol=1e-9,atol=1e-14))
    check('tie_worst_joint_BH',np.allclose(false_discovery_control(worst_ps),tests.q_tie_worst_joint,rtol=1e-9,atol=1e-14))
    parent=pd.read_parquet(ROOT/'data/processed/cardio_public_translation/public_translation_20261027_v1/external_tests.parquet')
    parent_p=parent.p_nominal.dropna().to_numpy();both=np.r_[parent_p,pvalues]
    check('232_two_round_context_tests',len(both)==232)
    check('two_round_context_BH',np.allclose(false_discovery_control(both)[len(parent_p):],tests.q_two_round_context,rtol=1e-9,atol=1e-14))
    check('both_sources_cover_all_33_module_genes',all(int(a.gene_id.isin(members).sum())==33 for a in assays.values()))
    audit=json.loads((out/'final_source_audit.json').read_text(encoding='utf-8'))
    check('smith_HTTP200_error_excluded',audit['excluded'][0]['actual_content']=='XML_error_not_ZIP' and (raw/'smith2022_supplementary.zip').stat().st_size==297)
    target=out/'completion_manifest.json'
    if target.exists():
        for item in json.loads(target.read_text(encoding='utf-8'))['files']:check('sealed:'+item['path'],file_hash(ROOT/item['path'])==item['sha256'])
    receipt={'utc':datetime.now(timezone.utc).isoformat(),'status':'passed','checks_passed':len(checks),'checks':checks,
        'independent_pdf_engine':'pypdf_line_text_vs_production_PyMuPDF_word_coordinates','all_primary_rows_reextracted':40804,
        'statistical_reconstruction':'Fisher_exact;explicit_U_normal_with_tie_correction;SciPy_BH;tie_extremes',
        'legacy_model_refit_from_legacy_only':True,'clinical_efficacy_proven':False,'private_patient_data_used':False}
    if write_receipt and not target.exists():write_json(out/'independent_verification.json',receipt)
    configure_logger().info('stage=round2_independent_verification status=passed checks=%s',len(checks));return receipt


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--read-only',action='store_true');args=parser.parse_args()
    verify(write_receipt=not args.read_only)
