"""External cellular checks of frozen predictions; never fitting a new model."""
from __future__ import annotations
from collections import defaultdict
from typing import Any
import numpy as np
import pandas as pd
from scipy.stats import hypergeom, mannwhitneyu
from cardio_mechanism_system.functional_validation import assay_recovery

def map_functional_table(
    frame: pd.DataFrame, candidates: pd.DataFrame, *, symbol: str, ncbi_id: str | None=None,
) -> tuple[pd.DataFrame,pd.DataFrame,dict[str,Any]]:
    """Map official/unique alias or explicit canonical NCBI ID, rejecting conflicts.

    Numeric strings in a symbol field are not interpreted as NCBI IDs. A
    published Entrez field is accepted only when present in the frozen catalogue.
    """
    official,aliases=defaultdict(set),defaultdict(set)
    known=set(candidates.gene_id.astype(str))
    if len(known)!=len(candidates): raise ValueError('Duplicate candidate gene IDs')
    for r in candidates.itertuples(index=False):
        official[str(r.gene_symbol)].add(str(r.gene_id))
        for token in str(r.Synonyms).split('|'):
            if token not in {'','-'}: aliases[token].add(str(r.gene_id))
    full=frame.copy();mapped=[];reasons=[];statuses=[]
    for row in full.to_dict('records'):
        token=str(row.get(symbol,'')).strip();by_symbol=official.get(token,set()) or aliases.get(token,set())
        explicit=str(row.get(ncbi_id,'')).strip() if ncbi_id else ''
        by_id={explicit} if explicit in known else set()
        conflict=bool(by_id and by_symbol and by_id!=by_symbol)
        if conflict: gene,reason,status=None,'published_NCBI_symbol_conflict','conflict'
        elif len(by_symbol)>1:gene,reason,status=None,'ambiguous_symbol','ambiguous'
        elif by_id:gene,reason,status=next(iter(by_id)),'','explicit_canonical_NCBI'
        elif ncbi_id and explicit:gene,reason,status=None,'published_NCBI_not_current_candidate','unresolved'
        elif len(by_symbol)==1:gene,reason,status=next(iter(by_symbol)),'','official_symbol' if token in official else 'unique_NCBI_alias'
        else:gene,reason,status=None,'unresolved_symbol','unresolved'
        mapped.append(gene);reasons.append(reason);statuses.append(status)
    full['gene_id']=mapped;full['mapping_status']=statuses;full['exclusion_reason']=reasons
    duplicate=full.gene_id.notna() & full.gene_id.duplicated(keep=False)
    full.loc[duplicate,'exclusion_reason']='duplicate_canonical_gene_all_excluded'
    invalid=~full.numeric_valid.astype(bool)
    full.loc[full.exclusion_reason.eq('') & invalid,'exclusion_reason']='missing_or_invalid_primary_outcome'
    full['eligible_assay']=full.exclusion_reason.eq('')
    selected=full.loc[full.eligible_assay].copy()
    return full,selected,{'input_rows':len(full),'measured_rows':len(selected),'excluded_rows':len(full)-len(selected),
        'unresolved_identifier_rows':int(full.gene_id.isna().sum()),'duplicate_canonical_rows':int(duplicate.sum()),
        'reason_counts':{str(k):int(v) for k,v in full.loc[~full.eligible_assay,'exclusion_reason'].value_counts().items()},
        'row_accounting_passed':len(full)==len(selected)+int((~full.eligible_assay).sum())}

def module_tests(
    measured: pd.DataFrame, members: set[str], endpoint: str, *, binary: bool, minimum_measured: int=2,
) -> tuple[list[dict[str,Any]],pd.DataFrame]:
    """Test every measured frozen member with separate effect directions."""
    if measured.gene_id.duplicated().any() or not np.isfinite(measured.effect).all(): raise ValueError('Invalid measured universe')
    inside=measured.gene_id.astype(str).isin(members);n=int(inside.sum());N=len(measured)
    records=[]
    for direction,alternative in [('KO_decreases_uptake','less'),('KO_increases_uptake','greater')]:
        base={'endpoint':endpoint,'test_type':'module_continuous','method':'lipid_M006','scope':'all_measured_module_members',
            'direction':direction,'k':0,'measured_universe':N,'measured_selected':n,'all_module_members':len(members),
            'evaluable':n>=minimum_measured and N>n,'clinical_validation':False}
        if base['evaluable']:
            a,b=measured.loc[inside,'effect'].to_numpy(float),measured.loc[~inside,'effect'].to_numpy(float)
            test=mannwhitneyu(a,b,alternative=alternative,method='asymptotic')
            base.update(p_nominal=float(test.pvalue),module_median_effect=float(np.median(a)),
                background_median_effect=float(np.median(b)),rank_biserial=2*float(test.statistic)/(len(a)*len(b))-1)
        else:base.update(p_nominal=np.nan,exclusion='fewer_than_two_measured_module_genes_or_no_comparison')
        records.append(base)
        if binary:
            hit=measured.author_hit.astype(bool) & (measured.effect.lt(0) if alternative=='less' else measured.effect.gt(0))
            K=int(hit.sum());x=int(hit.loc[inside].sum())
            records.append({**base,'test_type':'module_binary','evaluable':n>0,'p_nominal':float(hypergeom.sf(x-1,N,K,n)) if n else np.nan,
                'assay_hits_selected':x,'assay_hits_in_universe':K,'random_expected_hits':n*K/N if N else 0.,
                'enrichment':x/(n*K/N) if n and K else np.nan})
    card=measured.loc[inside].copy();card['endpoint']=endpoint
    return records,card

def ranking_tests(measured: pd.DataFrame, rankings: dict[str,pd.DataFrame], endpoint: str) -> list[dict[str,Any]]:
    """Retain frozen ranks and exact-score boundary uncertainty at fixed k."""
    records=[]
    for direction in ['KO_decreases_uptake','KO_increases_uptake']:
        assay=measured[['gene_id']].copy()
        assay['assay_hit']=measured.author_hit.astype(bool) & (measured.effect.lt(0) if direction=='KO_decreases_uptake' else measured.effect.gt(0))
        for name,ranked in rankings.items():
            rows,_=assay_recovery(ranked,assay,name,[],[100,500])
            for row in rows.to_dict('records'):
                row.update(endpoint=endpoint,direction=direction,test_type='ranking_binary',p_nominal=row['enrichment_p_nominal'],evaluable=True)
                records.append(row)
    return records
