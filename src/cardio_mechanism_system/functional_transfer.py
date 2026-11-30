"""Study-separated cellular transfer checks and one fixed linear comparator.

Assay detection scores are research outputs, not disease probabilities.
"""
from __future__ import annotations
from typing import Any, Iterable
import numpy as np
import pandas as pd
from scipy.stats import rankdata,mannwhitneyu,spearmanr
from cardio_mechanism_system.functional_validation import normalize_ranking
from cardio_mechanism_system.ranking import rank_scores

def parse_lucero_pdf(path: Any) -> tuple[pd.DataFrame,dict[str,Any]]:
    """Read the complete first table in contiguous published rank order.

    Word coordinates preserve seven table columns. The sequence must finish
    at 19,114 before selected secondary tables; no selected list is admitted.
    """
    import pymupdf
    with pymupdf.open(path) as pdf:
        # The PDF clips two long symbols at cell borders. Recover stored glyphs,
        # retaining independent pypdf text reconstruction as the verification.
        flags=pymupdf.TEXTFLAGS_WORDS & ~pymupdf.TEXT_MEDIABOX_CLIP
        return parse_lucero_word_pages((page.get_text('words',flags=flags) for page in pdf))


def parse_lucero_word_pages(pages: Iterable[list[Any]], *, expected_count: int=19114) -> tuple[pd.DataFrame,dict[str,Any]]:
    """Preserve blank guide cells by fixed column centers, requiring every rank.

    Only the published summary defines the endpoint. Missing guides remain NaN;
    their available-guide mean is an extraction audit, never an imputation.
    """
    rows=[];expected=1;used_pages=[]
    if expected_count<1:raise ValueError('Expected count must be positive')
    for page_number,words in enumerate(pages):
            if expected>expected_count:break
            groups: list[list[Any]]=[]
            for w in sorted(words,key=lambda x:(x[1],x[0])):
                if groups and abs(w[1]-groups[-1][0][1])<2:groups[-1].append(w)
                else:groups.append([w])
            found=False
            for line in groups:
                if expected>expected_count:break
                cells=[[] for _ in range(7)]
                for w in sorted(line,key=lambda x:x[0]):
                    col=int(np.searchsorted([110,195,245,295,345,425],(w[0]+w[2])/2))
                    cells[col].append(w[4].replace('\u2212','-'))
                tokens=[''.join(c) for c in cells]
                if not tokens[0].isdigit():continue
                if int(tokens[0])!=expected:raise ValueError('Missing or noncontiguous primary rank '+str(expected))
                if not tokens[1] or not tokens[6]:raise ValueError('Missing gene or published summary')
                try:values=np.asarray([float(v) if v else np.nan for v in tokens[2:]],float)
                except ValueError as exc:raise ValueError('Malformed primary PDF value') from exc
                if not np.isfinite(values[4]):raise ValueError('Nonfinite primary PDF summary')
                guides=values[:4][np.isfinite(values[:4])]
                recomputed=float(np.mean(guides[:3])) if len(guides) else np.nan
                rows.append({'source_rank':expected,'source_page':page_number+1,'published_symbol':tokens[1],
                    **{'guide_'+str(i+1)+'_lfc':float(values[i]) for i in range(4)},'reported_top3_average':float(values[4]),
                    'recomputed_available_top3_average':recomputed,'available_guide_count':len(guides),
                    'guide_order_descending':not bool(np.any(np.diff(guides)>1e-5)),
                    'published_average_matches_available_first3':bool(len(guides) and abs(recomputed-values[4])<=.0051),
                    'effect':-float(values[4]),'numeric_valid':True})
                expected+=1;found=True
            if found:used_pages.append(page_number+1)
            elif expected<=expected_count:raise ValueError('Missing primary rank '+str(expected)+' at PDF page '+str(page_number+1))
    if expected!=expected_count+1 or len(rows)!=expected_count:raise ValueError('Incomplete primary PDF table')
    result=pd.DataFrame(rows)
    if not np.array_equal(result.source_rank,np.arange(1,expected_count+1)):raise ValueError('Noncontiguous source ranks')
    return result,{'source_rows':len(result),'expected_source_rows':expected_count,'complete_contiguous_ranks':True,'primary_table_pages':used_pages,
        'secondary_selected_tables_excluded':True,'max_available_top3_average_rounding_error':float(np.nanmax(np.abs(result.reported_top3_average-result.recomputed_available_top3_average))),
        'available_guide_count_distribution':{str(k):int(v) for k,v in result.available_guide_count.value_counts().items()},
        'guide_order_non_descending_rows':int((~result.guide_order_descending).sum()),
        'published_average_disagreement_rows':int((~result.published_average_matches_available_first3).sum()),
        'published_summary_retained_missing_guides_not_imputed':True,
        'binary_hit_threshold_defined':False,'cell_context':'HepG2','perturbation':'CRISPR_KO','effect_sign':'negative_means_KO_reduces_uptake'}

def pubchem_primary_frames(pages: list[pd.DataFrame]) -> tuple[pd.DataFrame,pd.DataFrame,dict[str,Any]]:
    """Preserve depositor outcomes, three scores, controls and parsing audits."""
    d=pd.concat(pages,ignore_index=True)
    d=d.loc[d.PUBCHEM_RESULT_TAG.ne('RESULT_TYPE')].copy().reset_index(drop=True)
    if d.PUBCHEM_SID.duplicated().any():raise ValueError('Duplicate PubChem SIDs')
    if not d.PUBCHEM_ACTIVITY_OUTCOME.isin(['Active','Inactive','Probe','Inconclusive','Unspecified']).all():raise ValueError('Unknown depositor activity category')
    d['source_row']=np.arange(len(d));values=d[['Robust Z-Score '+str(i) for i in [1,2,3]]].apply(pd.to_numeric,errors='coerce')
    d['numeric_valid']=np.isfinite(values).all(axis=1)
    d['effect']=values.mean(axis=1,skipna=False)
    d['author_hit']=d.PUBCHEM_ACTIVITY_OUTCOME.eq('Active')
    d['classification_supported']=d.PUBCHEM_ACTIVITY_OUTCOME.isin(['Active','Inactive'])
    d['control']=d.PUBCHEM_ACTIVITY_OUTCOME.eq('Probe')
    d['replicate_rule_recomputed']=(values.gt(2).sum(axis=1)>=2)|(values.lt(-2).sum(axis=1)>=2)
    d['source_author_rule_disagreement']=d.classification_supported & d.numeric_valid & d.author_hit.ne(d.replicate_rule_recomputed)
    keep=d.classification_supported & ~d.control
    return d.loc[keep].copy(),d.loc[~keep].copy(),{'input_source_rows':len(d),'noncontrol_classified_rows':int(keep.sum()),'controls_or_unclassified_rows':int((~keep).sum()),
        'source_activity_counts':{str(k):int(v) for k,v in d.PUBCHEM_ACTIVITY_OUTCOME.value_counts().items()},
        'author_rule_disagreement_rows':int(d.source_author_rule_disagreement.sum()),'author_classification_not_overridden':True,
        'mean_score_requires_three_finite_replicates':True,'row_accounting_passed':len(d)==int(keep.sum())+int((~keep).sum())}

def rank_feature_matrix(rankings: dict[str,pd.DataFrame],names: list[str]) -> pd.DataFrame:
    """Encode exact-score ties equally using average ranks on the frozen universe."""
    if not names or any(k not in rankings for k in names):raise ValueError('Missing predefined feature')
    first=normalize_ranking(rankings[names[0]]);genes=first.gene_id.tolist();N=len(genes)
    if N<2:raise ValueError('Insufficient candidates')
    output=pd.DataFrame({'gene_id':genes}).set_index('gene_id')
    for name in names:
        frame=normalize_ranking(rankings[name]).set_index('gene_id')
        if set(frame.index)!=set(genes):raise ValueError('Feature candidate universes differ')
        scores=frame.reindex(genes).score.to_numpy(float)
        output[name]=1-(rankdata(-scores,method='average')-1)/(N-1)
    return output.reset_index()

def train_linear_comparator(
    training: pd.DataFrame,features: pd.DataFrame,config: dict[str,Any],
) -> tuple[pd.DataFrame,pd.DataFrame,dict[str,Any]]:
    """Fit only legacy assay labels; no new study outputs are function arguments."""
    names=config['features']
    from sklearn.linear_model import LogisticRegression
    if training.gene_id.duplicated().any() or features.gene_id.duplicated().any():raise ValueError('Duplicate training identity')
    merged=training.merge(features,on='gene_id',how='left',validate='one_to_one')
    labels=pd.to_numeric(merged['neg|fdr'],errors='coerce')
    valid=np.isfinite(labels)&labels.between(0,1)&np.isfinite(merged[names]).all(axis=1)
    if not valid.all():raise ValueError('Training rows require explicit valid outcomes and full frozen features')
    y=labels.lt(.05).astype(int).to_numpy();X=merged[names].to_numpy(float)
    if len(np.unique(y))!=2:raise ValueError('Both detected and assayed nondetected genes required')
    kwargs=dict(config['model']);kwargs.pop('algorithm')
    model=LogisticRegression(**kwargs).fit(X,y)
    if model.n_iter_[0]>=kwargs['max_iter']:raise ValueError('Comparator failed to converge')
    scores=model.decision_function(features[names].to_numpy(float));ranking=rank_scores(features.gene_id.astype(str).tolist(),scores)
    coefficients=pd.DataFrame({'feature':names,'coefficient':model.coef_[0]})
    return ranking,coefficients,{'training_rows':len(merged),'training_positive_genes':int(y.sum()),'training_assay_nondetected_genes':int((1-y).sum()),
        'new_test_study_outcomes_used':False,'training_input_columns':names,'iterations':int(model.n_iter_[0]),
        'intercept':float(model.intercept_[0]),'hyperparameter_search':False,'clinical_probability':False,
        'query_scope':'fixed_frozen_research_rankings_only;not_new_patient_queries','score_type':'legacy_assay_logistic_decision_function'}

def continuous_rank_tests(measured: pd.DataFrame,rankings: dict[str,pd.DataFrame],endpoint: str) -> tuple[list[dict[str,Any]],pd.DataFrame]:
    """Compare top-k continuous effects and report descriptive whole-universe rho."""
    if measured.gene_id.duplicated().any() or not np.isfinite(measured.effect).all():raise ValueError('Invalid continuous test universe')
    rows,correlations=[],[]
    for method,ranking in rankings.items():
        ordered=normalize_ranking(ranking).merge(measured[['gene_id','effect']],how='inner',on='gene_id',validate='one_to_one').sort_values('rank')
        if len(ordered)!=len(measured):raise ValueError('Measured genes outside frozen universe')
        correlations.append({'endpoint':endpoint,'method':method,'rho_score_vs_signed_effect':float(spearmanr(ordered.score,ordered.effect).statistic),
            'scope':'descriptive_gene_dependence_not_study_level_accuracy','measured_genes':len(ordered)})
        for k in [100,500]:
            inside=np.arange(len(ordered))<k;a=ordered.loc[inside,'effect'];b=ordered.loc[~inside,'effect']
            cutoff=ordered.score.iloc[min(k,len(ordered))-1];tied=ordered.score.eq(cutoff);above=ordered.score.gt(cutoff)
            for direction,alt in [('KO_decreases_uptake','less'),('KO_increases_uptake','greater')]:
                test=mannwhitneyu(a,b,alternative=alt,method='asymptotic')
                rows.append({'endpoint':endpoint,'test_type':'ranking_continuous','method':method,'scope':'measured_top','k':k,'direction':direction,
                    'measured_universe':len(ordered),'measured_selected':len(a),'p_nominal':float(test.pvalue),'evaluable':True,
                    'selected_median_effect':float(a.median()),'background_median_effect':float(b.median()),
                    'rank_biserial':2*float(test.statistic)/(len(a)*len(b))-1,'boundary_tie_size':int(tied.sum()),
                    'boundary_tie_selected':min(k,len(ordered))-int(above.sum()),'boundary_crosses_tie':int(tied.sum())>min(k,len(ordered))-int(above.sum()),
                    'disease_accuracy':False})
    return rows,pd.DataFrame(correlations)


def tie_sensitivity(tests: pd.DataFrame,assays: dict[str,pd.DataFrame],rankings: dict[str,pd.DataFrame]) -> pd.DataFrame:
    """Bound each fixed top-k test over all selections within exact-score ties.

    Extremes describe rank ambiguity, not alternate fitted models. The worst
    p value is conservative for every possible resolution of that score tie.
    """
    from scipy.stats import hypergeom
    result=tests.copy();bounds=[]
    for row in result.to_dict('records'):
        if not row['test_type'].startswith('ranking_'):
            bounds.append({'p_tie_best':row['p_nominal'],'p_tie_worst':row['p_nominal']});continue
        a=assays[row['endpoint']]
        d=normalize_ranking(rankings[row['method']]).merge(a,on='gene_id',how='inner',validate='one_to_one').sort_values('rank')
        n=min(int(row['k']),len(d));cutoff=d.score.iloc[n-1]
        above=d.score.gt(cutoff);tied=d.score.eq(cutoff);slots=n-int(above.sum())
        if row['test_type']=='ranking_binary':
            hit=d.author_hit.astype(bool)&(d.effect.lt(0) if row['direction']=='KO_decreases_uptake' else d.effect.gt(0))
            fixed=int(hit.loc[above].sum());t=int(hit.loc[tied].sum());K=int(hit.sum());N=len(d)
            low=fixed+max(0,slots-int(tied.sum())+t);high=fixed+min(slots,t)
            bounds.append({'p_tie_best':float(hypergeom.sf(high-1,N,K,n)),'p_tie_worst':float(hypergeom.sf(low-1,N,K,n)),
                'tie_min_hits':low,'tie_max_hits':high})
        else:
            alt='less' if row['direction']=='KO_decreases_uptake' else 'greater'
            values=[]
            for ascending in [True,False]:
                selected=set(d.loc[above,'gene_id'])|set(d.loc[tied].sort_values('effect',ascending=ascending).head(slots).gene_id)
                mask=d.gene_id.isin(selected)
                values.append(float(mannwhitneyu(d.loc[mask,'effect'],d.loc[~mask,'effect'],alternative=alt,method='asymptotic').pvalue))
            bounds.append({'p_tie_best':min(values),'p_tie_worst':max(values)})
    return pd.concat([result.reset_index(drop=True),pd.DataFrame(bounds)],axis=1)
