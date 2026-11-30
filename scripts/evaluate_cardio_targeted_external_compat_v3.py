"""Review corrected DOMINO membership; preserve the first frozen review separately."""
from __future__ import annotations

from datetime import datetime,timezone
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import numpy as np
import pandas as pd
from scipy.stats import hypergeom,mannwhitneyu
from cardio_mechanism_system.io import configure_logger
from cardio_mechanism_system.modular_pilot import digest_file,save_json
from cardio_mechanism_system.mechanism_cohorts import fixed_module_scores,expression_variable_genes,partial_spearman,paired_tissue_test,benjamini_hochberg


def associations(cohort:str,scores:pd.DataFrame,store:Path)->list[dict]:
    """Preserve each cohort's outcomes and previously specified adjustment set."""
    cov=pd.read_parquet(store/f'cohort/{cohort.lower()}_covariates.parquet')
    outcomes=pd.read_parquet(store/f'cohort/{cohort.lower()}_outcomes.parquet')
    numeric=['age'] if cohort=='PESA' else ['age_numeric','bcell_numeric','tcell_numeric','nkcell_numeric','neutro_numeric']
    categorical=['sex'] if cohort=='PESA' else ['racegendersite']
    rows=[]
    for key,group in scores.groupby('module_key',sort=True):
        for endpoint,labels in outcomes.groupby('endpoint_id',sort=True):
            joined=group.merge(cov,on='sample_id',validate='one_to_one').merge(labels[['sample_id','value']],on='sample_id',validate='one_to_one')
            observed=joined[numeric+categorical+['score','value']].notna().all(axis=1)
            d=joined.loc[observed]
            design=pd.concat([d[numeric].rank(method='average'),pd.get_dummies(d[categorical].astype(str),drop_first=True,dtype=float)],axis=1)
            estimate=partial_spearman(d.score.to_numpy(float),d.value.to_numpy(float),design.to_numpy(float))
            rows.append({'cohort_id':cohort,'module_key':key,'endpoint_id':endpoint,
                'n_input':len(joined),'n_missing':int((~observed).sum()),'covariates':numeric+categorical,**estimate})
    return rows


def evaluate()->None:
    """Freeze membership before reading outcomes and report all eligible tests."""
    c=json.loads((ROOT/'configs/cardio_targeted_optimization.json').read_text(encoding='utf8'))
    proc,out,store=[ROOT/c[k] for k in ['processed','output','parent_cohort']]
    folder=proc/'external_review_compat_v3';folder.mkdir(parents=True,exist_ok=True)
    member_path=proc/'domino_compat_v3/module_membership_for_external.parquet'
    registry_path=proc/'domino_compat_v3/all_module_registry.parquet'
    public=ROOT/'data/processed/cardio_public_cohorts/cohort_review_20261030_v1'
    assays={
        'Emmer_LDL_rich':ROOT/'data/processed/cardio_source_repair/source_repair_cycle_20261027_v1/assays/LDL_rich_measured.parquet',
        'Emmer_LDL_depleted':ROOT/'data/processed/cardio_source_repair/source_repair_cycle_20261027_v1/assays/LDL_depleted_measured.parquet',
        'Goedeke2021':ROOT/'data/processed/cardio_holdout_round2/holdout_round2_20261027_v1/assays/goedeke2021_measured.parquet',
        'Lucero2022':ROOT/'data/processed/cardio_holdout_round2/holdout_round2_20261027_v1/assays/lucero2022_measured.parquet',
    }
    paths=[member_path,registry_path,Path(__file__),ROOT/'src/cardio_mechanism_system/mechanism_cohorts.py']+list(assays.values())
    paths += [store/f'cohort/{stem}_{kind}.parquet' for stem in ['pesa','mesa'] for kind in ['covariates','outcomes']]
    paths += [store/'cohort/tissue_samples.parquet',store/'cohort/pesa_expression_by_gene.parquet',store/'cohort/tissue_expression_by_gene.parquet',public/'mesa_expression_by_gene.parquet']
    fingerprint={str(p.resolve()):digest_file(p) for p in paths}
    protocol=out/'external_protocol_compat_v3.json'
    if protocol.exists():
        if json.loads(protocol.read_text(encoding='utf8'))['inputs']!=fingerprint:raise ValueError('External review frozen input changed')
    else:save_json(protocol,{'created_utc':datetime.now(timezone.utc).isoformat(),'inputs':fingerprint,
        'outcomes_previously_exposed':True,'selection_after_external_testing':False,
        'cohort_BH_family':'all_methods_graphs_modules_cohorts_endpoints_joint',
        'functional_BH_family':'all_lipid_modules_and_registered_screen_tests_joint',
        'functional_direction':'KO_decreases_LDL_uptake_not_serum_LDL_direction',
        'functional_conditions_not_independent_studies':True})
    members=pd.read_parquet(member_path);registry=pd.read_parquet(registry_path)
    expression={
        'PESA':pd.read_parquet(store/'cohort/pesa_expression_by_gene.parquet'),
        'MESA':pd.read_parquet(public/'mesa_expression_by_gene.parquet'),
        'tissue':pd.read_parquet(store/'cohort/tissue_expression_by_gene.parquet')}
    allowed=expression_variable_genes(expression['PESA'])&expression_variable_genes(expression['MESA'])
    rows=[];cover=[]
    for cohort,expr in expression.items():
        scores,coverage=fixed_module_scores(expr,members,cohort_id=cohort,allowed_genes=allowed,minimum_genes=5,minimum_fraction=.5)
        scores.to_parquet(folder/f'{cohort}_module_scores.parquet',index=False);cover.append(coverage)
        if cohort!='tissue':rows.extend(associations(cohort,scores,store))
        else:
            samples=pd.read_parquet(store/'cohort/tissue_samples.parquet')
            for key,group in scores.groupby('module_key',sort=True):
                estimate,pairs=paired_tissue_test(group,samples)
                rows.append({'cohort_id':'GSE43292','module_key':key,'endpoint_id':'plaque_minus_adjacent_early_lesion',
                    'n_input':samples.subject_id.nunique(),'n_missing':0,'covariates':['same_patient_pair'],**estimate})
    table=pd.DataFrame(rows);table['q_value']=benjamini_hochberg(table.p_value)
    metadata=members[['analysis_id','original_branch','method','graph_arm','passes_graph_and_seed_gate']].drop_duplicates()
    table['analysis_id']=table.module_key.str.rsplit(':',n=1).str[0]
    table=table.merge(metadata,on='analysis_id',validate='many_to_one')
    table.to_parquet(folder/'cohort_associations.parquet',index=False)
    pd.concat(cover,ignore_index=True).to_parquet(folder/'coverage_audit.parquet',index=False)
    # Retain all PESA/MESA pair comparisons; MESA CAC/plaque differ from PESA extent.
    a=table.loc[table.cohort_id.eq('PESA')]
    b=table.loc[table.cohort_id.eq('MESA')]
    pairs=a.merge(b,on='analysis_id',suffixes=('_pesa','_mesa'))
    pairs['same_direction']=pairs.effect_pesa*pairs.effect_mesa>0
    pairs['both_q_below_05']=pairs.q_value_pesa.lt(.05)&pairs.q_value_mesa.lt(.05)
    pairs['same_endpoint']=False
    pairs.to_parquet(folder/'cross_cohort_comparisons.parquet',index=False)
    functional=[]
    lipid=registry.loc[registry.branch.eq('lipid')]
    for study,path in assays.items():
        frame=pd.read_parquet(path)
        if frame.gene_id.duplicated().any():raise ValueError('Functional measured universe duplicated')
        universe=set(frame.gene_id.astype(str))
        if study.startswith('Emmer'):
            hit=frame.neg_fdr.lt(.05).to_numpy();effect=None
        elif study=='Goedeke2021':
            hit=(frame.author_hit & frame.effect.lt(0)).to_numpy();effect=-frame.effect.to_numpy(float)
        else:hit=None;effect=frame.effect.to_numpy(float)
        for row in lipid.itertuples(index=False):
            genes=set(map(str,row.gene_ids));inside=frame.gene_id.astype(str).isin(genes).to_numpy();n=int(inside.sum())
            base={'study':study,'graph_arm':row.graph_arm,'method':row.method,'module_id':row.module_id,
                  'members':len(genes),'measured_members':n,'measured_universe':len(frame),
                  'passes_graph_and_seed_gate':row.passes_graph_and_seed_gate,'endpoint':'KO_decreases_cellular_LDL_uptake',
                  'scope':'exposed_development_functional_support_not_patient_risk'}
            if hit is not None:
                hits=int(hit[inside].sum());total=int(hit.sum())
                functional.append({**base,'test':'binary_hypergeometric','hits':hits,'universe_hits':total,
                    'effect':float(hits/max(n,1)/(total/len(frame))) if total else None,
                    'p_value':float(hypergeom.sf(hits-1,len(frame),total,n)) if n else None})
            if effect is not None:
                valid=np.isfinite(effect)
                x=effect[inside&valid];rest=effect[~inside&valid]
                p=float(mannwhitneyu(x,rest,alternative='greater',method='asymptotic').pvalue) if len(x)>=2 and len(rest) else None
                functional.append({**base,'test':'continuous_MannWhitney','hits':None,'universe_hits':None,
                    'effect':float(np.median(x)-np.median(rest)) if len(x) and len(rest) else None,'p_value':p})
    f=pd.DataFrame(functional);f['q_value']=benjamini_hochberg(f.p_value)
    f.to_parquet(folder/'functional_support.parquet',index=False)
    save_json(out/'external_review_summary_compat_v3.json',{'status':'complete','cohort_tests':len(table),
        'cohort_q_pass':int(table.q_value.lt(.05).sum()),'cross_cohort_same_direction_both_q_pass':int((pairs.same_direction & pairs.both_q_below_05).sum()),
        'functional_tests':len(f),'functional_q_pass':int(f.q_value.lt(.05).sum()),'scope':'all_existing_outcomes_previously_exposed_no_new_holdout',
        'module_membership_selected_using_outcomes':False})
    configure_logger().info('targeted_external_review_complete')


if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=4):
        evaluate()
