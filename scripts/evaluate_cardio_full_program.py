"""Evaluate frozen full-program ranks on all prespecified exposed outcomes."""
from __future__ import annotations
import json
import logging
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
os.environ['PATH']=str(ROOT/'.venv/Library/bin')+os.pathsep+os.environ.get('PATH','')
sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'scripts'))
import numpy as np
import pandas as pd
from scipy.stats import hypergeom
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits
from cardio_mechanism_system.modular_pilot import digest_file,save_json
from cardio_mechanism_system.trait_cells import paired_ap_bootstrap
from cardio_mechanism_system.mechanism_cohorts import benjamini_hochberg
from run_cardio_trait_cells_mechanism import check_receipt
import evaluate_cardio_repair_programs as previous

C=json.loads((ROOT/'configs/cardio_full_program.json').read_text(encoding='utf8'))
P,O=ROOT/C['processed'],ROOT/C['output']
METHODS=C['ranking']['methods']
LOGGER=logging.getLogger(__name__)


def save(name: str,frame: pd.DataFrame) -> Path:
    path=P/(name+'.parquet');path.parent.mkdir(parents=True,exist_ok=True)
    frame.to_parquet(path,index=False);return path


def evaluate_target(target: pd.DataFrame,ranks: pd.DataFrame,*,assay: str,domain: str) -> tuple[list,list,list]:
    metrics=[];differences=[];aligned=[]
    y=target.assay_hit.to_numpy(int)
    if not 0<y.sum()<len(y):raise ValueError('Prespecified domain has no hit/control contrast')
    for query in C['evaluation']['queries']:
        lookup=ranks.loc[ranks['query'].eq(query)].set_index('gene_id')
        scores={m:target.gene_id.map(lookup[m]).to_numpy(float) for m in METHODS}
        for method,values in scores.items():
            if not np.isfinite(values).all():raise ValueError('Missing fixed-domain score')
            row={'assay':assay,'domain':domain,'query':query,'method':method,'measured_genes':len(y),
                'assay_hits':int(y.sum()),'hit_prevalence':float(y.mean()),'AP':float(average_precision_score(y,values)),
                'role':'hepatic_cross_context_function' if assay!='endothelial_transcriptome_response' else 'endothelial_KD_transcriptome_effect_not_CAD_truth',
                'new_blind_validation':False}
            for k in C['evaluation']['top_k']:
                ix=np.lexsort((target.gene_id.to_numpy(int),-values))[:k]
                row[f'top{k}_actual_k']=len(ix);row[f'top{k}_assay_hits']=int(y[ix].sum())
                row[f'top{k}_recall']=float(y[ix].sum()/y.sum())
            metrics.append(row)
            z=target.copy();z['score']=values;z['assay']=assay;z['domain']=domain;z['query']=query;z['method']=method;aligned.append(z)
        diff=paired_ap_bootstrap(y,scores,seed=C['seed'],draws=C['evaluation']['bootstrap_draws'],baseline=METHODS[0])
        diff['query']=query;diff['assay']=assay;diff['domain']=domain;differences.append(diff)
    return metrics,differences,aligned


def functional() -> list[Path]:
    ranks=pd.read_parquet(P/'gene_rankings.parquet')
    universe=set.intersection(*(set(g.gene_id) for _,g in ranks.groupby('query')))
    supported=set(ranks.loc[ranks.full_program_supported,'gene_id'])
    old=set()
    for ct in C['programs']['cell_types']:
        old.update(pd.read_parquet(ROOT/C['parent_processed']/'programs'/ct.replace(' ','_')/'gene_weights.parquet').gene_id)
    metrics=[];differences=[];aligned=[];audits=[];coverage=[]
    sources=[]
    for assay in C['evaluation']['assays']:
        x=pd.read_parquet(ROOT/C['functional_data']/(assay+'_measured.parquet'))
        sources.append((assay,x,x.eligible_assay&x.gene_id.notna()))
    x=pd.read_parquet(ROOT/C['perturbation_data']/'endothelial_perturbation_universe.parquet')
    eligible=x.gene_id.notna()&~x.gene_id.duplicated(keep=False)&x.transcriptome_effect_FDR.notna()
    x['assay_hit']=x.transcriptome_effect_FDR.le(.05)
    sources.append(('endothelial_transcriptome_response',x,eligible))
    for assay,x,eligible in sources:
        if x.loc[eligible,'gene_id'].duplicated().any():raise ValueError('Duplicate canonical measured target')
        for label,genes in [('all_graph',universe),('old_top100_program',old),('full_program',supported)]:
            mask=eligible&x.gene_id.isin(genes)
            coverage.append({'assay':assay,'representation':label,'measured_genes':int(mask.sum()),
                'assay_hits':int(x.loc[mask,'assay_hit'].sum()),'eligible_source_genes':int(eligible.sum()),
                'eligible_source_hits':int(x.loc[eligible,'assay_hit'].sum())})
        for domain,allowed in [('all_common_measured',universe),('common_full_program_measured',universe&supported)]:
            include=eligible&x.gene_id.isin(allowed)
            audit=x[['source_excel_row','gene_id']].copy();audit['assay']=assay;audit['domain']=domain;audit['included']=include
            audit['reason']=np.where(include,'included',np.where(~eligible,'source_contract_unmapped_duplicate_or_missing_response','outside_fixed_domain'))
            audits.append(audit)
            target=x.loc[include,['gene_id','assay_hit']].sort_values('gene_id',key=lambda s:s.astype(int)).reset_index(drop=True)
            m,d,a=evaluate_target(target,ranks,assay=assay,domain=domain)
            metrics+=m;differences+=d;aligned+=a
        LOGGER.info('same-universe evaluation complete %s',assay)
    return [save('functional_metrics',pd.DataFrame(metrics)),save('functional_paired_differences',pd.concat(differences,ignore_index=True)),
        save('functional_domain_audit',pd.concat(audits,ignore_index=True)),save('functional_aligned_scores',pd.concat(aligned,ignore_index=True)),
        save('representation_coverage',pd.DataFrame(coverage))]


def members() -> tuple[pd.DataFrame,pd.DataFrame]:
    x=pd.read_parquet(P/'base_modules.parquet').sort_values('module_key')
    aliases=x[['module_key','query','method','module_signature','gene_ids']].copy()
    unique=aliases.drop_duplicates('module_signature')
    aliases=aliases.merge(unique[['module_signature','module_key']].rename(columns={'module_key':'canonical_key'}),on='module_signature',validate='many_to_one')
    membership=pd.DataFrame([{'module_key':r.module_key,'gene_id':g} for r in unique.itertuples() for g in r.gene_ids])
    return membership,aliases


def module_perturbations(membership: pd.DataFrame) -> list[Path]:
    x=pd.read_parquet(ROOT/C['perturbation_data']/'endothelial_perturbation_universe.parquet')
    x=x.loc[x.gene_id.notna()&~x.gene_id.duplicated(keep=False)&x.transcriptome_effect_FDR.notna()]
    universe=set(x.gene_id);hits=set(x.loc[x.transcriptome_effect_FDR.le(.05),'gene_id'])
    rows=[]
    for key,g in membership.groupby('module_key'):
        observed=set(g.gene_id)&universe;n=len(observed);k=len(observed&hits);enough=n>=5 and n/len(g)>=.5
        rows.append({'module_key':key,'module_genes':len(g),'measured_targets':n,'measured_fraction':n/len(g),
            'transcriptome_effect_hits':k,'measured_universe':len(universe),'universe_hits':len(hits),
            'p_value':float(hypergeom.sf(k-1,len(universe),len(hits),n)) if enough else None,
            'status':'evaluable' if enough else 'not_evaluable_coverage','CAD_or_direction_validation':False})
    result=pd.DataFrame(rows);result['q_value']=benjamini_hochberg(result.p_value)
    return [save('module_perturbation_support',result)]


def main() -> None:
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s')
    if check_receipt(O/'evaluation_complete.json'):return
    if not check_receipt(O/'candidates_complete.json'):raise ValueError('Freeze candidates first')
    membership,aliases=members();files=[save('fixed_membership',membership),save('member_aliases',aliases)]
    parent_config=json.loads((ROOT/'configs/cardio_repair_program.json').read_text(encoding='utf8'))
    previous.C={**parent_config,**C};previous.P=P;previous.O=O
    inputs=[Path(__file__),ROOT/'scripts/evaluate_cardio_repair_programs.py',ROOT/'src/cardio_mechanism_system/program_repair.py',
        ROOT/'src/cardio_mechanism_system/trait_cells.py',ROOT/'src/cardio_mechanism_system/mechanism_cohorts.py',
        ROOT/'scripts/evaluate_cardio_public_background.py',P/'gene_rankings.parquet',P/'base_modules.parquet',*files]
    inputs += [ROOT/C['functional_data']/(a+'_measured.parquet') for a in C['evaluation']['assays']]
    inputs += [ROOT/C['perturbation_data']/'endothelial_perturbation_universe.parquet',ROOT/parent_config['pilot_data']/'folds.parquet',
        ROOT/parent_config['public_cohort_data']/'mesa_expression_by_gene.parquet']
    inputs += list((ROOT/parent_config['cohort_data']/'cohort').glob('*.parquet'))
    record={'inputs':{str(p.resolve()):digest_file(p) for p in inputs},'settings':C['evaluation'],
        'all_outcomes_previously_exposed':True,'cohort_family':'all_unique_sets_all_cohorts_endpoints_roles_BH',
        'selection_fixed_before_current_outcome_read':True,'PESA_scaling':'development_folds_only',
        'MESA_GSE43292_scaling':'within_cohort_descriptive','new_blind_validation':False}
    protocol=O/'evaluation_protocol.json'
    if protocol.exists() and json.loads(protocol.read_text(encoding='utf8'))!=record:raise ValueError('Frozen evaluation changed')
    if not protocol.exists():save_json(protocol,record)
    for stage,fun in [('functional',functional),('cohort',lambda:previous.cohort_review(membership)),('module_perturbation',lambda:module_perturbations(membership))]:
        receipt=O/(stage+'_evaluation_complete.json')
        if check_receipt(receipt):paths=[Path(p) for p in json.loads(receipt.read_text(encoding='utf8'))['outputs']]
        else:
            paths=fun();save_json(receipt,{'status':'complete','outputs':{str(p.resolve()):digest_file(p) for p in paths}})
        files+=paths
    save_json(O/'evaluation_complete.json',{'status':'complete','outputs':{str(p.resolve()):digest_file(p) for p in files},'new_blind_test':False})


if __name__=='__main__':
    with threadpool_limits(limits=2):main()
