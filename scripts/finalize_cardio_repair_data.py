"""Materialize the evidence chain and finite family/source sensitivity checks."""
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
from scipy.sparse import diags
from threadpoolctl import threadpool_limits
from cardio_mechanism_system.modular_pilot import digest_file,save_json
from cardio_mechanism_system.source_compare import harmonic_kernel
from phenotype_network_v0.graph.graph_builder import compose_transition_matrix
from run_cardio_repair_mechanism import Repair, METHODS
from run_cardio_trait_cells_mechanism import check_receipt


def main() -> None:
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s')
    r=Repair();p,o=r.proc,r.out
    if check_receipt(o/'data_chain_complete.json'):return
    catalog=pd.read_parquet(ROOT/'data/processed/candidate_scope/candidate_scope_20261023/candidates.parquet')
    files=[r.save('organized/gene_dimension',catalog[['gene_id','gene_symbol','chromosome','type_of_gene','candidate_source']])]
    traits=pd.DataFrame([{'trait_id':q['name'],'hpo_id':q['hpo_ids'][0],'source_trait':q['traits'][0],
        'CRP_is_hsCRP_calibrated':False,'gene_key':'NCBI_Gene_ID','individual_severity_validated':False} for q in r.queries[:3]])
    files.append(r.save('organized/trait_dimension',traits))
    querylinks=pd.DataFrame([{'query':q['name'],'hpo_id':h,'weight':v,'original_trait':t} for q in r.queries
        for h,v,t in zip(q['hpo_ids'],q['weights'],q['traits'],strict=True)])
    files.append(r.save('organized/query_trait_links',querylinks))
    studies=pd.read_parquet(p/'genetic/exact_trait_study_inventory_v2.parquet')
    studies['source_family_id']=studies.pubmedId.fillna(studies.id)
    studies['role']='supplementary_trait_genetics_not_graph_input'
    files.append(r.save('organized/study_dimension',studies))
    fact=[]
    for source,name,idcol in [('exact_trait_L2G','exact_trait_l2g_v2','study_locus_id'),('quality_fallback_L2G','quality_fallback_l2g','locus_id')]:
        f=pd.read_parquet(p/'genetic'/(name+'.parquet'))
        if f.empty:continue
        f=f.copy();f['evidence_source']=source;f['canonical_locus_id']=f[idcol]
        f['source_family_id']=f.pmid.fillna(f.study_id)
        f['fact_id']=[source+':'+str(i) for i in range(len(f))]
        fact.append(f)
    genetic=pd.concat(fact,ignore_index=True)
    genetic['included_as_gene_evidence']=genetic.gene_id.notna()&genetic.mapping_status.eq('unique_current_ensembl')
    files.append(r.save('organized/trait_locus_gene_fact',genetic))
    counts=genetic.groupby(['trait','evidence_source'],dropna=False).agg(input_rows=('fact_id','size'),mapped_rows=('included_as_gene_evidence','sum'),
        unique_genes=('gene_id','nunique'),loci=('canonical_locus_id','nunique'),studies=('study_id','nunique')).reset_index()
    counts['excluded_or_unresolved_rows']=counts.input_rows-counts.mapped_rows
    files.append(r.save('organized/genetic_transformation_counts',counts))
    files.append(r.save('organized/program_gene_fact',r.weights))
    modules=pd.read_parquet(p/'all_modules.parquet')
    modulefact=pd.DataFrame([{'query':row.query,'method':row.method,'module_key':row.module_key,'module_signature':row.module_signature,
        'program_id':row.program_id,'gene_id':g,'passes_graph_gate':row.passes_graph_and_seed_gate,
        'passes_phenotype_gate':row.passes_phenotype_gate,'validated_mechanism':False} for row in modules.itertuples() for g in row.gene_ids])
    files.append(r.save('organized/module_gene_fact',modulefact))
    experiments=[]
    for assay in r.c['evaluation']['assays']:
        f=pd.read_parquet(ROOT/r.c['functional_data']/(assay+'_measured.parquet'))
        f['experiment_id']=assay;f['assay_hit_is_CAD_label']=False;experiments.append(f)
    files.append(r.save('organized/experiment_gene_fact',pd.concat(experiments,ignore_index=True)))
    # Explicit join coverage, without multiplying locus evidence by repeated program aliases.
    links=[]
    programs=r.weights.groupby('gene_id').program_id.agg(lambda x:sorted(set(x)))
    supported=set(programs.index)
    measured=set(pd.concat(experiments,ignore_index=True).loc[lambda x:x.eligible_assay,'gene_id'].dropna())
    for trait,group in genetic.loc[genetic.included_as_gene_evidence].groupby('trait'):
        ids=set(group.gene_id)
        links.append({'trait':trait,'unique_genetic_genes':len(ids),'in_programs':len(ids&supported),
            'in_functional_screen':len(ids&measured),'in_both':len(ids&supported&measured),
            'independent_evidence_count_is_not_joined_row_count':True})
    files.append(r.save('organized/join_coverage',pd.DataFrame(links)))
    # Source removal affects the separate support table only, by design.
    source_rows=[]
    for trait,group in genetic.loc[genetic.included_as_gene_evidence].groupby('trait'):
        full=set(group.gene_id)
        for family in sorted(group.source_family_id.unique()):
            remain=group.loc[group.source_family_id.ne(family)]
            source_rows.append({'trait':trait,'removed_source_family':family,'before_unique_genes':len(full),
                'after_unique_genes':remain.gene_id.nunique(),'remaining_gene_fraction':remain.gene_id.nunique()/len(full),
                'network_potential_delta':0.,'reason':'genetic_support_is_not_written_into_mechanism_edges',
                'no_claim_of_refitting_cNMF_without_source':True})
    files.append(r.save('source_removal_sensitivity',pd.DataFrame(source_rows)))
    # Genuine family deletion; no chromosome proxy is represented as an LD block.
    symbols=r.nodes.node_id.map(catalog.set_index('gene_id').gene_symbol).fillna('')
    removals={'olfactory_receptors':symbols.str.match(r'^OR\d'),
        'ribosomal_RPL_RPS':symbols.str.match(r'^RP[LS]\d'), 'mitochondrial_prefix':symbols.str.startswith('MT-')}
    protocol=o/'family_deletion_protocol.json'
    record={'inputs':{str(Path(__file__).resolve()):digest_file(Path(__file__)),str((p/'all_modules.parquet').resolve()):digest_file(p/'all_modules.parquet')},
        'families':['olfactory_receptors','ribosomal_RPL_RPS','mitochondrial_prefix'],
        'delete_all_incident_edges_and_repeat_propagation_and_selection':True,
        'frozen_programs_refitted':False,'valid_locus_random_null':False,'LD_blocks_not_available':True}
    if protocol.exists() and json.loads(protocol.read_text(encoding='utf8'))!=record:raise ValueError('Family sensitivity protocol changed')
    if not protocol.exists():save_json(protocol,record)
    deletion=[];removedaudit=[]
    for family,mask in removals.items():
        keep=(~mask).to_numpy(float);d=diags(keep,format='csr')
        graph={name:(d@matrix@d).tocsr() for name,matrix in r.original.items()}
        for matrix in graph.values():matrix.eliminate_zeros()
        kernel=harmonic_kernel(compose_transition_matrix(graph,r.p.b['relation_budget']))
        removedaudit.extend({'family':family,'node_id':row.node_id,'symbol':str(symbols.iloc[row.node_index])} for row in r.nodes.loc[mask].itertuples())
        for q in r.queries:
            scores=r.p.solve(kernel,q)
            for method in METHODS:
                found=r.found(scores,graph,method)
                before=modules.loc[modules['query'].eq(q['name'])&modules.method.eq(method)]
                oldmax=float(before.module_statistic.max());newmax=float(found.module_statistic.max()) if len(found) else 0.
                deletion.append({'family':family,'query':q['name'],'method':method,'deleted_genes':int(mask.sum()),
                    'before_modules':len(before),'after_modules':len(found),'before_maximum_statistic':oldmax,'after_maximum_statistic':newmax,
                    'relative_maximum_change':(newmax-oldmax)/oldmax if oldmax>0 else None,
                    'deleted_family_is_not_valid_random_null':True})
        logging.info('actual family deletion %s complete',family)
    files+=[r.save('actual_family_deletion_sensitivity',pd.DataFrame(deletion)),r.save('deleted_family_gene_audit',pd.DataFrame(removedaudit))]
    # Donor means are the units; this diagnostic never counts each cell as a person.
    studychecks=[]
    for celltype in r.c['programs']['cell_types']:
        cell=pd.read_parquet(p/'programs'/celltype.replace(' ','_')/'projected_cell_usage.parquet')
        donor=cell.groupby(['reference_role','study','donor_id','program_id'],observed=True).agg(usage=('usage','mean'),library=('library_size_all_atlas_genes','mean')).reset_index()
        for (role,program),group in donor.groupby(['reference_role','program_id'],observed=True):
            y=group.usage.to_numpy(float);lib=np.log1p(group.library.to_numpy(float));base=np.column_stack([np.ones(len(y)),lib])
            design=np.column_stack([base,pd.get_dummies(group.study,drop_first=True,dtype=float).to_numpy()])
            err0=float(np.square(y-base@np.linalg.lstsq(base,y,rcond=None)[0]).sum())
            err1=float(np.square(y-design@np.linalg.lstsq(design,y,rcond=None)[0]).sum())
            studychecks.append({'cell_type':celltype,'reference_role':role,'program_id':program,'donor_labels':len(y),'studies':group.study.nunique(),
                'additional_source_explained_fraction_after_library':(err0-err1)/err0 if err0>1e-15 else None,
                'interpretation':'descriptive_source_dependence_not_biological_vs_batch_separation',
                'donor_label_person_uniqueness_verified':False})
    files.append(r.save('program_source_dependence',pd.DataFrame(studychecks)))
    save_json(o/'data_chain_complete.json',{'status':'complete','outputs':{str(path.resolve()):digest_file(path) for path in files},
        'same_gene_links_not_same_patient_records':True,'full_trait_matched_LD_null':'not_evaluable',
        'private_gateway_preserved':True})


if __name__=='__main__':
    with threadpool_limits(limits=2):main()
