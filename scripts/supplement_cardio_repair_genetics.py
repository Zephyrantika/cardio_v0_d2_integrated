"""Finite source-quality fallback for incomplete highest-N trait records."""
from __future__ import annotations
from collections import defaultdict
import json
import logging
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src')); sys.path.insert(0,str(ROOT/'scripts'))
import pandas as pd
from audit_cardio_repair_sources import api, P, O
from cardio_mechanism_system.modular_pilot import digest_file, save_json
from run_cardio_trait_cells_mechanism import check_receipt


def main() -> None:
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s')
    if check_receipt(O/'genetic_quality_fallback_complete.json'): return
    save_json(O/'genetic_quality_fallback_protocol.json', {
        'trigger': 'Largest-N LDL record has one locus; largest-N CRP record has none, both flagged missing harmonized summary statistics.',
        'rule': 'One supplementary study per LDL/CRP, largest N then ID among exact ontology mapped GWAS without summary-statistics-missing QC flag.',
        'maximum_loci':2000,'used_to_select_or_validate_modules':False,'cannot_substitute_for_ancestry_matched_LD':True,
        'original_measurement_names_and_transformations_preserved':True})
    inventory=pd.read_parquet(P/'genetic/exact_trait_study_inventory_v2.parquet')
    query='''query($ids:[String!]!,$page:Pagination!){credibleSets(studyIds:$ids,studyTypes:[gwas],page:$page){count rows{studyLocusId studyId chromosome position region finemappingMethod confidence qualityControls variant{id} l2GPredictions(page:{index:0,size:100}){count rows{score target{id approvedSymbol}}}}}}'''
    overflow='''query($id:String!,$page:Pagination!){credibleSet(studyLocusId:$id){l2GPredictions(page:$page){count rows{score target{id approvedSymbol}}}}}'''
    statuses=[]; records=[]; loci=[]
    for trait in ['lipid','inflammation']:
        selected=inventory.loc[inventory.trait.eq(trait)&inventory.exact_mapped_id_verified&inventory.studyType.eq('gwas')].copy()
        selected=selected.loc[selected.qualityControls.map(lambda q:not any('summary statistics are not available' in x for x in q))].sort_values(['nSamples','id'],ascending=[False,True])
        if selected.empty:
            statuses.append({'trait':trait,'status':'no_verified_summary_stat_source','usable_l2g':False});continue
        best=selected.iloc[0]; total=None; cs=[]; complete=True
        for page in range(80):
            result=api(f'{trait}_quality_fallback_{page:03d}',query,{'ids':[best.id],'page':{'index':page,'size':25}})
            if result is None:complete=False;break
            total=result['credibleSets']['count']
            if total>2000:complete=False;break
            cs+=result['credibleSets']['rows']
            if len(cs)>=total:break
        complete &= total is not None and len(cs)==total
        for row in cs:
            predictions=row['l2GPredictions']['rows']; count=row['l2GPredictions']['count']
            for page in range(1,(count+99)//100):
                extra=api(f'{trait}_quality_nested_{row["studyLocusId"]}_{page}',overflow,{'id':row['studyLocusId'],'page':{'index':page,'size':100}})
                if extra is None:complete=False;break
                predictions+=extra['credibleSet']['l2GPredictions']['rows']
            complete &= len(predictions)==count
            loci.append({'trait':trait,'study_id':best.id,'source_trait':best.traitFromSource,
                'locus_id':row['studyLocusId'],'chromosome':row['chromosome'],'position':row['position'],
                'finemapping_method':row['finemappingMethod'],'locus_QC':row['qualityControls']})
            for pred in predictions:
                records.append({'trait':trait,'study_id':best.id,'source_trait':best.traitFromSource,'pmid':best.pubmedId,
                    'locus_id':row['studyLocusId'],'ensembl_id':pred['target']['id'],'source_symbol':pred['target']['approvedSymbol'],
                    'l2g_score':pred['score'],'finemapping_method':row['finemappingMethod'],'locus_QC':row['qualityControls'],
                    'study_QC':best.qualityControls,'cohorts':best.cohorts,'used_to_change_graph':False,'independent_validation':False})
        statuses.append({'trait':trait,'study_id':best.id,'source_trait':best.traitFromSource,
            'loci_count':total,'downloaded_loci':len(cs),'complete':complete,'usable_l2g':complete and bool(cs),
            'status':'complete_supplementary_source' if complete else 'not_promoted_incomplete_or_budget'})
        logging.info('quality fallback %s %s loci=%s complete=%s',trait,best.id,total,complete)
    catalog=pd.read_parquet(ROOT/'data/processed/candidate_scope/candidate_scope_20261023/candidates.parquet')
    lookup=defaultdict(set)
    for row in catalog.itertuples():
        for ens in re.findall(r'Ensembl:(ENSG\d+)',str(row.dbXrefs)):lookup[ens].add(str(row.gene_id))
    frame=pd.DataFrame(records)
    if len(frame):
        frame['gene_id']=frame.ensembl_id.map(lambda e:next(iter(lookup[e])) if len(lookup[e])==1 else None)
        frame['mapping_status']=frame.ensembl_id.map(lambda e:'unique_current_ensembl' if len(lookup[e])==1 else 'ambiguous_or_unresolved')
        usable={r['study_id'] for r in statuses if r['usable_l2g']}
        frame['source_complete']=frame.study_id.isin(usable)
    files=[]
    for name,f in [('quality_fallback_status',pd.DataFrame(statuses)),('quality_fallback_loci',pd.DataFrame(loci)),('quality_fallback_l2g',frame)]:
        path=P/'genetic'/(name+'.parquet');f.to_parquet(path,index=False);files.append(path)
    save_json(O/'genetic_quality_fallback_complete.json',{'status':'complete','outputs':{str(p.resolve()):digest_file(p) for p in files},
        'branch_results':statuses,'LD_acquired':False,'new_graph_or_validated_mechanism':False})


if __name__=='__main__':main()
