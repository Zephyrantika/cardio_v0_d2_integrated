"""Finite full-program ranking and query-dependent module comparison."""
from __future__ import annotations
from datetime import datetime, timezone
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
from cardio_mechanism_system.full_program import FrozenProgramSupport,positive_full_weights
from cardio_mechanism_system.modular_pilot import digest_file,save_json
from cardio_mechanism_system.trait_cells import module_statistic,paired_perturbations
from cardio_mechanism_system.branch_modules import match_trials,summarize_stability
from cardio_mechanism_system.program_repair import member_signature
from cardio_mechanism_system.source_compare import harmonic_kernel,batched_clamped
from cardio_mechanism_system.mechanism_cohorts import benjamini_hochberg
from cardio_mechanism_system.simplified import partition_potentials,clamped_diffusion,current_paths,clamped_node_contributions
from phenotype_network_v0.graph.graph_builder import compose_transition_matrix
from run_cardio_trait_cells_mechanism import Pilot,check_receipt

LOGGER=logging.getLogger(__name__)
METHODS=['N0_original','N1_full_program_addition']


class FullProgram:
    def __init__(self) -> None:
        self.c=json.loads((ROOT/'configs/cardio_full_program.json').read_text(encoding='utf8'))
        self.proc,self.out=ROOT/self.c['processed'],ROOT/self.c['output']
        self.proc.mkdir(parents=True,exist_ok=True);self.out.mkdir(parents=True,exist_ok=True)
        self.p=Pilot();self.original=self.p.original;self.nodes=self.p.nodes
        self.queries=self.p.c['queries'];self.kernel=self.p.kernels['A_original']
        self.potentials={q['name']:self.p.solve(self.kernel,q) for q in self.queries}
        self.prepare()
        self.weights=pd.read_parquet(self.proc/'full_gene_weights.parquet')
        self.support=FrozenProgramSupport.from_frame(self.weights,self.nodes,strength=self.c['ranking']['additional_strength'])
        inputs=[ROOT/'configs/cardio_full_program.json',ROOT/self.c['plan'],Path(__file__),
            ROOT/'src/cardio_mechanism_system/full_program.py',ROOT/self.c['parent_seal'],self.proc/'full_gene_weights.parquet']
        inputs += [ROOT/self.c['mechanism']['HPO_pool']/(q['name']+'.parquet') for q in self.queries]
        record={'inputs':{str(p.resolve()):digest_file(p) for p in inputs},'settings':self.c,
            'outcomes_used_to_fit_or_tune':False,'all_source_outcomes_previously_exposed':True}
        # v1 is retained verbatim. v2 records the single-output Ridge shape repair,
        # which is outside the ranking and module calculations already executed.
        record['technical_revision']='single_output_Ridge_prediction_reshape_only_no_ranking_or_selection_change'
        record['original_protocol_sha256']=digest_file(self.out/'scientific_protocol.json')
        protocol=self.out/'scientific_protocol_v2.json'
        if protocol.exists():
            if json.loads(protocol.read_text(encoding='utf8'))!=record:raise ValueError('Frozen full-program inputs changed')
        else:save_json(protocol,record)

    def save(self,name: str,frame: pd.DataFrame) -> Path:
        path=self.proc/(name+'.parquet');path.parent.mkdir(parents=True,exist_ok=True)
        frame.to_parquet(path,index=False);return path

    def complete(self,name: str,files: list[Path],**extra) -> None:
        save_json(self.out/(name+'_complete.json'),{'status':'complete','outputs':{str(p.resolve()):digest_file(p) for p in files},**extra})

    def prepare(self) -> None:
        if check_receipt(self.out/'weights_complete.json'):return
        inputs={};weights=[];audits=[];counts=[]
        catalog=set(self.nodes.loc[self.nodes.node_type.eq('gene'),'node_id'].astype(str))
        parent=ROOT/self.c['parent_processed']
        for celltype in self.c['programs']['cell_types']:
            key=celltype.replace(' ','_')
            path=parent/f'programs/{key}/official/cnmf_tmp/official.gene_spectra_score.k_10.dt_0_5.df.npz'
            inputs[str(path.resolve())]=digest_file(path)
            z=np.load(path,allow_pickle=True)
            raw=pd.DataFrame(z['data'].T,index=z['columns'].astype(str),columns=[key+':K10:P'+str(x) for x in z['index']])
            positive,audit=positive_full_weights(raw,source='official_development_cNMF_gene_spectra_score_all_genes')
            audit['cell_type']=celltype;audit['in_graph']=audit.gene_id.isin(catalog)
            # Prior frozen reference uses canonical graph genes. Fail rather than silently renormalize exclusions.
            if not set(positive.gene_id)<=catalog:raise ValueError('Frozen reference contains unknown graph gene')
            positive['cell_type']=celltype
            weights.append(positive);audits.append(audit)
            counts.append({'cell_type':celltype,'input_program_gene_rows':len(audit),'positive_rows':len(positive),
                'excluded_nonpositive_rows':int((~audit.included).sum()),'unresolved_rows':int((~audit.in_graph).sum()),
                'unique_positive_genes':positive.gene_id.nunique(),'top100_gate':False})
        files=[self.save('full_gene_weights',pd.concat(weights,ignore_index=True)),
            self.save('full_gene_score_audit',pd.concat(audits,ignore_index=True)),self.save('weight_transformation_counts',pd.DataFrame(counts))]
        self.complete('weights',files,inputs=inputs)

    def method_scores(self,scores: np.ndarray,method: str) -> np.ndarray:
        return scores if method==METHODS[0] else self.support.apply(scores)[0]

    def found(self,scores: np.ndarray,graph: dict,method: str,seed: int | None=None) -> pd.DataFrame:
        enhanced=self.method_scores(scores,method)
        frame=partition_potentials(enhanced,graph,self.nodes,self.p.b['modules'],seed=self.c['seed'] if seed is None else seed)
        frame['module_signature']=frame.gene_ids.map(lambda g:member_signature(list(g)))
        frame['module_statistic']=module_statistic(frame,enhanced,self.nodes)
        return frame.sort_values(['module_statistic','module_id'],ascending=[False,True]).reset_index(drop=True)

    def candidates(self) -> None:
        if check_receipt(self.out/'candidates_complete.json'):return
        rows=[];rankings=[];scales=[];overlap=[];files=[]
        geneids=self.nodes.iloc[self.p.gix].node_id.astype(str).to_numpy()
        for q in self.queries:
            query=q['name'];v=self.potentials[query];enhanced,extra,diagnostics=self.support.apply(v)
            before=pd.read_parquet(ROOT/self.c['trait_data']/f'potentials/{query}/A_original.parquet').potential.to_numpy()
            if np.max(np.abs(before-v))>1e-12:raise ValueError('Original potential failed reproduction')
            scales.append({'query':query,'baseline_potential_max_error':float(np.max(np.abs(before-v))),**diagnostics})
            ranking=pd.DataFrame({'gene_id':geneids,'N0_original':v[self.p.gix],'N1_full_program_addition':enhanced[self.p.gix],
                'program_additional_support':extra,'full_program_supported':self.support.supported,'query':query})
            for method in METHODS:
                frame=self.found(v,self.original,method);frame['query']=query;frame['method']=method
                frame['module_key']=query+'|'+method+'|'+frame.module_id;rows.append(frame)
                order=np.lexsort((self.p.gix,-ranking[method].to_numpy(float)))
                rank=np.empty(len(order),int);rank[order]=np.arange(1,len(order)+1);ranking[method+'_rank']=rank
                files.append(self.save(f'potentials/{query}/{method}',pd.DataFrame({'node_index':self.nodes.node_index,
                    'potential':self.method_scores(v,method)})))
            rankings.append(ranking)
        modules=pd.concat(rows,ignore_index=True);ranking=pd.concat(rankings,ignore_index=True)
        for method in METHODS:
            for i,q1 in enumerate(self.queries):
                for q2 in self.queries[i+1:]:
                    g1=ranking.loc[ranking['query'].eq(q1['name'])].sort_values(method+'_rank').head(300)
                    g2=ranking.loc[ranking['query'].eq(q2['name'])].sort_values(method+'_rank').head(300)
                    a,b=set(g1.gene_id),set(g2.gene_id)
                    m1=set(modules.loc[modules['query'].eq(q1['name'])&modules.method.eq(method),'module_signature'])
                    m2=set(modules.loc[modules['query'].eq(q2['name'])&modules.method.eq(method),'module_signature'])
                    overlap.append({'method':method,'query1':q1['name'],'query2':q2['name'],'top300_gene_jaccard':len(a&b)/len(a|b),
                        'module_signature_jaccard':len(m1&m2)/len(m1|m2) if m1|m2 else None,
                        'different_members_is_not_validation':True})
        files +=[self.save('base_modules',modules),self.save('gene_rankings',ranking),self.save('scaling_audit',pd.DataFrame(scales)),
                 self.save('query_member_overlap',pd.DataFrame(overlap))]
        self.complete('candidates',files)
        LOGGER.info('full program candidates frozen supported=%d/%d',int(self.support.supported.sum()),len(geneids))

    def nulls(self) -> None:
        if check_receipt(self.out/'HPO_null_complete.json'):return
        base=pd.read_parquet(self.proc/'base_modules.parquet');files=[];all_rows=[]
        for q in self.queries:
            query=q['name'];pool=pd.read_parquet(ROOT/self.c['mechanism']['HPO_pool']/(query+'.parquet'))
            pool=pool.loc[pool.role.eq('evaluation')].reset_index(drop=True)
            if len(pool)!=199:raise ValueError('Expected 199 evaluation inputs')
            for start in range(0,len(pool),16):
                name=f'nulls/{query}_{start:03d}';path=self.proc/(name+'.parquet')
                if path.exists():frame=pd.read_parquet(path)
                else:
                    part=pool.iloc[start:start+16]
                    seeds=np.column_stack([self.p.vector({'hpo_ids':r.hpo_ids,'weights':r.weights}) for r in part.itertuples()])
                    scores,diag=batched_clamped(self.kernel,seeds,**self.p.b['diffusion']);records=[]
                    for j,row in enumerate(part.itertuples()):
                        for method in METHODS:
                            found=self.found(scores[:,j],self.original,method)
                            records.append({'query':query,'method':method,'draw':int(row.draw),'hpo_ids':list(row.hpo_ids),
                                'maximum_statistic':float(found.module_statistic.max()) if len(found) else 0.,'module_count':len(found),
                                'complete_selection_and_scaling_rerun':True,'maximum_equation_residual':diag['free_equation_max_residual']})
                    frame=pd.DataFrame(records);self.save(name,frame)
                files.append(path);all_rows.append(frame)
                if start%64==0:LOGGER.info('full selection HPO %s %d/199',query,min(start+16,199))
        controls=pd.concat(all_rows,ignore_index=True);registries=[];tests=[]
        for (query,method),group in base.groupby(['query','method'],sort=True):
            null=controls.loc[controls['query'].eq(query)&controls.method.eq(method),'maximum_statistic'].to_numpy()
            if len(null)!=199:raise ValueError('Incomplete null family')
            g=group.copy();g['HPO_maximum_FWER_p']=g.module_statistic.map(lambda x:(1+int((null>=x).sum()))/200)
            registries.append(g);tests.append({'query':query,'method':method,'module_count':len(g),
                'maximum_statistic':float(g.module_statistic.max()),'p_value':float(g.HPO_maximum_FWER_p.min()),'null_draws':199})
        test=pd.DataFrame(tests)
        if len(test)!=8:raise ValueError('Missing main hypotheses')
        test['q_value']=benjamini_hochberg(test.p_value)
        registry=pd.concat(registries,ignore_index=True);registry['HPO_module_q']=benjamini_hochberg(registry.HPO_maximum_FWER_p)
        registry=registry.merge(test[['query','method','q_value']].rename(columns={'q_value':'HPO_profile_q'}),on=['query','method'],validate='many_to_one')
        registry['passes_phenotype_gate']=registry.HPO_profile_q.le(.05)&registry.HPO_module_q.le(.05)
        self.complete('HPO_null',files+[self.save('HPO_nulls',controls),self.save('HPO_tests',test),self.save('tested_modules',registry)])

    def stability(self) -> None:
        if check_receipt(self.out/'stability_complete.json'):return
        base=pd.read_parquet(self.proc/'tested_modules.parquet');files=[];matches=[]
        settings={'graph_modes':['edge_noise','network_subsample'],'runs_per_mode':20,'random_seed_runs':10,
            'threshold_mode_mean_jaccard':.6,'core_frequency':.8,'minimum_core_genes':5}
        for mode,n,start in [('edge_noise',20,2000),('network_subsample',20,3000),('algorithm_seed',10,4000)]:
            for run in range(n):
                name=f'stability/{mode}_{run:02d}';path=self.proc/(name+'.parquet')
                if path.exists():found_all=pd.read_parquet(path)
                else:
                    if mode=='algorithm_seed':graph,kernel=self.original,self.kernel
                    else:
                        graph=paired_perturbations({'one':self.original},np.random.default_rng(self.c['seed']+start+run),mode=mode,
                            drop_fraction=self.p.b['stability']['drop_fraction'],noise_sigma=self.p.b['stability']['edge_noise_sigma'])['one']
                        kernel=harmonic_kernel(compose_transition_matrix(graph,self.p.b['relation_budget']))
                    parts=[]
                    for q in self.queries:
                        scores=self.potentials[q['name']] if mode=='algorithm_seed' else self.p.solve(kernel,q)
                        for method in METHODS:
                            f=self.found(scores,graph,method,self.c['seed']+run+1 if mode=='algorithm_seed' else None)
                            f['query']=q['name'];f['method']=method;parts.append(f)
                    found_all=pd.concat(parts,ignore_index=True);self.save(name,found_all)
                files.append(path)
                for (query,method),group in base.groupby(['query','method'],sort=True):
                    trial=found_all.loc[found_all['query'].eq(query)&found_all.method.eq(method)]
                    matches.extend({**r,'query':query,'method':method,'mode':mode,'run':run,'effective_perturbation':True} for r in match_trials(group,trial))
                if (run+1)%5==0:LOGGER.info('shared graph stability %s %d/%d',mode,run+1,n)
        match=pd.DataFrame(matches);summaries=[];frequencies=[]
        for (query,method),group in base.groupby(['query','method'],sort=True):
            selected=match.loc[match['query'].eq(query)&match.method.eq(method)]
            summary,freq=summarize_stability(group,selected,settings,method='weighted_leiden')
            summary['passes_computational_gates']=summary.passes_graph_and_seed_gate&summary.passes_phenotype_gate
            summary['validated_mechanism']=False;freq['query']=query;freq['method']=method
            summaries.append(summary);frequencies.append(freq)
        self.complete('stability',files+[self.save('all_modules',pd.concat(summaries,ignore_index=True)),self.save('stability_matches',match),
            self.save('module_membership_frequency',pd.concat(frequencies,ignore_index=True))])

    def explanations(self) -> None:
        if check_receipt(self.out/'explanations_complete.json'):return
        modules=pd.read_parquet(self.proc/'all_modules.parquet')
        hip=pd.read_parquet(ROOT/self.c['trait_data']/'hiphive_rankings.parquet')
        geneinfo=pd.read_parquet(ROOT/'data/processed/candidate_scope/candidate_scope_20261023/candidates.parquet').set_index('gene_id')
        genetic=pd.read_parquet(ROOT/self.c['parent_processed']/'organized/trait_locus_gene_fact.parquet')
        genetic=genetic.loc[genetic.included_as_gene_evidence]
        genetic=genetic.groupby(['trait','gene_id']).l2g_score.max()
        gi=self.nodes.loc[self.nodes.node_type.eq('gene')].set_index('node_id').node_index.to_dict()
        cards=[];paths=[];failures=[];deletions=[]
        for q in self.queries:
            query=q['name'];result=clamped_diffusion(self.original,self.p.vector(q),self.p.b['relation_budget'],**self.p.b['diffusion'])
            group=modules.loc[modules['query'].eq(query)&modules.passes_graph_and_seed_gate];targets=[]
            original=result.scores;enhanced,extra,_=self.support.apply(original)
            hp=hip.loc[hip['query'].eq(query)].set_index('gene_id')
            for row in group.itertuples():
                score=original if row.method==METHODS[0] else enhanced
                top=sorted(map(str,row.gene_ids),key=lambda g:(-score[gi[g]],int(g)))[:10]
                for gene in top:
                    gene_index=int(np.searchsorted(self.p.gix,gi[gene]))
                    cards.append({'module_key':row.module_key,'query':query,'method':row.method,'gene_id':gene,
                        'symbol':geneinfo.loc[gene,'gene_symbol'],'original_potential':float(original[gi[gene]]),
                        'program_additional_support':float(extra[gene_index]),'enhanced_potential':float(enhanced[gi[gene]]),
                        'HiPhive_score':float(hp.loc[gene,'score']) if gene in hp.index else None,
                        'HiPhive_scored':bool(hp.loc[gene,'scored']) if gene in hp.index else False,
                        'trait_L2G_max':float(genetic[(query,gene)]) if (query,gene) in genetic.index else None,
                        'L2G_is_independent_validation':False,'passes_phenotype_gate':row.passes_phenotype_gate,'validated_mechanism':False})
                targets+=top
            path,audit=current_paths(result,self.nodes,self.p.vector(q),sorted(set(targets),key=int),maximum_edges=6)
            for f in [path,audit]:f['query']=query
            paths.append(path);failures.append(audit)
            for method in METHODS:
                selected=group.loc[group.method.eq(method)]
                if len(selected):
                    d=clamped_node_contributions(result,self.original,self.nodes,self.p.vector(q),selected,
                        self.p.b['relation_budget'],self.p.b['diffusion'],maximum_nodes=3)
                    d['query']=query;d['method']=method;d['scope']='original_network_support_sensitivity_not_full_program_counterfactual_or_causality';deletions.append(d)
        self.complete('explanations',[self.save('node_cards',pd.DataFrame(cards)),self.save('actual_paths',pd.concat(paths,ignore_index=True)),
            self.save('path_exclusions',pd.concat(failures,ignore_index=True)),self.save('node_deletion_sensitivity',pd.concat(deletions,ignore_index=True) if deletions else pd.DataFrame())])

    def family_sensitivity(self) -> None:
        if check_receipt(self.out/'family_sensitivity_complete.json'):return
        catalog=pd.read_parquet(ROOT/'data/processed/candidate_scope/candidate_scope_20261023/candidates.parquet').set_index('gene_id')
        symbols=self.nodes.node_id.map(catalog.gene_symbol).fillna('')
        masks={'olfactory_receptors':symbols.str.match(r'^OR\d'),'ribosomal_RPL_RPS':symbols.str.match(r'^RP[LS]\d'),
            'mitochondrial_prefix':symbols.str.startswith('MT-')}
        rows=[];audit=[]
        for family,mask in masks.items():
            d=diags((~mask).to_numpy(float),format='csr');graph={name:(d@m@d).tocsr() for name,m in self.original.items()}
            for m in graph.values():m.eliminate_zeros()
            kernel=harmonic_kernel(compose_transition_matrix(graph,self.p.b['relation_budget']))
            audit.extend({'family':family,'gene_id':r.node_id,'symbol':str(symbols.iloc[r.node_index])} for r in self.nodes.loc[mask].itertuples())
            for q in self.queries:
                scores=self.p.solve(kernel,q)
                for method in METHODS:
                    found=self.found(scores,graph,method)
                    rows.append({'family':family,'query':q['name'],'method':method,'deleted_genes':int(mask.sum()),
                        'module_count':len(found),'maximum_statistic':float(found.module_statistic.max()) if len(found) else 0.,
                        'not_a_valid_LD_matched_random_null':True})
        self.complete('family_sensitivity',[self.save('family_deletion_sensitivity',pd.DataFrame(rows)),self.save('family_deletion_gene_audit',pd.DataFrame(audit))])


def main() -> None:
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s')
    with threadpool_limits(limits=2):
        r=FullProgram();r.candidates();r.nulls();r.stability();r.explanations();r.family_sensitivity()


if __name__=='__main__':main()
