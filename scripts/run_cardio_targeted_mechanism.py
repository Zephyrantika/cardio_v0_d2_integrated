"""Run source-budget, matched phenotype and official DOMINO development controls."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import igraph as ig
import leidenalg
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix,load_npz,save_npz,triu
import yaml

from cardio_mechanism_system.branch_modules import MODULE_COLUMNS,match_trials,summarize_stability
from cardio_mechanism_system.io import configure_logger
from cardio_mechanism_system.mechanism import perturb_relations
from cardio_mechanism_system.modular_pilot import digest_file,save_json
from cardio_mechanism_system.simplified import clamped_diffusion,partition_potentials,current_paths,clamped_node_contributions
from cardio_mechanism_system.source_compare import association_relations,harmonic_kernel,batched_clamped,ontology_closure
from cardio_mechanism_system.source_repair import aggregate_contributions
from cardio_mechanism_system.targeted_mechanism import limit_disease_contributions,matched_phenotype_pool,concentration_statistic,source_dependency
from phenotype_network_v0.graph.graph_builder import compose_transition_matrix


class Experiment:
    """A bounded new release with all graph and activity rules fixed before labels."""
    def __init__(self)->None:
        self.config=ROOT/'configs/cardio_targeted_optimization.json'
        self.c=json.loads(self.config.read_text(encoding='utf8'))
        self.mc=self.c['mechanism']
        self.b=yaml.safe_load((ROOT/self.c['baseline_config']).read_text(encoding='utf8'))
        self.br=yaml.safe_load((ROOT/self.c['branch_config']).read_text(encoding='utf8'))
        self.out,self.proc=[ROOT/self.c[k] for k in ['output','processed']]
        self.out.mkdir(parents=True,exist_ok=True);self.proc.mkdir(parents=True,exist_ok=True)
        self.logger=configure_logger()
        self.graph_dir=ROOT/self.b['graph_dir']
        self.names=['hpo_hpo','hpo_gene','gene_hpo','gene_gene','gene_pathway','pathway_gene','pathway_pathway']
        self.nodes=pd.read_parquet(self.graph_dir/'node_map.parquet')
        self.original={name:load_npz(self.graph_dir/f'A_{name}.npz').tocsr() for name in self.names}
        self.contributions=pd.read_parquet(ROOT/self.c['source_contributions'])
        self.settings={'graph_modes':['edge_noise','network_subsample'],'runs_per_mode':20,'random_seed_runs':10,
                       'threshold_mode_mean_jaccard':.6,'core_frequency':.8,'minimum_core_genes':5}
        self.freeze()

    def freeze(self)->None:
        """Fix rules and code before graph comparison and external label access."""
        paths=[self.config,Path(__file__),ROOT/'src/cardio_mechanism_system/targeted_mechanism.py',
            ROOT/'scripts/workers/cardio_targeted_domino.py',ROOT/self.c['baseline_config'],ROOT/self.c['branch_config'],
            ROOT/self.c['source_contributions'],ROOT/'data/raw/hpo/hp.obo',ROOT/self.c['private_gateway'],Path(self.c['draft']),
            self.graph_dir/'node_map.parquet',ROOT/self.c['external']/'domino_receipt.json']
        paths += [self.graph_dir/f'A_{r}.npz' for r in self.names]
        paths += [p for p in (ROOT/self.c['external']/'DOMINO-master/src').rglob('*.py')]
        paths += [p for p in (ROOT/self.c['external']/'runtime').rglob('*') if p.is_file() and p.suffix in {'.py','.pyd'}]
        inputs={str(p.resolve()):digest_file(p) for p in paths}
        protocol=self.out/'mechanism_protocol.json'
        if protocol.exists():
            if json.loads(protocol.read_text(encoding='utf8'))['inputs']!=inputs:
                raise ValueError('Mechanism protocol input changed')
        else:
            save_json(protocol,{'created_utc':datetime.now(timezone.utc).isoformat(),'inputs':inputs,'config':self.c,
                'knowledge_graph_is_undirected_for_harmonic_extension':True,
                'knowledge_disease_caps_are_not_independent_study_balancing':True,
                'networkx_scope':'official_DOMINO_only_small_300_gene_candidate_subgraphs_user_requested',
                'gene_projection_Leiden_weights':'sqrt((1+active_u)*(1+active_v));unweighted_PPI_topology_same_as_DOMINO',
                'DOMINO_stability':'20_gene_network_subsamples_and10_algorithm_seeds;edge_weight_noise_not_applicable_to_binary_topology',
                'DOMINO_empty_or_error_is_reported_not_replaced_with_Leiden':True,
                'gene_comparison_not_same_search_space_as_heterogeneous_gene_pathway_Leiden':True,
                'external_outcomes_previously_exposed':True,'model_selection_from_external_labels':False})

    def save(self,name:str,frame:pd.DataFrame)->None:
        path=self.proc/(name+'.parquet');path.parent.mkdir(parents=True,exist_ok=True)
        frame.to_parquet(path,index=False)

    def seed(self,hpo:str)->np.ndarray:
        ix=self.nodes.loc[self.nodes.node_id.eq(hpo),'node_index']
        if len(ix)!=1:raise ValueError('Invalid phenotype anchor')
        vector=np.zeros(len(self.nodes));vector[int(ix.iloc[0])]=1
        return vector

    def graphs(self)->dict[str,dict]:
        """Reweight only existing HPO-gene relations; preserve all other edges."""
        changed,budget=limit_disease_contributions(self.contributions)
        self.changed=changed
        self.save('mechanism/disease_budget_audit',budget)
        self.save('mechanism/changed_contributions',changed)
        _,original_audit=aggregate_contributions(self.contributions,.99)
        self.fixed_cap=original_audit['clip_cap']
        edges,audit=aggregate_contributions(changed,.99,fixed_cap=self.fixed_cap)
        self.save('mechanism/limited_hpo_gene_edges',edges)
        hg,gh=association_relations(self.nodes,edges)
        limited=dict(self.original,hpo_gene=hg,gene_hpo=gh)
        save_json(self.out/'source_budget_summary.json',{'input_contributions':len(self.contributions),
            'output_contributions':len(changed),'reduced_rows':int(changed.factor.lt(1).sum()),
            'single_source_HPOs_unchanged':int(budget.loc[budget.single_disease_source,'hpo_id'].nunique()),
            'limited_edges':audit,'source_independence_claimed':False})
        return {'original':self.original,'disease_limited':limited}

    def base_and_stability(self,graphs:dict)->None:
        """Use paired graph disturbances and the historical graph/seed gates."""
        summaries=[]
        for arm,relations in graphs.items():
            for branch in self.br['branches']:
                name=branch['branch'];folder=self.proc/'mechanism'/arm/name
                folder.mkdir(parents=True,exist_ok=True)
                result=clamped_diffusion(relations,self.seed(branch['hpo_id']),self.b['relation_budget'],**self.b['diffusion'])
                self.save(f'mechanism/{arm}/{name}/potentials',pd.DataFrame({'node_index':self.nodes.node_index,'potential':result.scores}))
                save_json(folder/'diffusion.json',result.diagnostics)
                base=partition_potentials(result.scores,relations,self.nodes,self.mc['modules'],seed=self.c['seed'])
                self.save(f'mechanism/{arm}/{name}/base_modules',base)
                records=[]
                for mode,total in [('edge_noise',20),('network_subsample',20),('algorithm_seed',10)]:
                    for run in range(total):
                        cache=folder/f'trial_{mode}_{run:02}.parquet'
                        if cache.exists():trial=pd.read_parquet(cache)
                        else:
                            rng=np.random.default_rng(self.c['seed']+run+{'edge_noise':1000,'network_subsample':2000,'algorithm_seed':3000}[mode])
                            if mode=='algorithm_seed':
                                trial=partition_potentials(result.scores,relations,self.nodes,self.mc['modules'],seed=self.c['seed']+run+1)
                            else:
                                changed=perturb_relations(relations,rng,mode=mode,drop_fraction=.15,noise_sigma=.10)
                                trial_result=clamped_diffusion(changed,self.seed(branch['hpo_id']),self.b['relation_budget'],**self.b['diffusion'])
                                trial=partition_potentials(trial_result.scores,changed,self.nodes,self.mc['modules'],seed=self.c['seed'])
                            trial.to_parquet(cache,index=False)
                        records.extend({**r,'mode':mode,'run':run,'effective_perturbation':True} for r in match_trials(base,trial))
                matches=pd.DataFrame(records,columns=['module_id','matched_gene_jaccard','matched_module_id','matched_gene_ids','primary_gene_jaccard','mode','run','effective_perturbation'])
                summary,frequency=summarize_stability(base,matches,self.settings,method='weighted_leiden')
                for frame in [summary,matches,frequency]:frame['graph_arm']=arm;frame['branch']=name
                self.save(f'mechanism/{arm}/{name}/matches',matches)
                self.save(f'mechanism/{arm}/{name}/membership_frequency',frequency)
                summary['method']='heterogeneous_Leiden'
                summaries.append(summary)
                self.logger.info(json.dumps({'event':'mechanism_stability_complete','graph':arm,'branch':name,'modules':len(summary),'passes':int(summary.passes_graph_and_seed_gate.sum())}))
        self.all_modules=pd.concat(summaries,ignore_index=True)
        self.save('mechanism/heterogeneous_modules',self.all_modules)

    def excluded_hpo(self,query:str)->set[str]:
        """Exclude ancestors and descendants using directed original ontology edges."""
        rows=[];child=None;obsolete=False
        for line in (ROOT/'data/raw/hpo/hp.obo').read_text(encoding='utf8').splitlines():
            if line=='[Term]':child=None;obsolete=False
            elif line.startswith('id: HP:'):child=line[4:]
            elif line=='is_obsolete: true':obsolete=True
            elif line.startswith('is_a: HP:') and child and not obsolete:rows.append({'child':child,'parent':line[6:].split()[0]})
        return ontology_closure({query},pd.DataFrame(rows))|{b['hpo_id'] for b in self.br['branches']}

    def phenotype_null(self,graphs:dict)->None:
        """Compare a fixed concentration statistic to degree-matched HPO controls."""
        rows=[];gene_ix=self.nodes.loc[self.nodes.node_type.eq('gene'),'node_index'].to_numpy(int)
        for arm,relations in graphs.items():
            kernel=harmonic_kernel(compose_transition_matrix(relations,self.b['relation_budget']))
            for branch in self.br['branches']:
                name=branch['branch'];query=branch['hpo_id']
                pool=matched_phenotype_pool(self.nodes,self.original,query,self.excluded_hpo(query))
                if len(pool)<99:raise ValueError('Insufficient predeclared matched null pool')
                chosen=pool.sample(n=99,replace=False,random_state=self.c['seed']).copy()
                chosen['query_hpo']=query;chosen['graph_arm']=arm;chosen['branch']=name
                self.save(f'mechanism/{arm}/{name}/matched_null_pool',chosen)
                true=pd.read_parquet(self.proc/f'mechanism/{arm}/{name}/potentials.parquet').potential.to_numpy()
                observed=concentration_statistic(true,gene_ix)
                draws=[]
                for start in range(0,len(chosen),12):
                    block=chosen.iloc[start:start+12]
                    seeds=np.zeros((len(self.nodes),len(block)))
                    seeds[block.node_index.to_numpy(int),np.arange(len(block))]=1
                    scores,_=batched_clamped(kernel,seeds,**self.b['diffusion'])
                    draws.extend(concentration_statistic(scores[:,i],gene_ix) for i in range(len(block)))
                chosen['top300_concentration']=draws
                self.save(f'mechanism/{arm}/{name}/matched_null_results',chosen)
                p=(1+np.sum(np.asarray(draws)>=observed))/(len(draws)+1)
                rows.append({'graph_arm':arm,'branch':name,'query_hpo':query,'statistic':'top300_gene_concentration',
                    'observed':observed,'null_mean':float(np.mean(draws)),'null_draws':len(draws),'empirical_p':float(p),
                    'scope':'network_localization_specificity_only_not_biological_accuracy'})
                self.logger.info(json.dumps({'event':'matched_null_complete','graph':arm,'branch':name,'p':float(p)}))
        from cardio_mechanism_system.mechanism_cohorts import benjamini_hochberg
        frame=pd.DataFrame(rows);frame['q_value']=benjamini_hochberg(frame.empirical_p)
        self.save('mechanism/phenotype_specificity',frame)

    def gene_modules(self,genes:list[str],edges:list[list[str]],active:list[str],seed:int,scores:np.ndarray)->pd.DataFrame:
        """Leiden on exactly the DOMINO gene topology, using binary activity weights."""
        index={g:i for i,g in enumerate(genes)};active_set=set(active)
        graph=ig.Graph(n=len(genes),edges=[(index[a],index[b]) for a,b in edges],directed=False)
        weights=[float(np.sqrt((1+(a in active_set))*(1+(b in active_set)))) for a,b in edges]
        partition=leidenalg.find_partition(graph,leidenalg.RBConfigurationVertexPartition,weights=weights,seed=seed,resolution_parameter=1.) if edges else [[i] for i in range(len(genes))]
        return self.wrap_modules([[genes[i] for i in group] for group in partition],scores)

    def wrap_modules(self,groups:list[list[str]],scores:np.ndarray)->pd.DataFrame:
        index=self.nodes.loc[self.nodes.node_type.eq('gene')].set_index('node_id').node_index
        rows=[]
        for group in groups:
            if not 5<=len(group)<=150:continue
            ix=sorted(index.loc[group].tolist());mass=float(scores[ix].sum()/scores.sum())
            rows.append({'node_indices':ix,'gene_ids':sorted(group,key=int),'pathway_ids':[],'gene_count':len(group),
                         'signal_mass':mass,'uniform_occupancy_ratio':mass/(len(ix)/len(self.nodes))})
        rows.sort(key=lambda r:(-r['signal_mass'],tuple(map(int,r['gene_ids']))))
        for i,row in enumerate(rows):row['module_id']=f'M{i+1:03d}'
        return pd.DataFrame(rows,columns=MODULE_COLUMNS)

    def domino_call(self,genes:list[str],edges:list[list[str]],active:list[str],folder:Path,seed:int,scores:np.ndarray)->pd.DataFrame:
        folder.mkdir(parents=True,exist_ok=True)
        job={'genes':genes,'edges':edges,'active':active,'folder':str(folder.resolve()),'seed':seed}
        job_path=folder/'job.json';save_json(job_path,job)
        result_path=folder/'domino_result.json'
        if not result_path.exists():
            with (folder/'worker.log').open('w',encoding='utf8') as stream:
                result=subprocess.run([str(ROOT/'.venv/python.exe'),'-X','utf8',str(ROOT/'scripts/workers/cardio_targeted_domino.py'),'--job',str(job_path)],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,timeout=120,env=dict(os.environ,PYTHONHASHSEED=str(seed),PYTHONUTF8='1'))
            if result.returncode:raise RuntimeError('Official DOMINO worker failed: '+str(folder))
        outcome=json.loads(result_path.read_text(encoding='utf8'))
        if outcome['status']!='complete':raise ValueError('DOMINO error must not become an empty successful result')
        return self.wrap_modules(outcome['modules'],scores)

    def domino_comparison(self)->None:
        """Compare methods on only small candidate gene graphs, preserving native rules."""
        all_rows=[];audit=[]
        gene_map=self.nodes.loc[self.nodes.node_type.eq('gene')].set_index('node_id').node_index
        for branch in self.br['branches']:
            name=branch['branch'];folder=self.proc/'domino'/name;folder.mkdir(parents=True,exist_ok=True)
            scores=pd.read_parquet(self.proc/f'mechanism/original/{name}/potentials.parquet').potential.to_numpy()
            order=sorted(gene_map.index,key=lambda g:(-scores[gene_map[g]],int(g)))[:300]
            genes=sorted(order,key=int);active=order[:30]
            sub=triu(self.original['gene_gene'][gene_map.loc[genes].to_numpy(int)][:,gene_map.loc[genes].to_numpy(int)],k=1).tocoo()
            edges=[[genes[i],genes[j]] for i,j in zip(sub.row,sub.col)]
            dbase=self.domino_call(genes,edges,active,folder/'base',self.c['seed'],scores)
            lbase=self.gene_modules(genes,edges,active,self.c['seed'],scores)
            for method,base in [('DOMINO',dbase),('gene_Leiden',lbase)]:
                matches=[]
                for mode,total in [('network_subsample',20),('algorithm_seed',10)]:
                    for run in range(total):
                        rng=np.random.default_rng(self.c['seed']+2000+run)
                        altered=[e for e,keep in zip(edges,rng.random(len(edges))>=.15) if keep] if mode=='network_subsample' else edges
                        seed=self.c['seed']+run+1 if mode=='algorithm_seed' else self.c['seed']
                        if method=='DOMINO':
                            trial=self.domino_call(genes,altered,active,folder/f'{mode}_{run:02}',seed,scores) if len(base) else dbase
                        else:trial=self.gene_modules(genes,altered,active,seed,scores)
                        matches.extend({**r,'mode':mode,'run':run,'effective_perturbation':True} for r in match_trials(base,trial))
                table=pd.DataFrame(matches,columns=['module_id','matched_gene_jaccard','matched_module_id','matched_gene_ids','primary_gene_jaccard','mode','run','effective_perturbation'])
                settings=dict(self.settings,graph_modes=['network_subsample'])
                summary,freq=summarize_stability(base,table,settings,method='weighted_leiden')
                summary['graph_arm']='original_gene_projection';summary['branch']=name;summary['method']=method
                self.save(f'domino/{name}/{method}_modules',summary);self.save(f'domino/{name}/{method}_matches',table)
                all_rows.append(summary)
                audit.append({'branch':name,'method':method,'candidate_genes':len(genes),'edges':len(edges),'active_genes':len(active),
                    'output_modules':len(summary),'passes_topology_seed_gate':int(summary.passes_graph_and_seed_gate.sum()),
                    'edge_weight_noise_evaluable':False,'gene_pathway_graph_comparison_equivalent':False})
            self.logger.info(json.dumps({'event':'DOMINO_comparison_complete','branch':name,'domino_modules':len(dbase),'leiden_modules':len(lbase)}))
        frame=pd.concat(all_rows,ignore_index=True)
        self.save('domino/all_modules',frame);self.save('domino/comparison_summary',pd.DataFrame(audit))
        self.all_modules=pd.concat([self.all_modules,frame],ignore_index=True)

    def dependencies_and_paths(self,graphs:dict)->None:
        """Keep source support, ranking and actual paths linked to each graph arm."""
        rows=[]
        for arm,relations in graphs.items():
            contributions=self.contributions if arm=='original' else self.changed
            for branch in self.br['branches']:
                name=branch['branch'];hpo=branch['hpo_id']
                modules=self.all_modules.loc[self.all_modules.graph_arm.eq(arm)&self.all_modules.branch.eq(name)]
                for row in modules.itertuples(index=False):
                    rows.append({'graph_arm':arm,'branch':name,'module_id':row.module_id,'method':row.method,
                        'passes_graph_and_seed_gate':row.passes_graph_and_seed_gate,
                        **source_dependency(set(map(str,row.gene_ids)),hpo,contributions)})
                vector=self.seed(hpo)
                result=clamped_diffusion(relations,vector,self.b['relation_budget'],**self.b['diffusion'])
                genes=self.nodes.loc[self.nodes.node_type.eq('gene'),['node_id','node_index']].copy()
                genes['score']=result.scores[genes.node_index.to_numpy(int)]
                genes=genes.sort_values(['score','node_index'],ascending=[False,True])
                self.save(f'mechanism/{arm}/{name}/gene_ranking',genes)
                paths,unresolved=current_paths(result,self.nodes,vector,genes.head(10).node_id.tolist())
                self.save(f'mechanism/{arm}/{name}/explanation_paths',paths)
                self.save(f'mechanism/{arm}/{name}/path_failures',unresolved)
                accepted=modules.loc[modules.passes_graph_and_seed_gate]
                contributions_nodes=clamped_node_contributions(result,relations,self.nodes,vector,accepted,self.b['relation_budget'],self.b['diffusion'],maximum_nodes=5)
                self.save(f'mechanism/{arm}/{name}/key_node_contributions',contributions_nodes)
        self.save('mechanism/module_source_dependency',pd.DataFrame(rows))
        self.save('mechanism/all_module_registry',self.all_modules)
        members=[]
        for row in self.all_modules.itertuples(index=False):
            analysis=f'{row.graph_arm}|{row.method}|{row.branch}|{row.module_id}'
            for gene in row.gene_ids:
                members.append({'branch':analysis,'module_id':row.module_id,'gene_id':str(gene),
                    'passes_graph_and_seed_gate':row.passes_graph_and_seed_gate,'original_branch':row.branch,
                    'method':row.method,'graph_arm':row.graph_arm,'analysis_id':analysis})
        self.save('mechanism/module_membership_for_external',pd.DataFrame(members))

    def run(self)->None:
        graphs=self.graphs()
        self.base_and_stability(graphs)
        self.phenotype_null(graphs)
        self.domino_comparison()
        self.dependencies_and_paths(graphs)
        files=[p for folder in ['mechanism','domino'] for p in (self.proc/folder).rglob('*') if p.is_file()]
        save_json(self.out/'mechanism_complete.json',{'status':'complete','outputs':{str(p.resolve()):digest_file(p) for p in files}})


if __name__=='__main__':
    Experiment().run()
