"""Run original DOMINO on small gene subgraphs using a Windows serial adapter."""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout, redirect_stderr
import io
import json
from pathlib import Path
import random
import sys
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[2]
C=json.loads((ROOT/'configs/cardio_targeted_optimization.json').read_text(encoding='utf8'))
EXT=ROOT/C['external']
sys.path.insert(0,str(EXT/'runtime'))
sys.path.insert(0,str(EXT/'DOMINO-master'))

import numpy as np
import networkx as nx
from src.core import domino
from src.core.preprocess_slices import create_slices,read_preprocessed_slices


class SerialPool:
    """Keep official module globals in one process, equivalent to Linux fork state."""
    def __init__(self,*args:object,**kwargs:object)->None: pass
    def map(self,function:object,items:list)->list: return list(map(function,items))
    def close(self)->None: pass


def run_job(job:dict)->dict:
    """Use the official core unchanged, recording all returned and excluded modules."""
    folder=Path(job['folder']);folder.mkdir(parents=True,exist_ok=True)
    result_path=folder/'domino_result.json'
    if result_path.exists(): return json.loads(result_path.read_text(encoding='utf8'))
    random.seed(job['seed']);np.random.seed(job['seed'])
    # DOMINO's original multiprocessing relies on fork-inherited globals.
    domino.multiprocessing=SimpleNamespace(Pool=SerialPool)
    domino.constants.N_OF_THREADS=1;domino.constants.USE_CACHE=False
    graph=nx.Graph()
    graph.add_nodes_from(sorted(job['genes']))
    graph.add_edges_from([tuple(edge) for edge in job['edges']])
    nx.set_node_attributes(graph,0,'score')
    network=folder/'network.edgelist'
    nx.write_edgelist(graph,network,data=False)
    # Preserve isolates omitted by the original edgelist reader in build_network.
    domino.build_network=lambda _:graph.copy()
    active=folder/'active_genes.txt'
    active.write_text('\n'.join(job['active'])+'\n',encoding='utf8')
    slices=folder/'slices.txt'
    stream=io.StringIO()
    try:
        with redirect_stdout(stream),redirect_stderr(stream):
            if graph.number_of_edges()==0:
                modules=[];reason='no_gene_interaction_edges'
            else:
                create_slices(str(network),str(slices),resolution=.15)
                if not read_preprocessed_slices(str(slices)):
                    modules=[];reason='no_official_slices_of_minimum_size10'
                else:
                    modules=domino.main(str(active),str(network),str(slices),slice_threshold=.3,module_threshold=.05)
                    reason='official_core_completed'
        result={'status':'complete','reason':reason,'modules':[sorted(map(str,m.nodes),key=int) for m in modules],
                'input_genes':len(job['genes']),'input_edges':len(job['edges']),'active_genes':len(job['active']),
                'adapter':'serial_pool_preserves_globals;explicit_graph_preserves_isolates;unchanged_official_core',
                'weights_used':False,'labels_used':False,'seed':job['seed']}
    except Exception as exc:
        result={'status':'error','error':repr(exc),'modules':[],'input_genes':len(job['genes'])}
    (folder/'official_stdout.log').write_text(stream.getvalue(),encoding='utf8')
    result_path.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    return result


def main()->None:
    parser=argparse.ArgumentParser();parser.add_argument('--job',required=True)
    args=parser.parse_args()
    result=run_job(json.loads(Path(args.job).read_text(encoding='utf8')))
    print(json.dumps({'status':result['status'],'modules':len(result['modules'])}))
    if result['status']=='error': raise RuntimeError(result['error'])


if __name__=='__main__': main()
