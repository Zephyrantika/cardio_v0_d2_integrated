"""Recompute official human HiPhive for the actual four phenotype queries."""
from __future__ import annotations

from datetime import datetime, timezone
import io
import json
import logging
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
os.environ['PATH'] = os.pathsep.join(str(ROOT / p) for p in
    ['.venv/Library/bin', '.venv/Scripts', '.venv']) + os.pathsep + os.environ.get('PATH', '')
sys.path.insert(0, str(ROOT / 'src'))
import pandas as pd
import yaml
from cardio_mechanism_system.modular_pilot import digest_file, save_json
from cardio_mechanism_system.query import normalize_query
from cardio_mechanism_system.ranking import live_hiphive

LOGGER = logging.getLogger(__name__)


def available() -> bool:
    try:
        with socket.create_connection(('127.0.0.1', 8085), timeout=2):
            return True
    except OSError:
        return False


def main() -> None:
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    c = json.loads((ROOT / 'configs/cardio_trait_cells.json').read_text(encoding='utf8'))
    b = yaml.safe_load((ROOT / c['baseline_config']).read_text(encoding='utf8'))
    proc, out = ROOT / c['processed'], ROOT / c['output']
    receipt = out / 'hiphive_complete.json'
    if receipt.exists():
        for name, sha in json.loads(receipt.read_text(encoding='utf8'))['outputs'].items():
            if digest_file(Path(name)) != sha:
                raise ValueError('Changed HiPhive output: ' + name)
        return
    resource = Path('D:/projects/CardioMechanism_Model-main-fixed/.cache/comparators')
    jar = resource / 'exomiser-rest-prioritiser-15.1.0.jar'
    java = resource / 'java/zulu21.44.17-ca-jre21.0.8-win_x64/bin/java.exe'
    phenotype = resource / 'exomiser-data/2512_phenotype/2512_phenotype.mv.db'
    hp = resource / 'exomiser-data/2512_phenotype/hp.obo'
    sources = [Path(__file__), ROOT / 'src/cardio_mechanism_system/ranking.py',
        ROOT / 'src/cardio_mechanism_system/query.py', jar, phenotype, hp,
        ROOT / b['candidate_file'], ROOT / b['hpo_nodes'], ROOT / b['graph_dir'] / 'node_map.parquet']
    protocol = out / 'hiphive_protocol.json'
    inputs = {str(p.resolve()): digest_file(p) for p in sources}
    if protocol.exists() and json.loads(protocol.read_text(encoding='utf8'))['inputs'] != inputs:
        raise ValueError('Changed HiPhive source contract')
    if not protocol.exists():
        save_json(protocol, {'inputs': inputs, 'queries': c['queries'], 'prioritiserParams': 'human',
            'created_utc': datetime.now(timezone.utc).isoformat(), 'historical_CAD_scores_reused': False})
    owned, streams = None, []
    try:
        if not available():
            streams = [(out / ('hiphive_managed.' + name + '.log')).open('w', encoding='utf8')
                       for name in ['stdout', 'stderr']]
            args = [str(java), '-Xmx2g', '-Djdk.net.unixdomain.tmpdir=D:/__codex_unix_socket_unavailable__',
                '-jar', str(jar), '--server.address=127.0.0.1', '--server.port=8085',
                '--exomiser.data-directory=' + str(resource / 'exomiser-data'),
                '--exomiser.phenotype.data-version=2512', '--exomiser.phenotype.random-walk-preload=false']
            owned = subprocess.Popen(args, cwd=ROOT, stdout=streams[0], stderr=streams[1],
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
            for _ in range(60):
                if available(): break
                if owned.poll() is not None: raise RuntimeError('HiPhive server exited; inspect managed log')
                time.sleep(1)
            else: raise TimeoutError('HiPhive service did not start')
        nodes = pd.read_parquet(ROOT / b['graph_dir'] / 'node_map.parquet')
        hpo = pd.read_parquet(ROOT / b['hpo_nodes'])
        candidates = pd.read_parquet(ROOT / b['candidate_file']).gene_id.astype(str).tolist()
        config = dict(b['ranking'], prioritiser_params='human')
        paths, rankings, audits, provenance = [], [], [], []
        for q in c['queries']:
            payload = {'query_id': q['name'], 'fold': 0, 'phenotypes': [
                {'id': h, 'weight': w, 'source': 'frozen_trait_cells_protocol'}
                for h, w in zip(q['hpo_ids'], q['weights'], strict=True)]}
            query, audit, qc = normalize_query(payload, hpo, nodes)
            if set(query.hpo_ids) != set(q['hpo_ids']): raise ValueError('Current HPO normalization mismatch')
            raw = proc / 'hiphive' / (q['name'] + '_official_response.json')
            raw.parent.mkdir(parents=True, exist_ok=True)
            def capture(request, timeout):
                if raw.exists():
                    return io.BytesIO(raw.read_bytes())
                with urlopen(request, timeout=timeout) as response:
                    content = response.read()
                # The request contract is frozen above; persist the exact official response.
                raw.write_bytes(content)
                return io.BytesIO(content)
            ranking, tool_audit, meta = live_hiphive(query, candidates, config, opener=capture)
            if set(meta['returned_hpo_ids']) != set(query.hpo_ids):
                raise ValueError('Official HiPhive did not accept every current query term')
            ranking['query'] = q['name']; rankings.append(ranking)
            audit = pd.concat([audit, tool_audit], ignore_index=True)
            audit['query'] = q['name']; audits.append(audit)
            provenance.append({'query': q['name'], 'hpo_ids': list(query.hpo_ids),
                'normalization': qc, 'prioritiserParams': 'human', 'metadata': meta})
            paths.append(raw)
            LOGGER.info('official HiPhive completed %s; %d/%d mapped', q['name'], ranking.scored.sum(), len(ranking))
        for name, frame in [('hiphive_rankings', pd.concat(rankings, ignore_index=True)),
                             ('hiphive_identifier_audit', pd.concat(audits, ignore_index=True))]:
            dest = proc / (name + '.parquet'); frame.to_parquet(dest, index=False); paths.append(dest)
        save_json(out / 'hiphive_current_query_provenance.json', {'queries': provenance,
            'source': 'official_local_Exomiser_15.1.0_phenotype_2512_human_only',
            'is_independent_validation': False, 'joint_query_weights_used_by_HiPhive': False})
        paths.append(out / 'hiphive_current_query_provenance.json')
        save_json(receipt, {'outputs': {str(p.resolve()): digest_file(p) for p in paths}})
    finally:
        if owned is not None:
            owned.terminate(); owned.wait(timeout=30)
        for stream in streams: stream.close()


if __name__ == '__main__': main()
