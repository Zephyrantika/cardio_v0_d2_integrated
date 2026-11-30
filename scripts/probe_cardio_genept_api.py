"""At most one bounded public-text embedding probe against configured API.

The model here is a connectivity probe, not a substitute for the fixed ada-002
features used by the pilot. No clinical input is accepted by this script.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

from cardio_mechanism_system.io import configure_logger, write_json

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    config = json.loads((ROOT/'configs/cardio_genept_pilot.json').read_text(encoding='utf-8'))
    output = ROOT/config['output']
    output.mkdir(parents=True, exist_ok=True)
    receipt = output/'api_smoke_receipt.json'
    logger = configure_logger()
    if receipt.exists():
        old = json.loads(receipt.read_text(encoding='utf-8'))
        logger.info('stage=genept_api status=previous_attempt_preserved result=%s', old['status'])
        return
    key = os.environ.get('OPENAI_API_KEY')
    base = os.environ.get('OPENAI_BASE_URL', 'https://api.openai.com/v1').rstrip('/')
    endpoint = base+'/embeddings'
    parts = urlsplit(endpoint)
    result = {'utc': datetime.now(timezone.utc).isoformat(), 'model': config['api_smoke']['model'],
              'configured_endpoint_used': True, 'private_data_sent': False,
              'response_body_recorded': False, 'key_recorded': False,
              'genept_pilot_model_weights_changed': False}
    if not key:
        result['status'] = 'missing_key'
        write_json(receipt, result)
        return
    if parts.scheme != 'https' or parts.username or parts.password or parts.query or parts.fragment:
        raise ValueError('Configured API requires HTTPS without URL credentials, query or fragment')
    candidates = pd.read_parquet(ROOT/config['candidates'])
    symbols = ['LDLR', 'PCSK9', 'APOB'][:config['api_smoke']['maximum_public_gene_texts']]
    texts = []
    for symbol in symbols:
        rows = candidates.loc[candidates.gene_symbol.eq(symbol)]
        if len(rows) != 1:
            raise ValueError('Public probe gene must resolve uniquely')
        texts.append(symbol+': '+str(rows.iloc[0].description))
    if sum(map(len, texts)) > config['api_smoke']['maximum_total_input_characters']:
        raise ValueError('Public probe exceeded fixed input bound')
    result['public_symbols'] = symbols
    result['input_characters'] = sum(map(len, texts))
    payload = json.dumps({'model': result['model'], 'input': texts, 'dimensions': 256}).encode('utf-8')
    request = Request(endpoint, data=payload, headers={'Authorization': 'Bearer '+key,
                      'Content-Type': 'application/json'}, method='POST')
    try:
        with urlopen(request, timeout=45) as response:
            body = response.read(2*1024*1024+1)
            result['http_status'] = response.status
        if len(body) > 2*1024*1024:
            raise ValueError('Unexpected response size')
        data = json.loads(body)['data']
        if sorted(item['index'] for item in data) != list(range(len(texts))):
            raise ValueError('Embedding response count or index mismatch')
        vectors = np.asarray([item['embedding'] for item in sorted(data, key=lambda x: x['index'])], dtype=float)
        if vectors.shape != (len(texts), 256) or not np.isfinite(vectors).all():
            raise ValueError('Embedding response shape or values invalid')
        np.savez_compressed(output/'api_public_probe_embeddings.npz', symbols=np.asarray(symbols), embeddings=vectors)
        result.update(status='success', shape=list(vectors.shape))
    except HTTPError as error:
        result.update(status='http_error', http_status=error.code)
    except (URLError, TimeoutError, OSError, ValueError, KeyError, TypeError) as error:
        result.update(status='request_or_schema_error', error_type=type(error).__name__)
    write_json(receipt, result)
    logger.info('stage=genept_api status=%s', result['status'])


if __name__ == '__main__':
    main()
