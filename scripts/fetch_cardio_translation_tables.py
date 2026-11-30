"""Acquire three bounded primary supplements through lawful public endpoints."""
from __future__ import annotations
import json
from pathlib import Path
from fetch_cardio_functional_sources import acquire
from cardio_mechanism_system.io import file_hash, write_json
ROOT=Path(__file__).resolve().parents[1]

def main() -> None:
    c=json.loads((ROOT/'configs/cardio_public_translation.json').read_text(encoding='utf-8'))
    raw,out=ROOT/c['raw'],ROOT/c['output']
    rules=ROOT/'configs/cardio_translation_endpoints.json'; frozen=out/'endpoint_protocol.json'
    if not frozen.exists(): write_json(frozen,{'path':str(rules.relative_to(ROOT)), 'sha256':file_hash(rules),'rules':json.loads(rules.read_text(encoding='utf-8')),'new_gene_outcome_tables_read_before_freeze':False})
    elif json.loads(frozen.read_text(encoding='utf-8'))['sha256']!=file_hash(rules): raise ValueError('Endpoint rules changed')
    rows=[]
    targets=[('hamilton_table_S2.xlsx','https://ars.els-cdn.com/content/image/1-s2.0-S2666979X23000708-mmc3.xlsx'),
        ('kraehling_primary.xlsx','https://media.springernature.com/original/springer-static/esm/art%3A10.1038%2Fncomms13516/MediaObjects/41467_2016_BFncomms13516_MOESM1549_ESM.xlsx')]
    for name,url in targets:
        record={'name':name,'url':url}
        try: record['receipt']=acquire(raw/name,url);record['status']='acquired'
        except Exception as exc: record.update(status='access_failed',error=str(exc))
        rows.append(record)
    write_json(out/'table_acquisition.json',rows)

if __name__=='__main__':main()
