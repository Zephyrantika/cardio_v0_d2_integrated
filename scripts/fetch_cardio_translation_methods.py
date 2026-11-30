"""Acquire bounded OA methods and metadata without gene outcome tables."""
from __future__ import annotations
import json
from pathlib import Path
from urllib.parse import urlencode
import xml.etree.ElementTree as ET
from fetch_cardio_functional_sources import acquire
from cardio_mechanism_system.io import write_json, configure_logger
ROOT = Path(__file__).resolve().parents[1]

def main() -> None:
    c = json.loads((ROOT/'configs/cardio_public_translation.json').read_text(encoding='utf-8'))
    raw, out = ROOT/c['raw'], ROOT/c['output']; raw.mkdir(parents=True, exist_ok=True)
    if not (out/'protocol.json').exists(): raise ValueError('Freeze predictions first')
    rows = []
    for s in c['studies']:
        item = dict(s); key=s['key']
        for suffix, url in [('metadata.json','https://www.ebi.ac.uk/europepmc/webservices/rest/search?'+urlencode({'query':'EXT_ID:'+s['pmcid'],'format':'json'})),
                ('fulltext.xml','https://www.ebi.ac.uk/europepmc/webservices/rest/'+s['pmcid']+'/fullTextXML')]:
            try: acquire(raw/(key+'_'+suffix),url)
            except Exception as exc: item[suffix+'_error']=str(exc)
        path=raw/(key+'_fulltext.xml')
        if path.exists():
            tree=ET.parse(path).getroot()
            item['ids']=[{'type':n.get('pub-id-type'),'value':n.text} for n in tree.findall('.//article-id')]
            item['supplements']=[{'id':n.get('id'),'text':' '.join(n.itertext()),'hrefs':[x.get('{http://www.w3.org/1999/xlink}href') for x in n.iter() if x.get('{http://www.w3.org/1999/xlink}href')]} for n in tree.findall('.//supplementary-material')]
            body='\n'.join(' '.join(n.itertext()) for n in tree.findall('.//body//p'))
            (out/(key+'_methods_excerpt.txt')).write_text(body,encoding='utf-8')
        rows.append(item)
        configure_logger().info('stage=translation_methods source=%s complete',key)
    write_json(out/'source_candidates.json',rows)

if __name__=='__main__': main()
