"""Extract published program annotations without modifying the source workbook."""
from __future__ import annotations
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import zipfile
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import pandas as pd
from cardio_mechanism_system.modular_pilot import save_json,digest_file


def main() -> None:
    c=json.loads((ROOT/'configs/cardio_author_reproduction.json').read_text(encoding='utf8'))
    source=ROOT/c['raw']/'author_supplement_Tables.xlsx'
    ns={'s':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
    with zipfile.ZipFile(source) as z:
        strings=[''.join(x.itertext()) for x in ET.fromstring(z.read('xl/sharedStrings.xml'))]
        rel={x.attrib['Id']:x.attrib['Target'] for x in ET.fromstring(z.read('xl/_rels/workbook.xml.rels'))}
        book=ET.fromstring(z.read('xl/workbook.xml'))
        sheet=next(x for x in book.find('s:sheets',ns) if x.attrib['name']=='Suppl.Table.13')
        rid=sheet.attrib['{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id']
        path=rel[rid];path=path.lstrip('/') if path.startswith('/') else 'xl/'+path
        rows=[]
        for row in ET.fromstring(z.read(path)).find('s:sheetData',ns):
            record={}
            for cell in row:
                value=cell.find('s:v',ns)
                if value is None:continue
                text=value.text
                record[''.join(x for x in cell.attrib['r'] if x.isalpha())]=strings[int(text)] if cell.attrib.get('t')=='s' else text
            rows.append(record)
    header=rows[0]
    df=pd.DataFrame([{header[k]:v for k,v in row.items() if k in header} for row in rows[1:]])
    df=df.loc[df.ProgramID.str.match(r'^K60_\d+$',na=False)].rename(columns={'ProgramID':'program_id'})
    df['author_batch_program']=df.ProgramCategoryLabel.eq('Batch')
    if len(df)!=60 or df.program_id.duplicated().any() or df.author_batch_program.sum()!=10:
        raise ValueError('Author60 programs/10 batch annotations not reproduced')
    p=ROOT/c['processed'];p.mkdir(parents=True,exist_ok=True)
    df.to_parquet(p/'program_annotations.parquet',index=False)
    save_json(ROOT/c['output']/'program_annotation_audit.json',{'source':str(source.resolve()),'source_sha256':digest_file(source),
        'sheet':'Suppl.Table.13','programs':len(df),'batch_programs':df.loc[df.author_batch_program,'program_id'].tolist(),
        'batch_programs_retained_for_fit_excluded_from_biological_module_support':True,'effect_selection_used':False})

if __name__=='__main__':main()
