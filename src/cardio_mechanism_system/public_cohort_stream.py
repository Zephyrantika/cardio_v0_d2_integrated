"""Read large public XLSX and GEO samples without changing source files."""
from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
import re
from typing import Any
from xml.etree import ElementTree as ET
import zipfile

import pandas as pd

NS = {'m': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}


def streamed_xlsx_rows(path: Path) -> Iterator[tuple[int, dict[str, str]]]:
    """Yield sparse cached rows of Matrix, rejecting formulas without values."""
    with zipfile.ZipFile(path) as archive:
        sheets = ET.fromstring(archive.read('xl/workbook.xml')).findall('m:sheets/m:sheet', NS)
        matching = [s for s in sheets if s.attrib['name'] == 'Matrix']
        if len(matching) != 1: raise ValueError('Expected exactly one Matrix worksheet')
        rel = matching[0].attrib['{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id']
        mapping = {r.attrib['Id']: r.attrib['Target'] for r in ET.fromstring(archive.read('xl/_rels/workbook.xml.rels'))}
        target = mapping[rel].lstrip('/')
        member = target if target.startswith('xl/') else 'xl/' + target
        if '..' in member.split('/'): raise ValueError('Unsafe worksheet relationship')
        strings = []
        if 'xl/sharedStrings.xml' in archive.namelist():
            with archive.open('xl/sharedStrings.xml') as stream:
                for _, element in ET.iterparse(stream, events=['end']):
                    if element.tag.endswith('}si'):
                        strings.append(''.join(t.text or '' for t in element.findall('.//m:t', NS)))
                        element.clear()
        with archive.open(member) as stream:
            for _, element in ET.iterparse(stream, events=['end']):
                if not element.tag.endswith('}row'): continue
                row = int(element.attrib['r']); values = {}
                for cell in element.findall('m:c', NS):
                    address = cell.attrib['r']; matched = re.fullmatch(r'([A-Z]+)[0-9]+', address)
                    if matched is None: raise ValueError('Invalid cell address')
                    cached = cell.find('m:v', NS)
                    if cell.find('m:f', NS) is not None and cached is None:
                        raise ValueError('Uncached formula at ' + address)
                    raw = cached.text if cached is not None else ''.join(t.text or '' for t in cell.findall('.//m:t', NS))
                    values[matched.group(1)] = strings[int(raw)] if cell.attrib.get('t') == 's' and raw else raw or ''
                yield row, values
                element.clear()


def geo_samples(text: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep actual GEO/title IDs and missing covariates; no invented age values."""
    rows: list[dict[str, Any]] = []; audit = []
    for block in text.split('^SAMPLE = ')[1:]:
        lines = block.splitlines(); sample = lines[0].strip(); fields = {}
        titles = []
        for line in lines[1:]:
            if line.startswith('!Sample_title = '): titles.append(line.split(' = ', 1)[1].strip())
            if line.startswith('!Sample_characteristics_ch1 = '):
                value = line.split(' = ', 1)[1]
                if ': ' in value:
                    key, value = value.split(': ', 1); fields[key.lower()] = value.strip()
        if len(titles) != 1: raise ValueError('Ambiguous GEO title')
        state = fields.get('cad status', '').strip()
        label = {'LOW': 0, 'MID+': 1}.get(state)
        sex = {'M': 'Male', 'F': 'Female'}.get(fields.get('gender', ''))
        try: age = float(fields.get('age', ''))
        except ValueError: age = None
        rows.append({'sample_id': sample, 'source_title': titles[0], 'label': label,
            'cad_status_original': state, 'sex': sex, 'age': age,
            'same_study_group': 'GSE180083', 'endpoint_definition': 'LOW_le20_vs_MIDplus_gt20_percent_stenosis',
            'age_publicly_available': age is not None})
        audit.extend({'sample_id': sample, 'field': k, 'source_value': v} for k, v in fields.items())
    frame = pd.DataFrame(rows)
    if frame.empty or frame.sample_id.duplicated().any() or frame.source_title.duplicated().any():
        raise ValueError('Empty or duplicate GEO samples')
    return frame, pd.DataFrame(audit)
