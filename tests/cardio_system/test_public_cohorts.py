"""Synthetic public-cohort linkage and missingness checks."""
from __future__ import annotations

import gzip
from pathlib import Path
import pandas as pd
import pytest

from cardio_mechanism_system.public_cohorts import (
    map_geo_probes, parse_geo_metadata, read_geo_expression, read_nhanes_mortality,
)


def test_geo_metadata_preserves_missing_original_value_and_sample_key() -> None:
    text='!Sample_geo_accession\t"GSM1"\t"GSM2"\n!Sample_characteristics_ch1\t"cac: 0"\t"cac: NA"\n'
    wide,long=parse_geo_metadata(text,'GSE1')
    assert wide.cac.tolist()==['0','NA'] and long.value_original.tolist()==['0','NA']
    with pytest.raises(ValueError): parse_geo_metadata(text.replace('GSM2','GSM1'),'GSE1')


def test_two_channel_array_keeps_subject_metadata_on_second_channel() -> None:
    text='!Sample_geo_accession\tGSM1\n!Sample_characteristics_ch1\tcontrol type: reference RNA\n!Sample_characteristics_ch2\tcad class: 3\n'
    wide,long=parse_geo_metadata(text,'GSE2')
    assert wide['cad class'].iloc[0]=='3'
    assert long.channel.tolist()==['ch1','ch2']


def test_published_probe_gene_ambiguity_is_not_resolved_by_picking_one() -> None:
    annotation=pd.DataFrame({'ID':['a','b','c','d'],'Gene ID':['1','1 /// 2','99',None],'Gene symbol':['X']*4})
    out=map_geo_probes(annotation,pd.DataFrame({'gene_id':['1','2']}))
    assert out.eligible_gene_mapping.tolist()==[True,False,False,False]
    assert out.gene_id.iloc[1:].isna().all()


def test_mortality_ineligible_is_not_assigned_survival_label(tmp_path: Path) -> None:
    lines=[]
    for seqn,elig,mort in [(123,1,'0'),(124,3,' ')]:
        chars=list(' '*48);chars[:6]=list(f'{seqn:6}');chars[14]=str(elig);chars[15]=mort
        lines.append(''.join(chars)+'\n')
    p=tmp_path/'mort.dat';p.write_text(''.join(lines))
    f=read_nhanes_mortality(p,'2015-2016')
    assert f.participant_id.tolist()==['2015-2016:123','2015-2016:124']
    assert f.MORTSTAT.iloc[0]==0 and pd.isna(f.MORTSTAT.iloc[1])


def test_matrix_requires_same_sample_ids_in_same_order(tmp_path: Path) -> None:
    p=tmp_path/'matrix.gz'
    with gzip.open(p,'wt') as f:
        f.write('!Series_title\tX\n!series_matrix_table_begin\n"ID_REF"\t"GSM1"\t"GSM2"\n"p1"\t1.2\t3.4\n!series_matrix_table_end\n')
    out=read_geo_expression(p,['GSM1','GSM2'])
    assert out.GSM1.tolist()==[1.2]
    with pytest.raises(ValueError,match='order'): read_geo_expression(p,['GSM2','GSM1'])
