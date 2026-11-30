"""Small fixtures for sample identity and streamed published expressions."""
import zipfile
import pytest
from cardio_mechanism_system.public_cohort_stream import streamed_xlsx_rows, geo_samples


def test_soft_missing_age_remains_missing_and_unknown_label_not_control():
    text = '^SAMPLE = GSM1\n!Sample_title = IN1\n!Sample_characteristics_ch1 = cad status: LOW\n!Sample_characteristics_ch1 = gender: M\n^SAMPLE = GSM2\n!Sample_title = IN2\n!Sample_characteristics_ch1 = cad status: UNKNOWN\n'
    frame, audit = geo_samples(text)
    assert frame.age.isna().all()
    assert frame.label.iloc[0] == 0
    assert frame.label.isna().iloc[1]
    assert len(audit) == 3


def test_streaming_preserves_sparse_cell_address_and_source_row(tmp_path):
    path = tmp_path / 'tiny.xlsx'
    with zipfile.ZipFile(path, 'w') as z:
        z.writestr('xl/workbook.xml', '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets><sheet name="Matrix" r:id="rId1"/></sheets></workbook>')
        z.writestr('xl/_rels/workbook.xml.rels', '<Relationships><Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>')
        z.writestr('xl/sharedStrings.xml', '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><si><t>GENE</t></si></sst>')
        z.writestr('xl/worksheets/sheet1.xml', '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData><row r="5"><c r="A5" t="s"><v>0</v></c><c r="C5"><v>2.5</v></c></row></sheetData></worksheet>')
    assert list(streamed_xlsx_rows(path)) == [(5, {'A': 'GENE', 'C': '2.5'})]


def test_duplicate_titles_rejected():
    with pytest.raises(ValueError, match='duplicate'):
        geo_samples('^SAMPLE = GSM1\n!Sample_title = X\n^SAMPLE = GSM2\n!Sample_title = X\n')
