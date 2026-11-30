import pandas as pd
import pytest
from cardio_mechanism_system.public_label_contract import gse180082_labels


def test_CAD_label_requires_series_specific_endpoint_definition():
    samples = pd.DataFrame({'cad_status_original': ['LOW', 'CAD'], 'label': [0., None]})
    with pytest.raises(ValueError, match='not verified'):
        gse180082_labels(samples, '')
    fixed = gse180082_labels(samples, '!Series_overall_design = CAD defined as >20% stenosis')
    assert fixed.label.tolist() == [0, 1]
    assert samples.label.isna().sum() == 1


def test_unknown_category_cannot_silently_become_control_or_missing():
    samples = pd.DataFrame({'cad_status_original': ['LOW', 'OTHER']})
    with pytest.raises(ValueError, match='Unknown'):
        gse180082_labels(samples, 'CAD defined as >20% stenosis')
