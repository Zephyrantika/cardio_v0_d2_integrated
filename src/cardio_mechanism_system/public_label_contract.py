"""Series-specific endpoint contracts; do not infer labels from generic names."""
from __future__ import annotations
import pandas as pd


def gse180082_labels(samples: pd.DataFrame, series_text: str) -> pd.DataFrame:
    """Map CAD only after verifying this series explicitly defines >20% stenosis."""
    if 'CAD defined as >20% stenosis' not in series_text:
        raise ValueError('GSE180082 series endpoint definition not verified')
    if set(samples.cad_status_original) != {'LOW', 'CAD'}:
        raise ValueError('Unknown or missing GSE180082 endpoint category')
    result = samples.copy()
    result['label'] = result.cad_status_original.map({'LOW': 0, 'CAD': 1}).astype(int)
    result['endpoint_definition'] = 'GSE180082_series_defined_CAD_gt20_vs_LOW_le20_percent_stenosis'
    if result.label.isna().any() or result.label.nunique() != 2:
        raise ValueError('Binary endpoint must contain both real groups')
    return result
