"""Historical minimum-tie ranks alongside deterministic top-k ordering."""
from __future__ import annotations

import numpy as np
import pandas as pd

from cardio_mechanism_system.candidate_specificity import normalized_gene_support
from cardio_mechanism_system.ranking import rank_scores


def audited_ranking(gene_ids: list[str], potentials: np.ndarray) -> pd.DataFrame:
    """Match historical normalized-support ranks without changing top-k ties."""
    result = rank_scores(gene_ids, potentials).rename(columns={'rank':'sequential_rank'})
    result['normalized_gene_support'] = normalized_gene_support(result.score.to_numpy(float))
    result['rank'] = result.normalized_gene_support.rank(method='min',ascending=False).to_numpy(int)
    return result
