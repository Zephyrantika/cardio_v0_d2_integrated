"""Protocol correction: auxiliary evidence only changes scored exact ties."""
from __future__ import annotations

import numpy as np
import pandas as pd

from phenotype_network_v0.evaluation.cardio_optimization import rerank_exact_ties


def rerank_scored_exact_ties(primary: pd.DataFrame, evidence: pd.DataFrame) -> pd.DataFrame:
    """Keep the complete original unscored tail in its original positions.

    Version 1 sorted unscored genes by auxiliary evidence too. This adapter
    corrects that protocol deviation without altering the frozen v1 code.
    """
    ordered = primary.sort_values("rank", kind="stable").reset_index(drop=True)
    scored = ordered.scored.to_numpy(dtype=bool)
    if np.any(np.diff(scored.astype(int)) > 0):
        raise ValueError("Original scored candidates must precede the unscored tail")
    result = rerank_exact_ties(ordered, evidence)
    head = result.loc[result.scored].copy()
    tail = result.set_index("gene_id").loc[ordered.loc[~scored, "gene_id"]].reset_index()
    result = pd.concat([head, tail], ignore_index=True)
    result["rank"] = np.arange(1, len(result) + 1)
    result["rank_delta"] = result.hiphive_rank - result["rank"]
    if result.loc[~result.scored, "rank_delta"].ne(0).any():
        raise ValueError("Unscored candidate order changed")
    return result
