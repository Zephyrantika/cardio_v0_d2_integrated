"""Integration guards using in-memory score/module fixtures only."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import cardio_mechanism_system.joint_cycle as common
from cardio_mechanism_system.integrated_cycle import evaluation_methods, require_exact_reproduction, METHODS
from cardio_mechanism_system.integrated import IntegratedResult
from cardio_mechanism_system.joint_model import JointResult


def reference() -> tuple:
    modules = pd.DataFrame({"module_id":["M001"],"node_indices":[[1,2]],"gene_ids":[["1","2"]],
        "pathway_ids":[[]],"gene_count":[2],"signal_mass":[.3],"module_statistic":[.2]})
    scores = pd.DataFrame({"score":[1.,.2,.1],"trajectory_support":[.1,.3,.2]})
    result = IntegratedResult(JointResult(scores.score.to_numpy(copy=True),scores.trajectory_support.to_numpy(copy=True),{}),modules.copy(deep=True),
        pd.DataFrame(),pd.DataFrame(),pd.DataFrame(),(),None,{})
    return result,scores,modules


def test_evaluation_family_restores_global_methods_on_error() -> None:
    original = common.METHODS,common.PRIMARY
    with pytest.raises(RuntimeError):
        with evaluation_methods():
            assert common.METHODS == METHODS
            raise RuntimeError("synthetic failure")
    assert (common.METHODS,common.PRIMARY) == original


def test_exact_guard_normalizes_parquet_list_containers() -> None:
    result,scores,modules = reference()
    modules = modules.copy()
    for name in ["node_indices","gene_ids","pathway_ids"]:
        modules[name] = modules[name].map(np.asarray)
    assert require_exact_reproduction(result,scores,modules)["scores_exact"]


@pytest.mark.parametrize("change",["score","trace","member"])
def test_exact_guard_rejects_small_changes(change: str) -> None:
    result,scores,modules = reference()
    if change == "score": scores.loc[1,"score"] += 1e-15
    elif change == "trace": scores.loc[1,"trajectory_support"] += 1e-15
    else: modules.at[0,"gene_ids"] = ["1","3"]
    with pytest.raises(ValueError,match="C0"):
        require_exact_reproduction(result,scores,modules)
