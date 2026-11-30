"""Synthetic equivalence tests; no external data required."""

import numpy as np
import pandas as pd
import pytest

from phenotype_network_v0.models.compiled_mouse import CompiledMouseScores
from phenotype_network_v0.models.evidence_channels import mouse_query_max_scores


def test_compiled_is_bit_exact_and_union_monotone():
    rng = np.random.default_rng(42)
    candidates = tuple(str(i) for i in range(1, 12))
    matches = pd.DataFrame([
        (f"HP:{h}", f"MP:{m}", float(rng.uniform(.1, 4)))
        for h in range(5) for m in range(6) if rng.random() > .2
    ], columns=["hpo_id", "mp_id", "resnik_ic"])
    edges = pd.DataFrame([
        (f"MP:{m}", str(g)) for m in range(6) for g in range(1, 10) if rng.random() > .7
    ], columns=["mp_id", "gene_id"])
    compiled = CompiledMouseScores(matches, edges, candidates)
    union = pd.concat([edges, pd.DataFrame({"mp_id": ["MP:0"], "gene_id": ["11"]})], ignore_index=True)
    expanded = CompiledMouseScores(matches, union, candidates)
    for _ in range(10):
        hpo = tuple(f"HP:{i}" for i in rng.permutation(5)) + ("HP:unmatched",)
        weights = rng.random(len(hpo))
        weights /= weights.sum()
        reference = mouse_query_max_scores(matches, edges, hpo, weights, candidates)
        assert np.array_equal(compiled.score(hpo, weights), reference)
        assert (expanded.score(hpo, weights) >= reference).all()
        assert reference[-1] == 0.


def test_compiled_validates_evidence_and_query():
    matches = pd.DataFrame({"hpo_id": ["HP:1"], "mp_id": ["MP:1"], "resnik_ic": [2.]})
    edges = pd.DataFrame({"mp_id": ["MP:1"], "gene_id": ["1"]})
    with pytest.raises(ValueError, match="Duplicate"):
        CompiledMouseScores(pd.concat([matches, matches]), edges, ("1",))
    with pytest.raises(ValueError, match="Duplicate"):
        CompiledMouseScores(matches, pd.concat([edges, edges]), ("1",))
    with pytest.raises(ValueError, match="scope"):
        CompiledMouseScores(matches, edges, ("2",))
    compiled = CompiledMouseScores(matches, edges, ("1", "2"))
    with pytest.raises(ValueError, match="normalized"):
        compiled.score(("HP:1",), np.array([.3]))
    assert np.array_equal(compiled.score(("HP:missing",), np.array([1.])), np.zeros(2))
