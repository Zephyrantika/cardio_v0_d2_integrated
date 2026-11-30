"""Small coessential resource, edge provenance and deterministic sparse fixtures."""
import io
import json

import numpy as np
import pandas as pd
import pytest

from cardio_mechanism_system.coessential_trial import capture_resource, fixed_scores, module_support, parse_modules, parse_tree, positive_network, source_text


def test_http200_challenge_is_not_a_network_inventory() -> None:
    with pytest.raises(ValueError, match="not JSON"):
        parse_tree("<html>verify you are human</html>")
    with pytest.raises(ValueError, match="Incomplete"):
        parse_tree(json.dumps({"tree": [], "truncated": True}))


def test_duplicate_nonpositive_and_unmapped_edges_remain_in_audit() -> None:
    edges = pd.DataFrame(dict(source_gene_id=["1", "2", "1", "1", "1"],
        target_gene_id=["2", "1", "3", "1", "unknown"], weight=[.3, .7, -.2, 1., .9]))
    matrix, audit = positive_network(edges, ["1", "2", "3"])
    assert matrix.shape == (3, 3)
    assert matrix[0, 1] == .7 and matrix[1, 0] == .7
    assert len(audit) == 5
    assert audit.reason.value_counts().to_dict() == {"duplicate_pair_maximum_weight_retained": 1, "": 1, "nonpositive_similarity": 1, "self_edge": 1, "unresolved_identifier": 1}


def test_fixed_propagation_retains_isolates_and_is_deterministic() -> None:
    edges = pd.DataFrame(dict(source_gene_id=["1"], target_gene_id=["2"], weight=[.5]))
    matrix, _ = positive_network(edges, ["1", "2", "3"])
    one, scores, info = fixed_scores(matrix, np.array([1., 0., 0.]))
    _, again, _ = fixed_scores(matrix, np.array([1., 0., 0.]))
    assert np.array_equal(scores, again)
    assert len(scores) == 3 and scores[2] == 0
    assert one.tolist() == [0., 1., 0.]
    assert info["residual"] <= 1e-12 and info["isolated_genes"] == 1


def test_module_mapping_keeps_ambiguous_unknown_and_duplicate_rows() -> None:
    catalog = pd.DataFrame({"gene_id": ["1", "2"], "gene_symbol": ["A", "B"], "Synonyms": ["oldA|X", "X"]})
    header = "\t".join(["Cluster number"] + [""] * 10 + ["Genes"])
    row = "\t".join(["1"] + [""] * 10 + ["A", "oldA", "B", "X", "unknown"])
    membership, audit, modules = parse_modules(header + "\n" + row, catalog)
    assert len(membership) == 2 and len(audit) == 5
    assert audit.reason.tolist() == ["", "duplicate_canonical_membership", "", "ambiguous", "unresolved"]
    assert modules.author_symbol_count.iloc[0] == 5


def test_co_module_formula_excludes_self_and_preserves_isolated_candidates() -> None:
    membership = pd.DataFrame({"module_id": ["A", "A", "B", "B", "B"], "gene_id": ["1", "2", "1", "2", "3"]})
    modules = pd.DataFrame({"module_id": ["A", "B"], "author_symbol_count": [2, 3]})
    result, _ = module_support(membership, modules, ["1", "2", "3", "4"], pd.Series({"1": 1.}))
    assert result.score.tolist() == [0., 1.5, .5, 0.]
    assert result.co_module_degree.tolist() == [2., 2., 1., 0.]
    assert result.in_author_modules.tolist() == [True, True, True, False]


def test_range_ignored_by_server_is_not_a_usable_matrix(tmp_path) -> None:
    class Response(io.BytesIO):
        status = 200
        headers = {"Content-Type": "application/octet-stream", "Content-Length": "9999999999"}
        def geturl(self):
            return "https://example.org/matrix.npy"
    result = capture_resource("header", "https://example.org/matrix.npy", tmp_path,
        opener=lambda request, timeout: Response(b"x" * 64), maximum_bytes=16, byte_range=(0, 15))
    assert result["attempts"][0]["truncated"]
    assert result["status"] != "usable_byte_range"
    assert not source_text(result, tmp_path)
