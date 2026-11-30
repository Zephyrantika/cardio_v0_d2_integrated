from __future__ import annotations

import json
import runpy
from pathlib import Path

import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "run_mouse_phenotype_expansion.py"


@pytest.fixture(scope="module")
def api():
    return runpy.run_path(str(SCRIPT))


def test_complete_rankings_include_uncovered_reference_positives(api, tmp_path: Path) -> None:
    path = tmp_path / "rankings.parquet"
    pd.DataFrame({
        "disease_id": ["d1", "d1", "d2", "d2"],
        "gene_id": ["1", "2", "1", "2"], "rank": [1, 2, 1, 2],
    }).to_parquet(path)
    metrics, positives = api["ranking_metrics"](
        path, {"d1", "d2"}, {"1", "2"}, {"d1": {"1", "999"}, "d2": {"998"}},
    )
    indexed = metrics.set_index("disease_id")
    assert indexed.loc["d1", "recall_at_500"] == .5
    assert indexed.loc["d2", "mrr"] == 0
    summary = api["aggregate"](metrics)
    assert summary["mrr"] == .5
    assert summary["median_first_positive_rank"] == 1
    assert summary["queries"] == 2 and summary["queries_with_candidate_positive"] == 1
    assert len(positives) == 1
    with pytest.raises(ValueError):
        api["ranking_metrics"](path, {"d1"}, {"1", "2"}, {"d1": {"1"}})


def test_frozen_raw_verification_never_downloads_or_overwrites(api, tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "frozen.tsv"
    source.write_text("source", encoding="utf-8")
    fingerprint = api["source_fingerprint"](source)
    config = {"mouse_phenotype_expansion": {
        "raw_dir": str(tmp_path),
        "sources": {"alignments": {"filename": source.name, "url": "https://example.invalid/source",
                                   "sha256": fingerprint["sha256"]}},
    }}
    manifest = {"sources": {"alignments": {"fingerprint": fingerprint,
                                          "url": "https://example.invalid/source"}}}
    (tmp_path / "download_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setattr("urllib.request.urlopen", lambda *args, **kwargs: pytest.fail("Network not allowed"))
    logger = type("Logger", (), {"info": lambda *args, **kwargs: None})()
    api["download_sources"](config, logger=logger)
    assert source.read_text(encoding="utf-8") == "source"
    source.write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="changed"):
        api["download_sources"](config, logger=logger)
    assert source.read_text(encoding="utf-8") == "changed"


def test_exact_query_overlap_is_pair_specific_not_any_gene_annotation(api) -> None:
    pairs = pd.DataFrame({"disease_id": ["d1", "d2", "d3"], "gene_id": ["1", "1", "2"]})
    edges = pd.DataFrame({"gene_id": ["1", "1"], "hpo_id": ["HP:1", "HP:2"]})
    phenotypes = pd.DataFrame({"disease_id": ["d1", "d2", "d3"],
                               "hpo_id": ["HP:1", "HP:3", "HP:1"]})
    before = pairs.copy(deep=True)
    result = api["exact_query_overlap"](pairs, edges, phenotypes)
    assert result.mouse_query_exact_hpo_overlap_count.tolist() == [1, 0, 0]
    pd.testing.assert_frame_equal(before, pairs)
