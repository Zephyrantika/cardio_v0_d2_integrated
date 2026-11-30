"""Reproduction infrastructure integrity checks on small synthetic files only."""
import importlib.util
from pathlib import Path
import zipfile
import zlib

import pytest

ROOT = Path(__file__).resolve().parents[2]


def load_fetcher():
    path = ROOT/"scripts/workers/fetch_undergraduate_reproduction_assets.py"
    spec = importlib.util.spec_from_file_location("d2_fetcher_test",path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_range_extraction_checks_crc_and_preserves_raw(monkeypatch,tmp_path):
    fetcher = load_fetcher()
    path = tmp_path/"tiny.zip"
    with zipfile.ZipFile(path,"w",compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("input/table.txt",b"canonical IDs\n")
    binary = path.read_bytes()
    with zipfile.ZipFile(path) as archive:
        info = archive.infolist()[0]
    monkeypatch.setattr(fetcher,"RAW",tmp_path/"raw")
    monkeypatch.setattr(fetcher,"SIZE",len(binary))
    monkeypatch.setattr(fetcher,"request_range",lambda start,end:binary[start:end+1])
    row = dict(name=info.filename,size=info.file_size,compressed_size=info.compress_size,
        offset=info.header_offset,crc=info.CRC,compression=info.compress_type)
    result = fetcher.extract_one(row)
    assert len(result["sha256"]) == 64
    assert result == fetcher.extract_one(row)
    target = tmp_path/"raw/v1_entries/input/table.txt"
    target.write_bytes(b"tampered")
    with pytest.raises(ValueError,match="integrity"):
        fetcher.extract_one(row)
    assert target.read_bytes() == b"tampered"


@pytest.mark.parametrize("name",["../outside.txt","/absolute.txt"])
def test_archive_path_traversal_rejected(name,monkeypatch,tmp_path):
    fetcher = load_fetcher(); monkeypatch.setattr(fetcher,"RAW",tmp_path)
    with pytest.raises(ValueError,match="Unsafe"):
        fetcher.extract_one(dict(name=name))


def test_author_nonconvergence_is_preserved_audited_and_cached(monkeypatch,tmp_path):
    """Faithful reproduction must expose, rather than relabel, false convergence."""
    import numpy as np
    from scipy.sparse import csr_matrix
    from phenotype_network_v0.models import modules,rwr

    path = ROOT/"scripts/run_cardio_undergraduate_reproduction.py"
    spec = importlib.util.spec_from_file_location("d2_runner_test",path)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    # Ensure monkeypatch restores the upstream functions after cache installation.
    original_rwr,original_detect = rwr.run_rwr,modules.detect_leiden_modules
    monkeypatch.setattr(rwr,"run_rwr",original_rwr)
    monkeypatch.setattr(modules,"detect_leiden_modules",original_detect)
    counts = runner.install_caches(tmp_path)
    transition = csr_matrix([[0.,1.],[1.,0.]])
    seed = np.array([1.,0.])
    expected = original_rwr(transition,seed,alpha=0.,max_iterations=1)
    first = rwr.run_rwr(transition,seed,alpha=0.,max_iterations=1)
    second = rwr.run_rwr(transition.copy(),seed.copy(),alpha=0.,max_iterations=1)
    np.testing.assert_array_equal(first.scores,expected.scores)
    assert first is second
    assert not first.converged
    assert counts["rwr_cache_hits"] == 1
    assert counts["convergence_failures"] == 1
    assert counts["convergence_audit"][0]["maximum_final_difference"] == 2.
    # Changed seeds must not be substituted by a prior cached query.
    third = rwr.run_rwr(transition,np.array([0.,1.]),alpha=0.,max_iterations=1)
    assert not np.array_equal(third.scores,first.scores)
    assert counts["convergence_failures"] == 2


def test_completed_fold_resume_preserves_original_receipt(tmp_path):
    """Resuming a completed run must not replace provenance with empty counters."""
    path = ROOT/"scripts/run_cardio_undergraduate_reproduction.py"
    spec = importlib.util.spec_from_file_location("d2_runner_resume_test",path)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    receipt = tmp_path/"outputs/stages/fold_0_complete.json"
    receipt.parent.mkdir(parents=True)
    original = b'{"cache_counts":{"rwr_calls":123},"status":"complete"}\n'
    receipt.write_bytes(original)
    runner.worker(tmp_path,{"output":"outputs"},0)
    assert receipt.read_bytes() == original
