"""Portable manifests and scoped server archives for the next finite cycle."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import logging
from pathlib import Path
import subprocess
from typing import Any
import zipfile

import pandas as pd

from cardio_mechanism_system.io import file_hash, write_json

LOGGER = logging.getLogger(__name__)
SOURCE_FOLDERS = ("src", "scripts", "configs", "tests", "docs", "examples", "requirements")
SOURCE_SUFFIXES = {".py", ".json", ".yaml", ".yml", ".md", ".toml", ".txt", ".R"}


def relative_files(root: Path, files: list[Path]) -> dict[str, str]:
    """Hash existing files while rejecting paths outside the portable root."""
    root = root.resolve()
    result = {}
    for item in sorted(set(p.resolve() for p in files)):
        if not item.is_relative_to(root) or not item.is_file():
            raise ValueError("Missing or escaping delivery file: " + str(item))
        result[item.relative_to(root).as_posix()] = file_hash(item)
    return result


def verify_files(root: Path, hashes: dict[str, str]) -> None:
    """Fail closed on changes and never follow a manifest outside its root."""
    root = root.resolve()
    for name, expected in hashes.items():
        path = (root / name).resolve()
        if Path(name).is_absolute() or not path.is_relative_to(root) or not path.is_file() or file_hash(path) != expected:
            raise ValueError("Delivery asset missing, changed or unsafe: " + name)


def source_files(root: Path) -> list[Path]:
    """Select project implementation and documentation, excluding runtime data."""
    files = [p for name in SOURCE_FOLDERS for p in (root / name).rglob("*")
        if p.is_file() and "__pycache__" not in p.parts and (p.suffix in SOURCE_SUFFIXES
            or (name == "tests" and "fixtures" in p.parts and p.suffix in {".obo", ".hpoa", ".tsv", ".csv", ".parquet", ".npz"}))]
    files += list(root.glob("*.md"))
    files += [root / name for name in ("pyproject.toml", ".gitignore") if (root / name).is_file()]
    return sorted(set(files))


def verify_stage_receipt(root: Path, receipt: dict[str, Any]) -> None:
    """A completed stage binds both its implementation inputs and outputs."""
    if not receipt.get("inputs") or not receipt.get("outputs"):
        raise ValueError("Stage receipt must freeze nonempty inputs and outputs")
    verify_files(root, receipt["inputs"])
    verify_files(root, receipt["outputs"])


def git_delivery_inventory(root: Path, output: Path) -> dict[str, Any]:
    """Record reviewable source changes without staging, committing or pushing."""
    def git(*args: str) -> list[str]:
        result = subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True, text=True, encoding="utf-8")
        return result.stdout.splitlines()
    tracked = set(git("ls-files"))
    modified = set(git("diff", "--name-only"))
    rows = []
    for path in source_files(root):
        name = path.relative_to(root).as_posix()
        rows.append(dict(path=name, sha256=file_hash(path), bytes=path.stat().st_size,
            git_status="tracked_modified" if name in modified else "tracked" if name in tracked else "untracked_review_for_add"))
    table = pd.DataFrame(rows)
    table.to_parquet(output, index=False)
    return dict(input_count=len(rows), output_count=len(rows), removed_count=0, unresolved_count=0,
        status_counts={str(k): int(v) for k, v in table.git_status.value_counts().items()},
        git_index_changed=False, commit_created=False, pushed=False)


def sealed_dependency_files(root: Path, manifests: list[Path]) -> dict[str, str]:
    """Merge verified completed-run contracts; disagreement is a hard failure."""
    result: dict[str, str] = {}
    for manifest in manifests:
        record = json.loads(manifest.read_text(encoding="utf-8"))
        if record.get("status") != "complete":
            raise ValueError("Cannot deliver unfinished run: " + str(manifest))
        for group in ("inputs", "outputs"):
            verify_files(root, record[group])
            for name, sha in record[group].items():
                if name in result and result[name] != sha:
                    raise ValueError("Sealed histories disagree: " + name)
                result[name] = sha
        result[manifest.relative_to(root).as_posix()] = file_hash(manifest)
    return result


def package_archive(
    root: Path, output: Path, hashes: dict[str, str], *, scope: str,
    external_requirements: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Create and fully hash-check a server archive with an explicit scope.

    Raw databases are acquired separately; recording an external requirement
    is not equivalent to including or licensing that database for redistribution.
    """
    root, output = root.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError("Choose a new package path: " + str(output))
    if output.is_relative_to(root / "data/raw"):
        raise ValueError("Archive cannot overwrite raw storage")
    verify_files(root, hashes)
    if any(name.startswith("data/raw/") for name in hashes):
        raise ValueError("Raw sources must be listed separately, not bundled")
    external = external_requirements or {}
    metadata = dict(scope=scope, created_utc=datetime.now(timezone.utc).isoformat(), python="3.11",
        files=hashes, external_required_files=external,
        all_registered_inputs_included=not bool(external), linux_execution_verified=False,
        raw_sources_redistribution_authorized=False, gpu_required=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as archive:
        for name in sorted(hashes):
            archive.write(root / name, arcname=name)
        archive.writestr("bundle_manifest.json", json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
    with zipfile.ZipFile(output) as archive:
        if archive.testzip() is not None:
            raise ValueError("ZIP CRC failed")
        for name, expected in hashes.items():
            digest = hashlib.sha256()
            with archive.open(name) as stream:
                while block := stream.read(1024 * 1024):
                    digest.update(block)
            if digest.hexdigest() != expected:
                raise ValueError("ZIP member hash mismatch: " + name)
    receipt = dict(path=output.relative_to(root).as_posix() if output.is_relative_to(root) else str(output),
        sha256=file_hash(output), bytes=output.stat().st_size, files=len(hashes), scope=scope,
        zip_crc_and_all_member_hashes_verified=True, external_required_files=len(external))
    LOGGER.info("server_archive_verified scope=%s files=%d bytes=%d", scope, len(hashes), output.stat().st_size)
    return receipt


def verify_archive(root: Path, archive_path: Path, *, allow_external_missing: bool = True) -> dict[str, Any]:
    """Check an extracted package locally, distinguishing absent external inputs."""
    with zipfile.ZipFile(archive_path) as archive:
        metadata = json.loads(archive.read("bundle_manifest.json"))
    verify_files(root, metadata["files"])
    missing = []
    for name, sha in metadata["external_required_files"].items():
        path = (root / name).resolve()
        if Path(name).is_absolute() or not path.is_relative_to(root.resolve()):
            raise ValueError("Unsafe external input")
        if not path.is_file():
            missing.append(name)
        elif file_hash(path) != sha:
            raise ValueError("External source hash differs: " + name)
    if missing and not allow_external_missing:
        raise FileNotFoundError("External inputs must be obtained before full replay")
    return dict(status="included_files_verified", files=len(metadata["files"]),
        external_missing=missing, full_replay_inputs_available=not bool(missing))
