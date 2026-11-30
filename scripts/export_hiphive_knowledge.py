"""Export small human evidence tables from an existing Exomiser DB read-only.

No database server, install, large download, migrations or writes to the source
database are performed. CSVWRITE writes exclusively into a fresh interim run.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import logging
from pathlib import Path
import re
import subprocess
from typing import Any
import urllib.request
import zipfile

import pandas as pd

from phenotype_network_v0.config import load_config
from phenotype_network_v0.data.background_expansion import source_fingerprint
from phenotype_network_v0.logging_utils import configure_logging

SMALL_TABLES = (
    "DISEASE", "DISEASE_HP", "ENTREZ2SYM", "HP_ALT_IDS", "HPO", "METADATA",
)
CODE_PATHS = (
    "scripts/export_hiphive_knowledge.py", "scripts/audit_hiphive_knowledge.py",
    "scripts/verify_hiphive_knowledge.py",
    "src/phenotype_network_v0/data/hiphive_knowledge.py",
    "configs/hiphive_knowledge_audit.yaml",
)


def write_json(path: Path, value: Any) -> None:
    """Create one new artifact without replacing an earlier file."""
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")


def destination(config: dict[str, Any], run_id: str) -> Path:
    """Keep the immutable export separate from source and historical data."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run_id):
        raise ValueError("Unsafe run ID")
    path = (Path(config["hiphive_knowledge_audit"]["interim_dir"]) / run_id).resolve()
    protected = [Path(config["paths"][x]).resolve()
                 for x in ("raw", "folds", "graphs", "processed", "outputs")]
    protected += [Path(config["project_root"]) / x
                  for x in ("src", "scripts", "tests", "configs", "docs", ".git")]
    if any(path == p or path.is_relative_to(p) or p.is_relative_to(path) for p in protected):
        raise ValueError("Unsafe export destination")
    return path


def sql_quote(value: str) -> str:
    """Quote a SQL literal, not an identifier or an executable expression."""
    return "'" + value.replace("'", "''") + "'"


def jdbc_url(database_file: Path) -> str:
    """Require an existing database and enforce H2 read-only file access."""
    database_file = database_file.resolve(strict=True)
    if not database_file.name.endswith(".mv.db") or ";" in str(database_file):
        raise ValueError("Expected a plain H2 .mv.db path")
    base = database_file.as_posix()[:-len(".mv.db")]
    return f"jdbc:h2:file:{base};ACCESS_MODE_DATA=r;IFEXISTS=TRUE;DB_CLOSE_ON_EXIT=FALSE"


def source_urls(ref: str) -> dict[str, str]:
    """Document builder behavior separately from the unrecorded data releases."""
    base = f"https://raw.githubusercontent.com/exomiser/Exomiser/{ref}/"
    prefix = "exomiser-data-phenotype/"
    readers = prefix + "src/main/java/org/monarchinitiative/exomiser/data/phenotype/processors/readers/disease/"
    return {
        "builder_readme": base + prefix + "README.md",
        "builder_properties": base + prefix + "src/main/resources/application.properties",
        "phenotype_reader": base + readers + "DiseasePhenotypeReader.java",
        "disease_gene_builder": base + prefix + "src/main/java/org/monarchinitiative/exomiser/data/phenotype/processors/steps/disease/DiseaseGeneStep.java",
        "orphanet_gene_factory": base + readers + "OrphanetDiseaseGeneFactory.java",
        "monarch_terms": "https://monarchinitiative.org/kg/terms",
        "omim_terms": "https://www.omim.org/help/agreement",
    }


def fetch_metadata(item: tuple[str, str], folder: Path) -> dict[str, Any]:
    """Freeze a bounded public source page, or explicitly preserve its failure."""
    name, url = item
    result: dict[str, Any] = {"name": name, "url": url}
    for attempt in range(2):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "phenotype-network-evidence-audit/1.0"})
            with urllib.request.urlopen(request, timeout=10) as response:
                content = response.read(2_000_001)
                if len(content) > 2_000_000:
                    raise ValueError("Source metadata exceeds size limit")
                result.update({"final_url": response.url, "http_status": response.status})
            path = folder / (name + ".txt")
            with path.open("xb") as stream:
                stream.write(content)
            result.update({"status": "retrieved", "resource": source_fingerprint(path)})
            return result
        except Exception as exc:
            result.update({"status": "unavailable", "error": f"{type(exc).__name__}: {exc}",
                           "attempts": attempt + 1})
    return result


def export(
    config: dict[str, Any], run_id: str, resource_root: Path,
    java_file: Path, logger: logging.Logger, *, fetch_sources: bool = True,
) -> dict[str, Any]:
    """Freeze schema and human records; do not scan huge semantic mapping tables."""
    folder = destination(config, run_id)
    if folder.exists():
        raise FileExistsError("Export run already exists")
    settings = config["hiphive_knowledge_audit"]
    resource_root = resource_root.resolve(strict=True)
    jar = resource_root / f"exomiser-rest-prioritiser-{settings['software_version']}.jar"
    database = resource_root / f"exomiser-data/{settings['phenotype_database']}_phenotype/{settings['phenotype_database']}_phenotype.mv.db"
    url = jdbc_url(database)
    if folder.is_relative_to(resource_root) or resource_root.is_relative_to(folder):
        raise ValueError("Export destination overlaps source resources")
    java_file = java_file.resolve(strict=True)
    logger.info("stage=hash_read_only_database bytes=%d", database.stat().st_size)
    initial_stat = (database.stat().st_size, database.stat().st_mtime_ns)
    identity = source_fingerprint(database)
    folder.mkdir(parents=True)
    h2_name = "BOOT-INF/lib/h2-2.2.224.jar"
    with zipfile.ZipFile(jar) as archive:
        content = archive.read(h2_name)
    h2 = folder / "h2-2.2.224.jar"
    with h2.open("xb") as stream:
        stream.write(content)
    root = Path(config["project_root"])
    write_json(folder / "contract.json", {
        "run_id": run_id, "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "database": identity, "database_file": str(database),
        "source_stat": {"bytes": initial_stat[0], "mtime_ns": initial_stat[1]},
        "official_jar": source_fingerprint(jar), "java_runtime": source_fingerprint(java_file),
        "h2": source_fingerprint(h2), "jdbc_options": "ACCESS_MODE_DATA=r;IFEXISTS=TRUE;DB_CLOSE_ON_EXIT=FALSE",
        "source_ref": settings["source_ref"], "phenotype_package_label": settings["phenotype_database"],
        "code": {p: source_fingerprint(root / p) for p in CODE_PATHS},
        "data_redistribution": "not authorized; upstream terms must be checked separately",
        "source_ref_matches_actual_builder": "not established by package label",
    })
    queries = {
        "schema_tables": "SELECT TABLE_SCHEMA,TABLE_NAME,ROW_COUNT_ESTIMATE FROM INFORMATION_SCHEMA.TABLES WHERE TABLE_SCHEMA='EXOMISER' ORDER BY TABLE_NAME",
        "schema_columns": "SELECT TABLE_NAME,COLUMN_NAME,DATA_TYPE,ORDINAL_POSITION FROM INFORMATION_SCHEMA.COLUMNS WHERE TABLE_SCHEMA='EXOMISER' ORDER BY TABLE_NAME,ORDINAL_POSITION",
        **{table.lower(): f"SELECT * FROM EXOMISER.{table} ORDER BY "
           + {"DISEASE": "DISEASE_ID,GENE_ID,OMIM_GENE_ID,TYPE,INHERITANCE,DISEASENAME",
              "DISEASE_HP": "DISEASE_ID,HP_ID", "ENTREZ2SYM": "ENTREZID",
              "HP_ALT_IDS": "ALT_ID", "HPO": "ID", "METADATA": "RESOURCE,VERSION"}[table]
           for table in SMALL_TABLES},
        "migration_history": 'SELECT * FROM EXOMISER."flyway_schema_history" ORDER BY "installed_rank"',
        "exact_counts": " UNION ALL ".join(
            f"SELECT '{table}' AS TABLE_NAME,COUNT(*) AS EXACT_ROWS FROM EXOMISER.{table}"
            for table in SMALL_TABLES
        ),
    }
    statements = []
    for name, query in queries.items():
        csv_path = folder / (name + ".csv")
        statements.append(f"CALL CSVWRITE({sql_quote(csv_path.as_posix())},{sql_quote(query)},'charset=UTF-8')")
    logger.info("stage=export_human_tables read_only=true")
    result = subprocess.run([
        str(java_file), "-Xmx512m", "-cp", str(h2), "org.h2.tools.Shell",
        "-url", url, "-user", "sa", "-password", "", "-sql", ";\n".join(statements) + ";",
    ], capture_output=True, encoding="utf-8", errors="replace", timeout=180)
    if result.returncode or "Error:" in result.stdout or "Exception" in result.stderr:
        raise RuntimeError(f"H2 export failed: {result.stdout}\n{result.stderr}")
    tables = {}
    for name in queries:
        frame = pd.read_csv(folder / (name + ".csv"), dtype=str, keep_default_na=False)
        frame.to_parquet(folder / (name + ".parquet"), index=False)
        tables[name] = {"rows": len(frame), "columns": list(frame.columns)}
    counts = pd.read_parquet(folder / "exact_counts.parquet")
    if any(tables[row.TABLE_NAME.lower()]["rows"] != int(row.EXACT_ROWS)
           for row in counts.itertuples(index=False)):
        raise ValueError("CSV export row counts differ from DB counts")
    with (database.parent / "hp.obo").open(encoding="utf-8") as stream:
        header = []
        for line in stream:
            if line.startswith("["):
                break
            header.append(line.rstrip())
    sources_folder = folder / "source_metadata"
    sources_folder.mkdir()
    sources = []
    if fetch_sources:
        with ThreadPoolExecutor(max_workers=7) as pool:
            sources = list(pool.map(
                lambda item: fetch_metadata(item, sources_folder),
                source_urls(settings["source_ref"]).items(),
            ))
    write_json(folder / "source_metadata.json", {
        "resources": sources, "fetch_requested": fetch_sources,
        "upstream_data_license_status": "not fully established; no redistribution or automatic import",
    })
    logger.info("stage=verify_read_only_database")
    if initial_stat != (database.stat().st_size, database.stat().st_mtime_ns):
        raise ValueError("Source database stat changed")
    if identity != source_fingerprint(database):
        raise ValueError("Source database content changed")
    summary = {
        "tables": tables, "hpo_header": header, "database_unchanged_sha256": True,
        "data_releases": "not inferred from archive name, HPO header or Flyway timestamps",
        "metadata_rows": tables["metadata"]["rows"],
        "default_graph_modified": False, "ranking_evaluated": False,
    }
    write_json(folder / "summary.json", summary)
    write_json(folder / "manifest.json", {
        "status": "complete",
        "artifacts": {p.relative_to(folder).as_posix(): source_fingerprint(p)
                      for p in sorted(folder.rglob("*")) if p.is_file()},
    })
    logger.info("stage=export_complete disease_rows=%d phenotype_profiles=%d",
                tables["disease"]["rows"], tables["disease_hp"]["rows"])
    return summary


def main() -> None:
    """Export only the locally provided package using a pre-existing Java runtime."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/hiphive_knowledge_audit.yaml"))
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--resource-root", type=Path, required=True)
    parser.add_argument("--java-file", type=Path, required=True)
    parser.add_argument("--no-fetch-sources", action="store_true")
    args = parser.parse_args()
    export(load_config(args.config), args.run_id, args.resource_root, args.java_file,
           configure_logging(logger_name=__name__), fetch_sources=not args.no_fetch_sources)


if __name__ == "__main__":
    main()
