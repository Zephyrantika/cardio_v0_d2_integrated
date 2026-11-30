"""Package verified code, materialized inputs and results for server migration."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import logging
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cardio_mechanism_system.io import configure_logger, file_hash
from cardio_mechanism_system.joint_cycle import verify_hashes

LOGGER = logging.getLogger("cardio_mechanism_system.package")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=Path("dist/cardio_joint_server_bundle_20261114.zip"))
    args = parser.parse_args()
    configure_logger()
    root = args.root.resolve()
    selected: set[Path] = set()
    for run_id in ["joint_mechanism_20261114_v1", "joint_fused_20261114_v1"]:
        out = root / "outputs/cardio_joint" / run_id
        seal = out / "completion_manifest.json"
        record = json.loads(seal.read_text(encoding="utf-8"))
        if record["status"] != "complete":
            raise ValueError("Cannot package unfinished cycle")
        for group in ["inputs", "outputs"]:
            verify_hashes(root, record[group])
            selected.update(root / name for name in record[group])
        selected.add(seal)
        for protocol in ["scientific_protocol.json", "evaluation_protocol.json"]:
            data = json.loads((out / protocol).read_text(encoding="utf-8"))
            for group in ["inputs", "frozen_candidates"]:
                verify_hashes(root, data.get(group, {}))
                selected.update(root / name for name in data.get(group, {}))
    for folder in ["src", "tests", "configs", "scripts", "docs", "requirements", "examples"]:
        selected.update(p for p in (root / folder).rglob("*") if p.is_file()
                        and "__pycache__" not in p.parts and p.suffix in {".py", ".md", ".json", ".yaml", ".yml", ".txt", ".tsv", ".csv", ".toml", ".R", ".obo", ".hpoa"})
    selected.update(p for p in root.glob("*.md") if p.is_file())
    selected.add(root / "pyproject.toml")
    output = args.output if args.output.is_absolute() else root / args.output
    if output.exists():
        raise FileExistsError("Bundle already exists; choose a new output name")
    output.parent.mkdir(parents=True, exist_ok=True)
    files = []
    for path in sorted(selected):
        path = path.resolve()
        if not path.is_relative_to(root):
            raise ValueError("Bundle path escapes repository")
        files.append({"path": path.relative_to(root).as_posix(), "bytes": path.stat().st_size, "sha256": file_hash(path)})
    versions = json.loads((root / "outputs/cardio_joint/joint_mechanism_20261114_v1/scientific_protocol.json").read_text(encoding="utf-8"))["runtime"]
    metadata = {"created_utc": datetime.now(timezone.utc).isoformat(), "files": files, "runtime": versions,
                "private_data": False, "new_blind_or_clinical_validation_claim": False,
                "contents": "materialized graph and evaluation inputs; code; unit fixtures; both complete result cycles"}
    readme = ("# 心血管共同求解版本服务器交接包\n\n"
        "先读CARDIO_NEXT_VERSION_PLAN.md、CARDIO_JOINT_DELIVERY.md及CARDIO_JOINT_FUSED_ENTRY.md。\n"
        "使用Python3.11，CPU即可；本包不含本机虚拟环境。\n"
        "建议新建环境并执行 python -m pip install -r requirements/cardio_joint_cpu_20261114.txt，再执行 python -m pip install -e . --no-deps。\n"
        "运行 python scripts/run_cardio_joint_release.py --verify 只核验两个已完成周期。运行 python -m pytest -q 可复核小型合成测试。\n"
        "新实验需另开run_id/输出目录；不得覆盖封存结果或根据既有功能命中调参。\n"
        "包中含实际读取的图、匹配池和功能/队列表，不包含完整原始数据库下载镜像。\n"
        "没有私有患者资料，没有新增盲测或IVUS临床验证；源研究和用途限制见方案与结果。\n")
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for row in files:
            archive.write(root / row["path"], arcname=row["path"])
        archive.writestr("bundle_manifest.json", json.dumps(metadata, ensure_ascii=False, indent=2))
        archive.writestr("CARDIO_BUNDLE_README.md", readme)
    with zipfile.ZipFile(output) as archive:
        if archive.testzip() is not None:
            raise ValueError("ZIP CRC verification failed")
        for row in files:
            digest = hashlib.sha256()
            with archive.open(row["path"]) as stream:
                while block := stream.read(1024 * 1024):
                    digest.update(block)
            if digest.hexdigest() != row["sha256"]:
                raise ValueError("Packaged bytes differ: " + row["path"])
    LOGGER.info("bundle_verified files=%d compressed_bytes=%d path=%s", len(files), output.stat().st_size, output)


if __name__ == "__main__":
    main()
