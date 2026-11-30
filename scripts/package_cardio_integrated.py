"""Bundle the integrated result plus its verified historical inputs for servers."""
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
sys.path.insert(0,str(ROOT / "src"))
from cardio_mechanism_system.io import configure_logger, file_hash
from cardio_mechanism_system.joint_cycle import verify_hashes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--output",type=Path,default=Path("dist/cardio_integrated_server_20261114.zip"))
    args = parser.parse_args()
    configure_logger()
    root = args.root.resolve()
    paths: set[Path] = set()
    for folder in ["cardio_joint/joint_mechanism_20261114_v1","cardio_joint/joint_fused_20261114_v1","cardio_integrated/integrated_20261114_v1"]:
        out = root / "outputs" / folder
        seal = out / "completion_manifest.json"
        value = json.loads(seal.read_text(encoding="utf-8"))
        if value["status"] != "complete":
            raise ValueError("Cannot package unfinished run")
        for group in ["inputs","outputs"]:
            verify_hashes(root,value[group])
            paths.update(root / name for name in value[group])
        paths.add(seal)
        protocol = json.loads((out / "evaluation_protocol.json").read_text(encoding="utf-8"))
        for group in ["inputs","frozen_candidates"]:
            verify_hashes(root,protocol[group])
            paths.update(root / name for name in protocol[group])
    suffixes = {".py",".md",".json",".yaml",".yml",".txt",".tsv",".csv",".toml",".R",".obo",".hpoa"}
    for folder in ["src","tests","configs","scripts","docs","requirements","examples"]:
        paths.update(p for p in (root / folder).rglob("*") if p.is_file() and "__pycache__" not in p.parts and p.suffix in suffixes)
    paths.update(root.glob("*.md")); paths.add(root / "pyproject.toml")
    output = args.output if args.output.is_absolute() else root / args.output
    if output.exists():
        raise FileExistsError("Bundle exists; choose another output")
    output.parent.mkdir(parents=True,exist_ok=True)
    files = []
    for path in sorted(paths):
        if not path.resolve().is_relative_to(root):
            raise ValueError("Bundle path escapes root")
        files.append(dict(path=path.relative_to(root).as_posix(),bytes=path.stat().st_size,sha256=file_hash(path)))
    metadata = dict(created_utc=datetime.now(timezone.utc).isoformat(),files=files,python="3.11",private_data=False,
        new_independent_validation=False,clinical_validation=False,default_method="C0_clamped_Leiden")
    with zipfile.ZipFile(output,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        for row in files:
            archive.write(root / row["path"],arcname=row["path"])
        archive.writestr("bundle_manifest.json",json.dumps(metadata,ensure_ascii=False,indent=2))
        archive.writestr("INTEGRATED_BUNDLE_README.md","# 心血管整合版服务器包\n\n先读CARDIO_INTEGRATED_GUIDE.md和CARDIO_INTEGRATED_ENTRY.md。\n"
            "Python3.11、CPU；依赖版本见requirements/cardio_joint_cpu_20261114.txt。\n"
            "执行python scripts/run_cardio_integrated.py --stage verify核验，python -m pytest -q运行合成测试。\n"
            "包含实际物化输入和三轮封存结果；无虚拟环境、完整原始数据库镜像或私有临床数据。\n")
    with zipfile.ZipFile(output) as archive:
        if archive.testzip() is not None:
            raise ValueError("ZIP CRC failed")
        for row in files:
            digest = hashlib.sha256()
            with archive.open(row["path"]) as stream:
                while block := stream.read(1024*1024):
                    digest.update(block)
            if digest.hexdigest() != row["sha256"]:
                raise ValueError("Bundle hash mismatch: "+row["path"])
    logging.getLogger("cardio_mechanism_system.integrated_package").info("bundle_verified files=%d bytes=%d path=%s",len(files),output.stat().st_size,output)


if __name__ == "__main__":
    main()
