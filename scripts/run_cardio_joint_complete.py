"""Complete the registered cycles using an exactly equivalent faster readout."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if os.name == "nt":
    os.environ["PATH"] = str(Path(sys.executable).parent / "Library/bin") + os.pathsep + os.environ.get("PATH", "")
sys.path.insert(0, str(ROOT / "src"))

from threadpoolctl import threadpool_limits
from cardio_mechanism_system.io import configure_logger, write_json
from cardio_mechanism_system.joint_cycle import relative_hashes, verify_hashes
from cardio_mechanism_system.joint_fused_cycle import FusedCycle, configure_methods
from cardio_mechanism_system.joint_readout_fast import enable_fast_readout

# Windows spawn reimports this module. Each worker receives the same registered
# readout replacement before its FusedCycle is constructed.
enable_fast_readout()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--stage", choices=["all", "prepare", "calibrate", "candidates", "nulls", "stability", "explain", "evaluate", "report", "test", "verify"], default="all")
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 11):
        parser.error("Python 3.11 required")
    root = args.root.resolve()
    configure_logger(); configure_methods()
    config = root / "configs/cardio_joint_fused.json"
    cycle = FusedCycle(root, config)
    protocol = cycle.out / "performance_protocol.json"
    sources = [root / "src/cardio_mechanism_system/joint_readout_fast.py", root / "scripts/run_cardio_joint_complete.py",
               root / "tests/cardio_system/test_joint_readout_fast.py"]
    if protocol.exists():
        value = json.loads(protocol.read_text(encoding="utf-8"))
        verify_hashes(root, value["inputs"]); verify_hashes(root, value["snapshots"])
    else:
        if (cycle.out / "completion_manifest.json").exists():
            raise ValueError("Cannot add a technical protocol to a sealed run")
        archive = cycle.out / "technical_sources"
        archive.mkdir(parents=True, exist_ok=True)
        copies = []
        for source in sources:
            target = archive / source.name
            if target.exists():
                raise FileExistsError("Unexpected technical snapshot already exists")
            shutil.copyfile(source, target); copies.append(target)
        value = {"inputs": relative_hashes(root, sources), "snapshots": relative_hashes(root, copies),
                 "change": "replace repeated pandas component slicing by identical NumPy indexing",
                 "objective_solver_tolerances_parameters_unchanged": True,
                 "previous_completed_null_batches_reused": True,
                 "bitwise_component_equality_checked_on_synthetic_and_four_observed_profiles": True}
        write_json(protocol, value)
    if args.stage == "all":
        subprocess.run([sys.executable, str(root / "scripts/run_cardio_joint_cycle.py"), "--root", str(root)], check=True)
    with threadpool_limits(limits=1):
        cycle.run(args.stage)


if __name__ == "__main__":
    main()
