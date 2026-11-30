"""方向二（v1d2）完整整合的命令行入口。

用法：
    python scripts/run_v1d2_full.py --stage verify
    python scripts/run_v1d2_full.py --stage table
    python scripts/run_v1d2_full.py --stage grade --disease MONDO:0007269 --fold 0
    python scripts/run_v1d2_full.py --stage compare            # 五折合并对照（冻结结果）
    python scripts/run_v1d2_full.py --stage compare --fold 0   # 单折对照
    python scripts/run_v1d2_full.py --stage reproduce --fold 0 --draws 100 --runs 20
    python scripts/run_v1d2_full.py --stage five-fold --draws 100 --runs 20
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cardio_mechanism_system.v1d2_full import (  # noqa: E402
    compare_five_fold,
    compare_frozen,
    graded_row,
    module_table,
    reproduce_five_fold,
    run_pipeline,
    verify_bundle,
)

LOGGER = logging.getLogger("v1d2_full")


def main() -> int:
    parser = argparse.ArgumentParser(description="方向二完整整合入口")
    parser.add_argument(
        "--stage",
        choices=["verify", "table", "grade", "compare", "reproduce", "five-fold"],
        required=True,
    )
    parser.add_argument("--disease", default=None)
    parser.add_argument("--fold", type=int, default=-1)
    parser.add_argument("--draws", type=int, default=100)
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if args.stage == "verify":
        payload = verify_bundle()
        LOGGER.info("bundle complete=%s size_mb=%s", payload["all_present"], payload["size_mb"])
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    if args.stage == "table":
        table = module_table()
        out = args.out or ROOT / "outputs" / "v1d2_module_table.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(out, index=False, encoding="utf-8-sig")
        LOGGER.info("rows=%d grades=%s out=%s", len(table), table["grade"].value_counts().to_dict(), out)
        return 0

    if args.stage == "grade":
        if not args.disease:
            parser.error("--stage grade 需要 --disease")
        fold = 0 if args.fold < 0 else args.fold
        row = graded_row(args.disease, fold)
        printable = {k: (float(v) if isinstance(v, (int, float)) else str(v)) for k, v in row.items()}
        print(json.dumps(printable, ensure_ascii=False, indent=2))
        return 0

    if args.stage == "compare":
        payload = compare_five_fold() if args.fold < 0 else compare_frozen(args.fold)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    if args.stage == "reproduce":
        fold = 0 if args.fold < 0 else args.fold
        result = run_pipeline(fold=fold, draws=args.draws, runs=args.runs)
        payload = {"fold": result.fold, "grades": result.grade_counts,
                   "fraction_a": round(result.fraction_a, 4), "dir": result.output_dir}
        LOGGER.info("reproduce done: %s", payload)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    payload = reproduce_five_fold(draws=args.draws, runs=args.runs)
    LOGGER.info("five-fold done: A=%d/%d", payload["A"], payload["total"])
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
