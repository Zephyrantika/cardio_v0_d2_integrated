"""Register a long-term plan without pretending its future scientific work ran."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import shutil

import pandas as pd

from cardio_mechanism_system.io import configure_logger, file_hash, write_json

ROOT = Path(__file__).resolve().parents[1]
RUN = "program_20261027_v1"
BASELINES = {
    "new_functional_cycle": "outputs/cardio_new_sources/new_sources_20261027_v1/completion_manifest.json",
    "source_holdout": "outputs/cardio_source_compare/source_compare_20261027_v2/completion_manifest.json",
    "branch_modules": "outputs/cardio_branch_modules/branch_modules_20261027_v1/completion_manifest.json",
    "edge_diagnostics": "outputs/cardio_diagnostics/signal_edge_diagnostics_20261027_v1/completion_manifest.json",
    "lipid_consensus": "outputs/cardio_consensus/lipid_consensus_20261027_v1/completion_manifest.json",
    "candidate_catalogue": "data/processed/candidate_scope/candidate_scope_20261023/candidates.parquet",
    "phenotype_source_records": "data/processed/background_scope/scope_20261022_final/fold_0/all_disease/phenotype_sources.parquet",
    "phenotype_gene_edges": "data/processed/evidence_channels/channels_20261023/fold_0/phenotype_gene_edges.parquet",
    "simplified_baseline": "configs/cardio_simplified.yaml",
    "source_holdout_config": "configs/cardio_source_compare.yaml",
}
STAGES = [
    ("P0", "总计划与基线登记", []),
    ("P1", "任务、标识与来源台账", ["P0"]),
    ("P2", "原图与来源处理图对照", ["P1"]),
    ("P3", "机制稳定性验收", ["P2"]),
    ("P4", "节点贡献与统一研究输出", ["P3"]),
    ("P5", "效果检验与算法取舍", ["P4"]),
    ("P6", "独立复核、封存和交付", ["P5"]),
]


def main() -> None:
    """Persist audited prerequisites and a future queue, with no scientific runs."""
    out = ROOT / "outputs/cardio_continuous_program" / RUN
    state_path = ROOT / "CARDIO_PROJECT_STATE.json"
    if state_path.exists():
        raise FileExistsError("Existing live project state must not be reset; resume its next action")
    out.mkdir(parents=True, exist_ok=True)
    prerequisites = []
    for name, relative in BASELINES.items():
        path = ROOT / relative
        if not path.is_file():
            raise FileNotFoundError("Missing planning prerequisite: " + relative)
        record = {"name": name, "path": relative, "bytes": path.stat().st_size,
                  "sha256": file_hash(path), "status": "present_hashed_not_full_run_reverified"}
        if path.suffix == ".parquet":
            frame = pd.read_parquet(path)
            record.update(rows=len(frame), columns=list(frame.columns))
        prerequisites.append(record)
    write_json(out / "baseline_prerequisites.json", prerequisites)
    plan_path = ROOT / "CARDIO_CONTINUOUS_EXECUTION_PLAN.md"
    continue_path = ROOT / "CONTINUE_HERE.md"
    stages = [{"id": key, "name": name, "depends_on": depends,
        "status": "verification_pending" if key == "P0" else "not_started",
        "completion_evidence": []} for key, name, depends in STAGES]
    state = {
        "schema_version": 1, "program_id": RUN, "updated_utc": datetime.now(timezone.utc).isoformat(),
        "timezone_for_user_reports": "Asia/Shanghai",
        "user_authorization": "完整方案持续推进，常规阶段不要求用户逐次回复继续",
        "plan": {"path": plan_path.relative_to(ROOT).as_posix(), "sha256": file_hash(plan_path)},
        "resume_instructions": {"path": continue_path.relative_to(ROOT).as_posix(), "sha256": file_hash(continue_path)},
        "status": "plan_written_verification_pending", "current_stage": "P0",
        "next_stage": "P1", "stages": stages,
        "next_action": {
            "task": "核对来源和聚合边的逐记录追溯；统一任务与标识策略；先审真实重复及来源覆盖再冻结A1/A2",
            "allowed_without_routine_user_confirmation": True,
            "start_after": "P0_plan_delivery_verified",
            "preferred_new_run_id": "source_repair_cycle_20261027_v1",
            "scientific_run_already_started": False,
            "inputs": [BASELINES[n] for n in ["candidate_catalogue", "phenotype_source_records", "phenotype_gene_edges"]],
            "outputs_to_create": ["task_registry.parquet", "identifier_audit.parquet", "source_ledger.parquet", "source_coverage.json", "protocol.json"]},
        "execution_policy": {
            "routine_continue_prompt_required": False, "finish_cycle_before_yielding_for_routine_next_step": True,
            "preserve_completed_runs": True, "unknown_sources_treated_as_proven_independent": False,
            "new_holdout_unavailable_blocks_development_delivery": False,
            "small_sample_learning_requires_separate_same_endpoint_studies": True,
            "maximum_graph_arms_first_cycle": 3, "maximum_additional_module_comparators": 1,
            "maximum_targeted_source_search_rounds": 2, "maximum_candidate_studies_per_search_round": 3},
        "scientific_defaults": {"experimental_gene_ranking": "HiPhive_PoPS_equal_RRF_k60",
            "historical_CLI_unified": False, "mechanism_propagation": "clamped_harmonic_diffusion",
            "module_baseline": "weighted_Leiden", "new_algorithms_implemented_by_this_plan": False},
        "external_conditions": [{"task": "clinical_IVUS_validation", "status": "waiting_external_data",
            "blocking_public_data_cycle": False, "patient_data_available": False,
            "request_same_missing_patient_data_again": False}],
        "baseline_prerequisites": {"path": (out / "baseline_prerequisites.json").relative_to(ROOT).as_posix(),
            "sha256": file_hash(out / "baseline_prerequisites.json")},
        "latest_completed_scientific_run": "new_sources_20261027_v1",
        "existing_runner": {"path": "scripts/run_cardio_public_cycle.py",
            "scope": "previous_completed_new_sources_cycle_only", "implements_future_P1_to_P6": False},
        "automatic_background_or_scheduled_execution_configured": False,
        "latest_full_tests": {"tests_passed": 939, "source": "outputs/cardio_new_sources/new_sources_20261027_v1/pytest_receipt.json",
                              "new_plan_task_tests": "pending"},
    }
    write_json(state_path, state)
    for source in [plan_path, continue_path, state_path]:
        shutil.copy2(source, out / source.name)
    configure_logger().info("stage=continuous_program_plan status=registered prerequisites=%s future_scientific_tasks_started=false", len(prerequisites))


if __name__ == "__main__":
    main()
