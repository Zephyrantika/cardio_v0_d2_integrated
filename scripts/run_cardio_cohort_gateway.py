"""Validate local private cohort input and optionally run research mechanism inference."""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import pandas as pd
from cardio_mechanism_system.clinical_signal import clinical_calibration_template
from cardio_mechanism_system.cohort_gateway import REQUIRED,KEYS,compatibility_template,encode_cohort,subject_partitions,validate_outcomes
from cardio_mechanism_system.cohort_inference import infer_episodes
from cardio_mechanism_system.io import file_hash,write_json,configure_logger
ROOT=Path(__file__).resolve().parents[1]
REFERENCE=ROOT/'data/processed/nhanes_network_research/nhanes_network_20261027_v1/reference_knots.parquet'

def read_table(path: Path) -> pd.DataFrame:
    """Read a local long table preserving string IDs and CSV missing values."""
    if path.suffix.lower()=='.parquet':return pd.read_parquet(path)
    if path.suffix.lower()=='.csv':return pd.read_csv(path,dtype={k:'string' for k in KEYS},encoding='utf-8-sig')
    raise ValueError('Only CSV or Parquet cohort tables are supported')

def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path)
    parser.add_argument('--output',required=True,type=Path);parser.add_argument('--template',action='store_true')
    parser.add_argument('--compatibility',type=Path);parser.add_argument('--outcomes',type=Path)
    parser.add_argument('--infer',action='store_true');parser.add_argument('--maximum-episodes',type=int,default=10)
    parser.add_argument('--lookback-days',type=int,default=365)
    parser.add_argument('--split-mode',choices=['subject_hash','temporal','site_holdout'],default='subject_hash')
    parser.add_argument('--cutoff');parser.add_argument('--holdout-site',action='append');args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    if args.template:
        pd.DataFrame(columns=REQUIRED).to_csv(args.output/'measurements_template.csv',index=False,encoding='utf-8-sig')
        pd.DataFrame(columns=KEYS+['outcome_time','endpoint','value','unit']).to_csv(args.output/'outcomes_template.csv',index=False,encoding='utf-8-sig')
        write_json(args.output/'laboratory_compatibility_template.json',compatibility_template())
        write_json(args.output/'clinical_calibration_disabled.json',clinical_calibration_template());return
    if args.input is None:raise ValueError('--input or --template required')
    inputs=read_table(args.input);policy=json.loads(args.compatibility.read_text(encoding='utf-8')) if args.compatibility else None
    episodes,audit,qc=encode_cohort(inputs,pd.read_parquet(REFERENCE),lookback_days=args.lookback_days,compatibility=policy)
    episodes.to_parquet(args.output/'episodes.parquet',index=False);audit.to_parquet(args.output/'measurement_audit.parquet',index=False)
    subject_partitions(episodes,mode=args.split_mode,cutoff=args.cutoff,holdout_sites=args.holdout_site).to_parquet(args.output/'subject_partitions.parquet',index=False)
    write_json(args.output/'validation_receipt.json',{'utc':datetime.now(timezone.utc).isoformat(),**qc,
        'input_sha256':file_hash(args.input),'reference_sha256':file_hash(REFERENCE),
        'compatibility_sha256':file_hash(args.compatibility) if args.compatibility else None,'private_output_local_only':True,
        'public_package_includes_this_output':False,'time_split_validation_performed':False,'site_holdout_validation_performed':False})
    if args.outcomes:
        outcome_audit,receipt=validate_outcomes(read_table(args.outcomes),episodes)
        outcome_audit.to_parquet(args.output/'separate_outcome_registry.parquet',index=False);write_json(args.output/'separate_outcome_receipt.json',receipt)
    if args.infer:infer_episodes(episodes,ROOT,args.output/'mechanism_inference',maximum_episodes=args.maximum_episodes)
    configure_logger().info('stage=local_cohort_gateway episodes=%s evaluable=%s',len(episodes),qc['network_evaluable_episodes'])

if __name__=='__main__':main()
