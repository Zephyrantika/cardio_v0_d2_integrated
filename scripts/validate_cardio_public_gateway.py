"""Replay frozen NHANES inputs through the shared cohort gateway."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from cardio_mechanism_system.cohort_gateway import encode_cohort,subject_partitions
from cardio_mechanism_system.cohort_inference import infer_episodes
from cardio_mechanism_system.io import write_json,file_hash,configure_logger
from cardio_mechanism_system.public_research_signal import FEATURES
ROOT=Path(__file__).resolve().parents[1]

def main() -> None:
    c=json.loads((ROOT/'configs/cardio_public_translation.json').read_text(encoding='utf-8'));out,data=ROOT/c['output'],ROOT/c['processed']
    if (out/'completion_manifest.json').exists():raise ValueError('Completed run immutable')
    source=ROOT/'data/processed/nhanes_feasibility/nhanes_2015_2018_20261027_v1/common_support_measurements.parquet'
    ref=ROOT/c['reference_knots'];d=pd.read_parquet(source)
    d['subject_id']=d.participant_id.astype(str);d['site_id']='NHANES_PUBLIC';d['visit_id']=d.cycle
    # Public export lacks exact dates. These dates are administrative interoperability
    # anchors only, not observed dates or a claim of prospective temporal validation.
    d['index_time']=d.cycle.map({'2015-2016':'2016-12-31T00:00:00Z','2017-2018':'2018-12-31T00:00:00Z'})
    d['measurement_time']=d.index_time;d['assay_scale']='NHANES_2017';d['value']=d.value_2017_scale
    from cardio_mechanism_system.cohort_gateway import REQUIRED
    measurements=d[REQUIRED].copy()
    episodes,audit,qc=encode_cohort(measurements,pd.read_parquet(ref),trusted_public=True)
    episodes.to_parquet(data/'public_gateway_episodes.parquet',index=False);audit.to_parquet(data/'public_gateway_measurement_audit.parquet',index=False)
    old=pd.read_parquet(ROOT/'data/processed/nhanes_network_research/nhanes_network_20261027_v1/participant_research_signals.parquet').set_index('participant_id')
    aligned=episodes.set_index('subject_id').reindex(old.index)
    checks={f:float(np.max(np.abs(aligned[f].to_numpy(float)-old[f].to_numpy(float)))) for f in FEATURES}
    if any(v>1e-12 for v in checks.values()) or not np.array_equal(aligned.network_evaluable,old.network_evaluable):raise ValueError('Gateway does not reproduce frozen public signals')
    records=[]
    for (cycle,feature),group in d.groupby(['cycle','feature']):
        knots=pd.read_parquet(ref);knots=knots.loc[knots.feature.eq(feature)];v=group.value.to_numpy(float)
        records.append({'cycle':cycle,'feature':feature,'n':len(group),'below_reference_minimum':int((v<knots.value.min()).sum()),
            'above_reference_maximum':int((v>knots.value.max()).sum()),'min':float(v.min()),'median':float(np.median(v)),'max':float(v.max()),
            'clinical_outcomes_used':False,'reference_refitted':False})
    pd.DataFrame(records).to_parquet(data/'public_cross_cycle_applicability.parquet',index=False)
    profiles=pd.read_parquet(ROOT/'data/processed/nhanes_network_research/nhanes_network_20261027_v1/research_profiles.parquet')
    examples=profiles.loc[profiles.scope.eq('selected_input_extreme_not_typical_patient')]
    selected=episodes.loc[episodes.subject_id.isin(examples.source_participant_id)].copy()
    inference=out/'public_gateway_inference'
    if not (inference/'inference_receipt.json').exists():infer_episodes(selected,ROOT,inference,maximum_episodes=3)
    registry=pd.read_parquet(inference/'inference_registry.parquet');ranking_checks=[]
    for row in registry.itertuples(index=False):
        matched=examples.loc[examples.source_participant_id.eq(row.subject_id)]
        new=pd.read_parquet(inference/row.folder/'mechanism_support_ranking.parquet')
        for example in matched.itertuples(index=False):
            parent=ROOT/'outputs/nhanes_network_research/nhanes_network_20261027_v1/profiles'/example.profile_id/'mechanism_support_ranking.parquet'
            prior=pd.read_parquet(parent);ok=new.gene_id.equals(prior.gene_id) and np.allclose(new.score,prior.score,rtol=0,atol=1e-12)
            if not ok:raise ValueError('Actual graph inference differs from frozen public example')
            ranking_checks.append({'profile_id':example.profile_id,'exact_gene_order_and_scores':bool(ok),'parent_sha256':file_hash(parent)})
    subject_partitions(episodes).to_parquet(data/'public_gateway_subject_partitions.parquet',index=False)
    write_json(out/'public_gateway_validation.json',{**qc,'public_participants':len(episodes),'maximum_signal_abs_error':checks,
        'actual_graph_inference_checks':ranking_checks,'public_measurements_sha256':file_hash(source),'reference_sha256':file_hash(ref),
        'public_date_fields':'administrative_cycle_end_anchors_not_observed_dates','prospective_time_validation':False,
        'private_patient_data_used':False,'clinical_calibration_validated':False,'public_reference_reused_no_refit':True})
    configure_logger().info('stage=public_gateway status=passed participants=%s examples=%s',len(episodes),len(ranking_checks))

if __name__=='__main__':main()
