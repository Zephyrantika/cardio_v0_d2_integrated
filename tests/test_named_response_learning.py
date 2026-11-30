"""Keep whole targets held out and late collection outcomes out of model fitting."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import evaluate_cardio_named_response as runner


def test_late_collection_labels_do_not_change_predictions_or_train_mean(tmp_path,monkeypatch):
    rng=np.random.default_rng(19);genes=[str(i) for i in range(1,51)];x=rng.normal(size=(50,3))
    for name in ['plaque_target_features','control_target_features']:
        pd.DataFrame({'gene_id':genes,'a':x[:,0],'b':x[:,1],'c':x[:,2]}).to_parquet(tmp_path/(name+'.parquet'),index=False)
    rows=[]
    for i,gene in enumerate(genes):
        for collection,factor in [('11AMDox',1.),('2PMDox1',10000.),('2PMDox2',-10000.)]:
            for lane in range(1,5):rows.append({'gene_id':gene,'collection':collection,'lane':lane,'p1':factor*x[i,0],'p2':factor*x[i,1]})
    lanes=pd.DataFrame(rows)
    monkeypatch.setattr(runner,'P',tmp_path)
    monkeypatch.setitem(runner.C,'bootstrap_target_draws',10)
    runner.learning(lanes,['p1','p2'])
    pred=pd.read_parquet(tmp_path/'out_of_fold_predictions.parquet');folds=pd.read_parquet(tmp_path/'target_folds.parquet')
    assert pred.groupby('gene_id').fold.nunique().eq(1).all()
    pivot=pred.pivot(index=['gene_id','program_id','method'],columns='collection',values='predicted')
    np.testing.assert_allclose(pivot['11AMDox'],pivot['2PMDox1']);np.testing.assert_allclose(pivot['11AMDox'],pivot['2PMDox2'])
    truth=lanes.loc[lanes.collection.eq('11AMDox')].groupby('gene_id')[['p1','p2']].mean()
    for fold in range(5):
        mean=truth.loc[folds.loc[folds.fold.ne(fold),'gene_id']].mean()
        actual=pred.loc[pred.fold.eq(fold)&pred.method.eq('training_target_mean')]
        np.testing.assert_allclose(actual.predicted,actual.program_id.map(mean))
