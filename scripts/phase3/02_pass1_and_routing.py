"""Recheck original Pass-1 scores, calibrate tau, and freeze final routing.
Uses saved scores, no model calls. Gold is used only in calibration/evaluation.
"""
import numpy as np
import pandas as pd
from common import ROOT, DATA, OUTPUTS, WORK, CONFIG, FIELDS, read_csv, save_csv, save_json

def main():
    scores=read_csv(DATA/'ArabicMMLU_undiac_pass1_scores.csv')
    selective=read_csv(DATA/'ArabicMMLU_selective_test.csv',keep_default_na=False)
    split=read_csv(ROOT/'metadata/ArabicMMLU_frozen_eval_split.csv')
    for df in [scores,selective,split]: assert len(df)==14455 and df.ID.is_unique
    assert set(scores.ID)==set(selective.ID)==set(split.ID)
    assert selective.set_index('ID')['Evaluation_Split'].sort_index().equals(split.set_index('ID')['Evaluation_Split'].sort_index())
    assert selective.set_index('ID')['Answer Key'].sort_index().equals(scores.set_index('ID').Answer_Key.sort_index())
    assert tuple(selective[c].sum() for c in ['candidate_count','copied_words','eligible'])==(103851,102792,13950)
    for row in scores.itertuples(index=False):
        labels=row.Option_Labels.split(',')
        ll=np.array([getattr(row,'LL_'+c) for c in labels],dtype=float)
        assert len(labels)==row.Num_Options and np.isfinite(ll).all()
        probs=np.exp(ll-ll.max());probs/=probs.sum()
        top=np.sort(probs)[-2:]
        assert np.isclose(top[1]-top[0],row.Top2_Margin,rtol=0,atol=1e-12)
        assert labels[int(ll.argmax())]==row.Pass1_Prediction
        assert int(row.Answer_Key==row.Pass1_Prediction)==row.Pass1_Correct
    assert scores.Pass1_Correct.sum()==9025
    joined=scores.merge(selective[['ID','eligible','copied_words','candidate_count','Evaluation_Split']],on='ID',validate='one_to_one')
    cal=joined[joined.Evaluation_Split.eq('calibration')].copy()
    final=joined[joined.Evaluation_Split.eq('final')].drop(columns=['Answer_Key','Pass1_Correct']).copy()
    assert (len(cal),len(final))==(2168,12287)
    # The archived final input order is authoritative (preserve original job ordering).
    for actual,name in [(cal,'ArabicMMLU_calibration_pass1.csv'),(final,'ArabicMMLU_final_pass1_no_labels.csv')]:
        old=read_csv(DATA/name)
        pd.testing.assert_frame_equal(actual.set_index('ID').sort_index()[old.columns.drop('ID')],old.set_index('ID').sort_index(),check_dtype=False,rtol=1e-12,atol=1e-12)
    final=read_csv(DATA/'ArabicMMLU_final_pass1_no_labels.csv',keep_default_na=False)
    p2=read_csv(OUTPUTS/'calibration/ArabicMMLU_calibration_pass2_predictions.csv')
    replay=WORK/'parsed/calibration/ArabicMMLU_calibration_pass2_predictions.csv'
    if replay.exists():
        parsed=read_csv(replay);pd.testing.assert_frame_equal(parsed,p2,check_dtype=False,rtol=1e-12,atol=1e-12);p2=parsed
    assert len(p2)==650 and p2.ID.is_unique and set(p2.ID)<=set(cal.ID)
    jobs=read_csv(DATA/'requests/calibration/calibration_pass2_budget_sweep_jobs.csv',keep_default_na=False)
    assert set(jobs.ID)==set(p2.ID)
    # Original 650-query calibration budget supplies all scores required by the grid.
    assert set(cal[cal.eligible.eq(1)].sort_values('Top2_Margin').head(650).ID)==set(p2.ID)
    df=cal.merge(p2[['ID','Pass2_Prediction']],on='ID',how='left',validate='one_to_one')
    rows=[]
    for tau in CONFIG['threshold_grid']:
        trigger=df.Top2_Margin.lt(tau)&df.eligible.eq(1)
        assert df.loc[trigger,'Pass2_Prediction'].notna().all()
        pred=df.Pass1_Prediction.copy();pred.loc[trigger]=df.loc[trigger,'Pass2_Prediction']
        correct=int(pred.eq(df.Answer_Key).sum())
        rows.append({'Threshold':tau,'Adaptive_Accuracy_%':100*correct/len(df),'Correct_Answers':correct,'Triggered':int(trigger.sum()),'Trigger_Rate_%':100*trigger.mean()})
    sweep=pd.DataFrame(rows)
    archived_sweep=read_csv(ROOT/'analysis/phase3_quantitative/calibration/calibration_direct_threshold_sweep.csv')
    pd.testing.assert_frame_equal(sweep, archived_sweep, check_dtype=False, rtol=1e-12, atol=1e-12)
    best=sweep.sort_values(['Correct_Answers','Threshold'],ascending=[False,True]).iloc[0]
    tau=float(best.Threshold);assert tau==CONFIG['threshold']==.08
    out=WORK/'calibration';save_csv(sweep,out/'calibration_direct_threshold_sweep.csv')
    final['trigger_pass2']=(final.Top2_Margin.lt(tau)&final.eligible.eq(1)).astype(int)
    plan=final[['ID','Pass1_Prediction','Top2_Margin','eligible','trigger_pass2']]
    old=read_csv(DATA/'requests/adaptive_selective/final_routing_plan_tau008.csv')
    pd.testing.assert_frame_equal(plan.reset_index(drop=True),old,check_dtype=False,rtol=1e-12,atol=1e-12)
    ids=plan.loc[plan.trigger_pass2.eq(1),'ID'];assert len(ids)==622
    jobs=selective.set_index('ID').loc[ids,FIELDS].reset_index()
    oldjobs=read_csv(DATA/'requests/adaptive_selective/final_pass2_jobs_tau008.csv',keep_default_na=False)
    pd.testing.assert_frame_equal(jobs,oldjobs,check_dtype=False)
    save_csv(plan,out/'final_routing_plan_tau008.csv');save_csv(jobs,out/'final_pass2_jobs_tau008.csv')
    save_json({'tau':tau,'calibration_accuracy_percent':float(best['Adaptive_Accuracy_%']),'calibration_triggered':int(best.Triggered),'final_triggered':len(ids),'final_size':len(final)},out/'selected_threshold.json')
    print(sweep.to_string(index=False));print('Frozen threshold and 622 final IDs verified.')

if __name__=='__main__': main()
