"""Verify the original aggregate reproduction and Undiac confidence analysis.
Optional complete Wild/Full per-question prediction tables enable the original
Phase 2 instance comparisons. The supplied archives do not contain those two
full-test tables. Do not substitute final-only Full for the entire test split.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'work/phase2'


def read(path):return pd.read_csv(path,dtype={'ID':str})


def summarize_baseline():
    old=pd.read_csv(ROOT/'analysis/baseline_comparison/baseline_comparison.csv')
    rows=[]
    for condition,task in [('undiac','arabicmmlu_undiac'),('wild','arabicmmlu'),('full','arabicmmlu_full')]:
        folder=ROOT/'outputs/baseline'/condition
        files=list(folder.glob('results_*.json'));assert len(files)==1
        j=json.loads(files[0].read_text());acc=100*j['results'][task]['acc,none']
        paper=float(old.loc[old.condition.eq(condition),'paper_accuracy'].iloc[0]);runtime=int((folder/'runtime_seconds.txt').read_text())
        rows.append(dict(condition=condition,paper_accuracy=paper,reproduced_accuracy=acc,difference_pp=acc-paper,runtime_seconds=runtime))
    result=pd.DataFrame(rows);pd.testing.assert_frame_equal(result,old,check_dtype=False,atol=1e-12,rtol=1e-12)
    return result


def confidence(scores):
    d=scores.copy();d['Quartile']=pd.qcut(d.Top2_Margin,4,labels=['Q1','Q2','Q3','Q4'])
    out=d.groupby('Quartile',observed=True).Pass1_Correct.agg(N='size',Correct='sum',Accuracy='mean').reset_index()
    out['Accuracy_%']=100*out.pop('Accuracy');out['Error_Rate_%']=100-out['Accuracy_%']
    return d,out


def instance_analysis(base,predictions):
    """Predictions must contain ID, Prediction, Answer_Key for all 14,455 items."""
    assert len(predictions)==14455 and predictions.ID.is_unique and set(predictions.ID)==set(base.ID)
    joined=base.merge(predictions,on='ID',validate='one_to_one',suffixes=('_Undiac','_Other'))
    assert joined.Answer_Key_Undiac.eq(joined.Answer_Key_Other).all()
    before=joined.Pass1_Prediction.eq(joined.Answer_Key_Undiac);after=joined.Prediction.eq(joined.Answer_Key_Other)
    benefit=~before&after
    counts={'Correct_to_Correct':int((before&after).sum()),'Wrong_to_Wrong':int((~before&~after).sum()),'Wrong_to_Correct':int(benefit.sum()),'Correct_to_Wrong':int((before&~after).sum())}
    quartile=joined.assign(Beneficial=benefit).groupby('Quartile',observed=True).Beneficial.sum().reset_index()
    quartile['Share_of_Benefit_%']=100*quartile.Beneficial/max(1,int(benefit.sum()))
    return counts,quartile


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--wild',type=Path);ap.add_argument('--full',type=Path);args=ap.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    baseline=summarize_baseline();baseline.to_csv(OUT/'baseline_comparison.csv',index=False)
    scores=read(ROOT/'data/phase3/ArabicMMLU_undiac_pass1_scores.csv');assert len(scores)==14455 and scores.ID.is_unique and scores.Pass1_Correct.sum()==9025
    base,q=confidence(scores);q.to_csv(OUT/'undiac_confidence_quartiles.csv',index=False);print(baseline.to_string(index=False));print(q.to_string(index=False))
    for condition,path in [('wild',args.wild),('full',args.full)]:
        if path is None:continue
        counts,quartiles=instance_analysis(base,read(path));(OUT/f'{condition}_transitions.json').write_text(json.dumps(counts,indent=2));quartiles.to_csv(OUT/f'{condition}_benefit_by_quartile.csv',index=False)
        print(condition,counts)
    if not (args.wild and args.full):print('Full-test Wild/Full instance tables are not bundled; optional instance analysis requires these original predictions.')

if __name__=='__main__':main()
