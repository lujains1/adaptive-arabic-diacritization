"""Recompute scientific results from frozen gold, routes and model predictions.
The default replays parsed archived samples. No final-set threshold tuning.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from common import DATA, OUTPUTS, ANALYSIS, WORK, CONFIG, read_csv, save_csv, save_json


def transitions(before,after):
    return {'Correct_to_Correct':int((before&after).sum()),'Correct_to_Wrong':int((before&~after).sum()),'Wrong_to_Correct':int((~before&after).sum()),'Wrong_to_Wrong':int((~before&~after).sum())}


def compare_json(actual,path):
    expected=json.loads(path.read_text())
    def verify(a,b):
        if isinstance(b,dict):
            assert set(a)==set(b)
            for k in b:verify(a[k],b[k])
        elif isinstance(b,(int,float)):assert np.isclose(a,b,rtol=1e-12,atol=1e-12),(a,b)
        else:assert a==b,(a,b)
    verify(actual,expected)


def evaluate(pred_dir,verify=True,out=WORK/'evaluation'):
    gold=read_csv(DATA/'offline/final_gold_offline_only.csv')
    full=read_csv(DATA/'offline/final_full_predictions_offline.csv')
    route=read_csv(DATA/'requests/adaptive_selective/final_routing_plan_tau008.csv')
    manifest=read_csv(DATA/'requests/fixed_selective/fixed_selective_reuse_manifest.csv')
    p2=read_csv(pred_dir/'adaptive_selective/ArabicMMLU_final_pass2_predictions.csv')
    fixed=read_csv(pred_dir/'fixed_selective/ArabicMMLU_fixed_selective_all_predictions.csv')
    for name,table,n in [('gold',gold,12287),('full',full,12287),('route',route,12287),('manifest',manifest,12287),('fixed',fixed,12287),('adaptive',p2,622)]:
        assert len(table)==n and table.ID.is_unique,name
    assert set(gold.ID)==set(full.ID)==set(route.ID)==set(manifest.ID)==set(fixed.ID)
    tau=CONFIG['threshold'];trigger=route.Top2_Margin.lt(tau)&route.eligible.eq(1)
    assert route.trigger_pass2.eq(trigger.astype(int)).all() and trigger.sum()==622
    assert set(p2.ID)==set(route.loc[trigger,'ID'])
    assert route.set_index('ID').Pass1_Prediction.loc[gold.ID].tolist()==gold.Pass1_Prediction.tolist()
    allowed=read_csv(DATA/'ArabicMMLU_final_pass1_no_labels.csv').set_index('ID').Option_Labels
    for table,col in [(p2,'Pass2_Prediction'),(fixed,'Pass2_Prediction'),(full,'Full_Prediction')]:
        # Full can have different choice strings, but answer letters must be A-E;
        # selective inputs use exactly the original Undiac option mapping.
        if table is not full:assert all(v in allowed[q].split(',') for q,v in zip(table.ID,table[col]))
        else:assert table[col].isin(list('ABCDE')).all()
    df=gold.rename(columns={'Pass1_Prediction':'Undiac_Prediction'})
    for table in [full[['ID','Full_Prediction']],route[['ID','trigger_pass2','Top2_Margin','eligible']],manifest[['ID','source']],fixed[['ID','Pass2_Prediction']].rename(columns={'Pass2_Prediction':'Fixed_Prediction'})]:
        df=df.merge(table,on='ID',validate='one_to_one')
    df=df.merge(p2[['ID','Pass2_Prediction']].rename(columns={'Pass2_Prediction':'Adaptive_Pass2_Prediction'}),on='ID',how='left',validate='one_to_one')
    cols=['Undiac_Prediction','Full_Prediction','Fixed_Prediction','Answer_Key']
    for col in cols:
        df[col]=df[col].str.strip().str.upper();assert df[col].isin(list('ABCDE')).all()
    r=df.trigger_pass2.eq(1)
    assert df.loc[r,'Adaptive_Pass2_Prediction'].notna().all()
    reuse=df.source.eq('reuse_undiac_identical_prompt');assert df.loc[reuse,'Fixed_Prediction'].eq(df.loc[reuse,'Undiac_Prediction']).all()
    reuse=df.source.eq('reuse_adaptive_pass2');assert df.loc[reuse,'Fixed_Prediction'].eq(df.loc[reuse,'Adaptive_Pass2_Prediction']).all()
    df['Adaptive_Prediction']=df.Undiac_Prediction.copy();df.loc[r,'Adaptive_Prediction']=df.loc[r,'Adaptive_Pass2_Prediction']
    for m in ['Undiac','Full','Fixed','Adaptive']:df[m+'_Correct']=df[m+'_Prediction'].eq(df.Answer_Key)
    n=len(df);nt=int(r.sum());u=df.Undiac_Correct;a=df.Adaptive_Correct;f=df.Fixed_Correct
    benefit=~u&f;df['Beneficial_Fixed']=benefit.astype(int)
    tp=int((benefit&r).sum());fp=nt-tp;fn=int((benefit&~r).sum());tn=n-tp-fp-fn
    precision=tp/(tp+fp);recall=tp/(tp+fn);f1=2*precision*recall/(precision+recall)
    summary=pd.DataFrame([{'Condition':m,'Correct':int(df[m+'_Correct'].sum()),'Total':n,'Accuracy_%':100*int(df[m+'_Correct'].sum())/n,'Additional_Pass2_Rate_%':100*nt/n if m=='Adaptive' else 0.0} for m in ['Undiac','Full','Fixed','Adaptive']])
    result={'final_questions':n,'frozen_threshold':tau,'adaptive_triggered':nt,'adaptive_trigger_rate_percent':100*nt/n,'fixed_selective_new_inferences':int(df.source.eq('run_fixed_selective').sum()),'fixed_reuse_prior_pass2':int(df.source.eq('reuse_adaptive_pass2').sum()),'fixed_reuse_identical_undiac':int(df.source.eq('reuse_undiac_identical_prompt').sum()),'routing_precision':precision,'routing_recall':recall,'routing_f1':f1,'TP':tp,'FP':fp,'FN':fn,'TN':tn,'total_beneficial_fixed':tp+fn,'fixed_transitions':transitions(u,f),'adaptive_transitions':transitions(u,a),'accuracies_percent':dict(zip(summary.Condition,summary['Accuracy_%']))}
    rec=int((~u&a).sum());harm=int((u&~a).sum());flipped=int((r&df.Undiac_Prediction.ne(df.Adaptive_Prediction)).sum());bc=int(u.sum());ac=int(a.sum())
    adaptive={'Final_Questions':n,'Threshold_tau':tau,'Triggered':nt,'Trigger_Rate_%':100*r.mean(),'Baseline_Correct':bc,'Baseline_Accuracy_%':100*bc/n,'Adaptive_Correct':ac,'Adaptive_Accuracy_%':100*ac/n,'Accuracy_Gain_pp':100*ac/n-100*bc/n,'Recovered':rec,'Harmed':harm,'Net_Correct_Change':rec-harm,'Prediction_Flips_Routed':flipped,'Prediction_Flip_Rate_Routed_%':100*flipped/nt,'Pass1_Accuracy_Routed_%':100*u[r].mean(),'Pass2_Accuracy_Routed_%':100*a[r].mean()}
    assert ac-bc==rec-harm
    route_metrics=pd.DataFrame([dict(TP=tp,FP=fp,FN=fn,TN=tn,Precision=precision,Recall=recall,F1=f1)])
    if verify:
        compare_json(result,ANALYSIS/'four_way/fixed_selective_summary.json')
        compare_json(adaptive,ANALYSIS/'adaptive/final_summary_metrics.json')
        pd.testing.assert_frame_equal(df,read_csv(ANALYSIS/'four_way/fixed_selective_per_question_final.csv'),check_dtype=False,rtol=1e-12,atol=1e-12)
        pd.testing.assert_frame_equal(summary,read_csv(ANALYSIS/'four_way/four_way_accuracy_comparison.csv'),check_dtype=False,rtol=1e-12,atol=1e-12)
        pd.testing.assert_frame_equal(route_metrics,read_csv(ANALYSIS/'four_way/routing_precision_recall_f1.csv'),check_dtype=False,rtol=1e-12,atol=1e-12)
    save_csv(df,out/'fixed_selective_per_question_final.csv');save_csv(summary,out/'four_way_accuracy_comparison.csv');save_csv(route_metrics,out/'routing_precision_recall_f1.csv');save_json(result,out/'fixed_selective_summary.json');save_json(adaptive,out/'final_summary_metrics.json');save_csv(pd.DataFrame([adaptive]),out/'final_summary_metrics.csv')
    audit=df.rename(columns={'Undiac_Prediction':'Pass1_Prediction','Adaptive_Pass2_Prediction':'Pass2_Prediction','Undiac_Correct':'Pass1_IsCorrect','Adaptive_Correct':'Adaptive_IsCorrect'})[['ID','Answer_Key','Pass1_Prediction','Pass2_Prediction','Adaptive_Prediction','Top2_Margin','eligible','trigger_pass2','Pass1_IsCorrect','Adaptive_IsCorrect']].copy()
    audit['trigger_pass2']=audit.trigger_pass2.astype(bool)
    if verify:
        old=read_csv(ANALYSIS/'adaptive/final_per_question_audit.csv')
        pd.testing.assert_frame_equal(audit.set_index('ID').sort_index(),old.set_index('ID').sort_index(),check_dtype=False,rtol=1e-12,atol=1e-12)
    save_csv(audit,out/'final_per_question_audit.csv')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(5,3.5));ax.bar(['Recovered','Harmed'],[rec,harm]);ax.set_ylabel('Number of Final questions');ax.set_title('Selective Pass 2 — Prediction corrections vs harm')
    for i,v in enumerate((rec,harm)):ax.text(i,v+1,str(v),ha='center')
    ax.set_ylim(0,max(130,rec+10,harm+10));fig.tight_layout();fig.savefig(out/'final_recovered_vs_harmed.png',dpi=170);plt.close(fig)
    print(summary.to_string(index=False));print('Recovery/harm:',rec,harm);print('Routing:',tp,fp,fn,tn)
    return df

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--predictions',type=Path,default=WORK/'parsed');p.add_argument('--output',type=Path,default=WORK/'evaluation');p.add_argument('--fresh',action='store_true',help='Evaluate newly generated predictions separately; do not assert agreement with published outputs');args=p.parse_args();evaluate(args.predictions,not args.fresh,args.output)
