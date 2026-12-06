"""Reproduce the exact stratified 30-case sample and verify audited annotations.
"""
import pandas as pd
from common import ROOT, DATA, WORK, FIELDS, read_csv, save_csv


def main():
    df=read_csv(WORK/'evaluation/fixed_selective_per_question_final.csv')
    assert len(df)==12287 and df.ID.is_unique
    u=df.Undiac_Prediction.eq(df.Answer_Key);f=df.Fixed_Prediction.eq(df.Answer_Key)
    routed=df.trigger_pass2.eq(1);same=df.Undiac_Prediction.eq(df.Fixed_Prediction)
    groups={'Recovered':routed&~u&f,'Harmed':routed&u&~f,'Unchanged_Wrong':routed&~u&~f&same,'Unchanged_Correct':routed&u&f&same,'Missed_Beneficial':~routed&~u&f}
    selected=pd.concat([df.loc[mask].sample(n=6,random_state=42).assign(Case_Type=kind) for kind,mask in groups.items()],ignore_index=True)
    cols=['ID','Case_Type','Top2_Margin','eligible','Answer_Key','Undiac_Prediction','Fixed_Prediction','Adaptive_Prediction']
    sample=selected[cols].copy();assert len(sample)==30 and sample.ID.is_unique
    source=ROOT/'analysis/Qualitative_Error_Analysis_30_Cases.csv'
    review=read_csv(source,keep_default_na=False)
    pd.testing.assert_frame_equal(sample.reset_index(drop=True),review[cols].reset_index(drop=True),check_dtype=False,rtol=1e-12,atol=1e-12)
    selective=read_csv(DATA/'ArabicMMLU_selective_test.csv',keep_default_na=False).set_index('ID')
    for field in FIELDS:
        expected=selective.loc[review.ID,field].astype(str).tolist()
        assert expected==review['Selective_'+field].astype(str).tolist(),field
    assert selective.loc[review.ID,'Answer Key'].tolist()==review.Answer_Key.tolist()
    assert selective.loc[review.ID,'Subject'].tolist()==review.Subject.tolist()
    names=['Incorrect Diacritization','Knowledge Limitation','Contextually Irrelevant Ambiguity']
    totals=[]
    for name in names:
        values=review[name].value_counts();assert set(values.index)<={'Yes','Unclear','Not observed'}
        totals.append({'Category':name,**{s:int(values.get(s,0)) for s in ['Yes','Unclear','Not observed']},'Yes_Percent':100*values.get('Yes',0)/30})
    summary=pd.DataFrame(totals);assert summary.Yes.tolist()==[14,4,28]
    by_type=review.groupby('Case_Type',sort=False)[names].agg(lambda x:int(x.eq('Yes').sum())).reset_index()
    out=WORK/'qualitative'
    save_csv(summary,out/'category_counts.csv')
    save_csv(by_type,out/'category_by_outcome.csv')
    print('All 30 IDs, predictions, Selective text, and category counts verified.')
    print(summary.to_string(index=False))

if __name__=='__main__':main()
