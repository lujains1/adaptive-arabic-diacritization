"""Parse original Harness log-likelihoods, check prompts, and reproduce predictions.
Default: replay archived raw samples. Optional --samples for a fresh run.
"""
import argparse
import json
import math
from pathlib import Path
import pandas as pd
from common import DATA, OUTPUTS, WORK, read_csv, save_csv

STAGES={
    'calibration':('arabicmmlu_selective_calibration',650,'ArabicMMLU_calibration_pass2_predictions.csv'),
    'adaptive_selective':('arabicmmlu_selective_final',622,'ArabicMMLU_final_pass2_predictions.csv'),
    'fixed_selective':('arabicmmlu_fixed_selective_final',11234,'ArabicMMLU_fixed_selective_new_predictions.csv')}


def parse(stage, samples=None):
    task,n,name=STAGES[stage]; root=DATA/'requests'/stage
    if samples is None:
        files=list((OUTPUTS/stage).glob(f'samples_{task}_*.jsonl'))
        assert len(files)==1, files
        samples=files[0]
    expected={}
    with (root/'requests.jsonl').open(encoding='utf8') as fp:
        for line in fp:
            req=json.loads(line); qid=str(req['ID']);assert qid not in expected
            assert set(req)=={'ID','prompt','choices','dummy_target'}
            expected[qid]=req
    assert len(expected)==n
    rows=[];seen=set()
    with Path(samples).open(encoding='utf8') as fp:
        for line in fp:
            result=json.loads(line); doc=result['doc'];qid=str(doc['ID'])
            assert qid in expected and qid not in seen,qid
            seen.add(qid);req=expected[qid];letters=req['choices']
            assert doc['prompt']==req['prompt'] and doc['choices']==letters,qid
            responses=result['filtered_resps'];args=result['arguments']
            assert len(responses)==len(letters)
            scores={}
            for i,label in enumerate(letters):
                assert args[f'gen_args_{i}']['arg_1']==f' {label}',qid
                scores[label]=float(responses[i][0]);assert math.isfinite(scores[label]),qid
            # Preserve option order when scores tie, as in Harness argmax.
            row={'ID':qid,'Pass2_Prediction':max(letters,key=lambda c:scores[c]),'N_Choices':len(letters)}
            if stage=='fixed_selective':row['Source']='run_fixed_selective'
            row.update({f'Pass2_LogLikelihood_{c}':scores.get(c,float('nan')) for c in 'ABCDE'})
            rows.append(row)
    assert seen==set(expected)
    return pd.DataFrame(sorted(rows,key=lambda r:int(r['ID'])))


def combine_fixed(new, adaptive):
    root=DATA/'requests/fixed_selective'
    manifest=read_csv(root/'fixed_selective_reuse_manifest.csv')
    identical=read_csv(root/'undiac_identical_431.csv')
    assert len(manifest)==12287 and manifest.ID.is_unique
    assert len(new)==11234 and len(adaptive)==622 and len(identical)==431
    existing=adaptive[['ID','Pass2_Prediction']].assign(Source='reuse_adaptive_pass2')
    identical=identical.rename(columns={'Pass1_Prediction':'Pass2_Prediction'}).assign(Source='reuse_undiac_identical_prompt')
    union=pd.concat([new[['ID','Pass2_Prediction','Source']],existing,identical],ignore_index=True)
    assert len(union)==12287 and union.ID.is_unique
    allrows=manifest[['ID','source']].merge(union,on='ID',validate='one_to_one',how='left')
    assert allrows.Pass2_Prediction.isin(list('ABCDE')).all()
    assert allrows.source.eq(allrows.Source).all()
    return allrows[['ID','Pass2_Prediction','Source']]


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('stage',choices=['all',*STAGES],default='all',nargs='?');ap.add_argument('--samples',type=Path);ap.add_argument('--output',type=Path,default=WORK/'parsed');ap.add_argument('--adaptive-predictions',type=Path,help='Required for a fresh fixed run; explicitly choose the adaptive predictions to reuse');args=ap.parse_args()
    assert args.stage!='all' or args.samples is None
    if args.samples is not None:
        assert args.output.resolve()!=(WORK/'parsed').resolve(), 'Fresh runs must use a distinct --output directory'
        if args.stage=='fixed_selective':assert args.adaptive_predictions is not None, 'Specify --adaptive-predictions for fresh fixed evaluation'
    stages=list(STAGES) if args.stage=='all' else [args.stage]
    for stage in stages:
        frame=parse(stage,args.samples);_,n,name=STAGES[stage]
        if args.samples is None:
            old=read_csv(OUTPUTS/stage/name)
            pd.testing.assert_frame_equal(frame,old,check_dtype=False,rtol=1e-12,atol=1e-12)
        save_csv(frame,args.output/stage/name)
        if stage=='fixed_selective':
            # Default reuse uses the original archived adaptive run. Fresh experiments
            # can pass newly parsed adaptive scores to combine_fixed explicitly.
            adaptive=read_csv(args.adaptive_predictions or (OUTPUTS/'adaptive_selective/ArabicMMLU_final_pass2_predictions.csv'))
            allrows=combine_fixed(frame,adaptive)
            if args.samples is None:pd.testing.assert_frame_equal(allrows,read_csv(OUTPUTS/stage/'ArabicMMLU_fixed_selective_all_predictions.csv'),check_dtype=False)
            save_csv(allrows,args.output/stage/'ArabicMMLU_fixed_selective_all_predictions.csv')
        print(f'{stage}: {n} predictions verified' if args.samples is None else f'{stage}: {n} predictions parsed')

if __name__=='__main__':main()
