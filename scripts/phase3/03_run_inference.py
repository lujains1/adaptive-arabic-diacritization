"""Run exactly the archived Selective requests on Qwen3-8B.
No gold labels are supplied. Harness dummy-target accuracy is not scientific.
Each run uses a fresh work directory, preserving original outputs.
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from importlib.metadata import version
from common import ROOT, DATA, WORK, CONFIG

TASKS={'calibration':('arabicmmlu_selective_calibration','/workspace/pass2/requests.jsonl'),
       'adaptive_selective':('arabicmmlu_selective_final','/workspace/pass2_final/requests.jsonl'),
       'fixed_selective':('arabicmmlu_fixed_selective_final','/workspace/fixed_selective_final/requests.jsonl')}

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage',choices=TASKS);ap.add_argument('mode',choices=['smoke','full'])
    ap.add_argument('--local-model',type=Path,help='Optional complete snapshot of the exact pinned model revision')
    ap.add_argument('--run-name',default='reproduction')
    args=ap.parse_args()
    import torch
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    assert torch.cuda.get_device_properties(0).total_memory/2**30>70, 'Use an 80 GB BF16 GPU as in the original runs'
    assert version('lm_eval')==CONFIG['harness'] and version('transformers')==CONFIG['transformers']
    task,old_path=TASKS[args.stage]
    requests=DATA/'requests'/args.stage/'requests.jsonl'
    run=WORK/'gpu'/args.run_name/args.stage/args.mode
    run.mkdir(parents=True,exist_ok=False)
    model_args=f"pretrained={CONFIG['model']},revision={CONFIG['revision']},trust_remote_code=True,dtype=bfloat16"
    if args.local_model:
        p=args.local_model.resolve()
        import json
        idx=json.loads((p/'model.safetensors.index.json').read_text())
        assert json.loads((p/'config.json').read_text())['model_type']=='qwen3'
        for n in ['tokenizer.json','tokenizer_config.json']:
            assert (p/n).stat().st_size>100
            json.loads((p/n).read_text())
        assert all((p/n).stat().st_size>100_000_000 for n in set(idx['weight_map'].values()))
        # Caller must verify provenance of this snapshot; no silent fallback to a different model.
        model_args=f'pretrained={p},trust_remote_code=True,dtype=bfloat16'
    template=(ROOT/'configs/tasks'/f'{task}.yaml').read_text()
    assert template.count(old_path)==1
    (run/f'{task}.yaml').write_text(template.replace(old_path,str(requests.resolve())),encoding='utf8')
    env=os.environ.copy()
    env.update(HF_HUB_ENABLE_HF_TRANSFER='0',HF_HUB_DISABLE_XET='1',TOKENIZERS_PARALLELISM='false')
    cmd=[sys.executable,'-m','lm_eval','--model','hf','--model_args',model_args,'--tasks',task,'--include_path',str(run),'--device','cuda:0','--batch_size','1','--num_fewshot','0','--gen_kwargs','temperature=0.0,do_sample=False','--log_samples','--output_path',str(run/'outputs')]
    if args.mode=='smoke':cmd+=['--limit','2']
    print(' '.join(cmd),flush=True)
    with (run/'run.log').open('w',encoding='utf8') as log:
        with subprocess.Popen(cmd,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf8',errors='replace') as proc:
            for line in proc.stdout: print(line,end='');log.write(line)
            if proc.wait()!=0: raise SystemExit(proc.returncode)
    print('Saved:',run,'\nIgnore harness dummy-target accuracy.')

if __name__=='__main__':main()
