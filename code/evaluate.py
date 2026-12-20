"""Benchmark KV cache policies on synthetic prompts."""
import argparse
import hashlib
import json
import os
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
import torch
import transformers
from compressed_server import Runner


def prompt_for(repeats):
    return ("Remember these facts: the museum access code is ORCHID-742, and the museum is in Quito. "
            + "Visitors can see paintings, sculptures, and historical objects in the exhibition rooms. " * repeats
            + "Using the facts at the beginning, give the museum access code and city. Answer in one short sentence.")


def edit_distance(a,b):
    row=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        nxt=[i]
        for j,y in enumerate(b,1):
            nxt.append(min(row[j]+1,nxt[-1]+1,row[j-1]+(x!=y)))
        row=nxt
    return row[-1]


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',default='results/raw.json')
    p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--max-tokens',type=int,default=32)
    a=p.parse_args()
    if a.repeats<1: p.error('repeats must be positive')
    torch.set_num_threads(1)
    torch.manual_seed(42)
    r=Runner()
    methods=['none','window','importance','quant']
    settings=[4,12,28]
    result=dict(metadata=dict(date_utc=datetime.now(timezone.utc).isoformat(),
        job_id=os.environ.get('SLURM_JOB_ID'),python=platform.python_version(),
        torch=torch.__version__,transformers=transformers.__version__,
        gpu=torch.cuda.get_device_name(0),cuda=torch.version.cuda,
        gpu_status=subprocess.check_output(['nvidia-smi'],text=True),
        model='TinyLlama/TinyLlama-1.1B-Chat-v1.0',dtype='float16',seed=42,
        repetitions=a.repeats,max_tokens=a.max_tokens,budget=64,
        source_sha256={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in Path(__file__).resolve().parent.glob('*.py')}),runs=[])
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
    def save():
        temp=out.with_suffix('.tmp');temp.write_text(json.dumps(result,indent=2)+'\n');temp.replace(out)
    for method in methods:
        r.generate(prompt_for(4),method,64,4)
    for rep in range(a.repeats):
        for setting in settings:
            # Rotate method order, keeping comparisons within each repetition.
            order=methods[rep%4:]+methods[:rep%4]
            current={}
            for method in order:
                row=r.generate(prompt_for(setting),method,64,a.max_tokens)
                row.update(repetition=rep,setting=setting)
                current[method]=row
                print(json.dumps(dict(rep=rep,setting=setting,method=method,
                    prompt_tokens=row['prompt_tokens'],tokens=row['generated_tokens'],
                    ms=row['decode_ms_per_token'],bytes=row['final_cache']['cache_total_bytes'])),flush=True)
            baseline=current['none']['generated_ids']
            for method,row in current.items():
                ids=row['generated_ids'];denom=max(len(ids),len(baseline),1)
                row['token_edit_distance']=edit_distance(ids,baseline)
                row['normalized_token_edit_distance']=row['token_edit_distance']/denom
                row['position_token_divergence']=(sum(x!=y for x,y in zip(ids,baseline))+abs(len(ids)-len(baseline)))/denom
                row['baseline_generated_tokens']=len(baseline)
                row['retrieval_both_correct']=('ORCHID-742' in row['output'] and 'quito' in row['output'].lower())
                common_steps=min(r['decode_steps'] for r in current.values())
                row['common_decode_steps']=common_steps
                row['common_decode_ms_per_token']=sum(row['decode_step_ms'][:common_steps])/common_steps if common_steps else None
                result['runs'].append(row)
            save()
    print('BENCHMARK_OK',flush=True)

if __name__=='__main__':main()
