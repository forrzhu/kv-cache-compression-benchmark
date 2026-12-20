"""Aggregate the saved benchmark and regenerate its plots."""
import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
ROOT = parser.parse_args().root
raw=json.loads((ROOT/'results/raw.json').read_text())
# Reject partial/checkpoint data rather than silently reporting a full experiment.
expected={(s,m,r) for s in (4,12,28) for m in ('none','window','importance','quant')
          for r in range(raw['metadata']['repetitions'])}
actual=[(x['setting'],x['method'],x['repetition']) for x in raw['runs']]
assert len(actual)==len(expected) and set(actual)==expected, 'Incomplete or duplicate experiment matrix'
assert raw['metadata']['repetitions']==3 and raw['metadata']['max_tokens']==32
groups=defaultdict(list)
for row in raw['runs']: groups[(row['setting'],row['method'])].append(row)
summary=[]
methods=['none','window','importance','quant']
for (setting,method),rows in sorted(groups.items(),key=lambda item:(item[0][0],methods.index(item[0][1]))):
    times=[r['decode_ms_per_token'] for r in rows]
    assert all(t is not None for t in times)
    assert len({tuple(r['generated_ids']) for r in rows})==1, 'Non-deterministic outputs; inspect repetitions'
    r=rows[0]
    summary.append(dict(setting=setting,method=method,prompt_tokens=r['prompt_tokens'],
        kv_bytes=r['prefill_cache']['kv_data_bytes'],scale_bytes=r['prefill_cache']['scale_bytes'],
        auxiliary_bytes=r['prefill_cache']['auxiliary_bytes'],
        total_cache_bytes=r['prefill_cache']['cache_total_bytes'],
        final_cache_bytes=r['final_cache']['cache_total_bytes'],generated_tokens=r['generated_tokens'],
        decode_steps=r['decode_steps'],decode_ms=statistics.median(times),
        decode_ms_min=min(times),decode_ms_max=max(times),
        tokens_per_second=1000/statistics.median(times),
        token_edit_distance=r['token_edit_distance'],normalized_edit_distance=r['normalized_token_edit_distance'],
        position_divergence=r['position_token_divergence'],retrieval_both_correct=r['retrieval_both_correct'],
        common_decode_steps=r['common_decode_steps'],
        common_decode_ms=statistics.median([r['common_decode_ms_per_token'] for r in rows]),output=r['output']))
(ROOT/'results/summary.json').write_text(json.dumps(summary,indent=2)+'\n')
with (ROOT/'results/summary.csv').open('w') as f:
    writer=csv.DictWriter(f,fieldnames=summary[0].keys());writer.writeheader();writer.writerows(summary)
(ROOT/'plots').mkdir(exist_ok=True)
colors={'none':'#455a64','window':'#d97706','importance':'#167d9a','quant':'#7950a2'}
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
for metric,ylabel,filename,title in [
 ('total_cache_bytes','Resident cache bytes after prefill (including metadata)','cache_bytes.png','KV cache storage at equal prompt length'),
 ('decode_ms','Median decode milliseconds per token','decode_latency.png','Decode latency: 3 repetitions (bars: min–max)'),
 ('normalized_edit_distance','Token edit distance / max output length','quality.png','Output difference from the uncompressed baseline')]:
    fig,ax=plt.subplots(figsize=(8.6,5.1),layout='constrained')
    for j,method in enumerate(methods):
        rows=[r for r in summary if r['method']==method]
        x=[r['prompt_tokens'] for r in rows];y=[r[metric] for r in rows]
        if metric=='decode_ms':
            error=[[r[metric]-r['decode_ms_min'] for r in rows],[r['decode_ms_max']-r[metric] for r in rows]]
            ax.errorbar(x,y,yerr=error,color=colors[method],marker='o',capsize=3,label=method)
        else:ax.plot(x,y,color=colors[method],marker='o',label=method)
    ax.set(xlabel='Prompt tokens after chat formatting',ylabel=ylabel,title=title)
    ax.set_xticks(sorted({r['prompt_tokens'] for r in summary}))
    if metric=='total_cache_bytes':ax.ticklabel_format(axis='y',style='sci',scilimits=(0,0))
    if metric=='normalized_edit_distance':ax.set_ylim(-0.03,1.05)
    ax.grid(alpha=.18);ax.legend(frameon=False)
    fig.savefig(ROOT/'plots'/filename,dpi=160);plt.close(fig)
print(json.dumps(summary,indent=2))
