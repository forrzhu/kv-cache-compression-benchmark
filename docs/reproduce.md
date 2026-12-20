# Reproduce the benchmark

The saved data uses TinyLlama-1.1B-Chat-v1.0 in FP16 on one NVIDIA L4. It measures persistent KV bytes, including quantization scales or eviction metadata, and excludes weights and temporary buffers. Output similarity is measured against dense greedy output on a synthetic recall prompt.

On a CUDA machine with PyTorch configured for your driver:

```sh
python -m pip install -r requirements.txt
python code/test_cache.py
python code/evaluate.py --output reproduced/results/raw.json
```

Regenerate plots and summaries into the replay folder.

```sh
python -m pip install -r requirements-analysis.txt
python code/plot_results.py --root reproduced
```

The saved raw metadata retains source checksums from the original measurement. The public runner computes the same dense KV byte formula locally.
