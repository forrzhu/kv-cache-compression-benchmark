# KV Cache Compression Benchmark

How much KV memory can TinyLlama save before its greedy output changes? This benchmark compares a dense cache, a 64-token sliding window, attention-based eviction, and INT8 KV storage. It ran three repetitions at each of three prompt lengths on one NVIDIA L4.

At **567 prompt tokens**, INT8 cut the final retained cache from **13.27 MB to 7.05 MB** and matched the dense output in all three repetitions. It raised median decode time from **34.2 to 43.4 ms per token** in this implementation. The two eviction policies used about **1.45 MB** and changed the output on the synthetic recall prompt.

![Persistent KV cache size by prompt length](plots/cache_bytes.png)

[All metrics](results/summary.csv) · [Token-level measurements](results/raw.json) · [Reproduce](docs/reproduce.md)

Forrest Zhu · Columbia Networks for AI
