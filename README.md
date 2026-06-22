# KV Cache Reproduction

This repository contains a course paper and a small reproduction experiment for KV Cache management in large language model inference.

## Files

- `outputs/学习型KVCache管理策略研究.docx`: editable paper document.
- `outputs/学习型KVCache管理策略研究.pdf`: final paper PDF.
- `outputs/kv_cache_reproduction.py`: reproduction script with comments.
- `outputs/kv_cache_results.csv`: experiment results for the compared cache policies.
- `outputs/kv_cache_summary.json`: experiment parameters, learned weights, and summary metrics.
- `outputs/kv_cache_offchip_reads.png`: chart comparing off-chip reads.

## Experiment

The experiment abstracts KV Cache management as a cache replacement problem. It generates synthetic attention access traces, trains a lightweight linear predictor for the Learned policy, and compares `Recent-only`, `LRU`, `H2O-like`, and `Learned` under the same cache capacity and test traces.

Run the reproduction:

```bash
python outputs/kv_cache_reproduction.py
```
