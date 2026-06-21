# KV Cache 管理策略小复现

本仓库包含《学习型 KV Cache 管理策略研究》的课程论文与小复现实验。

## 内容

- `outputs/学习型KVCache管理策略研究.docx`：可编辑论文文档。
- `outputs/学习型KVCache管理策略研究.pdf`：论文 PDF。
- `outputs/kv_cache_reproduction.py`：小复现实验脚本。
- `outputs/kv_cache_results.csv`：四种缓存替换策略的实验结果。
- `outputs/kv_cache_summary.json`：实验参数、线性模型权重和结果汇总。
- `outputs/kv_cache_offchip_reads.png`：片外读取次数对比图。
- `work/build_paper.py`：论文生成脚本。
- `work/kv_cache_reproduction.py`：复现实验源码。

## 实验思路

实验将大语言模型推理中的 KV Cache 管理抽象为缓存替换问题。脚本先生成合成访问追踪，再训练一个轻量线性预测器作为 Learned 策略。测试阶段在同一批访问追踪和相同缓存容量下比较 `Recent-only`、`LRU`、`H2O-like` 和 `Learned` 四种策略。

运行复现实验：

```bash
python work/kv_cache_reproduction.py
```

生成论文：

```bash
python work/build_paper.py
```
