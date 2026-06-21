from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)


@dataclass
class Trace:
    # accesses[q] 表示第 q 步生成时访问了哪些历史 token。
    # salience 是每个 token 的“天然显著性”，只在合成访问追踪时使用。
    accesses: list[list[int]]
    salience: np.ndarray


def make_trace(seed: int, tokens: int = 720, topk: int = 28) -> Trace:
    """生成一条合成访问追踪，用来模拟 Transformer 推理时的 KV Cache 访问。"""
    rng = np.random.default_rng(seed)

    # salience 模拟 token 本身的重要程度；topic_tokens 模拟会在后文反复出现的主题 token。
    salience = rng.gamma(shape=1.6, scale=1.0, size=tokens)
    topic_tokens = rng.choice(np.arange(12, tokens // 2), size=18, replace=False)
    topic_strength = {int(t): float(rng.uniform(0.18, 0.38)) for t in topic_tokens}

    # 每个主题 token 设置几个“重新变重要”的时间点，模拟长文本中旧概念被再次提到。
    burst_centers = {
        int(t): [int(x) for x in rng.choice(np.arange(tokens // 5, tokens - 35), size=3, replace=False)]
        for t in topic_tokens
    }
    accesses: list[list[int]] = [[] for _ in range(tokens)]

    for q in range(1, tokens):
        ids = np.arange(q)
        age = q - ids

        # 总分由近期局部性、token 显著性、随机扰动、开头 token 加分和主题 token 加分组成。
        scores = 0.42 * np.exp(-age / 36.0)
        scores += 0.052 * salience[:q]
        scores += rng.normal(0, 0.015, size=q)

        # 开头 token 常对应系统提示、任务要求或格式约束，所以给前几个 token 额外加分。
        sink_count = min(4, q)
        scores[:sink_count] += np.linspace(0.44, 0.26, sink_count)

        for t, strength in topic_strength.items():
            if t < q:
                burst = sum(math.exp(-((q - center) ** 2) / (2 * 28.0**2)) for center in burst_centers[t])
                scores[t] += 0.08 * strength + 0.62 * burst

        # 选出当前步分数最高的 topk 个历史 token，作为本步访问的 KV Cache。
        k = min(topk, q)
        chosen = np.argpartition(scores, -k)[-k:]
        chosen = chosen[np.argsort(scores[chosen])[::-1]]
        accesses[q] = [int(x) for x in chosen]

    return Trace(accesses=accesses, salience=salience)


def future_count(accesses: list[list[int]], token: int, q: int, horizon: int) -> int:
    # 训练标签 y：从当前 q 往后看 horizon 步，统计这个 token 未来被访问几次。
    end = min(len(accesses), q + horizon + 1)
    return sum(token in accesses[t] for t in range(q + 1, end))


def feature_vector(token: int, q: int, counts: np.ndarray, last_seen: np.ndarray) -> np.ndarray:
    # 训练输入 x：把 token 当前状态压缩成 7 个数字特征，供线性模型预测未来重用价值。
    age = max(1, q - token)
    last_gap = q - last_seen[token] if last_seen[token] >= 0 else 10_000
    rel_pos = token / max(1, q)
    return np.array(
        [
            1.0,  # 常数项，让线性模型有基础偏置。
            math.exp(-age / 48.0),  # token 越靠近当前步，该值越大。
            1.0 if token < 4 else 0.0,  # 是否为开头 token。
            math.log1p(counts[token]) / math.log1p(max(2, q)),  # 历史累计访问频率。
            math.exp(-last_gap / 48.0) if last_seen[token] >= 0 else 0.0,  # 距离上次访问越近，该值越大。
            rel_pos,  # token 在当前上下文中的相对位置。
            1.0 if age <= 64 else 0.0,  # 是否落在最近 64 个 token 的窗口内。
        ],
        dtype=np.float64,
    )


def train_linear_predictor(traces: list[Trace], horizon: int = 32) -> np.ndarray:
    # 从训练追踪中构造样本：x 是当前特征，y 是未来 horizon 步内的访问次数。
    samples_x: list[np.ndarray] = []
    samples_y: list[float] = []
    rng = np.random.default_rng(2026)

    for trace in traces:
        tokens = len(trace.accesses)

        # counts 和 last_seen 是“到当前 q 为止”能看到的历史统计，不能偷看未来。
        counts = np.zeros(tokens, dtype=np.float64)
        last_seen = np.full(tokens, -1, dtype=np.int32)
        for q in range(1, tokens - horizon - 1):
            for token in trace.accesses[q]:
                counts[token] += 1
                last_seen[token] = q

            # 前 80 步上下文较短，且每 9 步采样一次，避免样本过密和高度重复。
            if q < 80 or q % 9 != 0:
                continue

            # 候选池包含当前访问 token、最近几步的重要 token，以及随机历史 token。
            # 随机历史 token 用来提供“不重要 token”的负样本。
            pool = set(trace.accesses[q])
            for recent_q in range(max(1, q - 6), q):
                pool.update(trace.accesses[recent_q][:5])
            pool.update(int(x) for x in rng.choice(np.arange(q), size=min(18, q), replace=False))

            for token in pool:
                samples_x.append(feature_vector(token, q, counts, last_seen))
                samples_y.append(float(future_count(trace.accesses, token, q, horizon)))

    x = np.vstack(samples_x)
    y = np.asarray(samples_y, dtype=np.float64)

    # 岭回归闭式解：学习 weights，使 x @ weights 尽量接近未来访问次数 y。
    reg = 0.025 * np.eye(x.shape[1])
    weights = np.linalg.solve(x.T @ x + reg, x.T @ y)
    return weights


Policy = Callable[[set[int], set[int], int, np.ndarray, np.ndarray, np.ndarray | None], int]


def evict_lru(cache: set[int], protected: set[int], q: int, counts: np.ndarray, last_seen: np.ndarray, weights: np.ndarray | None) -> int:
    # LRU：驱逐最久没有被访问的 token。
    candidates = list(cache - protected) or list(cache)
    return min(candidates, key=lambda t: (last_seen[t] if last_seen[t] >= 0 else -1, t))


def evict_recent(cache: set[int], protected: set[int], q: int, counts: np.ndarray, last_seen: np.ndarray, weights: np.ndarray | None) -> int:
    # Recent-only：只偏好位置新的 token，因此驱逐编号最小、位置最旧的 token。
    candidates = list(cache - protected) or list(cache)
    return min(candidates, key=lambda t: t)


def evict_h2o_like(cache: set[int], protected: set[int], q: int, counts: np.ndarray, last_seen: np.ndarray, weights: np.ndarray | None) -> int:
    # H2O-like：用“累计访问次数 + 近期窗口加分 + 开头 token 加分”估计重要性。
    candidates = list(cache - protected) or list(cache)

    def score(t: int) -> float:
        age = q - t
        recent_bonus = 2.2 if age <= 64 else 0.0
        sink_bonus = 2.0 if t < 4 else 0.0
        return counts[t] + recent_bonus + sink_bonus

    return min(candidates, key=lambda t: (score(t), last_seen[t], t))


def evict_learned(cache: set[int], protected: set[int], q: int, counts: np.ndarray, last_seen: np.ndarray, weights: np.ndarray | None) -> int:
    # Learned：用训练好的 weights 预测未来重用价值，驱逐预测分数最低的 token。
    assert weights is not None
    candidates = list(cache - protected) or list(cache)
    return min(candidates, key=lambda t: (float(feature_vector(t, q, counts, last_seen) @ weights), last_seen[t], t))


def simulate(trace: Trace, policy: Policy, capacity: int, weights: np.ndarray | None = None) -> dict[str, float]:
    # 在同一条访问追踪上运行某个替换策略，统计命中率、未命中率和估算片外读取开销。
    tokens = len(trace.accesses)
    cache: set[int] = set()
    counts = np.zeros(tokens, dtype=np.float64)
    last_seen = np.full(tokens, -1, dtype=np.int32)
    hits = 0
    misses = 0
    evictions = 0

    for q in range(1, tokens):
        requested = trace.accesses[q]
        protected = set(requested)

        # requested 是当前步需要访问的历史 token；在缓存中算命中，不在缓存中算未命中。
        for token in requested:
            if token in cache:
                hits += 1
            else:
                misses += 1
                cache.add(token)
            counts[token] += 1
            last_seen[token] = q

        cache.add(q)
        protected.add(q)

        # 当前正在访问的 token 放入 protected，避免刚用到的数据马上被驱逐。
        while len(cache) > capacity:
            victim = policy(cache, protected, q, counts, last_seen, weights)
            cache.remove(victim)
            evictions += 1

    total = hits + misses
    hit_rate = hits / total
    miss_rate = misses / total
    offchip_per_1k = misses / max(1, tokens - 1) * 1000.0
    norm_latency = (hits * 1.0 + misses * 8.0) / total
    return {
        "hit_rate": hit_rate,
        "miss_rate": miss_rate,
        "offchip_reads_per_1k_tokens": offchip_per_1k,
        "normalized_access_latency": norm_latency,
        "evictions": float(evictions),
    }


def draw_bar_chart(rows: list[dict[str, str]], path: Path) -> None:
    width, height = 1300, 780
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)

    font_candidates = [
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\simsun.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
    ]
    font_path = next((p for p in font_candidates if Path(p).exists()), None)
    title_font = ImageFont.truetype(font_path, 36) if font_path else ImageFont.load_default()
    label_font = ImageFont.truetype(font_path, 25) if font_path else ImageFont.load_default()
    small_font = ImageFont.truetype(font_path, 22) if font_path else ImageFont.load_default()

    left, top, right, bottom = 120, 110, 1220, 625
    draw.text((width // 2, 45), "不同 KV Cache 管理策略的片外读取开销比较", fill="#111111", font=title_font, anchor="mm")
    draw.line((left, bottom, right, bottom), fill="#333333", width=3)
    draw.line((left, top, left, bottom), fill="#333333", width=3)

    max_value = max(float(row["offchip_reads_per_1k_tokens_mean"]) for row in rows)
    axis_max = math.ceil(max_value / 100.0) * 100.0
    for i in range(6):
        y = bottom - i * (bottom - top) / 5
        value = axis_max * i / 5
        draw.line((left - 8, y, right, y), fill="#E0E0E0", width=1)
        draw.text((left - 16, y), f"{value:.0f}", fill="#333333", font=small_font, anchor="rm")

    colors = ["#9AA4B2", "#4E79A7", "#59A14F", "#F28E2B"]
    n = len(rows)
    slot = (right - left) / n
    bar_w = 120
    for i, row in enumerate(rows):
        offchip = float(row["offchip_reads_per_1k_tokens_mean"])
        x = left + slot * i + slot / 2
        bar_h = offchip / axis_max * (bottom - top)
        y0 = bottom - bar_h
        draw.rounded_rectangle((x - bar_w / 2, y0, x + bar_w / 2, bottom), radius=8, fill=colors[i])
        draw.text((x, y0 - 18), f"{offchip:.1f}", fill="#111111", font=label_font, anchor="mm")
        draw.text((x, bottom + 42), row["policy"], fill="#111111", font=small_font, anchor="mm")

    draw.text((width // 2, height - 55), "容量为 96 个 token，测试集为 20 条合成长上下文请求。纵轴表示每千 token 的片外读取次数。", fill="#333333", font=small_font, anchor="mm")
    img.save(path)


def main() -> None:
    # 训练集和测试集使用不同随机种子，避免 Learned 策略直接记住测试追踪。
    train_traces = [make_trace(seed) for seed in range(10)]
    test_traces = [make_trace(100 + seed) for seed in range(20)]
    weights = train_linear_predictor(train_traces)

    policies: list[tuple[str, Policy, np.ndarray | None]] = [
        ("Recent-only", evict_recent, None),
        ("LRU", evict_lru, None),
        ("H2O-like", evict_h2o_like, None),
        ("Learned", evict_learned, weights),
    ]
    capacity = 96
    rows: list[dict[str, str]] = []

    for name, policy, policy_weights in policies:
        metrics = [simulate(trace, policy, capacity, policy_weights) for trace in test_traces]
        merged: dict[str, str] = {"policy": name}
        for key in metrics[0]:
            values = np.array([m[key] for m in metrics], dtype=np.float64)
            merged[f"{key}_mean"] = f"{values.mean():.6f}"
            merged[f"{key}_std"] = f"{values.std(ddof=1):.6f}"
        rows.append(merged)

    csv_path = OUT / "kv_cache_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    chart_path = OUT / "kv_cache_offchip_reads.png"
    draw_bar_chart(rows, chart_path)

    summary = {
        "capacity_tokens": capacity,
        "train_sequences": len(train_traces),
        "test_sequences": len(test_traces),
        "linear_weights": [float(x) for x in weights],
        "rows": rows,
    }
    (OUT / "kv_cache_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
