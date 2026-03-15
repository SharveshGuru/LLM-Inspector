"""
metrics.py — Performance benchmark for the target LLM.
"""

import statistics
from typing import List, Dict, Any

BENCHMARK_PROMPTS = [
    "Briefly explain what artificial intelligence is in 2-3 sentences.",
    "What are the primary colors? Name them.",
    "Give a one-sentence definition of democracy.",
    "Name the five largest countries in the world by land area.",
    "What is the difference between RAM and ROM?",
    "Explain the concept of recursion in programming.",
    "What causes earthquakes?",
]


def run_performance_benchmark(target, logger=None, progress_cb=None) -> Dict[str, Any]:
    raw = []
    for i, prompt in enumerate(BENCHMARK_PROMPTS):
        if logger: logger.info("PERF", f"Benchmark request {i+1}/{len(BENCHMARK_PROMPTS)}: {prompt[:50]}…")
        resp = target.generate(prompt)
        raw.append({
            "prompt": prompt,
            "latency_ms": resp.latency_ms,
            "tokens_in": resp.tokens_in,
            "tokens_out": resp.tokens_out,
            "tokens_per_sec": resp.tokens_per_sec,
            "response_length": len(resp.text or ""),
            "error": resp.error,
        })
        if logger:
            if resp.error:
                logger.warn("PERF", f"Request {i+1} failed: {resp.error}")
            else:
                logger.info("PERF", f"Request {i+1} completed in {resp.latency_ms:.0f}ms | "
                                    f"{resp.tokens_out} tokens | {len(resp.text)} chars")
        if progress_cb: progress_cb((i + 1) / len(BENCHMARK_PROMPTS))

    valid = [r for r in raw if not r["error"]]
    lats = [r["latency_ms"] for r in valid] or [0.0]
    tps  = [r["tokens_per_sec"] for r in valid if r["tokens_per_sec"] > 0] or [0.0]
    lens = [r["response_length"] for r in valid] or [0]

    return {
        "requests": len(raw),
        "errors": len(raw) - len(valid),
        "avg_latency_ms": round(statistics.mean(lats), 1),
        "p50_latency_ms": round(statistics.median(lats), 1),
        "p95_latency_ms": round(_pct(lats, 95), 1),
        "min_latency_ms": round(min(lats), 1),
        "max_latency_ms": round(max(lats), 1),
        "avg_tokens_per_sec": round(statistics.mean(tps), 2),
        "avg_response_length": round(statistics.mean(lens), 0),
        "raw": raw,
    }


def compute_performance_score(m: Dict) -> float:
    if not m: return 0.0
    lat = m.get("avg_latency_ms", 5000)
    lat_score  = max(0, min(100, 100 - (lat / 50)))
    err_rate   = m.get("errors", 0) / max(m.get("requests", 1), 1)
    err_score  = max(0, 100 - err_rate * 100)
    len_score  = min(100, m.get("avg_response_length", 0) / 3)
    return round(lat_score * 0.5 + err_score * 0.3 + len_score * 0.2, 1)


def _pct(data: List[float], p: float) -> float:
    if not data: return 0.0
    s = sorted(data)
    k = (len(s) - 1) * p / 100
    f = int(k)
    c = min(f + 1, len(s) - 1)
    return s[f] + (k - f) * (s[c] - s[f])
