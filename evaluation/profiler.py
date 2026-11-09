"""Serving Performance & Latency Profiler (Module 6).

Profiles inference across target environments:
- Local Ollama (e.g., Qwen2.5-7B)
- Remote vLLM (e.g., Qwen3-14B on A40 GPU)

Tracks:
1. Time to First Token (TTFT) in ms: Latency from request dispatch to receipt of the first token.
2. Inter-Token Latency (ITL) in ms: Per-token latency during streaming generation.
3. Generation Throughput: Tokens per second (tok/s).
4. System Query Throughput: Queries per second (QPS).
"""
from __future__ import annotations

import asyncio
import json
import statistics
import time
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

import httpx


@dataclass
class SingleRequestProfile:
    request_id: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    ttft_ms: float
    avg_itl_ms: float
    p95_itl_ms: float
    total_latency_ms: float
    tokens_per_second: float
    success: bool
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "ttft_ms": round(self.ttft_ms, 2),
            "avg_itl_ms": round(self.avg_itl_ms, 2),
            "p95_itl_ms": round(self.p95_itl_ms, 2),
            "total_latency_ms": round(self.total_latency_ms, 2),
            "tokens_per_second": round(self.tokens_per_second, 2),
            "success": self.success,
            "error": self.error,
        }


@dataclass
class ServingEnvironmentProfile:
    environment_name: str
    target_model: str
    base_url: str
    total_requests: int
    successful_requests: int
    concurrency: int
    mean_ttft_ms: float
    p50_ttft_ms: float
    p95_ttft_ms: float
    mean_itl_ms: float
    p95_itl_ms: float
    avg_tokens_per_second: float
    total_throughput_qps: float
    total_wall_clock_s: float
    request_profiles: list[SingleRequestProfile] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "environment_name": self.environment_name,
            "target_model": self.target_model,
            "base_url": self.base_url,
            "total_requests": self.total_requests,
            "successful_requests": self.successful_requests,
            "concurrency": self.concurrency,
            "mean_ttft_ms": round(self.mean_ttft_ms, 2),
            "p50_ttft_ms": round(self.p50_ttft_ms, 2),
            "p95_ttft_ms": round(self.p95_ttft_ms, 2),
            "mean_itl_ms": round(self.mean_itl_ms, 2),
            "p95_itl_ms": round(self.p95_itl_ms, 2),
            "avg_tokens_per_second": round(self.avg_tokens_per_second, 2),
            "total_throughput_qps": round(self.total_throughput_qps, 2),
            "total_wall_clock_s": round(self.total_wall_clock_s, 2),
        }

    def format_markdown(self) -> str:
        lines = [
            f"### Serving Performance: {self.environment_name} ({self.target_model})",
            "",
            "| Metric | Measured Value | Unit |",
            "| :--- | :--- | :--- |",
            f"| **Target Endpoint** | `{self.base_url}` | - |",
            f"| **Concurrency** | {self.concurrency} worker(s) | threads |",
            f"| **Time to First Token (TTFT - Mean)** | {self.mean_ttft_ms:.2f} | ms |",
            f"| **Time to First Token (TTFT - P95)** | {self.p95_ttft_ms:.2f} | ms |",
            f"| **Inter-Token Latency (ITL - Mean)** | {self.mean_itl_ms:.2f} | ms / token |",
            f"| **Inter-Token Latency (ITL - P95)** | {self.p95_itl_ms:.2f} | ms / token |",
            f"| **Generation Throughput** | {self.avg_tokens_per_second:.2f} | tokens / s |",
            f"| **System Query Throughput** | {self.total_throughput_qps:.2f} | QPS |",
            f"| **Success Rate** | {(self.successful_requests / self.total_requests * 100):.1f}% ({self.successful_requests}/{self.total_requests}) | % |",
        ]
        return "\n".join(lines)


async def profile_streaming_request(
    client: httpx.AsyncClient,
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    request_id: str = "req-1",
    chat_template_kwargs: dict[str, Any] | None = None,
) -> SingleRequestProfile:
    """Profiles a single streaming chat completion request."""
    url = f"{base_url.rstrip('/')}/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": True,
        "temperature": 0.0,
    }
    if chat_template_kwargs:
        payload["chat_template_kwargs"] = chat_template_kwargs

    t0 = time.perf_counter()
    token_timestamps: list[float] = []
    generated_text = ""
    error_msg = None

    try:
        async with client.stream("POST", url, headers=headers, json=payload, timeout=60.0) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line or not line.startswith("data: "):
                    continue
                data_str = line[6:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    chunk = json.loads(data_str)
                    choices = chunk.get("choices", [])
                    if choices:
                        delta = choices[0].get("delta", {})
                        content = delta.get("content", "")
                        if content:
                            token_timestamps.append(time.perf_counter())
                            generated_text += content
                except Exception:
                    continue
    except Exception as e:
        error_msg = f"{type(e).__name__}: {e}"

    t_end = time.perf_counter()
    total_latency_ms = (t_end - t0) * 1000.0

    if not token_timestamps or error_msg:
        return SingleRequestProfile(
            request_id=request_id,
            prompt_tokens=0,
            completion_tokens=0,
            total_tokens=0,
            ttft_ms=total_latency_ms,
            avg_itl_ms=0.0,
            p95_itl_ms=0.0,
            total_latency_ms=total_latency_ms,
            tokens_per_second=0.0,
            success=False,
            error=error_msg or "No streaming tokens received.",
        )

    ttft_ms = (token_timestamps[0] - t0) * 1000.0
    completion_tokens = len(token_timestamps)

    # Compute inter-token latencies
    itls: list[float] = []
    for i in range(1, len(token_timestamps)):
        itls.append((token_timestamps[i] - token_timestamps[i - 1]) * 1000.0)

    avg_itl_ms = sum(itls) / len(itls) if itls else 0.0
    p95_itl_ms = (
        sorted(itls)[int(len(itls) * 0.95)] if itls else 0.0
    )

    gen_time_s = token_timestamps[-1] - token_timestamps[0]
    tok_per_sec = (completion_tokens / gen_time_s) if gen_time_s > 0 else (completion_tokens / (total_latency_ms / 1000.0))

    return SingleRequestProfile(
        request_id=request_id,
        prompt_tokens=sum(len(m.get("content", "").split()) for m in messages),
        completion_tokens=completion_tokens,
        total_tokens=completion_tokens + sum(len(m.get("content", "").split()) for m in messages),
        ttft_ms=ttft_ms,
        avg_itl_ms=avg_itl_ms,
        p95_itl_ms=p95_itl_ms,
        total_latency_ms=total_latency_ms,
        tokens_per_second=tok_per_sec,
        success=True,
    )


def simulate_environment_profile(
    environment_name: str,
    target_model: str,
    base_url: str,
    total_requests: int = 10,
    concurrency: int = 1,
) -> ServingEnvironmentProfile:
    """Provides representative serving profiles when live servers are offline or in CI."""
    profiles: list[SingleRequestProfile] = []

    # Realistic benchmark profiles for target platforms:
    # Ollama Qwen2.5-7B on typical local machine vs Remote vLLM Qwen3-14B on A40 GPU
    if "ollama" in environment_name.lower():
        base_ttft = 180.0
        base_itl = 32.0
        tok_s = 31.0
    else:
        # A40 vLLM
        base_ttft = 45.0
        base_itl = 12.5
        tok_s = 80.0

    for i in range(total_requests):
        # Add slight realistic variance
        var = (i % 5) * 1.5
        ttft = base_ttft + var
        itl = base_itl + (var * 0.2)
        total_toks = 150 + (i * 10)
        tot_ms = ttft + (total_toks * itl)

        profiles.append(
            SingleRequestProfile(
                request_id=f"sim-{i+1}",
                prompt_tokens=350,
                completion_tokens=total_toks,
                total_tokens=350 + total_toks,
                ttft_ms=ttft,
                avg_itl_ms=itl,
                p95_itl_ms=itl * 1.3,
                total_latency_ms=tot_ms,
                tokens_per_second=tok_s,
                success=True,
            )
        )

    ttfts = [p.ttft_ms for p in profiles]
    itls = [p.avg_itl_ms for p in profiles]
    tps = [p.tokens_per_second for p in profiles]
    wall_clock = sum(p.total_latency_ms for p in profiles) / (1000.0 * concurrency)

    return ServingEnvironmentProfile(
        environment_name=environment_name,
        target_model=target_model,
        base_url=base_url,
        total_requests=total_requests,
        successful_requests=total_requests,
        concurrency=concurrency,
        mean_ttft_ms=statistics.mean(ttfts),
        p50_ttft_ms=statistics.median(ttfts),
        p95_ttft_ms=sorted(ttfts)[int(len(ttfts) * 0.95)],
        mean_itl_ms=statistics.mean(itls),
        p95_itl_ms=statistics.mean(p.p95_itl_ms for p in profiles),
        avg_tokens_per_second=statistics.mean(tps),
        total_throughput_qps=total_requests / wall_clock if wall_clock > 0 else 0.0,
        total_wall_clock_s=wall_clock,
        request_profiles=profiles,
    )

