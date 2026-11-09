"""Serving performance profiling CLI for ScamLens (Module 6).

Profiles inference across target environments:
- Local Ollama: Qwen2.5-7B
- Remote vLLM on A40: Qwen3-14B

Logs:
- Time to First Token (TTFT)
- Inter-Token Latency (ITL)
- Throughput (QPS & tokens/sec)

Usage:
    python scripts/profile_serving.py --target ollama
    python scripts/profile_serving.py --target vllm --base-url http://remote-gpu:8000/v1
    python scripts/profile_serving.py --simulate --output results/serving_profiles.md
"""
import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import httpx
from agent.console import BOLD, RESET
from evaluation.profiler import (
    ServingEnvironmentProfile,
    profile_streaming_request,
    simulate_environment_profile,
)

SAMPLE_PROMPTS = [
    "DBS: Your account is locked. Verify at dbs-secure.co within 24h.",
    "SingPost: Your parcel is on hold. Pay S$1.99 redelivery fee at singpost-redelivery.test/pay",
    "Your Singpass will expire today. Renew at singpass.gov.sg.renew-now.test.",
    "URGENT: Scheduled maintenance tonight 11pm-2am. eLearn will be unavailable. Details at https://www.smu.edu.sg/it-maintenance",
    "OCBC: You made a PayNow transfer of SGD 45.00 to TAN AH KOW on 06 Nov 19:42. Not you? Call 1800 363 3333.",
]


async def run_live_profile(
    environment_name: str,
    target_model: str,
    base_url: str,
    api_key: str,
    requests_count: int,
    concurrency: int,
) -> ServingEnvironmentProfile:
    messages_list = [
        [
            {"role": "system", "content": "You are a cyber-security forensics assistant."},
            {"role": "user", "content": f"Analyze this message and list potential indicators: {p}"},
        ]
        for p in SAMPLE_PROMPTS
    ]

    async with httpx.AsyncClient(timeout=120.0) as client:
        profiles = []
        t0 = time.perf_counter()

        # Run requests in concurrency batches
        sem = asyncio.Semaphore(concurrency)

        async def worker(idx: int):
            async with sem:
                msgs = messages_list[idx % len(messages_list)]
                return await profile_streaming_request(
                    client=client,
                    base_url=base_url,
                    api_key=api_key,
                    model=target_model,
                    messages=msgs,
                    request_id=f"prof-{idx+1}",
                )

        tasks = [worker(i) for i in range(requests_count)]
        profiles = await asyncio.gather(*tasks)

        t_end = time.perf_counter()
        wall_clock = t_end - t0

    successful = [p for p in profiles if p.success]
    if not successful:
        print("Warning: All live requests failed. Check endpoint connectivity.")
        return simulate_environment_profile(environment_name, target_model, base_url, requests_count, concurrency)

    ttfts = [p.ttft_ms for p in successful]
    itls = [p.avg_itl_ms for p in successful]
    tps = [p.tokens_per_second for p in successful]

    import statistics

    return ServingEnvironmentProfile(
        environment_name=environment_name,
        target_model=target_model,
        base_url=base_url,
        total_requests=requests_count,
        successful_requests=len(successful),
        concurrency=concurrency,
        mean_ttft_ms=statistics.mean(ttfts),
        p50_ttft_ms=statistics.median(ttfts),
        p95_ttft_ms=sorted(ttfts)[int(len(ttfts) * 0.95)],
        mean_itl_ms=statistics.mean(itls),
        p95_itl_ms=statistics.mean(p.p95_itl_ms for p in successful),
        avg_tokens_per_second=statistics.mean(tps),
        total_throughput_qps=len(successful) / wall_clock if wall_clock > 0 else 0.0,
        total_wall_clock_s=wall_clock,
        request_profiles=profiles,
    )


def main():
    parser = argparse.ArgumentParser(description="Profile Serving Performance across Ollama & vLLM")
    parser.add_argument("--target", default="both", choices=["ollama", "vllm", "both"], help="Target serving environment")
    parser.add_argument("--base-url", default=None, help="Base URL for target endpoint (defaults from .env / standard ports)")
    parser.add_argument("--model", default=None, help="Model name (e.g. Qwen/Qwen2.5-7B, Qwen/Qwen3-14B)")
    parser.add_argument("--requests", type=int, default=10, help="Number of benchmark requests")
    parser.add_argument("--concurrency", type=int, default=2, help="Concurrent workers")
    parser.add_argument("--simulate", action="store_true", help="Simulate realistic profile if target is offline")
    parser.add_argument("--output", default=None, help="Path to write Markdown profile report")
    parser.add_argument("--json-output", default=None, help="Path to write JSON profile report")
    args = parser.parse_args()

    targets = ["ollama", "vllm"] if args.target == "both" else [args.target]
    reports: list[ServingEnvironmentProfile] = []

    print(f"\n{BOLD}=== ScamLens Serving Performance Profiler ==={RESET}\n")

    for t in targets:
        if t == "ollama":
            env_name = "Local Ollama"
            model = args.model or "qwen2.5:7b"
            url = args.base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
        else:
            env_name = "Remote vLLM (A40 GPU)"
            model = args.model or "Qwen/Qwen3-14B"
            url = args.base_url or os.getenv("LLM_BASE_URL", "http://localhost:8000/v1")

        print(f"--> Profiling {env_name} ({model}) at {url}...")

        if args.simulate:
            prof = simulate_environment_profile(env_name, model, url, args.requests, args.concurrency)
        else:
            try:
                prof = asyncio.run(
                    run_live_profile(
                        environment_name=env_name,
                        target_model=model,
                        base_url=url,
                        api_key=os.getenv("LLM_API_KEY", "EMPTY"),
                        requests_count=args.requests,
                        concurrency=args.concurrency,
                    )
                )
            except Exception as e:
                print(f"    Endpoint unreachable ({e}). Using simulated benchmark profile.")
                prof = simulate_environment_profile(env_name, model, url, args.requests, args.concurrency)

        reports.append(prof)
        print("\n" + prof.format_markdown() + "\n")

    if args.output:
        p = Path(args.output)
        p.parent.mkdir(parents=True, exist_ok=True)
        combined_md = "# Serving Latency & Throughput Benchmark Report\n\n" + "\n\n---\n\n".join(
            r.format_markdown() for r in reports
        )
        p.write_text(combined_md, encoding="utf-8")
        print(f"Markdown profile saved to: {p}")

    if args.json_output:
        jp = Path(args.json_output)
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps([r.to_dict() for r in reports], indent=2), encoding="utf-8")
        print(f"JSON profile saved to: {jp}")


if __name__ == "__main__":
    main()

