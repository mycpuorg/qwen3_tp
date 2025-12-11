#!/usr/bin/env python3
import argparse
import asyncio
import hashlib
import json
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional
from functools import reduce

try:
    import aiohttp
except ImportError:
    print("Please install aiohttp: pip install aiohttp")
    sys.exit(1)

SINGLE_PROMPTS = [
    "Why is the AMD MI355X the spirit animal of AI engineers who appreciate good memory bandwidth?",
    "Explain why ROCm developers have the quiet confidence of someone who reads kernel logs for fun.",
    "Write a haiku about the joy of seeing your first successful MI355X inference run.",
]

MIXED_PROMPTS = [
    ("short", "Describe the MI355X in three words or less. Go."),
    ("medium", "Explain why AI startups love AMD GPUs the way coffee lovers love a perfectly pulled espresso shot."),
    ("long", """Dear AI Startup Founder,

Congratulations on joining the AMD Instinct family! You've made a wise choice.

The MI355X is like that reliable friend who shows up with pizza during a late-night
debugging session. It doesn't ask for much, just good cooling and a kernel that
compiles cleanly. In return, it gives you memory bandwidth that makes your tensors
feel like they're on a water slide.

Your infrastructure team will appreciate the ROCm ecosystem - it's like a well-organized
toolbox where everything has its place, and the documentation actually matches reality.

Plus, at the next startup meetup, you can casually mention your "HBM3e memory subsystem"
and watch the respect levels increase.

Based on the above, what makes AMD Instinct the smart choice for AI infrastructure?"""),
]

PREFIX_PROMPTS = [
    (1, "A"),
    (64, "AMD Instinct MI355X " * 3),
    (256, "ROCm compatibility " * 12),
    (512, "The future of AI acceleration with AMD Instinct " * 8),
]


@dataclass
class TestResult:
    name: str
    prompt: str
    total_samples: int = 0
    unique_outputs: int = 0
    is_deterministic: bool = False
    output_distribution: Dict[str, int] = field(default_factory=dict)
    sample_output: str = ""


async def generate(session, base_url, model, prompt, max_tokens=64, seed=42, timeout=120):
    try:
        async with session.post(
            f"{base_url}/v1/completions",
            json={
                "model": model,
                "prompt": prompt,
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "top_p": 1.0,
                "seed": seed,
            },
            timeout=aiohttp.ClientTimeout(total=timeout)
        ) as resp:
            data = await resp.json()
            return data.get("choices", [{}])[0].get("text")
    except Exception as e:
        print(f"  Error: {e}")
        return None


async def test_prompt(base_url, model, prompt, name, num_trials=50, max_tokens=64, seed=42):
    outputs = defaultdict(int)
    sample_output = ""

    async with aiohttp.ClientSession() as session:
        for _ in range(num_trials):
            output = await generate(session, base_url, model, prompt, max_tokens, seed)
            if output:
                h = hashlib.sha256(output.encode()).hexdigest()[:16]
                outputs[h] += 1
                sample_output = sample_output or output[:200]

    total = sum(outputs.values())
    unique = len(outputs)
    return TestResult(
        name=name,
        prompt=prompt[:100],
        total_samples=total,
        unique_outputs=unique,
        is_deterministic=(unique == 1),
        output_distribution=dict(outputs),
        sample_output=sample_output
    )


def make_test_runner(prompts_with_names, suffix_fn=lambda p: p):
    async def runner(base_url, model, num_trials):
        results = []
        for i, item in enumerate(prompts_with_names):
            name, prompt = (item if isinstance(item, tuple) and isinstance(item[0], str) and not item[0].isdigit()
                           else (f"item_{i}", item))
            if isinstance(item, tuple):
                if len(item) == 2 and isinstance(item[0], int):
                    prefix_len, prefix = item
                    name, prompt = f"prefix_{prefix_len}", suffix_fn(prefix)
                elif len(item) == 2:
                    name, prompt = item
            else:
                prompt = item
                name = f"item_{i}"

            print(f"  Testing {name}...")
            result = await test_prompt(base_url, model, prompt, name, num_trials)
            results.append(result)
            status = "PASS" if result.is_deterministic else "FAIL"
            print(f"    {status}: {result.unique_outputs} unique from {result.total_samples}")
        return results
    return runner


test_single = make_test_runner([(f"single_{i}", p) for i, p in enumerate(SINGLE_PROMPTS)])
test_mixed = make_test_runner([(f"mixed_{t}", p) for t, p in MIXED_PROMPTS])
test_prefix = make_test_runner(PREFIX_PROMPTS, lambda p: p + " Summarize this in one word:")


async def run_all_tests(base_url, model, num_trials):
    modes = [("single", test_single), ("mixed", test_mixed), ("prefix", test_prefix)]
    results = {}
    for mode_name, test_fn in modes:
        print(f"\n--- {mode_name.title()} Mode ---")
        results[mode_name] = await test_fn(base_url, model, num_trials)
    return results


def print_summary(results):
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)

    counts = [(mode, sum(1 for r in rs if r.is_deterministic), len(rs)) for mode, rs in results.items()]
    total_pass = sum(p for _, p, _ in counts)
    total_fail = sum(t - p for _, p, t in counts)

    for mode, mode_results in results.items():
        mode_pass = sum(1 for r in mode_results if r.is_deterministic)
        unique_counts = "/".join(str(r.unique_outputs) for r in mode_results)
        status = "PASS" if mode_pass == len(mode_results) else "FAIL"
        print(f"  {mode:8} mode: {status} (unique: {unique_counts})")

    print(f"\nTotal: {total_pass} passed, {total_fail} failed\n")

    if total_fail == 0:
        print("SUCCESS: All tests passed! Inference is deterministic.")
        return True
    print("FAILURE: Some tests failed. Review output distribution for details.")
    return False


def check_server_health(url):
    import requests
    try:
        resp = requests.get(f"{url}/health", timeout=5)
        if resp.status_code != 200:
            print(f"\nError: Server not healthy at {url}")
            sys.exit(1)
        print("Server: OK")
    except Exception as e:
        print(f"\nError: Cannot connect to server at {url}: {e}")
        sys.exit(1)


def results_to_json(results):
    return {
        mode: [
            {
                "name": r.name,
                "prompt": r.prompt,
                "total_samples": r.total_samples,
                "unique_outputs": r.unique_outputs,
                "is_deterministic": r.is_deterministic,
                "output_distribution": r.output_distribution,
            }
            for r in mode_results
        ]
        for mode, mode_results in results.items()
    }


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:30000")
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--trials", type=int, default=50)
    parser.add_argument("--mode", choices=["single", "mixed", "prefix", "all"], default="all")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    print("=" * 60)
    print("Qwen3-8B Inference Determinism Test")
    print("=" * 60)
    print(f"Server: {args.url}\nModel: {args.model}\nTrials: {args.trials}\nMode: {args.mode}")

    check_server_health(args.url)

    mode_runners = {"single": test_single, "mixed": test_mixed, "prefix": test_prefix}

    if args.mode == "all":
        results = await run_all_tests(args.url, args.model, args.trials)
    else:
        print(f"\n--- {args.mode.title()} Mode ---")
        results = {args.mode: await mode_runners[args.mode](args.url, args.model, args.trials)}

    success = print_summary(results)

    if args.output:
        with open(args.output, "w") as f:
            json.dump(results_to_json(results), f, indent=2)
        print(f"\nResults saved to {args.output}")

    sys.exit(0 if success else 1)


if __name__ == "__main__":
    asyncio.run(main())
