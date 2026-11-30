"""Per-model latency/throughput benchmark with REAL DiLu prompts (E2 input; session B).

Builds DiLu prompts exactly as DiLuAdvisor does (describer + bge memory retrieval + DiLu
messages) from scenes of IDM-driven episodes on seeds 200+ (never eval 0-29 or tuning 100-109),
then against a running vLLM server:
  1. --seq requests one at a time (concurrency 1)  -> latency mean/p50/p90 = the model's real delay;
  2. 2 x --conc requests with --conc in flight       -> calls/s and output tok/s at that concurrency.
No cache: every request hits the server. Writes one JSON (default ~/llmdelay/results/bench/<model>.json)
and the raw replies (--samples).

  python cluster/bench_dilu.py --model qwen38-27b --seq 8 --conc 96
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import statistics
import time
from pathlib import Path

import yaml


def build_prompts(n: int, backend: str | None = None) -> list[dict]:
    from llmdelay.env import make_env
    from llmdelay.llm.dilu import DiLuAdvisor
    from llmdelay.llm.client import LLMClient, load_config
    from llmdelay.llm.cache import LLMCache
    from llmdelay.policies.idm import IDMPolicy

    cfg = load_config()
    # any backend works for building messages; use a throwaway in-memory-ish cache
    cache = LLMCache(Path(os.environ.get("TMPDIR", "/tmp")) / f"bench_prompts_{os.getpid()}.sqlite")
    adv = DiLuAdvisor(client=LLMClient(backend or cfg["default"], cfg, cache=cache))  # backend's prompt variant
    out, seed = [], 200
    while len(out) < n:
        for scen in ("dense", "brake", "aggressive"):
            env = make_env(scen, seed, obs="kinematics")
            o, _ = env.reset()
            pol = IDMPolicy()
            pol.reset(env, seed)
            for t in range(40):
                if t % 4 == 0:
                    msgs, info = adv.messages(env)
                    out.append({"scenario": scen, "seed": seed, "t": t, "messages": msgs,
                                "available": info["available"]})
                o, _, term, trunc, _ = env.step(pol.act(env, o, t))
                if term or trunc:
                    break
            env.close()
        seed += 1
    return out[:n]


def pct(xs, p):
    xs = sorted(xs)
    if not xs:
        return float("nan")
    i = (len(xs) - 1) * p / 100
    lo, hi = math.floor(i), math.ceil(i)
    return xs[lo] + (xs[hi] - xs[lo]) * (i - lo)


def summarize(rs):
    lat = [r["latency_s"] for r in rs]
    return {"n": len(rs), "latency_mean": statistics.mean(lat), "latency_p50": pct(lat, 50),
            "latency_p90": pct(lat, 90), "latency_min": min(lat), "latency_max": max(lat),
            "tokens_in_mean": statistics.mean(r["tokens_in"] for r in rs),
            "tokens_out_mean": statistics.mean(r["tokens_out"] for r in rs),
            "parse_ok_rate": sum(r["action"] is not None for r in rs) / len(rs),
            "finish_length_rate": sum(r["finish_reason"] == "length" for r in rs) / len(rs)}


async def main_async(a):
    from openai import AsyncOpenAI
    from llmdelay.llm.client import load_config
    from llmdelay.llm.dilu_prompt import parse_action

    b = load_config()["backends"][a.model]
    gen = load_config().get("generation", {})
    if b.get("api_key_env"):  # API backend (E3 reference): its own URL and key, latency from this machine
        client = AsyncOpenAI(base_url=b["base_url"], api_key=os.environ[b["api_key_env"]], max_retries=2, timeout=600)
    else:
        client = AsyncOpenAI(base_url=a.base_url, api_key="EMPTY", max_retries=0, timeout=600)
    t0 = time.time()
    prompts = build_prompts(a.seq + 2 * a.conc, a.model)
    print(f"built {len(prompts)} DiLu prompts in {time.time() - t0:.0f} s", flush=True)

    async def one(p):
        t = time.perf_counter()
        r = await client.chat.completions.create(model=b["model"], messages=p["messages"],
                                                 temperature=float(gen.get("temperature", 0)),
                                                 max_tokens=int(b.get("max_tokens") or gen.get("max_tokens", 2000)),
                                                 extra_body=b.get("extra_body") or None)
        dt = time.perf_counter() - t
        m = r.choices[0].message
        text = m.content or ""
        reasoning = getattr(m, "reasoning_content", None) or getattr(m, "reasoning", None) or ""
        return {"scenario": p["scenario"], "seed": p["seed"], "t": p["t"], "latency_s": dt,
                "tokens_in": r.usage.prompt_tokens, "tokens_out": r.usage.completion_tokens,
                "finish_reason": r.choices[0].finish_reason, "action": parse_action(text),
                "text": text, "reasoning": reasoning}

    await one(prompts[0])  # warm-up (CUDA graphs, prefix cache of the system prompt)
    seq = []
    for p in prompts[: a.seq]:
        seq.append(await one(p))
        print(f"seq {len(seq)}: {seq[-1]['latency_s']:.1f} s, {seq[-1]['tokens_out']} out, action {seq[-1]['action']}", flush=True)
    sem = asyncio.Semaphore(a.conc)

    async def guarded(p):
        async with sem:
            return await one(p)

    t1 = time.perf_counter()
    conc = await asyncio.gather(*[guarded(p) for p in prompts[a.seq: a.seq + 2 * a.conc]])
    wall = time.perf_counter() - t1
    s_seq, s_conc = summarize(seq), summarize(conc)
    s_conc.update(concurrency=a.conc, wall_s=wall, calls_per_s=len(conc) / wall,
                  out_tok_per_s=sum(r["tokens_out"] for r in conc) / wall)
    res = {"model": a.model, "hf_repo": a.hf_repo, "gpu": a.gpu, "vllm": a.vllm,
           "server_ready_s": a.server_ready_s, "job": os.environ.get("SLURM_JOB_ID"),
           "date": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "prompts": "real DiLu (describer + bge top-3 memories), seeds 200+",
           "seq": s_seq, "conc": s_conc,
           "k_nat": math.ceil(s_seq["latency_mean"]), "k_nat_p90": math.ceil(s_seq["latency_p90"])}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    if a.samples:
        with open(a.samples, "w") as f:
            for r in seq + conc:
                f.write(json.dumps(r) + "\n")
    print("BENCH_RESULT " + json.dumps(res), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--seq", type=int, default=8)
    ap.add_argument("--conc", type=int, default=96)
    ap.add_argument("--out")
    ap.add_argument("--samples")
    ap.add_argument("--server-ready-s", type=float, default=None)
    a = ap.parse_args()
    here = Path(__file__).resolve().parent
    models = yaml.safe_load(open(here / "models.yaml"))["models"]
    served = yaml.safe_load(open(here.parent / "configs" / "llm.yaml"))["backends"][a.model]["model"]
    a.hf_repo = models[served]["hf_repo"] if served in models else f"api:{served}"
    a.out = a.out or str(Path.home() / "llmdelay" / "results" / "bench" / f"{a.model}.json")
    try:
        import subprocess
        a.gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                               capture_output=True, text=True).stdout.strip()
    except Exception:
        a.gpu = "unknown"
    try:
        import vllm
        a.vllm = vllm.__version__
    except Exception:
        a.vllm = None
    asyncio.run(main_async(a))


if __name__ == "__main__":
    main()
