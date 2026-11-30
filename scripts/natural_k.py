"""Per-model latency table and natural delay k_nat (E2 input).

Reads results/bench/<model>.json (cluster/bench_dilu.py: real DiLu prompts, RTX Pro 6000) and
writes results/summary/latency_table.csv. Definition used for the E2 cells (master plan §3.4):
  k_nat = ceil(mean concurrency-1 latency in s x 1 Hz).
Also reported: a token-based estimate (mean output tokens over all benchmark replies / single-stream
decode speed), which is less noisy than 8 timed requests.

  python scripts/natural_k.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ORDER = ["qwen38-27b", "qwen36-35b-a3b", "gemma4-31b", "gptoss-120b",
         "gptoss-20b", "qwen35-9b", "qwen35-4b", "gemma4-e4b", "gpt4o-mini"]
E3 = ["gptoss-20b", "qwen35-9b", "qwen35-4b", "gemma4-e4b", "gpt4o-mini"]  # fast models (2026-11-30)
SHORT = ["qwen38-27b-short", "qwen36-35b-a3b-short", "gptoss-120b-short", "gptoss-20b-short", "gpt4o-mini-short"]  # E4
ORDER += SHORT
INFO = {  # from the model cards (report Table II)
    "qwen38-27b": {"label": "Qwen3.8-27B", "params": "27B dense", "quant": "FP8"},
    "qwen36-35b-a3b": {"label": "Qwen3.6-35B-A3B", "params": "35B MoE (3B active)", "quant": "FP8"},
    "gemma4-31b": {"label": "Gemma-4-31B", "params": "31B dense", "quant": "FP8 (RedHatAI)"},
    "gptoss-120b": {"label": "gpt-oss-120b", "params": "117B MoE (5.1B active)", "quant": "MXFP4"},
    "gptoss-20b": {"label": "gpt-oss-20b", "params": "21B MoE (3.6B active)", "quant": "MXFP4"},
    "qwen35-9b": {"label": "Qwen3.5-9B", "params": "9B dense", "quant": "BF16"},
    "qwen35-4b": {"label": "Qwen3.5-4B", "params": "4B dense", "quant": "BF16"},
    "gemma4-e4b": {"label": "Gemma-4-E4B", "params": "4B effective (8B with embeddings)", "quant": "BF16"},
    "gpt4o-mini": {"label": "gpt-4o-mini (API)", "params": "undisclosed", "quant": "API, latency from the Mac"},
}


def _info(model: str) -> dict:
    if model.endswith("-short") and model[:-6] in INFO:
        i = dict(INFO[model[:-6]])
        i["label"] += " (short)"
        return i
    return INFO.get(model, {})


def load() -> pd.DataFrame:
    rows = []
    for f in sorted((ROOT / "results" / "bench").glob("*.json")):
        d = json.loads(f.read_text())
        s, c = d["seq"], d["conc"]
        n_all = s["n"] + c["n"]
        out_all = (s["tokens_out_mean"] * s["n"] + c["tokens_out_mean"] * c["n"]) / n_all
        tok_s = s["tokens_out_mean"] / s["latency_mean"]
        est = out_all / tok_s
        rows.append({
            "model": d["model"], **_info(d["model"]), "hf_repo": d["hf_repo"],
            "latency_mean_s": round(s["latency_mean"], 2), "latency_p50_s": round(s["latency_p50"], 2),
            "latency_p90_s": round(s["latency_p90"], 2), "n_timed": s["n"],
            "tokens_in_mean": round(s["tokens_in_mean"]), "tokens_out_mean_all": round(out_all),
            "decode_tok_s": round(tok_s, 1), "latency_token_est_s": round(est, 2),
            "k_nat": math.ceil(s["latency_mean"]), "k_nat_token_est": math.ceil(est),
            "calls_per_s_at_96": round(c["calls_per_s"], 2), "parse_ok_rate": round(c["parse_ok_rate"], 3),
            "hit_max_tokens_rate": round(c["finish_length_rate"], 3), "server_ready_s": d.get("server_ready_s"),
            "job": d.get("job"),
        })
    df = pd.DataFrame(rows)
    df["order"] = df["model"].map({m: i for i, m in enumerate(ORDER)}).fillna(99)
    return df.sort_values("order").drop(columns="order").reset_index(drop=True)


def k_nat_map() -> dict[str, int]:
    return dict(zip(*load()[["model", "k_nat"]].T.values))


def main():
    df = load()
    out = ROOT / "results" / "summary" / "latency_table.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(df[["model", "latency_mean_s", "latency_p90_s", "latency_token_est_s", "k_nat", "k_nat_token_est",
              "calls_per_s_at_96"]].to_string(index=False))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
