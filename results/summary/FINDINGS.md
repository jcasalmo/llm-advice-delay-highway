# Findings (session C, 2026-11-29)

All numbers come from `results/summary/{main_table,model_table,paired_tests}.csv` (built by
`scripts/analyze.py` from `results/raw/grid_main/*.jsonl` and `grid_models/*.jsonl`). Figures:
`figures/F1–F7.{pdf,png}` (poster) and `figures/col/` (report column width). Videos of the F6 pair:
`figures/video/hybrid_{unfiltered,filtered}_brake_k4_s14.{mp4,gif}`.

**What ran.** Every cell has n = 30 (evaluation seeds 0–29), no cell reduced.
- E1: DQN only, unfiltered hybrid, filtered hybrid and LLM only (DiLu prompts, Qwen3.8-27B) ×
  k ∈ {0, 1, 2, 4, 8, 16} × {dense, brake, aggressive}: 57 cells, 1 710 episodes.
- E2 (brake): 4 models × {LLM only, filtered hybrid} × k ∈ {0, 2, 8, k_nat}: 30 cells (the qwen38 cells at
  k ∈ {0,2,8} are the E1 cells). 2 430 episodes in all.
- Filter thresholds tuned on separate seeds 100–104: A_max = 2 steps, TTC_min = 3.0 s.

Collision rates are given with Wilson 95% CIs. Paired comparisons use the same seeds: exact McNemar
for collisions, Wilcoxon signed-rank for distance.

## Collision rate (E1, Qwen3.8-27B), dense / brake / aggressive

| method | k=0 | k=1 | k=2 | k=4 | k=8 | k=16 |
|---|---|---|---|---|---|---|
| DQN only | .83 / .63 / .30 | (no LLM) | | | | |
| hybrid, unfiltered | .10 / .03 / .00 | .33 / .13 / .03 | .70 / .47 / .27 | .87 / .73 / .40 | .87 / .70 / .40 | .87 / .67 / .33 |
| hybrid, filtered | .10 / .07 / .00 | .30 / .23 / .07 | .80 / .60 / .30 | .83 / .63 / .30 | .83 / .63 / .30 | .83 / .63 / .30 |
| LLM only | .10 / .03 / .00 | .17 / .23 / .10 | .53 / .47 / .17 | .87 / 1.0 / .40 | 1.0 / 1.0 / .53 | 1.0 / 1.0 / .90 |

With n = 30, a rate of .63 has a 95% CI of about [.46, .78] and .10 about [.03, .26].

## Findings

1. **Instant LLM advice makes driving much safer, but slower.** At k = 0, every LLM method cuts
   collisions far below the DQN: dense .83 → .10 [.03, .26], brake .63 → .03–.07, aggressive .30 →
   .00 (McNemar p < 0.001 for dense and brake, p = 0.004 for aggressive). The price is speed. With the
   LLM in charge the car averages ~18 m/s on dense/brake (21 on aggressive) against the DQN's 25–27 m/s.
   The DQN is fast but crash-prone (it crashes in 83% of dense episodes), and the LLM is cautious
   (mostly IDLE and SLOWER).
2. **The benefit is gone within about 2 s of delay.** Every LLM method gets worse monotonically with
   k. At k = 1 the hybrids still beat the DQN on dense and brake (p ≤ 0.004). At k = 2 no hybrid
   differs significantly from the DQN (dense .70/.80 vs .83, brake .47/.60 vs .63), and at k ≥ 4 none
   is better anywhere. **This supports hypothesis H1 (LLM methods degrade with delay).** In this
   highway setting the useful window is k ≤ 1 s.
3. **An LLM driving alone fails outright once it is slow.** LLM only reaches 1.00 collisions on brake
   from k = 4, and 1.00 on dense from k = 8. While it waits for its first answer it holds IDLE at 25 m/s,
   and in these scenarios waiting is fatal: an always-IDLE driver crashes 30/30, 30/30 and 28/30. So
   LLM only at k ≥ 4 is not a fair driver. It shows what happens when nothing else is driving.
4. **The filter guarantees "no worse than the DQN", not "safer than both".** With A_max = 2, the age
   rule rejects 100% of advice at k ≥ 4, so the filtered hybrid *is* the DQN there: seed by seed it
   matches the DQN-only rows exactly. The unfiltered hybrid at k ≥ 4 is slightly worse than the DQN on
   brake (.73/.70/.67 vs .63) and aggressive (.40/.40/.33 vs .30). Those collision differences are not
   significant, but it covers clearly less distance (brake k=4: 429 vs 609 m, Wilcoxon p = 0.004;
   aggressive k=4/8: p = 0.017/0.003). Against the unfiltered hybrid at k ≥ 4, the filter's distance
   gain is significant on brake (p = 0.004, 0.037, 0.011) and aggressive k=4/8 (p = 0.017, 0.003).
   None of the collision differences is.
5. **Where the filter matters most (k = 2), it does not help.** At k = 2 the filtered hybrid crashes
   at least as often as the unfiltered one (.80/.60/.30 vs .70/.47/.27, McNemar p ≥ 0.39 everywhere).
   It rejects 20–37% of arrivals (25% pooled, F4): 19–29% because the scene changed (lane or lead
   vehicle differs from query time) and 1–8% because the action fails the TTC/gap check. The DQN action that replaces
   rejected advice is often the riskier one, because the DQN itself is crash-prone. **Hypothesis H2
   (filtered ≥ both) is not supported.** The filtered hybrid is never worse than its better parent only
   at k ≥ 4, and there that parent is the DQN.
6. **Model comparison (E2, brake): speed beats size, but no model is fast enough.** At k = 0 all four
   models are similarly safe: LLM only .03–.10 and filtered hybrid .00–.10, all p < 0.001 vs the DQN's
   .63. At each model's *own* latency (k_nat = ceil of mean latency at concurrency 1), the picture
   changes:
   - Qwen3.8-27B (21.9 s, k_nat 22) and Gemma-4-31B (14.7 s, k_nat 15): LLM only 1.00. The filtered
     hybrid falls back exactly to the DQN (.63).
   - Qwen3.6-35B-A3B (2.8 s, k_nat 3): LLM only .93 [.79, .98], worse than the DQN (p = 0.012).
     Filtered hybrid .63, which is the DQN.
   - gpt-oss-120b (1.9 s, k_nat 2, reasoning effort low): LLM only .60 [.42, .75] and filtered hybrid
     .50 [.33, .67], the only points below the DQN's .63. The difference is not significant (p = 0.34).

   So the model that "wins" is the fastest one, not the most capable one. Even it is only at the edge
   of the ≤ 1–2 s window from findings 1–2. Our models answer in 2–22 s, and the decision rate is 1 Hz.
7. **Engineering is not the bottleneck.** No answer failed to parse in 2 430 episodes. DiLu's
   format-check prompt rescued 3–11% of Qwen answers that hit the token cap or broke the format. On
   one RTX Pro 6000 with 128 episodes in flight, the whole E1 LLM-only block (540 episodes, ~10 k
   calls) took 2.0 h. All GPU work for C took 6.8 GPU-h (≈ $1.6).

## The F6 case (brake, k = 4, seed 14)

The lead car brakes at t = 9 s. The unfiltered hybrid asks the LLM at t = 8, one step *before* the
braking starts. The answer arrives at t = 12 and says IDLE. The DQN wants SLOWER at that step, the
stale IDLE overrides it, and the car crashes the same step. The DQN contributed too: it had chosen
FASTER at t = 10–11. The filtered hybrid rejects every arrival on age (4 > A_max = 2), drives as the
DQN and survives all 40 steps. In 26 unfiltered crashes at k ≥ 2, the filtered twin survived and the
crash came at or one step after a step where stale advice overrode the DQN. F6 shows the clearest of
these. It is an example, not a typical episode: on brake k = 4, the filter saves 6 crashes and causes
3 (n.s.).

## What this means for the poster and report (for D)

- Headline: "An LLM co-pilot helps only if it answers within ~1 s. A freshness filter cannot rescue
  slower advice; it can only stop it from doing harm." Findings 1, 2 and 4 are significant. Finding 5
  is a null result. Finding 6 rests on one model, gpt-oss, at n = 30.
- Say plainly that our DQN is weak (crashes 83/63/30%). Part of why fresh LLM advice helps so much is
  that the base policy is poor. A stronger base policy would shrink finding 1 and make the filter's
  "no worse than the base" floor more valuable.
- k_nat uses concurrency-1 latency. In the batch runs, in-episode wall latency was far higher (e.g.
  ~120 s for qwen38 with 128 requests in flight), but that is throughput, not the simulated delay. The
  simulated delay is always k.
- LLM-only rows at k ≥ 16 on brake are identical to always-IDLE, because the car crashes before the
  first answer arrives. The qwen38 k = 22 E2 cell is the same episodes as k = 16.
- Hypotheses: H1 supported. H2 not supported. The filter is a safety floor, not a booster.

## Filter ablation (2026-11-30): can a content-based filter rescue stale advice?

With A_max = 2 the age rule rejects everything at k ≥ 4, so the main grid cannot say whether *checking
the content* of stale advice helps. The ablation reruns the filtered hybrid (Qwen3.8-27B, brake, seeds
0–29) with each rule set: age only, scene only, TTC only, and scene + TTC (no age limit). "No filter"
and "all rules" are the E1 rows. Table: `results/summary/ablation_table.csv`; figure:
`figures/F8_ablation.pdf` (+ `figures/col/`). Paired tests are on the same seeds. The DQN alone is .63
(609 m).

| rule set | k=2 | k=4 | k=8 | advice applied (k=2 / 4 / 8) |
|---|---|---|---|---|
| no filter | .47 (474 m) | .73 (429 m) | .70 (481 m) | 100 / 100 / 100% |
| age only | .47 (473 m) | .63 (609 m) | .63 (609 m) | 100 / 0 / 0% |
| scene only | .63 (423 m) | .70 (516 m) | .67 (557 m) | 81 / 45 / 14% |
| TTC only | **.40** (508 m) | .73 (450 m) | .63 (543 m) | 96 / 88 / 80% |
| **scene + TTC** | .60 (449 m) | .70 (515 m) | .63 (608 m) | 76 / 37 / 8% |
| all rules | .60 (447 m) | .63 (609 m) | .63 (609 m) | 75 / 0 / 0% |

Collision rate (mean distance). With n = 30 each rate has a 95% CI about ±.17 wide.

8. **No: a content filter cannot rescue stale advice, it only throws it away.** Without the age
   rule, scene + TTC still applies 37% of the advice at k = 4. It lands between the unfiltered hybrid
   and the DQN: .70 vs .73 and .63, with a distance of 515 m vs 429 and 609 m (Wilcoxon p = 0.053 vs
   unfiltered, 0.064 vs DQN). At k = 8 the scene rule rejects 87% of arrivals by itself, and scene + TTC
   is the DQN in practice (.63, 608 m). No rule set beats the DQN at any k ≥ 2 (McNemar p ≥ 0.14).
   The best single point is **TTC only at k = 2: .40 vs the DQN's .63** (5 vs 12 seed-level
   crashes, p = 0.14) and vs unfiltered .47 (p = 0.50). Neither difference is significant.
9. **The scene rule is what makes the full filter worse at k = 2.** At k = 2 the age rule passes
   everything (age 2 is not > A_max = 2), so "all rules" = scene + TTC there. The scene rule rejects
   ~20% of arrivals, and that alone raises collisions from .47 to .63 (scene only). The rejected
   advice was conservative: 35 of the 55 rejected answers were SLOWER and 13 were IDLE. The DQN replaced
   them with FASTER 22 times. In 6 of the 8 seeds where scene-only crashed and the unfiltered hybrid
   did not, a SLOWER had been rejected in favour of a DQN FASTER, RIGHT or IDLE. A "the scene changed"
   rule assumes that stale advice is risky, but stale *caution* is still caution. The TTC rule rejects only 4% at k = 2 and
   never hurts (0 crashes it caused vs 2 it prevented, vs unfiltered). In hindsight a TTC-only
   filter tuned on k = 2 would have been the better design. We did not tune it (thresholds were frozen
   on tuning seeds before this ablation), so this is a lead for future work, not a result.
10. **Age is the rule that makes the filter safe.** At k ≥ 4 only the rule sets with the age rule
    reliably fall back to the DQN. Content checks alone let enough stale advice through to cost
    distance (scene only, TTC only) without a clear safety gain.

Replay check: at k = 2, "age only" must reproduce "no filter" and "scene + TTC" must reproduce "all
rules". 28 of 30 seeds match exactly in each pair, with identical collisions in all 60. The other 2+2
diverged after an LLM cache miss: vLLM is not bit-deterministic under batching. Job 67017862: 360
episodes in 10 min (0.17 GPU-h, ≈ $0.04), with most calls served from the E1 cache.

## E3: fast models (2026-11-30): can a small model answer fast enough?

Findings 1–2 say advice helps only within ~1–2 s. Latency ≈ output tokens ÷ decode speed, so E3 tries
small and sparse models. Each model was benchmarked with real DiLu prompts (16 timed requests at
concurrency 1, 192 at 96; `results/bench/<key>.json`), with k_nat = ceil(mean latency) as in E2. It
then ran on brake, seeds 0–29, {LLM only, filtered hybrid} × k ∈ {0, 1, 2, k_nat}. Table:
`results/summary/fast_model_table.csv` (paired McNemar vs the DQN per row); `latency_table.csv` now
lists all nine models. `figures/F7.pdf` now shows all nine models. The four-model version on the poster
is kept as `figures/F7_e2.pdf`.

| model (served as) | latency mean / p90 | tokens out | decode tok/s | k_nat | LLM only k=0 → k_nat | filtered k=0 → k_nat |
|---|---|---|---|---|---|---|
| gpt-oss-20b (MXFP4) | 1.62 / 3.06 s | 397 | 242 | 2 | .13 → .67 | .10 → .73 |
| Qwen3.5-4B (BF16) | 4.91 / 10.1 s | 575 | 120 | 5 | .60 → 1.00 | .40 → .63 |
| Gemma-4-E4B (BF16) | 8.74 / 11.2 s | 901 | 98 | 9 | .17 → 1.00 | .17 → .63 |
| gpt-4o-mini (API, from the Mac) | 6.44 / 7.45 s | 358 | 60 | 7 | .23 → 1.00 | .10 → .63 |
| Qwen3.5-9B (BF16) | 18.2 / 27.5 s | 1 187 | 73 | 19 | dropped | dropped |
| *E2 reference: gpt-oss-120b* | *1.87 / 2.66 s* | *313* | *171* | *2* | *.07 → .60* | *.00 → .50* |

DQN alone: .63. Collision rates on brake, n = 30 per cell.

11. **No fast model beats the DQN at its own speed.** At k_nat, every E3 filtered hybrid is the DQN
    (.63, all advice rejected on age), except gpt-oss-20b. Its k_nat = 2 passes the age rule, and it
    is *worse* (.73, p = 0.51). Every E3 LLM-only driver is at or above the DQN (gpt-oss-20b .67,
    p = 1.0; the others 1.00, p = 0.001). The only model below the DQN at its own speed is still
    gpt-oss-120b from E2 (.50, n.s.).
12. **Smaller is not faster.** The 4B dense models (Qwen3.5-4B, Gemma-4-E4B) decode at only 98–120
    tok/s in BF16 on the RTX Pro 6000. They write 575–900 tokens of DiLu reasoning, so they take
    5–9 s, slower than the 120B MoE. Latency is set by tokens out ÷ decode speed. Sparse MoE models
    with few active parameters (gpt-oss: 3.6–5.1B active, 170–240 tok/s) that write short answers
    (300–400 tokens) are the only ones near 2 s. The API model is no faster (6.4 s from the Mac).
    Qwen3.5-9B was dropped: with thinking off it still writes its own `<reasoning>` block, 33% of
    replies hit the 2 000-token cap, and only 38.5% parsed before the check prompt (rule: drop if
    < 80%).
13. **Quality at k = 0 does not track size either.** Instant advice from gpt-oss-20b is as safe as
    the big models (.10 filtered, .13 LLM only, both p ≤ 0.001 vs the DQN) and covers the most
    ground of any driver (~725 m vs the DQN's 609 m). Gemma-4-E4B (.17/.17) and gpt-4o-mini
    (.10/.23) are close. Qwen3.5-4B is the one weak model (LLM only .60, no better than the DQN).
14. **One second faster would matter.** At k = 1 (what a ~1 s model would get), gpt-oss-20b is .37
    LLM only (p = 0.057) and .40 filtered (p = 0.12). Gemma-4-E4B filtered is .33 (p = 0.049), the
    only E3 cell beyond k = 0 that is significant. That is one test among many, so it is not strong
    evidence. The shape matches E1 (Qwen3.8 on brake at k = 1: LLM only .23, filtered .23, unfiltered .13), and the gap between k = 1 and k = 2 is
    where the benefit disappears. The practical target is a model that answers in ≤ 1 s: gpt-oss-20b
    needs about a 1.6× speed-up (e.g. shorter reasoning or a faster GPU).

Budget: 4 GPU jobs, 58.5 min (≈ 0.98 GPU-h, ≈ $0.23). gpt-4o-mini: $1.01 of API for k ∈ {0, 7}
(k = 1, 2 would have cost ~$1.6 more, over the $2 cap). gpt-4.1-nano, the reference originally asked
for, is retired (404 on 2026-11-30).

## E4: short answers (2026-11-30): drop the chain of thought, keep the scene

Latency ≈ output tokens ÷ decode speed, and DiLu's chain of thought is 300–1 200 tokens. The E4 prompt
keeps DiLu's scene description, retrieved memories and action list. It asks for `#### <Action_id>`
only, with the few-shot answers trimmed to their final line. The parser, check prompt and cache scheme
are the same (backends `<model>-short` in `configs/llm.yaml`, `prompt: short`, max_tokens 16). So far
only the API reference has run; the four open models wait for Great Lakes. Table:
`results/summary/short_prompt_table.csv` (paired by seed with the DQN, the DQN + lane-hold control
from E5, and the same model's DiLu rows). Figure: `figures/F9_short.pdf` (+ `figures/col/`).

**gpt-4o-mini, short answer.** Benchmark from the Mac: 0.78 s mean (p90 0.81 s), 3 tokens out,
100% parsed, against 6.44 s with DiLu's chain of thought. During the runs, with 32 requests in flight,
the median was 0.61 s (p90 0.68 s). So k_nat = 1. It agrees with its own chain-of-thought decision on
31 of 48 benchmark scenes, changing lanes more and idling less.

| scenario (DQN alone) | method | k = 0 | **k = 1 = k_nat** | vs DQN at k_nat (McNemar) |
|---|---|---|---|---|
| brake (.63, 609 m) | LLM only | .10 (545 m) | **.10** (527 m) | 1 vs 17 crashes, p < 0.001 |
| | filtered hybrid | .07 (558 m) | **.10** (530 m) | 0 vs 16, p < 0.001 |
| | unfiltered hybrid | | **.23** (469 m) | 3 vs 15, p = 0.008 |
| dense (.83, 325 m) | LLM only | .30 (403 m) | **.43** (346 m) | 2 vs 14, p = 0.004 |
| | filtered hybrid | .07 (489 m) | **.37** (368 m) | 0 vs 14, p < 0.001 |

"1 vs 17" = seeds where only the model crashed vs only the DQN crashed. n = 30 per cell.

15. **This is the first model to beat the DQN at its own real speed, and by a wide margin.** On
    brake, every gpt-4o-mini-short driver at k = 1 crashes far less than the DQN (.10–.23 vs .63,
    p ≤ 0.008). On dense it is .37–.43 vs .83 (p ≤ 0.004). Every earlier model was at or above the
    DQN at its k_nat, except gpt-oss-120b's filtered hybrid (.50, n.s.). The same model with DiLu's
    chain of thought is at k_nat = 7 and crashes in every LLM-only episode (1.00); its filtered hybrid
    falls back to the DQN (.63). Distance is not significantly different from the DQN's at k = 1 (brake −79 to −140 m,
    dense +21 to +43 m; Wilcoxon p ≥ 0.14). The car is slower, though: 15–16.5 m/s against the DQN's
    25–27. The DQN covers distance fast and then crashes.
16. **Dropping the reasoning costs nothing measurable at k = 0.** On brake at k = 0, short vs chain of
    thought: LLM only .10 vs .23 (p = 0.22), filtered .07 vs .10 (p = 1.0). The decision quality the
    reasoning bought is within noise here. The latency it cost (6.4 s → 0.8 s) is what decides the
    outcome.
17. **Against the DQN + lane-hold control as well.** Holding lanes alone makes the DQN .63 on brake
    and .70 on dense. Every short-answer cell at k = 1 is still below that control (brake p ≤ 0.004;
    dense filtered p = 0.013, LLM only p = 0.057). So the gain does not come from simply changing lanes
    less.
18. **At k = 1 the filter is not what makes the difference.** The age rule passes everything (1 ≤
    A_max), and the scene rule rejects ~15% of arrivals (TTC rule 1–3%). The filtered hybrid applies
    82–84% of the advice and ends up close to LLM only (brake .10/.10, dense .37/.43). On brake it
    beats the unfiltered hybrid .10 vs .23 (only the unfiltered crashed on 6 seeds, only the filtered on 2; p = 0.29, n.s.).

Caveats: gpt-4o-mini is an API model. Its latency depends on the network and the provider's load, and
here it was measured from one Mac on one day. The simulated delay is a fixed k = 1. Its size and
weights are undisclosed, so this is a latency result, not a size result. n = 30 per cell.
E4 API spend: $2.19 of a $2.50 cap: validation $0.32, benchmarks ~$0.03, and 270 eval episodes. The
cluster part (short prompt for Qwen3.8-27B, gpt-oss-120b/20b and Qwen3.6-35B-A3B) waits for the Great
Lakes sign-in.

## Not done (Phase D, optional)

Thinking on vs off for qwen38, a failure taxonomy of 20 unfiltered crashes. Both can replay most LLM
calls from `llm_cache/cache.sqlite`.
