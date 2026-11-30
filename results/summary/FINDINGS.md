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

## Not done (Phase D, optional)

Filter ablation (age/scene/ttc only) at k ∈ {2,4,8}, thinking on vs off for qwen38, a failure
taxonomy of 20 unfiltered crashes. All of them can replay most LLM calls from `llm_cache/cache.sqlite`.
