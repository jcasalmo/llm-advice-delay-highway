# Talking points: poster session (Mon Dec 7, 3 PM, 1109 FXB)

## For poster v3 (the simpler one, `poster_v3.pdf`)

Use this section if we print v3. The detailed notes further down still hold for questions;
they use the paper's terms ("filtered hybrid" = "DQN + advice, fresh only", "unfiltered
hybrid" = "DQN + advice, always used", k = the delay in seconds).

**30 seconds.**
> LLMs can reason about traffic, but they're slow, and a car decides every second. So we let a
> normal RL driver, a DQN, drive, and asked an LLM for advice in the background. If the advice
> is instant, crashes drop a lot, 83% to 10% in dense traffic. But after about 2 seconds of
> delay the benefit is gone, and throwing out old advice only keeps it from hurting. Our big
> open models took 2 to 22 seconds. The one that worked was gpt-4o-mini asked for just the
> action: under a second, and it beat the DQN, 63% to 10% crashes when the car ahead brakes.

**2 minutes (left to right).**
1. *The problem.* LLM drivers explain their choices in words, but one answer took us up to 22 s.
   By then the road has changed.
2. *What we built* (diagram). The DQN acts every second. The LLM's answer shows up k seconds
   late. We either use it right away, use it only if it's still fresh (not too old, same scene,
   not unsafe), or let the LLM drive alone.
3. *Main plot.* Left edge = instant advice: way fewer crashes, but slower driving (about 18–21 vs
   25–27 m/s). Move right: by 2 s of delay all the lines are back at the DQN's dashed line or worse.
   The LLM driving alone gets worse and worse.
4. *Crash example.* Asked right before the car ahead braked; the answer "keep going" arrived 4 s
   later and overrode "slow down". The freshness check throws it out and the car survives. It's
   one example: the check stops harm, it doesn't make slow advice good.
5. *Which LLM.* At each model's real speed, only gpt-oss-120b squeaks under the DQN (50% vs 63%,
   not significant). The 63% rows mean every answer was too old, so the DQN drove. Asking
   gpt-4o-mini for just the action (3 tokens) took 0.8 s, and it beat the DQN: 10% vs 63% on
   braking, 37% vs 83% in dense traffic.
6. *Takeaway.* An LLM advisor only helps if it answers in about a second: keep its answer short.

**New since v2 (be ready for it).** v2 says "none of our models is fast enough". That was before
the short-answer runs. gpt-4o-mini goes through OpenAI's API; its 0.8 s was measured from a
laptop, network included. Dropping the reasoning didn't make its instant advice worse.

---

## Original notes (poster v2)

Final v2 (Nov 30, with the filter ablation and E3). Every number below is from
`results/summary/{main_table,model_table,paired_tests,ablation_table,fast_model_table,latency_table}.csv`
(via `report/tables/numbers.tex`) and matches the poster. Every teammate
should be able to give both pitches and explain any panel. **Be honest about H2: it failed.**

---

## 30-second pitch

> LLM drivers can reason about traffic in plain language, but they're slow: our open models take
> 1.6 to 22 seconds per answer, and the car decides every second. We let a fast learned driver, a
> CNN-DQN, drive every step, and let the LLM advise in the background with a delay of k steps; a
> filter throws out advice that's too old, made for a different scene, or unsafe. Fresh advice
> cuts crashes sharply, from 83% to 10% in dense traffic, but the benefit is gone by a 2-second
> delay, and the filter can't rescue stale advice; it only stops it from doing harm. We tried
> eight models, down to 4B parameters, and none is fast enough: small models write long answers.
> So ask the LLM only if it can answer within about a second.

## 2-minute pitch (walk the poster left to right)

1. **Motivation (left column, top).** LLM drivers like DiLu describe the scene in words, recall
   similar past situations, reason step by step, and explain their choice. That's something an
   RL controller can't do. But a single DiLu-style answer took about 20 s on one GPU in our
   benchmark. At one decision per second, advice lands k steps late. *Point at the timeline:*
   the query goes out with the scene at t, the answer comes back at t+k, and the DQN has acted
   k times in between.
2. **Question.** How much does that delay hurt safety and efficiency, and can we recover the
   value by filtering out stale advice? Our hypotheses: LLM-assisted driving degrades quickly
   with delay (H1), and a filtered hybrid beats both the DQN alone and the unfiltered hybrid
   (H2).
3. **Method (middle column).** *Point at the diagram.* The CNN-DQN sees four stacked grayscale
   frames and acts every step. The LLM gets a text description of the scene, three similar
   memories from DiLu, and reasons before choosing the same five actions. One query is in
   flight at a time. When advice arrives, the unfiltered hybrid uses it straight away; the
   filtered hybrid first checks it.
4. **Filter.** Three rules, in order: age (older than 2 steps), scene change (the ego lane, the
   lead car, or the cars in the target lane are different from when we asked), and a
   time-to-collision check: roll the scene forward 2 s with everyone at constant speed; reject
   if the TTC is under 3 s or any gap is under 10 m. If it's rejected, the DQN acts.
5. **Setup.** highway-env, 4 lanes, 40-s episodes, three scenarios: dense traffic, a lead car
   that brakes suddenly, and aggressive drivers. Delays from 0 to 16 s, 30 seeds per cell, and
   every driver sees the same traffic for the same seed.
6. **E1 result (right, top: F1).** *Point at k = 0:* every LLM driver is far safer than the
   DQN line: dense .83 → .10, braking .63 → .03–.07, aggressive .30 → .00 (p < 0.001 dense and
   braking, p = 0.004 aggressive). The price is speed: 18–21 m/s instead of the DQN's 25–27.
   *Move right:* at k = 1 both hybrids still beat the DQN on dense and braking; at k = 2 no hybrid
   differs significantly from it; at k ≥ 4 nothing is better anywhere. **H1 supported.** The
   LLM-only line shoots to 1.00: it idles at its current speed while waiting for the first
   answer, and waiting is fatal here.
7. **Filter (F4).** At k ≤ 1 it accepts almost everything (96% at k = 1). At k = 2 it rejects 25%,
   mostly because the scene changed, but the filtered hybrid crashes as often as the unfiltered
   one (.80/.60/.30 vs .70/.47/.27, n.s.): the DQN action it falls back to is no safer. At k ≥ 4
   the age rule rejects everything, so the filtered hybrid *is* the DQN, seed by seed. That's a
   floor: unfiltered stale advice costs distance (braking, k = 4: 429 vs 609 m, p = 0.004).
   **H2 not supported**: the filter is a safety floor, not a booster.
   *Ablation (braking, last bullet):* which rule does the work? Without the age rule, scene + TTC
   still let 37% of stale advice through at k = 4, and it lands between the two (.70 vs the
   DQN's .63 and unfiltered .73). Checking the content can't rescue stale advice; **the age rule
   is what makes the filter safe.** At k = 2 the scene rule is what hurts (.47 → .63 on its own):
   the advice it throws away is mostly cautious ("slower", "idle"), and the DQN often replaces it
   with "faster". No rule set is significantly better than the DQN (all p ≥ 0.14).
8. **Model comparison (F7, eight models).** Hollow = as if instant: almost all are far safer
   than the DQN (.00–.23; only Qwen3.5-4B isn't). Filled = at each model's real latency:
   **no model is significantly better than the DQN.** Every model with k_nat ≥ 3 crashes in
   .93–1.00 of LLM-only episodes, and its filtered hybrid falls back exactly to the DQN. Only the
   two gpt-oss models (k_nat = 2) get past the age rule: gpt-oss-120b (1.9 s) .50 filtered vs
   .63 (p = 0.34), gpt-oss-20b (1.6 s) .73 (p = 0.51). Neither difference is significant.
   **Smaller isn't faster:** the 4B dense models (Qwen3.5-4B, Gemma-4-E4B) take 4.9 and 8.7 s,
   because they write 575–901 tokens at only 98–120 tokens/s. The sparse gpt-oss models
   (3.6–5.1B active) write 300–400 tokens at 170–240 tokens/s. gpt-4o-mini through the API took
   6.4 s. **The target is ≤ 1 s:** at k = 1 gpt-oss-20b alone would be .37 (p = 0.057).
9. **Failure case (F6).** Braking, k = 4, seed 14. The lead brakes at t = 9; the LLM was asked at
   t = 8, one step before. Its "IDLE" arrives at t = 12, overrides the DQN's SLOWER, and the car
   crashes. The filter rejects it on age and the car survives. It's an example, not typical: on
   braking k = 4 the filter avoids 6 crashes and causes 3 (n.s.). The QR code has the videos.
10. **Takeaway.** Ask the LLM only if it can answer within about 1 s. None of our eight models
   does; short answers and sparse models (or predicting the scene k steps ahead) matter more
   than model size. Limitations: simulated delay, highway only, a weak DQN, one LLM in E1,
   braking only in E2/E3 and the ablation, and the LLM-only driver idles while it waits.

---

## Method details (so anyone can answer)

- **Delay model.** Advice computed from the snapshot at step t_q is applied at t_q + k. One
  query in flight; on arrival the next query goes out right away with the current scene, so
  queries go out at 0, k, 2k, … At k = 0 the LLM answers within the step, once per step.
- **Simulated, not real, delay.** The simulator waits for the server and then releases the
  answer exactly k steps later. That makes every run deterministic and repeatable from the
  cached answers. Real latency comes in through E2: each model's measured single-request
  latency on the RTX Pro 6000 sets its natural delay k_nat = ceil(latency × 1 Hz).
- **Hybrid rule.** Advice acts only on its arrival step; it replaces the DQN's action that
  step. It's not held as a plan. At k = 0 the unfiltered hybrid is the LLM-only driver.
- **LLM-only between answers.** It sends IDLE: keep lane and current target speed ("the stale
  plan keeps going"). Repeating the last action would repeat lane changes.
- **Filter thresholds.** A_max = 2 steps, TTC_min = 3 s, gap_min = 10 m (`configs/filter.yaml`),
  picked from 12 pairs on tuning seeds 100–104 (45 episodes per pair), never on the evaluation
  seeds 0–29. Several pairs tied within 1–3 episodes: "reasonable", not a sharp optimum.
- **Age rule note.** With A_max = 2, age alone rejects everything at k ≥ 3, so there the filtered
  hybrid is exactly the DQN. The ablation (age only, scene only, TTC only, scene + TTC; braking,
  k = 2/4/8, 360 episodes) shows that without the age rule the content checks let stale advice
  through.
- **The DQN.** SB3 CNN-DQN, 180 k steps (~2 h on a laptop). Honest point: it's weak. It crashes in
  83/63/30% of dense/braking/aggressive episodes, worse than highway-env's IDM driver. That's
  part of why fresh LLM advice helps so much.
- **LLM driver.** DiLu's prompt and its 20 released memories; retrieval with a local
  bge-small embedding model instead of DiLu's API embeddings; temperature 0; thinking off; the
  answer after "####"; parse failures fall back to IDLE and are logged.
- **Serving.** vLLM on one NVIDIA RTX Pro 6000 (96 GB) on U-M Great Lakes; the simulator runs
  in the same job and keeps ~128 episodes in flight to use batching.
- **Scale.** E1 + E2: 81 cells × 30 seeds = 2 430 episodes; ablation 360; E3 780 (660 on the GPU,
  120 through the API); 3 570 in all. No answer failed to parse in E1/E2; DiLu's format-check
  prompt rescued 3–11% of answers. Qwen3.5-9B was benchmarked but dropped: 33% of its answers hit
  the 2 000-token cap and most failed to parse.

## Questions to expect

- **Why a DQN?** It's the classic image-based RL baseline in highway-env, it's fast enough to
  act every step, and the proposal fixed it (Mnih et al. 2015). The point isn't the best
  possible driver but a fast one to pair with a slow advisor.
- **Why 1 Hz decisions?** It's the highway-env/DiLu default for meta-actions (lane change,
  speed up, slow down); the low-level controller runs at 15 Hz underneath. It also makes
  "k steps" = "k seconds".
- **Why not real latency in the main grid?** Real latency varies with load and would make runs
  unrepeatable. A simulated k lets us sweep the delay cleanly; E2 then plugs in each model's
  measured latency.
- **Why open models and not GPT-4-class APIs?** Reproducible, free per call, and we control the
  hardware, so latency is measurable. As a reference, E3 ran gpt-4o-mini through the API: 6.4 s
  per answer from a laptop, k_nat = 7, so it's no faster than the open models (only k = 0 and 7,
  to stay under a $2 cap).
- **How much did it cost?** About 9.6 GPU-hours on `gpu-rtx6000` (≈ $2.3 of the course
  allocation), plus ~$1.2 of API calls (gpt-4o-mini in E3 and early checks).
- **Does the filter just turn the LLM off?** At k ≥ 4, yes: 0% applied, so it *is* the DQN. At
  k = 2 it still applies 75% of advice. Turning stale advice off is the point; the surprise is
  that at k = 2 it didn't pick out the harmful advice.
- **Why didn't the filter help at k = 2?** The advice it rejects is replaced by the DQN's own
  action, and our DQN is crash-prone, so the replacement is often no safer.
- **Is gpt-oss really better?** Not significantly (p = 0.34, n = 30), and its smaller sibling
  gpt-oss-20b at the same k_nat = 2 is *worse* than the DQN (.73, n.s.). They're the only models
  near the window, which is the point: speed matters more than size here.
- **Why not just use a small model?** We did: 4B dense models are *slower* (4.9–8.7 s) than the
  120B sparse gpt-oss (1.9 s). Latency ≈ output tokens ÷ decode speed, and small dense models
  in BF16 decode slowly and ramble. gpt-oss-20b needs to be about 1.6× faster to reach 1 s.
- **Would a TTC-only filter be better?** It was the best point in the ablation at k = 2 (.40 vs
  .63, p = 0.14), but not significant and not tuned. A lead for future work, not a result.
- **Why is the hybrid at k = 0 the same as LLM-only?** At zero delay advice arrives every step
  and replaces every DQN action.
- **What would you do next?** Learn when to ask (like AdaDrive), predict the scene k steps
  ahead in the prompt, real asynchronous timing, more road types.
