# Talking points: poster session (Mon Dec 7, 3 PM, 1109 FXB)

Draft, phase 1 (Nov 29). The method parts are final; every `[RESULT …]` gets filled from
`results/summary/FINDINGS.md` in phase 2. Never quote a number that isn't in `main_table.csv`.
Every teammate should be able to give both pitches and explain any panel.

---

## 30-second pitch

> LLM drivers can reason about traffic in plain language, but they're slow: our 27-billion-parameter
> model takes about 20 seconds per answer, and the car decides every second. So by the time the
> advice arrives, it was written for a scene that no longer exists. We let a fast learned driver,
> a CNN-DQN, drive every step, and let the LLM advise in the background with a delay of k steps.
> A filter throws out advice that's too old, was made for a different scene, or fails a
> time-to-collision check. [RESULT: one-line headline, e.g. "Unfiltered advice gets X times
> more dangerous by k = 8; the filter keeps it at the DQN's level."]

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
   if the TTC is under 2 s or any gap is under 10 m. If it's rejected, the DQN acts.
5. **Setup.** highway-env, 4 lanes, 40-s episodes, three scenarios: dense traffic, a lead car
   that brakes suddenly, and aggressive drivers. Delays from 0 to 16 s, 30 seeds per cell, and
   every driver sees the same traffic for the same seed.
6. **Results (right).** [RESULT: F1: what happens to LLM-only and unfiltered as k grows; where
   the filtered hybrid sits relative to the DQN line.] [RESULT: F4: which rule does most of the
   work.] [RESULT: F5: where the LLM actually helps.]
7. **Model comparison.** Four open models on the same GPU, each run as if instant and at its
   real measured latency. [RESULT: is the smarter, slower model worth it?]
8. **Failure case.** [RESULT: F6 walk-through: stale lane change/speed-up, crash; filter
   rejects it, car survives.] The QR code links the videos.
9. **Takeaway.** [RESULT: 1 sentence.] Limitations: the delay is simulated, highway only, one
   LLM in the main grid, and everything depends on how good the DQN is.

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
- **Filter thresholds.** A_max = 2 steps, TTC_min = 2 s, gap_min = 10 m, tuned on seeds 100–109,
  never on the evaluation seeds 0–29. [confirm the final values from configs/filter.yaml]
- **Age rule note.** With A_max = 2, age alone rejects everything at k ≥ 3. That's on purpose:
  the ablation shows whether scene change + TTC alone can rescue stale advice.
- **LLM driver.** DiLu's prompt and its 20 released memories; retrieval with a local
  bge-small embedding model instead of DiLu's API embeddings; temperature 0; thinking off; the
  answer after "####"; parse failures fall back to IDLE and are logged.
- **Serving.** vLLM on one NVIDIA RTX Pro 6000 (96 GB) on U-M Great Lakes; the simulator runs
  in the same job and keeps ~96 episodes in flight to use batching.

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
  hardware, so latency is measurable. (Optional API reference in E2 if it ran.)
- **How much did it cost?** Planned ≈ 20 GPU-hours on `gpu-rtx6000` ≈ $5 of the course
  allocation. [RESULT: actual GPU-hours and $ from STATUS.md]
- **Does the filter just turn the LLM off?** Look at F4: [RESULT: share of advice still applied
  at each k]. At large k it mostly falls back to the DQN, which is the point: old advice is
  worth less than nothing.
- **Why is the hybrid at k = 0 the same as LLM-only?** At zero delay advice arrives every step
  and replaces every DQN action.
- **What would you do next?** Learn when to ask (like AdaDrive), predict the scene k steps
  ahead in the prompt, real asynchronous timing, more road types.
