"""Latency/throughput smoke test for a vLLM server using DiLu-style prompts.

Usage: python bench_llm.py --base-url http://localhost:8000/v1 --model qwen38 [--no-think]
Prints one JSON summary line starting with BENCH_RESULT.
"""
import argparse, asyncio, json, random, re, statistics, textwrap, time

from openai import AsyncOpenAI

D = "####"
SYSTEM = textwrap.dedent(f"""\
You are ChatGPT, a large language model trained by OpenAI. Now you act as a mature driving assistant, who can give accurate and correct advice for human driver in complex urban driving scenarios.
You will be given a detailed description of the driving scenario of current frame along with your history of previous decisions. You will also be given the available actions you are allowed to take. All of these elements are delimited by {D}.

Your response should use the following format:
<reasoning>
<reasoning>
<repeat until you have a decision>
Response to user:{D} <only output one `Action_id` as a int number of you decision, without any action name or explanation. The output decision must be unique and not ambiguous, for example if you decide to decelearate, then output `4`>

Make sure to include {D} to separate every step.
""")

ACTIONS = """IDLE - remain in the current lane with current speed Action_id: 1
Turn-left - change lane to the left of the current lane Action_id: 0
Turn-right - change lane to the right of the current lane Action_id: 2
Acceleration - accelerate the vehicle Action_id: 3
Deceleration - decelerate the vehicle Action_id: 4"""


def scene(rng):
    ego_x = rng.uniform(200, 600); v = rng.uniform(18, 28); lane = rng.choice(["first", "second", "third"])
    cars = []
    for vid, rel in [(rng.randint(100, 999), "on the same lane of you and is ahead of you"),
                     (rng.randint(100, 999), "on the lane to your right and is ahead of you"),
                     (rng.randint(100, 999), "on the lane to your left and is behind of you")]:
        cars.append(f"- Vehicle `{vid}` is driving {rel}. The speed of it is {rng.uniform(15, 30):.2f} m/s, "
                    f"acceleration is 0.00 m/s^2, and lane position is {ego_x + rng.uniform(-30, 40):.2f} m.")
    return (f"You are driving on a road with 4 lanes, and you are currently driving in the {lane} lane from the left. "
            f"Your speed is {v:.2f} m/s, acceleration is 0.00 m/s^2, and lane position is {ego_x:.2f} m.\n"
            "There are other vehicles driving around you, and below is their basic information:\n" + "\n".join(cars))


FEWSHOT_ANSWER = textwrap.dedent("""\
Well, I have 5 actions to choose from. Now, I would like to know which action is possible.
I should first check if I can acceleration, then idle, finally decelerate.  I can also try to change lanes but with caution and not too frequently.

- I want to know if I can accelerate, so I need to observe the car in front of me on the current lane, which is car `912`. The distance between me and car `912` is 382.33 - 363.14 = 19.19 m, and the difference in speed is 23.30 - 25.00 = -1.7 m/s. Car `912` is traveling 19.19 m ahead of me and its speed is 1.7 m/s slower than mine. This distance is too close and my speed is too high, so I should not accelerate.
- Since I cannot accelerate, I want to know if I can maintain my current speed. Car `912` is traveling 19.19 m ahead of me and its speed is 1.7 m/s slower than mine. If I maintain my current speed, I may collide with it.
- Maintain my current speed is not a good idea, so I can only decelearate to keep me safe on my current lane. Deceleraion is a feasible action.
- Besides decelearation, I can also try to change lanes. The car in front of me on the left lane is car `488`. The distance between me and car `488` is 368.75-363.14=5.61 m. This distance is too close, the safety lane-change distance is 25m. So I cannot change lanes to the left.
- The car in front of me on the right lane is car 864. The distance between me and car 864 is 373.74-363.14 = 10.6 m. The distance is too close. So I cannot change lanes to the right.
- Now my only option is to slow down to keep me safe.
Final Answer: Deceleration

Response to user:#### 4
""")


POOL = [scene(random.Random(1000 + i)) for i in range(20)]  # like DiLu's 20 stored memories


def messages(rng):
    msgs = [{"role": "system", "content": SYSTEM}]
    for shot in rng.sample(POOL, 3):
        msgs.append({"role": "user", "content": f"{D} Driving scenario description:\n{shot}\n{D} Your available actions:\n{ACTIONS}"})
        msgs.append({"role": "assistant", "content": FEWSHOT_ANSWER})
    msgs.append({"role": "user", "content":
                 "Above messages are some examples of how you make a decision successfully in the past. Those scenarios are similar to the current scenario. "
                 "You should refer to those examples to make a decision for the current scenario.\n\nHere is the current scenario:\n"
                 f"{D} Driving scenario description:\n{scene(rng)}\n{D} Driving Intensions:\nYour driving intention is to drive safely and avoid collisions.\n"
                 f"{D} Available actions:\n{ACTIONS}\n\nYou can stop reasoning once you have a valid action to take."})
    return msgs


async def one(client, model, msgs, extra, max_tokens):
    t0 = time.perf_counter()
    r = await client.chat.completions.create(model=model, messages=msgs, temperature=0, max_tokens=max_tokens, extra_body=extra)
    dt = time.perf_counter() - t0
    text = r.choices[0].message.content or ""
    m = re.search(r"####\s*([0-4])\s*$", text.strip())
    tail = text.split("####")[-1].strip().strip("`*. ")
    dilu = tail.isdigit() and 0 <= int(tail) <= 4
    loose = re.findall(r"####\s*\**\s*([0-4])\b", text)
    rec = {"latency": dt, "in": r.usage.prompt_tokens, "out": r.usage.completion_tokens, "parsed": m is not None,
           "dilu_parse": dilu, "loose_parse": bool(loose), "finish": r.choices[0].finish_reason}
    if SAMPLES is not None:
        SAMPLES.write(json.dumps({**rec, "text": text}) + "\n")
    return rec


SAMPLES = None


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--model", required=True)
    ap.add_argument("--no-think", action="store_true")
    ap.add_argument("--seq", type=int, default=6)
    ap.add_argument("--conc", type=int, nargs="+", default=[16, 48])
    ap.add_argument("--max-tokens", type=int, default=1200)
    ap.add_argument("--samples", default=None)
    a = ap.parse_args()
    global SAMPLES
    SAMPLES = open(a.samples, "w") if a.samples else None
    client = AsyncOpenAI(base_url=a.base_url, api_key="EMPTY", timeout=300)
    extra = {"chat_template_kwargs": {"enable_thinking": False}} if a.no_think else {}
    rng = random.Random(0)
    await one(client, a.model, messages(rng), extra, a.max_tokens)  # warm-up
    seq = [await one(client, a.model, messages(rng), extra, a.max_tokens) for _ in range(a.seq)]
    res = {"model": a.model, "no_think": a.no_think,
           "seq_latency_mean_s": statistics.mean(r["latency"] for r in seq),
           "seq_latency_max_s": max(r["latency"] for r in seq),
           "tokens_in_mean": statistics.mean(r["in"] for r in seq),
           "tokens_out_mean": statistics.mean(r["out"] for r in seq),
           "parse_ok": sum(r["parsed"] for r in seq) / len(seq),
           "dilu_parse_ok": sum(r["dilu_parse"] for r in seq) / len(seq),
           "loose_parse_ok": sum(r["loose_parse"] for r in seq) / len(seq),
           "finish_length": sum(r["finish"] == "length" for r in seq)}
    for c in a.conc:
        t0 = time.perf_counter()
        rs = await asyncio.gather(*[one(client, a.model, messages(rng), extra, a.max_tokens) for _ in range(c)])
        wall = time.perf_counter() - t0
        res[f"conc{c}_wall_s"] = wall
        res[f"conc{c}_calls_per_s"] = c / wall
        res[f"conc{c}_out_tok_per_s"] = sum(r["out"] for r in rs) / wall
        res[f"conc{c}_latency_mean_s"] = statistics.mean(r["latency"] for r in rs)
        res[f"conc{c}_parse_ok"] = sum(r["parsed"] for r in rs) / c
        res[f"conc{c}_loose_parse_ok"] = sum(r["loose_parse"] for r in rs) / c
        res[f"conc{c}_finish_length"] = sum(r["finish"] == "length" for r in rs)
    print("BENCH_RESULT " + json.dumps(res), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
