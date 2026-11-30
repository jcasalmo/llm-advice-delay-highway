"""DiLuAdvisor: DiLu's few-shot chain-of-thought driver as an Advisor (master plan §3.6, §6).

advise(env, snapshot) = describe the live scene (DiLu's describer) -> retrieve the 3 most similar
of DiLu's 20 memories (local bge embeddings) -> DiLu's messages -> one chat call -> parse the
last `#### n`; if that fails, DiLu's output-check prompt (a second call); if that fails too,
IDLE with parse_fail=True. Synchronous: the delay is applied by delay.py.
"""
from __future__ import annotations

import threading

from llmdelay.llm.base import IDLE, Advice
from llmdelay.llm.client import LLMClient, get_client, load_config
from llmdelay.llm.describe import DiLuDescriber
from llmdelay.llm.dilu_prompt import (DRIVING_INTENTION, build_messages, build_messages_short, check_message,
                                      decision_tail, parse_action, parse_check_reply)
from llmdelay.llm.memory import DrivingMemory

_memories: dict[int, DrivingMemory] = {}
_mem_lock = threading.Lock()


def _memory(client: LLMClient) -> DrivingMemory:
    with _mem_lock:
        k = id(client.cache)
        if k not in _memories:
            _memories[k] = DrivingMemory(cache=client.cache)
        return _memories[k]


class DiLuAdvisor:
    def __init__(self, backend: str | None = None, few_shot: int | None = None,
                 intention: str | None = None, client: LLMClient | None = None):
        cfg = load_config()
        self.client = client or get_client(backend)
        self.backend = self.client.backend
        dcfg = cfg.get("dilu", {})
        self.few_shot = int(few_shot if few_shot is not None else dcfg.get("few_shot", 3))
        self.intention = intention or dcfg.get("intention", DRIVING_INTENTION)
        self.memory = _memory(self.client)
        # E4: `prompt: short` in the backend's config asks for the decision only (no chain of thought)
        self.prompt = self.client.b.get("prompt", "dilu")

    def messages(self, env) -> tuple[list[dict], dict]:
        """DiLu's messages for the current scene, plus info (description, memory ids, available actions)."""
        d = DiLuDescriber(env)
        desc = d.describe()
        avail = d.available_actions_description()
        shots = self.memory.retrieve(desc, self.few_shot) if self.few_shot > 0 else []
        build = build_messages_short if self.prompt == "short" else build_messages
        msgs = build(desc, avail, shots, self.intention)
        info = {"prompt": self.prompt, "description": desc, "available": d.available_actions(),
                "memory_ids": [s["id"] for s in shots], "memory_actions": [s["action"] for s in shots]}
        return msgs, info

    def advise(self, env, snapshot) -> Advice:
        msgs, info = self.messages(env)
        r = self.client.chat(msgs)
        tin, tout, lat, cost, cached, calls = r.tokens_in, r.tokens_out, r.latency_s, r.cost, r.cached, 1
        action = parse_action(r.text)
        used_check = False
        if action is None:
            used_check = True
            c = self.client.chat([{"role": "user", "content": check_message(decision_tail(r.text))}])
            tin, tout, lat, cost, calls = tin + c.tokens_in, tout + c.tokens_out, lat + c.latency_s, cost + c.cost, 2
            cached = cached and c.cached
            action = parse_check_reply(c.text)
            info["check_reply"] = c.text
        parse_fail = action is None
        if parse_fail:
            action = IDLE
        info.update(finish_reason=r.finish_reason, unavailable=action not in info["available"])
        if r.reasoning:
            info["model_reasoning"] = r.reasoning
        return Advice(action=int(action), query_t=int(snapshot.t) if snapshot is not None else -1,
                      reasoning=r.text, latency_s=lat, tokens_in=tin, tokens_out=tout, cost=cost,
                      cached=cached, backend=self.backend, parse_fail=parse_fail, calls=calls,
                      used_check_prompt=used_check, query_snapshot=snapshot, extra=info)
