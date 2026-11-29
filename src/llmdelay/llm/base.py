"""LLM advice types (master plan §6). Shared by the DiLu advisor, the mock advisor and delay.py."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

# DiscreteMetaAction ids (same as DiLu and highway-env)
LANE_LEFT, IDLE, LANE_RIGHT, FASTER, SLOWER = 0, 1, 2, 3, 4
ACTION_NAMES = {0: "LANE_LEFT", 1: "IDLE", 2: "LANE_RIGHT", 3: "FASTER", 4: "SLOWER"}


@dataclass
class Advice:
    action: int
    query_t: int            # decision step whose scene the advice was computed from
    reasoning: str          # raw reply text (final content; for reasoning models, not the hidden reasoning)
    latency_s: float        # wall time of the LLM call(s); for cache hits, the originally measured latency
    tokens_in: int
    tokens_out: int         # includes reasoning tokens for reasoning models
    cost: float             # USD (0 for local backends)
    cached: bool            # True if every call behind this advice was a cache hit
    backend: str            # configs/llm.yaml backend key ("mock" for mocks)
    parse_fail: bool        # True if no action could be parsed (action falls back to IDLE)
    # optional extras (defaults keep the §6 positional order intact)
    calls: int = 1                      # LLM calls behind this advice (2 if the check-prompt fallback ran)
    used_check_prompt: bool = False     # DiLu's output-check fallback was needed
    query_snapshot: Any = None          # Snapshot at query time (delay.py may attach it for the filter)
    extra: dict = field(default_factory=dict)  # e.g. retrieved memory ids, finish_reason


@runtime_checkable
class Advisor(Protocol):
    def advise(self, env, snapshot) -> Advice:  # synchronous; the delay is applied by delay.py
        ...
