"""Session B tests: DiLu port (prompt, parser, describer, memory), cache, client, LLM-only policy."""
from __future__ import annotations

import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest

from llmdelay.llm import dilu_prompt as P
from llmdelay.llm.cache import LLMCache, merge_caches
from llmdelay.llm.client import CacheMiss, LLMClient, load_config

ROOT = Path(__file__).resolve().parents[1]
DILU_SRC = ROOT / "third_party" / "dilu_src" / "dilu" / "driver_agent" / "driverAgent.py"
FIXTURE = ROOT / "tests" / "fixtures" / "describe_seed0.txt"


# ---------- parser ----------
@pytest.mark.parametrize("text,want", [
    ("reasoning...\nResponse to user:#### 4", 4),
    ("Response to user:#### 2\nI chose to change lanes.", 2),       # trailing text after the answer
    ("**Response to user:** #### **3**", 3),                       # markdown
    ("#### step one\n#### step two\nResponse to user:#### 1", 1),   # #### used as a step separator
    ("first #### 0 then later #### 4", 4),                          # the LAST one wins
    ("Response to user:####\n0", 0),
    ("Response to user: #### `1`", 1),
    ("no delimiter at all, Final Answer: Deceleration", None),
    ("#### 7", None),
    ("", None),
    (None, None),
])
def test_parse_action(text, want):
    assert P.parse_action(text) == want


def test_parse_check_reply():
    assert P.parse_check_reply("#### 3") == 3
    assert P.parse_check_reply("4") == 4
    assert P.parse_check_reply("The answer is 2.") == 2
    assert P.parse_check_reply("none") is None


# ---------- prompt identical to DiLu ----------
@pytest.mark.skipif(not DILU_SRC.exists(), reason="third_party/dilu_src not cloned")
def test_prompt_strings_identical_to_dilu():
    src = DILU_SRC.read_text()
    ns = {"textwrap": textwrap, "delimiter": "####"}
    s = src[src.index("        system_message = textwrap.dedent"):src.index("        human_message = f")]
    exec(textwrap.dedent(s), ns)
    assert ns["system_message"] == P.SYSTEM_MESSAGE
    h = src[src.index("        human_message = f"):src.index("        if fewshot_messages is None")]
    ns.update(scenario_description="DESC\n", driving_intensions="INT", available_actions="AV\n")
    exec(textwrap.dedent(h), ns)
    assert ns["human_message"] == P.human_message("DESC\n", "AV\n", "INT")
    c = src[src.index("            check_message = f"):
            src.index("            messages = [\n                HumanMessage(content=check_message)")]
    ns["decision_action"] = "XYZ"
    exec("if 1:\n" + c, ns)
    assert ns["check_message"] == P.check_message("XYZ")
    assert 'driving_intensions="Drive safely and avoid collisons"' in (DILU_SRC.parents[2] / "run_dilu.py").read_text()


def test_build_messages_layout():
    shots = [{"human_question": f"q{i}", "LLM_response": f"a{i}"} for i in range(3)]
    m = P.build_messages("D\n", "A\n", shots)
    assert [x["role"] for x in m] == ["system", "user", "assistant"] * 1 + ["user", "assistant"] * 2 + ["user"]
    assert m[1]["content"] == "q0" and m[2]["content"] == "a0"
    assert "Drive safely and avoid collisons" in m[-1]["content"]


# ---------- describer ----------
def _env(scenario="dense", seed=0):
    from llmdelay.env import make_env
    env = make_env(scenario, seed, obs="kinematics")
    env.reset()
    return env


def test_describe_fixture_seed0():
    from llmdelay.llm.describe import DiLuDescriber
    d = DiLuDescriber(_env())
    text = d.describe() + "\n" + d.available_actions_description()
    if not FIXTURE.exists():  # first run writes the golden file
        FIXTURE.parent.mkdir(parents=True, exist_ok=True)
        FIXTURE.write_text(text)
    assert text == FIXTURE.read_text()


def test_describe_deterministic_across_runs():
    from llmdelay.llm.describe import DiLuDescriber
    a, b = _env("brake", 3), _env("brake", 3)
    for _ in range(3):
        a.step(1), b.step(1)
    assert DiLuDescriber(a).describe() == DiLuDescriber(b).describe()


def test_display_id_bijective():
    from llmdelay.llm.describe import display_id
    assert len({display_id(i) for i in range(1000)}) == 1000


# ---------- memory ----------
def test_memory_retrieve_returns_3(tmp_path):
    from llmdelay.llm.memory import DrivingMemory
    from llmdelay.llm.describe import DiLuDescriber
    cache = LLMCache(tmp_path / "c.sqlite")
    mem = DrivingMemory(cache=cache)
    assert len(mem.items) == 21
    desc = DiLuDescriber(_env()).describe()
    r = mem.retrieve(desc, 3)
    assert len(r) == 3 and r[0]["score"] >= r[1]["score"] >= r[2]["score"]
    assert all({"human_question", "LLM_response", "action"} <= set(x) for x in r)
    assert mem.retrieve(desc, 3) == r  # second time from the embedding cache
    assert cache._con().execute("SELECT COUNT(*) FROM emb").fetchone()[0] == 1


# ---------- client + cache (stubbed server) ----------
class _StubClient(LLMClient):
    """LLMClient whose HTTP call is replaced by a canned reply."""

    def __init__(self, replies, backend="gpt41-mini", **kw):
        super().__init__(backend, **kw)
        self.replies, self.n_http = list(replies), 0

    def _call_with_retries(self, messages, params, extra):
        self.n_http += 1
        text = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        msg = SimpleNamespace(content=text, model_extra={})
        r = SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="stop")],
                            usage=SimpleNamespace(prompt_tokens=1000, completion_tokens=100))
        return r, 0.5


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_SPEND_PATH", str(tmp_path / "spend.json"))
    monkeypatch.delenv("LLM_CACHE_ONLY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "test-not-a-key")
    return LLMCache(tmp_path / "cache.sqlite")


def test_cache_hit_path_costs_nothing(isolated):
    c = _StubClient(["... Response to user:#### 4"], cache=isolated)
    msgs = [{"role": "user", "content": "hi"}]
    r1 = c.chat(msgs)
    r2 = c.chat(msgs)
    assert c.n_http == 1 and not r1.cached and r2.cached
    assert r1.cost == pytest.approx((1000 * 0.40 + 100 * 1.60) / 1e6) and r2.cost == 0
    assert r2.text == r1.text and r2.latency_s == r1.latency_s
    assert c.spend.total() == pytest.approx(r1.cost)


def test_cache_only_raises_on_miss(isolated, monkeypatch):
    c = _StubClient(["#### 1"], cache=isolated)
    c.chat([{"role": "user", "content": "a"}])
    monkeypatch.setenv("LLM_CACHE_ONLY", "1")
    assert c.chat([{"role": "user", "content": "a"}]).cached
    with pytest.raises(CacheMiss):
        c.chat([{"role": "user", "content": "b"}])


def test_budget_guard(isolated):
    from llmdelay.llm.client import BudgetExceeded
    cfg = load_config()
    cfg["budget_usd"] = 0.0
    c = _StubClient(["#### 1"], config=cfg, cache=isolated)
    with pytest.raises(BudgetExceeded):
        c.chat([{"role": "user", "content": "x"}])


def test_merge_caches(tmp_path):
    a, b = LLMCache(tmp_path / "a.sqlite"), LLMCache(tmp_path / "b.sqlite")
    a.put("k1", "x", "m", {"text": "1"}); b.put("k2", "x", "m", {"text": "2"})
    a.checkpoint(); b.checkpoint()
    assert merge_caches(tmp_path / "all.sqlite", [tmp_path / "a.sqlite", tmp_path / "b.sqlite"]) == 2


def test_env_expansion(monkeypatch):
    monkeypatch.setenv("LLM_BASE_URL", "http://node:9000/v1")
    assert load_config()["backends"]["qwen38-27b"]["base_url"] == "http://node:9000/v1"
    monkeypatch.delenv("LLM_BASE_URL")
    assert load_config()["backends"]["qwen38-27b"]["base_url"] == "http://localhost:8000/v1"


# ---------- advisor + policy end to end (stubbed server) ----------
def test_dilu_advisor_check_prompt_fallback(isolated):
    from llmdelay.llm.dilu import DiLuAdvisor
    from llmdelay.snapshot import take_snapshot
    c = _StubClient(["I think I should slow down. Final Answer: Deceleration", "#### 4"], cache=isolated)
    adv = DiLuAdvisor(client=c)
    env = _env()
    a = adv.advise(env, take_snapshot(env, 0))
    assert a.action == 4 and a.used_check_prompt and not a.parse_fail and a.calls == 2 and c.n_http == 2


def test_dilu_advisor_parse_fail_is_idle(isolated):
    from llmdelay.llm.dilu import DiLuAdvisor
    from llmdelay.snapshot import take_snapshot
    c = _StubClient(["no idea", "still no idea"], cache=isolated)
    env = _env()
    a = DiLuAdvisor(client=c).advise(env, take_snapshot(env, 0))
    assert a.action == 1 and a.parse_fail


@pytest.mark.parametrize("k,calls", [(0, 40), (2, 19), (8, 4), (16, 2)])
def test_llm_only_episode_call_counts(isolated, k, calls):
    """The number of queries matches the delay schedule (A's DelayedAdvisor: queries whose
    answer could only arrive after step 39 are not sent)."""
    from llmdelay.llm.dilu import DiLuAdvisor
    from llmdelay.policies.llm_only import LLMOnlyPolicy
    from llmdelay.runner import run_episode
    c = _StubClient(["Response to user:#### 1"], cache=isolated)
    pol = LLMOnlyPolicy(DiLuAdvisor(client=c), k=k)
    row = run_episode(pol, "dense", 5)
    steps = row["steps_survived"]  # decisions made at t = 0 .. steps-1
    # k=0: one query per step. k>0: queries at 0, k, 2k, ... < steps whose arrival t+k <= 39.
    assert row["llm_queries"] == (steps if k == 0 else
                                  sum(1 for t in range(0, steps, k) if t + k <= 39))
    assert row["advice_applied"] == (steps if k == 0 else (steps - 1) // k)
    if steps == 40:
        assert row["llm_queries"] == calls
    assert row["llm_backend"] == "gpt41-mini" and row["parse_fails"] == 0
