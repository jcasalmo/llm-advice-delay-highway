from llmdelay.filter import StalenessFilter, load_filter_config
from llmdelay.llm.base import Advice
from llmdelay.llm.mock import MockAdvisor, NoisyMockAdvisor
from llmdelay.policies.factory import build_policy
from llmdelay.policies.hybrid import HybridPolicy
from llmdelay.policies.idm import IDMPolicy
from llmdelay.runner import run_episode


class ConstAdvisor:
    backend = "const"

    def __init__(self, action, parse_fail=False):
        self.action, self.parse_fail = action, parse_fail

    def advise(self, env, snapshot):
        return Advice(self.action, snapshot.t, "", 0.0, 10, 5, 0.0, False, "const", self.parse_fail)


def test_k0_unfiltered_equals_advisor_every_step():
    pol = HybridPolicy(IDMPolicy(), ConstAdvisor(4), 0)
    row = run_episode(pol, "dense", 0, trace=True)
    assert all(s["action"] == 4 and s["source"] == "llm" for s in row["trace"])
    assert row["llm_calls"] == row["steps_survived"] == row["advice_applied"]
    assert row["llm_tokens_in"] == 10 * row["llm_calls"]


def test_k4_advice_only_on_arrival_steps():
    pol = HybridPolicy(IDMPolicy(), ConstAdvisor(4), 4)
    row = run_episode(pol, "aggressive", 0, trace=True)
    llm_steps = [s["t"] for s in row["trace"] if s["source"] == "llm"]
    assert llm_steps == [t for t in range(4, row["steps_survived"], 4)][: len(llm_steps)]
    assert all(s["age"] == 4 for s in row["trace"] if s["source"] == "llm")


def test_parse_fail_advice_ignored():
    pol = HybridPolicy(IDMPolicy(), ConstAdvisor(1, parse_fail=True), 0)
    row = run_episode(pol, "dense", 0)
    assert row["advice_applied"] == 0 and row["advice_parse_fail_ignored"] == row["llm_calls"]


def test_filter_age_rejects_everything_at_k8():
    filt = StalenessFilter(load_filter_config())
    row = run_episode(HybridPolicy(IDMPolicy(), MockAdvisor(), 8, filt), "aggressive", 1)
    assert row["advice_applied"] == 0
    assert row["advice_rejected_age"] == row["advice_arrived"] > 0


def test_factory_names_and_columns():
    for m in ("hybrid_unfiltered", "hybrid_filtered"):
        p = build_policy({"method": m, "k": 2, "base": "idm", "advisor": "noisymock", "p_bad": 0.5})
        assert p.name == m and p.k == 2
        row = run_episode(p, "brake", 3)
        assert row["method"] == m and row["k"] == 2
        for c in ("llm_calls", "advice_applied", "advice_overrode_dqn", "advice_rejected_age",
                  "advice_rejected_scene", "advice_rejected_ttc", "would_fail_ttc", "llm_backend"):
            assert c in row


def test_noisy_mock_deterministic():
    a = run_episode(build_policy({"method": "hybrid_unfiltered", "k": 1, "base": "idm",
                                  "advisor": "noisymock"}), "dense", 5)
    b = run_episode(build_policy({"method": "hybrid_unfiltered", "k": 1, "base": "idm",
                                  "advisor": "noisymock"}), "dense", 5)
    assert a["distance"] == b["distance"] and a["advice_overrode_dqn"] == b["advice_overrode_dqn"]
