import pytest

from llmdelay.delay import DELAYS, DelayedAdvisor
from llmdelay.env import make_env
from llmdelay.llm.mock import MockAdvisor


class CountingAdvisor(MockAdvisor):
    def __init__(self):
        self.calls = []

    def advise(self, env, snapshot):
        assert snapshot.t == env.t  # called at query time: env and snapshot match
        self.calls.append(snapshot.t)
        return super().advise(env, snapshot)


def _timeline(k, steps=40, skip_unreachable=True):
    env = make_env("aggressive", 0, obs="kinematics")
    env.reset()
    adv = CountingAdvisor()
    d = DelayedAdvisor(adv, k, skip_unreachable=skip_unreachable, horizon=steps)
    arrivals = []
    for t in range(steps):
        a = d.step(env, t)
        if a is not None:
            arrivals.append(t)
            assert a.query_t == t - k and a.query_snapshot.t == a.query_t
        env.step(1)  # the schedule doesn't depend on driving; stepping after a crash is allowed
    return adv.calls, arrivals, d


@pytest.mark.parametrize("k", DELAYS)
def test_timeline(k):
    calls, arrivals, d = _timeline(k)
    if k == 0:
        assert calls == list(range(40)) and arrivals == list(range(40))  # exactly one call per step
    else:
        expected_q = [t for t in range(0, 40, k) if t + k <= 39]
        assert calls == expected_q
        assert arrivals == [q + k for q in expected_q]
    assert d.log.query_steps == calls and d.log.arrival_steps == arrivals


def test_k4_explicit():
    calls, arrivals, _ = _timeline(4)
    assert calls == [0, 4, 8, 12, 16, 20, 24, 28, 32]
    assert arrivals == [4, 8, 12, 16, 20, 24, 28, 32, 36]


def test_call_counts():
    counts = {k: len(_timeline(k)[0]) for k in DELAYS}
    assert counts == {0: 40, 1: 39, 2: 19, 4: 9, 8: 4, 16: 2}


def test_without_skip_last_query_is_sent():
    calls, arrivals, _ = _timeline(16, skip_unreachable=False)
    assert calls == [0, 16, 32] and arrivals == [16, 32]


def test_negative_k_rejected():
    with pytest.raises(ValueError):
        DelayedAdvisor(MockAdvisor(), -1)
