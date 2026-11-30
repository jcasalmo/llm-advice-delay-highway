import numpy as np
import pytest

from llmdelay.delay import DelayedAdvisor
from llmdelay.env import make_env
from llmdelay.filter import StalenessFilter, load_filter_config
from llmdelay.llm.mock import MockAdvisor
from llmdelay.predict import predict_snapshot, predicted_scene
from llmdelay.snapshot import Snapshot, VehicleState, take_snapshot

L, I, R, F, S = 0, 1, 2, 3, 4


def V(vid, lane, x, speed=25.0, y=None, heading=0.0):
    return VehicleState(vid, lane, x, 4.0 * lane if y is None else y, speed, heading)


def snap(t, ego, others):
    return Snapshot(t, ego, tuple(others), 4)


EGO = V(0, 1, 100.0, speed=25.0)


# ---------------------------------------------------------------- pure prediction
def test_k0_is_identity():
    s = snap(3, EGO, [V(1, 1, 150.0)])
    assert predict_snapshot(s, 0) is s


def test_constant_velocity_keeps_lane_and_id():
    s = snap(5, EGO, [V(1, 1, 150.0, speed=20.0), V(2, 2, 90.0, speed=30.0)])
    p = predict_snapshot(s, 4)
    assert p.t == 9 and p.lanes_count == 4
    assert (p.ego.vid, p.ego.lane, p.ego.x, p.ego.speed) == (0, 1, 200.0, 25.0)
    o = {v.vid: v for v in p.others}
    assert o[1].x == pytest.approx(230.0) and o[1].lane == 1 and o[1].speed == 20.0
    assert o[2].x == pytest.approx(210.0) and o[2].lane == 2


def test_lane_change_in_progress_snaps_to_lane_centre():
    s = snap(0, EGO, [V(1, 2, 150.0, y=6.3, heading=0.1)])  # drifting between lanes 1 and 2
    (v,) = predict_snapshot(s, 2).others
    assert (v.lane, v.y, v.heading) == (2, 8.0, 0.0)


def test_vehicles_leaving_the_window_are_dropped():
    # ego moves 30 m/s * 8 s = 240 m; a stopped car 30 m ahead ends 210 m behind; a car
    # 190 m ahead at the same speed stays 190 m ahead
    ego = V(0, 1, 0.0, speed=30.0)
    s = snap(0, ego, [V(1, 1, 30.0, speed=0.0), V(2, 2, 190.0, speed=30.0)])
    p = predict_snapshot(s, 8)
    assert [v.vid for v in p.others] == [2]


def test_predicted_lead_changes_when_a_slow_car_is_overtaken_in_time():
    # a slow car in the next lane is now ahead; in 4 s the ego has passed it
    s = snap(0, EGO, [V(1, 2, 120.0, speed=10.0)])
    p = predict_snapshot(s, 4)
    (v,) = p.others
    assert v.x < p.ego.x


def test_ego_action_plan():
    s = snap(0, V(0, 1, 0.0, speed=25.25), [])
    p = predict_snapshot(s, 3, ego_action_plan=[L, F, I])
    assert p.ego.lane == 0
    assert p.ego.speed == pytest.approx(28.625)  # one step up the DiLu grid (5..32, 9 speeds)
    assert p.ego.x == pytest.approx(25.25 + (25.25 + 28.625) / 2 + 28.625)
    assert predict_snapshot(s, 1, ego_action_plan=[R]).ego.lane == 2
    assert predict_snapshot(snap(0, V(0, 0, 0.0), []), 1, ego_action_plan=[L]).ego.lane == 0
    with pytest.raises(ValueError):
        predict_snapshot(s, 2, ego_action_plan=[I])


# ---------------------------------------------------------------- live env patch
def _env(scenario="dense", seed=101, steps=3):
    env = make_env(scenario, seed, obs="kinematics")
    env.reset()
    for _ in range(steps):
        env.step(1)
    return env


def _state(env):
    return [(v.position.copy(), v.heading, v.speed, v.lane_index, dict(v.action)) for v in env.unwrapped.road.vehicles]


def test_patch_restores_exactly_and_dynamics_unchanged():
    a, b = _env(), _env()
    before = _state(a)
    objs = [(v.position, v.action) for v in a.unwrapped.road.vehicles]
    with predicted_scene(a, 4):
        assert not np.allclose(a.unwrapped.vehicle.position, before[0][0])
    after = _state(a)
    for (p0, h0, s0, l0, a0), (p1, h1, s1, l1, a1) in zip(before, after):
        assert np.array_equal(p0, p1) and h0 == h1 and s0 == s1 and l0 == l1 and a0 == a1
    assert all(v.position is p and v.action is act for v, (p, act) in zip(a.unwrapped.road.vehicles, objs))
    for _ in range(5):  # a patched-and-restored env drives exactly like an untouched twin
        oa, *_ = a.step(3)
        ob, *_ = b.step(3)
        assert np.array_equal(oa, ob)


def test_patch_restores_on_exception():
    env = _env()
    before = _state(env)
    with pytest.raises(RuntimeError):
        with predicted_scene(env, 8):
            raise RuntimeError("boom")
    assert all(np.array_equal(p0, p1) and h0 == h1 for (p0, h0, *_), (p1, h1, *_) in zip(before, _state(env)))


def test_env_patch_agrees_with_predict_snapshot():
    env = _env("dense", 102)
    s = take_snapshot(env, env.t)
    for k in (1, 2, 4, 8):
        p = predict_snapshot(s, k)
        with predicted_scene(env, k):
            q = take_snapshot(env, env.t + k)
        assert q.t == p.t
        assert (q.ego.lane, q.ego.speed) == (p.ego.lane, p.ego.speed)
        assert q.ego.x == pytest.approx(p.ego.x) and q.ego.y == pytest.approx(p.ego.y)
        qo = {v.vid: v for v in q.others}
        for v in p.others:  # the env patch may add cars that entered the window; never loses one
            w = qo[v.vid]
            assert (w.lane, w.speed) == (v.lane, v.speed)
            assert w.x == pytest.approx(v.x) and w.y == pytest.approx(v.y)


def test_dilu_prompt_wording_is_unchanged_under_prediction():
    from llmdelay.llm.describe import DiLuDescriber

    env = _env("dense", 103)
    d = DiLuDescriber(env)
    now = d.describe()
    ego = env.unwrapped.vehicle
    x_pred = ego.position[0] + ego.speed * 4
    with predicted_scene(env, 4):
        pred = d.describe()
    assert pred != now and d.describe() == now
    assert f"Your current position is `({x_pred:.2f}," in pred
    assert "acceleration is 0.00 m/s^2" in pred
    head = "You are driving on a road with 4 lanes"
    assert pred.startswith(head) and now.startswith(head)


# ---------------------------------------------------------------- delay + policies
class SpyAdvisor(MockAdvisor):
    def __init__(self):
        self.seen = []

    def advise(self, env, snapshot):
        # inside the patch: the env's ego is where the snapshot says
        assert env.unwrapped.vehicle.position[0] == pytest.approx(snapshot.ego.x)
        self.seen.append(snapshot)
        return super().advise(env, snapshot)


@pytest.mark.parametrize("k", [1, 4])
def test_delayed_advisor_predict_queries_the_predicted_scene(k):
    env = make_env("aggressive", 104, obs="kinematics")
    env.reset()
    spy = SpyAdvisor()
    d = DelayedAdvisor(spy, k, predict=True, horizon=40)
    plain = DelayedAdvisor(MockAdvisor(), k, horizon=40)
    for t in range(12):
        x_now = env.unwrapped.vehicle.position[0]
        a = d.step(env, t)
        b = plain.step(env, t)
        assert env.unwrapped.vehicle.position[0] == x_now  # restored after the query
        assert (a is None) == (b is None)  # same schedule as without prediction
        if a is not None:
            assert a.query_t == t - k and a.query_snapshot.t == t
        env.step(1)
    assert all(s.t == q + k for s, q in zip(spy.seen, d.log.query_steps))


def test_factory_builds_e5_methods():
    from llmdelay.policies.factory import build_policy

    for m in ("hybrid_unfiltered_pred", "hybrid_filtered_pred", "llm_only_pred"):
        p = build_policy({"method": m, "k": 4, "advisor": "mock", "base": "idm"})
        assert p.name == m and p.delayed.predict
    p = build_policy({"method": "hybrid_filtered_pred", "k": 4, "advisor": "mock", "base": "idm"})
    assert p.filt.cfg["rules"] == ["scene", "ttc"]
    p = build_policy({"method": "hybrid_filtered", "k": 4, "advisor": "mock", "base": "idm",
                      "predict": True, "filter": "full", "A_max": 8})
    assert p.delayed.predict and p.filt.cfg["A_max"] == 8 and p.filt.cfg["rules"] == ["age", "scene", "ttc"]
    assert not build_policy({"method": "hybrid_filtered", "k": 4, "advisor": "mock", "base": "idm"}).delayed.predict


def test_scene_rule_accepts_a_correct_prediction():
    # a scene that evolves at constant velocity: the predicted scene IS the arrived scene
    s = snap(0, EGO, [V(1, 1, 160.0, speed=25.0), V(2, 2, 60.0, speed=25.0)])
    p = predict_snapshot(s, 4)
    f = StalenessFilter(load_filter_config("pred"))
    from llmdelay.llm.base import Advice
    adv = Advice(L, 0, "", 0.0, 0, 0, 0.0, False, "test", False)
    assert f.scene_fails(L, p, p) is False
    assert f.scene_fails(L, s, p) is False  # nothing overtook here either
    s2 = snap(0, EGO, [V(1, 1, 110.0, speed=0.0)])  # stopped car just ahead: ego passes it
    p2 = predict_snapshot(s2, 4)
    assert f.scene_fails(I, s2, p2) is True and f.scene_fails(I, p2, p2) is False
    assert f.check(adv, p, p, 4)[0] in (True, False)  # runs with the pred preset (no age rule)
    assert "age" in f.last_flags


# ---------------------------------------------------------------- lane hold
class _QBase:
    """Stub base: proposes a fixed action and exposes Q-values like DQNPolicy."""

    def __init__(self, action, q=None):
        self.action, self.last_q = action, q
        self.name, self.obs_type = "stub", "kinematics"

    def reset(self, env, seed):
        pass

    def act(self, env, obs, t):
        return self.action

    def episode_info(self):
        return {}

    def step_info(self):
        return {}


def test_hold_action_uses_best_lane_keeping_q():
    from llmdelay.policies.lane_hold import hold_action

    q = [9.0, 1.0, 8.0, 3.0, 2.0]  # wants a lane change; best lane-keeping action is FASTER
    assert hold_action(_QBase(L, q), L) == S  # default mode: slower
    assert hold_action(_QBase(L, q), L, "q") == F
    assert hold_action(_QBase(R, q), R, "q") == F
    assert hold_action(_QBase(R, q), R, "idle") == I
    for mode in ("slower", "q", "idle"):
        assert hold_action(_QBase(F, q), F, mode) == F  # lane-keeping actions pass through
    assert hold_action(_QBase(L, None), L, "q") == I  # no Q-values: IDLE
    with pytest.raises(ValueError):
        hold_action(_QBase(L, q), L, "brake")


def test_dqn_act_is_greedy_on_q_values():
    import numpy as np
    from llmdelay.policies.dqn import DQNPolicy

    p = DQNPolicy()
    env = make_env("dense", 105, obs=p.obs_type)
    obs, _ = env.reset()
    for t in range(6):
        a = p.act(env, obs, t)
        ref, _ = p.model.predict(obs, deterministic=True)
        assert a == int(ref) == int(np.argmax(p.last_q))
        obs, *_ = env.step(a)


@pytest.mark.parametrize("predict", [False, True])
def test_hybrid_lane_hold_blocks_base_lane_changes_only_while_pending(predict):
    from llmdelay.policies.hybrid import HybridPolicy

    env = make_env("dense", 106, obs="kinematics")
    obs, _ = env.reset()
    base = _QBase(L, [9.0, 1.0, 8.0, 3.0, 2.0])
    h = HybridPolicy(base, MockAdvisor(), 4, predict=predict, lane_hold=True)
    h.reset(env, 106)
    acts, srcs = [], []
    for t in range(12):
        a = h.act(env, obs, t)
        acts.append(a)
        srcs.append(h.step_info()["source"])
        obs, *_ = env.step(a)
    assert all(a == S for a, s in zip(acts, srcs) if s == "base")  # held: SLOWER instead of LEFT
    info = h.episode_info()
    assert info["lane_hold"] and info["lane_changes_blocked"] == srcs.count("base")
    assert info["advice_arrived"] == 2 and 0 <= info["advice_same_lane"] <= 2
    # k = 0: nothing is ever pending, so nothing is held
    h0 = HybridPolicy(_QBase(L, [9.0, 1.0, 8.0, 3.0, 2.0]), MockAdvisor(), 0, lane_hold=True)
    h0.reset(env, 106)
    h0.act(env, obs, 0)
    assert h0.episode_info()["lane_changes_blocked"] == 0


def test_factory_lane_hold_cells():
    from llmdelay.policies.dqn import DQNPolicy
    from llmdelay.policies.factory import build_policy
    from llmdelay.policies.lane_hold import LaneHoldPolicy

    p = build_policy({"method": "hybrid_unfiltered", "k": 4, "advisor": "mock", "base": "dqn", "lane_hold": True})
    assert p.lane_hold and not p.predict and isinstance(p.base, DQNPolicy)  # the base itself is not wrapped
    p = build_policy({"method": "hybrid_filtered_pred", "k": 4, "advisor": "mock", "lane_hold": True})
    assert p.lane_hold and p.predict
    assert isinstance(build_policy({"method": "dqn", "lane_hold": True}), LaneHoldPolicy)
    assert build_policy({"method": "dqn", "lane_hold": True, "lane_hold_action": "q"}).mode == "q"
    p = build_policy({"method": "hybrid_unfiltered", "k": 2, "advisor": "mock", "lane_hold": True,
                      "lane_hold_action": "idle"})
    assert p.lane_hold_action == "idle" and isinstance(p.base, DQNPolicy)
    assert not build_policy({"method": "hybrid_unfiltered", "k": 4, "advisor": "mock"}).lane_hold
