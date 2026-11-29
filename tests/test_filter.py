import pytest

from llmdelay.filter import StalenessFilter, load_filter_config
from llmdelay.llm.base import Advice
from llmdelay.snapshot import Snapshot, VehicleState

L, I, R, F, S = 0, 1, 2, 3, 4


def V(vid, lane, x, speed=25.0):
    return VehicleState(vid, lane, x, 4.0 * lane, speed, 0.0)


def snap(t, ego, others):
    return Snapshot(t, ego, tuple(others), 4)


def adv(action, query_t):
    return Advice(action, query_t, "", 0.0, 0, 0, 0.0, False, "test", False)


CFG = dict(A_max=2, TTC_min=2.0, gap_min=10.0, horizon_s=2.0, speed_tau_s=0.6,
           ttc_exempt_slower=True, rules=["age", "scene", "ttc"])


def F_(**kw):
    return StalenessFilter({**CFG, **kw})


# a calm scene: ego lane 1 at x=100, 25 m/s; lead far ahead; adjacent lanes empty nearby
EGO = V(0, 1, 100.0)
CALM = [V(1, 1, 180.0), V(2, 0, 300.0), V(3, 2, 320.0), V(4, 2, -100.0)]


def test_fresh_safe_advice_passes():
    s = snap(5, EGO, CALM)
    assert F_().check(adv(I, 5), s, s, 5) == (True, None)
    assert F_().check(adv(L, 5), s, s, 5) == (True, None)


def test_age_rule():
    s = snap(10, EGO, CALM)
    f = F_()
    assert f.check(adv(I, 8), s, s, 10) == (True, None)        # age 2 == A_max: ok
    assert f.check(adv(I, 7), s, s, 10) == (False, "age")      # age 3 > A_max
    assert f.last_flags == {"age": True, "scene": False, "ttc": False}


def test_scene_rule_ego_lane_changed():
    q = snap(4, EGO, CALM)
    c = snap(5, V(0, 2, 125.0), CALM)
    assert F_().check(adv(I, 4), q, c, 5) == (False, "scene")


def test_scene_rule_lead_changed():
    q = snap(4, EGO, CALM)
    cut_in = CALM + [V(9, 1, 160.0)]  # a new lead appears between ego and old lead
    c = snap(5, V(0, 1, 125.0), cut_in)
    assert F_().check(adv(I, 4), q, c, 5) == (False, "scene")


def test_scene_rule_target_lane_vehicles_only_for_lane_changes():
    q = snap(4, EGO, CALM)
    new_left = CALM + [V(9, 0, 160.0)]  # new front vehicle in the left lane
    c = snap(5, V(0, 1, 125.0), new_left)
    f = F_(rules=["scene"])
    assert f.check(adv(I, 4), q, c, 5) == (True, None)        # keeping lane: left lane irrelevant
    assert f.check(adv(L, 4), q, c, 5) == (False, "scene")    # moving left: its front changed
    assert f.check(adv(R, 4), q, c, 5) == (True, None)


def test_ttc_rule_faster_into_slow_lead():
    s = snap(3, EGO, [V(1, 1, 135.0, speed=15.0)])  # 30 m gap, closing 10 m/s
    f = F_()
    ok, reason = f.check(adv(F, 3), s, s, 3)
    assert (ok, reason) == (False, "ttc")
    assert f.last_detail["ttc_lead"] < 2.0


def test_ttc_rule_lane_change_into_rear_vehicle():
    s = snap(3, EGO, CALM + [V(7, 0, 92.0, speed=30.0)])  # fast car just behind in the left lane
    assert F_().check(adv(L, 3), s, s, 3) == (False, "ttc")
    assert F_().check(adv(R, 3), s, s, 3) == (True, None)


def test_ttc_lane_change_into_occupied_gap():
    s = snap(3, EGO, CALM + [V(7, 2, 103.0, speed=25.0)])  # car alongside in the right lane
    assert F_().check(adv(R, 3), s, s, 3) == (False, "ttc")


def test_slower_exempt_from_ttc():
    s = snap(3, EGO, [V(1, 1, 108.0, speed=10.0)])  # already too close
    assert F_().check(adv(S, 3), s, s, 3) == (True, None)
    assert F_(ttc_exempt_slower=False).check(adv(S, 3), s, s, 3) == (False, "ttc")


def test_rule_order_and_disabled_rules():
    q = snap(0, EGO, CALM)
    c = snap(5, V(0, 2, 225.0), [V(1, 2, 240.0, speed=10.0)])  # old, scene changed, unsafe
    f = F_()
    assert f.check(adv(F, 0), q, c, 5) == (False, "age")
    assert f.last_flags == {"age": True, "scene": True, "ttc": True}
    assert F_(rules=["ttc", "scene"]).check(adv(F, 0), q, c, 5) == (False, "scene")  # order fixed
    assert F_(rules=["ttc"]).check(adv(F, 0), q, c, 5) == (False, "ttc")
    assert F_(rules=[]).check(adv(F, 0), q, c, 5) == (True, None)


def test_presets_load():
    assert load_filter_config("age_only")["rules"] == ["age"]
    assert load_filter_config()["A_max"] == 2
    assert load_filter_config("full", A_max=4)["A_max"] == 4
    with pytest.raises(KeyError):
        load_filter_config("nope")
