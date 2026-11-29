import numpy as np
import pytest

from llmdelay.env import make_env
from llmdelay.policies.idm import IDMPolicy
from llmdelay.scenarios import SCENARIOS
from llmdelay.snapshot import Snapshot, VehicleState, lead_vehicle, take_snapshot


def _trajectory(scenario, seed, obs="kinematics", steps=10):
    env = make_env(scenario, seed, obs=obs)
    o, _ = env.reset()
    pol = IDMPolicy()
    pol.reset(env, seed)
    traj = []
    for t in range(steps):
        a = pol.act(env, o, t)
        o, _, term, trunc, _ = env.step(a)
        s = take_snapshot(env, t + 1)
        traj.append((a, round(s.ego.x, 6), round(s.ego.y, 6), round(s.ego.speed, 6),
                     tuple((v.vid, round(v.x, 6)) for v in s.others)))
        if term or trunc:
            break
    env.close()
    return traj


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_same_seed_same_trajectory(scenario):
    assert _trajectory(scenario, 3) == _trajectory(scenario, 3)


def test_different_seed_different_traffic():
    assert _trajectory("dense", 1, steps=1) != _trajectory("dense", 2, steps=1)


def test_obs_type_does_not_change_dynamics():
    assert _trajectory("brake", 5, obs="image", steps=6) == _trajectory("brake", 5, obs="kinematics", steps=6)


def test_image_obs_shape():
    env = make_env("dense", 0, obs="image")
    assert env.observation_space.shape == (4, 128, 64)
    o, _ = env.reset()
    assert o.shape == (4, 128, 64) and o.dtype == np.uint8
    o, *_ = env.step(1)
    assert o.max() > 100 and o.mean() > 10  # not a blank frame (SDL "dummy" driver bug)


def test_vehicle_ids_stable_and_unique():
    env = make_env("dense", 0, obs="kinematics")
    env.reset()
    s0 = take_snapshot(env, 0)
    assert s0.ego.vid == 0
    ids = [v.vid for v in s0.others]
    assert len(ids) == len(set(ids))
    env.step(1)
    s1 = take_snapshot(env, 1)
    # the same vehicle objects keep their ids
    road_ids = {getattr(v, "_llmdelay_vid") for v in env.unwrapped.road.vehicles}
    assert {v.vid for v in s1.others} <= road_ids


def test_lead_vehicle_handcrafted():
    ego = VehicleState(0, 1, 100.0, 4.0, 25.0, 0.0)
    others = (
        VehicleState(1, 1, 130.0, 4.0, 20.0, 0.0),   # lead in ego lane
        VehicleState(2, 1, 160.0, 4.0, 20.0, 0.0),   # farther ahead, same lane
        VehicleState(3, 1, 80.0, 4.0, 20.0, 0.0),    # behind, same lane
        VehicleState(4, 2, 110.0, 8.0, 20.0, 0.0),   # other lane
    )
    s = Snapshot(0, ego, others, 4)
    assert lead_vehicle(s, 1).vid == 1
    assert lead_vehicle(s, 1, ahead=False).vid == 3
    assert lead_vehicle(s, 2).vid == 4
    assert lead_vehicle(s, 0) is None


def test_lead_vehicle_matches_highway_env():
    env = make_env("dense", 4, obs="kinematics")
    env.reset()
    for t in range(3):
        env.step(1)
    base = env.unwrapped
    front, rear = base.road.neighbour_vehicles(base.vehicle, base.vehicle.lane_index)
    s = take_snapshot(env, 3)
    lead = lead_vehicle(s, s.ego.lane)
    if front is None:
        assert lead is None
    else:
        assert lead.vid == front._llmdelay_vid


def test_brake_fires_and_decelerates():
    fired = 0
    for seed in range(5):
        env = make_env("brake", seed, obs="kinematics")
        o, _ = env.reset()
        assert 8 <= env.brake_step <= 15
        pol = IDMPolicy()
        speeds = {}
        for t in range(25):
            o, _, term, trunc, _ = env.step(pol.act(env, o, t))
            if env.brake_vid is not None:
                v = next((v for v in env.unwrapped.road.vehicles if v._llmdelay_vid == env.brake_vid), None)
                speeds[env.t] = v.speed
            if term or trunc:
                break
        if env.brake_fired_t is not None:
            fired += 1
            assert env.brake_fired_t >= env.brake_step
            # 3 s after firing the braking car is (close to) 5 m/s, much slower than traffic
            t3 = env.brake_fired_t + 3
            if t3 in speeds:
                assert speeds[t3] < 9.0
    assert fired >= 3


def test_no_brake_in_other_scenarios():
    env = make_env("dense", 0)
    env.reset()
    assert env.brake_step is None
