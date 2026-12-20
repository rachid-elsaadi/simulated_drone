"""Sprint 1 acceptance tests.  Run:  python -m pytest -q"""
import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from drone_sim import Simulator, Mission, Waypoint, WindModel, QuadrotorDynamics, SPRINT1_MISSIONS
from drone_sim.config import G


@pytest.fixture(scope="module")
def sim():
    return Simulator()


def test_free_fall_without_thrust():
    d = QuadrotorDynamics()
    d.reset(position=(0, 0, 50))
    for _ in range(250):          # 1 s
        d.step(np.zeros(4), 0.004)
    assert d.p[2] == pytest.approx(50 - 0.5 * G, abs=0.6)   # drag slows it slightly


def test_hover_thrust_balances_weight():
    d = QuadrotorDynamics()
    d.reset(position=(0, 0, 10))
    f = np.full(4, d.params.mass * G / 4)
    d.motor_thrust[:] = f
    for _ in range(500):
        d.step(f, 0.004)
    assert np.linalg.norm(d.p - [0, 0, 10]) < 1e-6


def test_mixer_roundtrip():
    d = QuadrotorDynamics()
    u = np.array([12.0, 0.1, -0.05, 0.01])
    assert np.allclose(d.mixer @ (d.mixer_inv @ u), u)


def test_trajectory_is_continuous():
    traj = SPRINT1_MISSIONS["square"]().build()
    ts = np.arange(0, traj.total_time, 0.01)
    P = np.array([traj.sample(t)["p"] for t in ts])
    assert np.max(np.linalg.norm(np.diff(P, axis=0), axis=1)) < 0.05


def test_hover_holds_position(sim):
    log = sim.run(SPRINT1_MISSIONS["hover"]())
    hold = (log.t > 8) & (log.t < 15)
    assert np.max(np.linalg.norm(log.pos[hold] - [0, 0, 5], axis=1)) < 0.05


@pytest.mark.parametrize("name", list(SPRINT1_MISSIONS))
def test_missions_track_and_land(sim, name):
    m = sim.run(SPRINT1_MISSIONS[name]()).metrics()
    assert m["rms_tracking_error_m"] < 0.25
    assert m["max_tracking_error_m"] < 0.6
    assert m["landed"]
    assert m["max_tilt_deg"] < 35


def test_square_in_gusty_wind(sim):
    wind = WindModel(mean=(3, 1, 0), gust_std=1.5, seed=7)
    m = sim.run(SPRINT1_MISSIONS["square"](), wind).metrics()
    assert m["rms_tracking_error_m"] < 0.4 and m["landed"]


def test_custom_mission(sim):
    mission = Mission("custom", [Waypoint(5, 5, 8, hold=1), Waypoint(-5, 5, 8, speed=1.5)])
    log = sim.run(mission)
    assert log.metrics()["landed"]
    assert np.linalg.norm(log.pos[-1, :2] - [-5, 5]) < 0.3
