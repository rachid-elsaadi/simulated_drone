"""Sprint 2 acceptance tests: flight-path library and passive-radar physics.  Run:  python -m pytest -q"""
import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from drone_sim import Simulator
from drone_sim.paths import PATH_LIBRARY, circle
from drone_sim.radar import PassiveRadar, PassiveRadarConfig


@pytest.fixture(scope="module")
def sim():
    return Simulator()


@pytest.fixture(scope="module")
def radar():
    return PassiveRadar()


# ---------------- flight-path library ----------------
@pytest.mark.parametrize("name", list(PATH_LIBRARY))
def test_reference_is_continuous(name):
    traj = PATH_LIBRARY[name]().build()
    ts = np.arange(0, traj.total_time, 0.01)
    P = np.array([traj.sample(t)["p"] for t in ts])
    assert np.max(np.linalg.norm(np.diff(P, axis=0), axis=1)) < 0.2      # < 20 m/s everywhere


def test_circle_reference_geometry():
    m = circle(radius=25.0, speed=6.0, center=(40.0, 0.0))
    traj = m.build()
    seg = [i for i, l in enumerate(traj.labels) if l == "circle"][0]
    s = traj.segments[seg]
    ts = np.linspace(s.t0 + s.ta + 1, s.t0 + s.ta + s.tc - 1, 200)          # cruise part only
    refs = [traj.sample(t) for t in ts]
    r = np.array([np.hypot(x["p"][0] - 40, x["p"][1]) for x in refs])
    speed = np.array([np.linalg.norm(x["v"]) for x in refs])
    acc = np.array([np.linalg.norm(x["a"]) for x in refs])
    assert np.allclose(r, 25.0, atol=0.05)
    assert np.allclose(speed, 6.0, atol=0.05)
    assert np.allclose(acc, 6.0 ** 2 / 25.0, rtol=0.05)                    # centripetal v^2/R


@pytest.mark.parametrize("name", ["circle", "figure_eight", "vertical_loop", "helix"])
def test_curved_paths_fly_well(sim, name):
    m = sim.run(PATH_LIBRARY[name]()).metrics()
    assert m["rms_tracking_error_m"] < 0.3
    assert m["max_tilt_deg"] < 30
    assert m["landed"]


# ---------------- radar physics ----------------
def test_stationary_target_has_zero_doppler(radar):
    rb, fd, *_ = radar.geometry(np.array([[10.0, 20.0, 30.0]]), np.zeros((1, 3)))
    assert abs(fd[0]) < 1e-12


def test_bistatic_range_zero_on_baseline(radar):
    tx, rx = np.array(radar.cfg.tx_pos), np.array(radar.cfg.rx_pos)
    rb, *_ = radar.geometry((0.3 * tx + 0.7 * rx)[None, :], np.zeros((1, 3)))
    assert abs(rb[0]) < 1e-6


def test_doppler_matches_path_length_rate(radar):
    p, v, dt = np.array([50.0, -30.0, 25.0]), np.array([4.0, -3.0, 1.0]), 1e-4
    rb0, fd, *_ = radar.geometry(p[None], v[None])
    rb1, *_ = radar.geometry((p + v * dt)[None], v[None])
    assert fd[0] == pytest.approx(-(rb1[0] - rb0[0]) / dt / radar.cfg.wavelength, rel=1e-4)


def test_snr_follows_radar_equation(radar):
    base = radar.snr_db(np.array(1000.0), np.array(500.0))
    assert radar.snr_db(np.array(1000.0), np.array(1000.0)) == pytest.approx(base - 6.0206, abs=1e-3)
    assert radar.snr_db(np.array(2000.0), np.array(1000.0)) == pytest.approx(base - 12.0412, abs=1e-3)
    big = radar.snr_db(np.array(1000.0), np.array(500.0), rcs=0.1)
    assert big == pytest.approx(base + 10.0, abs=1e-3)


def test_detection_probability_behaviour(radar):
    pd = radar.pd_swerling1(np.array([0.0, 10.0, 13.0, 20.0, 30.0]))
    assert np.all(np.diff(pd) > 0)
    assert pd[0] < 0.01 and pd[-1] > 0.98


def test_hover_target_is_hidden_in_clutter(sim, radar):
    m = PATH_LIBRARY["hover_target"]()
    tr = radar.observe(sim.run(m), m)
    s = tr.summary()
    assert s["detection_rate_pattern_pct"] == 0.0 and s["clutter_notch_pattern_pct"] == 100.0
    assert 150 < s["micro_doppler_hz"] < 400        # rotor blades still give micro-Doppler


def test_moving_target_is_detected(sim, radar):
    m = PATH_LIBRARY["racetrack"]()
    tr = radar.observe(sim.run(m), m)
    s = tr.summary()
    assert s["detection_rate_pattern_pct"] > 85
    assert s["range_rmse_m"] < PassiveRadarConfig().range_resolution
    assert s["doppler_rmse_hz"] < PassiveRadarConfig().doppler_resolution


def test_detection_falls_with_range(sim, radar):
    m = PATH_LIBRARY["radial_out_back"]()
    tr = radar.observe(sim.run(m), m)
    near = tr.pattern & (tr.rx_range < 600)
    far = tr.pattern & (tr.rx_range > 1700)
    assert tr.detected[near].mean() > 0.9
    assert tr.detected[far].mean() < 0.6
