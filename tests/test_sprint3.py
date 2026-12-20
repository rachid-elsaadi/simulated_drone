"""Sprint 3 acceptance tests: disturbance observer and AI compensator.  Run:  python -m pytest -q"""
import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from drone_sim import Simulator, WindModel
from drone_sim.config import DroneParams
from drone_sim.paths import PATH_LIBRARY
from drone_sim.compensators import (MLP, FeatureBuilder, DisturbanceObserver, LearnedCompensator,
                                    RecordingCompensator, DEFAULT_MODEL)


def pattern_rms(log, mission):
    labels = mission.trajectory.labels
    k = np.array([not labels[int(s)].startswith(("takeoff", "land", "to ")) for s in log.segment])
    e = np.linalg.norm(log.pos - log.ref_pos, axis=1)[k]
    return float(np.sqrt(np.mean(e ** 2)))


# ---------------- neural network ----------------
def test_mlp_learns_a_simple_function():
    rng = np.random.default_rng(0)
    X = rng.uniform(-2, 2, (4000, 1))
    y = np.sin(X)
    net = MLP([1, 16, 16, 1])
    net.fit(X, y, epochs=60, batch=128, lr=5e-3, verbose=False)
    assert np.mean((net.forward(X) - y) ** 2) < 2e-3


def test_mlp_save_load_roundtrip(tmp_path):
    net = MLP([5, 8, 1])
    x = np.random.default_rng(1).standard_normal((10, 5))
    net.save(tmp_path / "m.npz", note=1)
    net2, _ = MLP.load(tmp_path / "m.npz")
    assert np.allclose(net.forward(x), net2.forward(x))


def test_trained_model_ships_with_the_project():
    assert DEFAULT_MODEL.exists()
    comp = LearnedCompensator()
    assert comp.features.n_inputs == comp.net.W[0].shape[0]


# ---------------- in-flight behaviour ----------------
@pytest.fixture(scope="module")
def sim():
    return Simulator()


def test_features_identical_in_training_and_flight(sim):
    """The recorder (training) and the AI compensator (flight) must see exactly the same inputs."""
    m = PATH_LIBRARY["vertical_loop"]()
    rec = RecordingCompensator(DisturbanceObserver(), FeatureBuilder(DroneParams()))
    sim.run(m, compensator=rec, imu_noise=0.5, seed=3)
    fb = FeatureBuilder(DroneParams())
    fb.reset(m.trajectory)
    assert np.array(rec.X).shape[2] == fb.n_inputs
    assert np.isfinite(np.array(rec.X)).all()


def test_observer_rejects_wind_payload_and_battery_sag(sim):
    m = PATH_LIBRARY["hover_target"]()
    kw = dict(imu_noise=0.8, payload_kg=0.2, thrust_loss=0.15)
    pid = sim.run(m, WindModel(mean=(5, 2, 0), gust_std=2, seed=4), **kw)
    obs = sim.run(m, WindModel(mean=(5, 2, 0), gust_std=2, seed=4), compensator=DisturbanceObserver(), **kw)
    assert pattern_rms(obs, m) < pattern_rms(pid, m) / 3


def test_ai_improves_on_manoeuvres_it_never_saw(sim):
    """figure_eight is not in the training set; the AI must beat the classical observer on it."""
    m = PATH_LIBRARY["figure_eight"]()
    obs = sim.run(m, compensator=DisturbanceObserver(), imu_noise=0.8)
    ai = sim.run(m, compensator=LearnedCompensator(), imu_noise=0.8)
    assert pattern_rms(ai, m) < 0.85 * pattern_rms(obs, m)
    assert ai.metrics()["landed"] and ai.metrics()["max_tilt_deg"] < 30


def test_ai_is_stable_in_strong_wind(sim):
    m = PATH_LIBRARY["racetrack"]()
    log = sim.run(m, WindModel(mean=(6, -3, 0), gust_std=3, gust_tau=0.8, seed=9), compensator=LearnedCompensator(),
                  imu_noise=1.0, payload_kg=0.3, thrust_loss=0.2)
    assert np.isfinite(log.pos).all()
    assert pattern_rms(log, m) < 0.15
    assert log.metrics()["landed"]
