"""Sprint 3: disturbance handling for the flight controller.

The controller cannot measure the wind directly. It can measure acceleration
(an IMU, noisy because of propeller vibration) and it knows the thrust and
attitude it is producing. The difference between what the drone *does* and what
the nominal model says it *should* do is the external disturbance:

    d_raw = a_measured - a_model,   a_model = R e3 T / m_nom - g - c v / m_nom

d_raw contains the wind push (and any unknown payload) buried in vibration
noise. A compensator turns d_raw into an estimate d_hat, and the position
controller subtracts it from its acceleration command (feed-forward
cancellation of the disturbance).

Three compensators are compared:
  NoCompensation        the Sprint 1/2 cascaded PID on its own
  DisturbanceObserver   classical: first-order low-pass filter of d_raw
  LearnedCompensator    AI: a small neural network that looks at the last 0.5 s
                        of d_raw and predicts the disturbance 0.1 s ahead
"""
from pathlib import Path
import numpy as np

from .config import DroneParams, G
from .dynamics import rotation_matrix

DEFAULT_MODEL = Path(__file__).parent / "models" / "disturbance_mlp.npz"


def controller_model_acceleration(drone, params: DroneParams, thrust_cmd) -> np.ndarray:
    """What a flight controller can predict on its own: commanded thrust along the body
    z axis, minus gravity. It does not know the drag coefficient, the payload, the
    battery state or the motor lag, so all of those end up in the residual."""
    R = rotation_matrix(*drone.eul)
    return R[:, 2] * thrust_cmd / params.mass - np.array([0.0, 0.0, G])


def model_acceleration(drone, params: DroneParams, thrust=None) -> np.ndarray:
    """Acceleration the nominal model expects from a total thrust, the attitude and the speed.

    With thrust=None the true (lagged) motor thrust is used: that defines the *true*
    external disturbance in the simulator. A real flight controller only knows the
    thrust it *commanded*, so the compensators pass that instead.
    """
    thrust = drone.motor_thrust.sum() if thrust is None else thrust
    R = rotation_matrix(*drone.eul)
    return (R[:, 2] * thrust - params.drag_coeff * drone.v) / params.mass - np.array([0.0, 0.0, G])


class NoCompensation:
    name = "PID"

    def reset(self, traj=None):
        pass

    def update(self, drone, a_meas, dt, thrust_cmd, t, a_true=None):
        return np.zeros(3)


class DisturbanceObserver:
    """Classical disturbance observer: low-pass filtered model residual."""
    name = "PID + observer"

    def __init__(self, params: DroneParams | None = None, tau: float = 0.02, limit: float = 6.0):
        self.params = params or DroneParams()
        self.tau, self.limit = tau, limit
        self.reset()

    def reset(self, traj=None):
        self.d_hat = np.zeros(3)

    def update(self, drone, a_meas, dt, thrust_cmd, t, a_true=None):
        if drone.on_ground:
            self.reset()
            return self.d_hat
        d_raw = a_meas - controller_model_acceleration(drone, self.params, thrust_cmd)
        alpha = dt / (self.tau + dt)
        self.d_hat = self.d_hat + alpha * (d_raw - self.d_hat)
        return np.clip(self.d_hat, -self.limit, self.limit)


# ----------------------------------------------------------------------------- neural network
class MLP:
    """Tiny fully connected network (tanh hidden layers, linear output), numpy only."""

    def __init__(self, sizes, rng=None):
        rng = rng or np.random.default_rng(0)
        self.W = [rng.standard_normal((a, b)) * np.sqrt(1.0 / a) for a, b in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(b) for b in sizes[1:]]

    def forward(self, x, keep=False):
        acts = [x]
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            x = x @ W + b
            if i < len(self.W) - 1:
                x = np.tanh(x)
            acts.append(x)
        return (x, acts) if keep else x

    def fit(self, X, y, Xv=None, yv=None, epochs=40, batch=512, lr=2e-3, seed=0, verbose=True):
        """Adam on mean-squared error. Returns history of (train, validation) losses."""
        rng = np.random.default_rng(seed)
        params = self.W + self.b
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        b1, b2, eps, step = 0.9, 0.999, 1e-8, 0
        hist = []
        nl = len(self.W)
        for ep in range(epochs):
            idx = rng.permutation(len(X))
            lr_ep = lr * (0.5 * (1 + np.cos(np.pi * ep / epochs)) * 0.95 + 0.05)   # cosine decay
            for s in range(0, len(X), batch):
                j = idx[s:s + batch]
                out, acts = self.forward(X[j], keep=True)
                g = 2 * (out - y[j]) / len(j)
                gW, gb = [None] * nl, [None] * nl
                for i in range(nl - 1, -1, -1):
                    gW[i] = acts[i].T @ g
                    gb[i] = g.sum(0)
                    if i > 0:
                        g = (g @ self.W[i].T) * (1 - acts[i] ** 2)
                step += 1
                for k, (p, gr) in enumerate(zip(params, gW + gb)):
                    m[k] = b1 * m[k] + (1 - b1) * gr
                    v[k] = b2 * v[k] + (1 - b2) * gr * gr
                    p -= lr_ep * (m[k] / (1 - b1 ** step)) / (np.sqrt(v[k] / (1 - b2 ** step)) + eps)
            tr = float(np.mean((self.forward(X[:20000]) - y[:20000]) ** 2))
            va = float(np.mean((self.forward(Xv) - yv) ** 2)) if Xv is not None else np.nan
            hist.append((tr, va))
            if verbose:
                print(f"  epoch {ep + 1:3d}/{epochs}  train MSE {tr:.4f}  val MSE {va:.4f}")
        return hist

    def save(self, path, **extra):
        d = {f"W{i}": W for i, W in enumerate(self.W)} | {f"b{i}": b for i, b in enumerate(self.b)}
        np.savez(path, n_layers=len(self.W), **d, **extra)

    @classmethod
    def load(cls, path):
        z = np.load(path)
        net = cls.__new__(cls)
        n = int(z["n_layers"])
        net.W = [z[f"W{i}"] for i in range(n)]
        net.b = [z[f"b{i}"] for i in range(n)]
        return net, z


class FeatureBuilder:
    """Builds the network input every `sample_dt` seconds, identically in training and in flight.

    Per axis (x, y and z share one network):
      * the last `window` samples of the residual d_raw (averaged over each sample period)
      * the planned reference acceleration now and up to `preview` seconds ahead
        (the controller knows its own flight plan, so turns can be anticipated)
    """

    def __init__(self, params, window=32, sample_dt=0.01, preview=(0.0, 0.05, 0.1, 0.15, 0.2), scale=3.0):
        self.params, self.window, self.sample_dt = params, window, sample_dt
        self.preview, self.scale = tuple(preview), scale
        self.traj = None
        self.reset()

    @property
    def n_inputs(self):
        return self.window + len(self.preview)

    def reset(self, traj=None):
        self.traj = traj if traj is not None else self.traj
        self.buf = np.zeros((self.window, 3))
        self.filled = 0
        self.acc, self.acc_true, self.n, self.t_acc = np.zeros(3), np.zeros(3), 0, 0.0

    def push(self, drone, a_meas, dt, thrust_cmd, t, a_true=None):
        """Accumulate one control step; return (features (3, n_inputs), mean true residual) on a tick, else None."""
        a_model = controller_model_acceleration(drone, self.params, thrust_cmd)
        self.acc += a_meas - a_model
        if a_true is not None:
            self.acc_true += a_true - a_model
        self.n += 1
        self.t_acc += dt
        if self.t_acc + 1e-9 < self.sample_dt:
            return None
        self.buf = np.roll(self.buf, -1, axis=0)
        self.buf[-1] = self.acc / self.n
        true_mean = self.acc_true / self.n
        self.acc[:], self.acc_true[:], self.n, self.t_acc = 0.0, 0.0, 0, 0.0
        self.filled = min(self.filled + 1, self.window)
        prev = np.array([self.traj.sample(t + h)["a"] for h in self.preview]) if self.traj else np.zeros((len(self.preview), 3))
        x = np.concatenate([self.buf.T, prev.T], axis=1) / self.scale        # (3, n_inputs)
        return x, true_mean


class LearnedCompensator:
    """AI disturbance compensator (residual learning on top of the classical observer).

    The fast classical observer keeps reacting to whatever happens right now (gusts
    are random and cannot be predicted). A small neural network, trained on simulated
    flights (train_ai.py), adds the part that *can* be predicted: from the recent
    residual history and the next 0.2 s of the flight plan it predicts how the residual
    will differ, `horizon` seconds from now, from the observer's current estimate.
    This anticipates turns, braking and motor lag, which the observer only sees after
    they have pushed the drone off its path.
    """
    name = "PID + observer + AI"

    def __init__(self, model_path=DEFAULT_MODEL, params: DroneParams | None = None, limit: float = 6.0):
        self.params = params or DroneParams()
        self.observer = DisturbanceObserver(self.params, limit=limit)
        self.correction = np.zeros(3)
        self.net, z = MLP.load(model_path)
        self.horizon = float(z["horizon"])
        self.plan_only = str(z["inputs"]) == "plan" if "inputs" in z else False
        self.features = FeatureBuilder(self.params, window=int(z["window"]), sample_dt=float(z["sample_dt"]),
                                       preview=tuple(z["preview"]), scale=float(z["scale"]))
        self.limit = limit
        self.reset()

    def reset(self, traj=None):
        self.features.reset(traj)
        self.observer.reset(traj)
        self.correction = np.zeros(3)

    def update(self, drone, a_meas, dt, thrust_cmd, t, a_true=None):
        d_obs = self.observer.update(drone, a_meas, dt, thrust_cmd, t)
        if drone.on_ground:
            self.reset()
            return d_obs
        out = self.features.push(drone, a_meas, dt, thrust_cmd, t)
        if out is not None:
            f = self.features
            x = out[0][:, f.window:] if self.plan_only else out[0]
            ready = self.plan_only or f.filled == f.window
            self.correction = self.net.forward(x)[:, 0] * f.scale if ready else np.zeros(3)
        return np.clip(d_obs + self.correction, -self.limit, self.limit)


class RecordingCompensator:
    """Flies with an inner compensator while recording (features, future residual) training pairs."""

    def __init__(self, inner, builder: FeatureBuilder):
        self.inner, self.builder = inner, builder
        self.name = inner.name
        self.X, self.r_true, self.valid, self.d_inner = [], [], [], []

    def reset(self, traj=None):
        self.inner.reset(traj)
        self.builder.reset(traj)

    def update(self, drone, a_meas, dt, thrust_cmd, t, a_true=None):
        d = self.inner.update(drone, a_meas, dt, thrust_cmd, t, a_true)
        if drone.on_ground:
            self.builder.reset()
            return d
        out = self.builder.push(drone, a_meas, dt, thrust_cmd, t, a_true)
        if out is not None:
            self.X.append(out[0])
            self.r_true.append(out[1])
            self.valid.append(self.builder.filled == self.builder.window)
            # the AI correction is learned relative to the observer's estimate
            base = self.inner.observer.d_hat if hasattr(self.inner, "observer") else d
            self.d_inner.append(np.array(base, dtype=float))
        return d


COMPENSATORS = {"pid": NoCompensation, "observer": DisturbanceObserver, "ai": LearnedCompensator}
