"""Sprint 3: train the AI disturbance compensator.

1. Fly ~40 randomized training flights (random waypoint polygons, S-curves and the
   Sprint 1 missions) in random wind, gusts, payload, battery sag and sensor noise.
   The drone flies with the classical observer while every 10 ms the inputs the
   network will see in flight are recorded. The training target is what the observer
   will have got wrong: the residual acceleration that actually occurs `horizon`
   seconds later, minus the observer's current estimate (residual learning).
2. Train a small neural network (numpy, no extra libraries) on those pairs.
   Then DAgger rounds: fly a fresh set of flights *with the AI switched on*, add them
   to the data and retrain, so the network also learns from situations its own
   corrections create (this removes a feedback problem seen without it).
3. Save it to drone_sim/models/disturbance_mlp.npz plus a learning-curve figure.

The Sprint 2 flight-path library (circles, racetrack, figure-eight, helix, loops,
spiral) is never used for training: it is the unseen test set in evaluate_ai.py.

Usage:  python train_ai.py            (about 5 minutes)
        python train_ai.py --flights 20 --epochs 20
"""
import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from drone_sim import Simulator, WindModel, Mission, Waypoint, SPRINT1_MISSIONS
from drone_sim.mission import Curve
from drone_sim.config import DroneParams
from drone_sim.compensators import (MLP, FeatureBuilder, RecordingCompensator, DisturbanceObserver,
                                    LearnedCompensator, DEFAULT_MODEL)

OUT = Path(__file__).parent / "results" / "sprint3"
FEATURES = dict(window=32, sample_dt=0.01, preview=(0.0, 0.05, 0.1, 0.15, 0.2), scale=3.0)


def random_scenario(rng):
    ang = rng.uniform(0, 2 * np.pi)
    speed = rng.uniform(0, 7)
    return dict(wind=dict(mean=(speed * np.cos(ang), speed * np.sin(ang), 0.0), gust_std=rng.uniform(0.3, 3.0),
                          gust_tau=rng.uniform(0.4, 3.0), seed=int(rng.integers(1e9))),
                payload_kg=rng.uniform(0, 0.3), thrust_loss=rng.uniform(0, 0.2), imu_noise=rng.uniform(0.3, 1.2))


def random_mission(i, rng):
    kind = i % 3
    if kind == 0:                                         # random polygon of waypoints
        n = rng.integers(3, 7)
        wps = [Waypoint(*rng.uniform(-40, 40, 2), rng.uniform(5, 30), hold=rng.uniform(0, 2)) for _ in range(n)]
        return Mission(f"train_polygon_{i}", wps, cruise_speed=rng.uniform(2, 8))
    if kind == 1:                                         # S-curve
        L, A, lam = rng.uniform(60, 140), rng.uniform(5, 20), rng.uniform(30, 70)
        x = np.linspace(0, L, 1500)
        pts = np.column_stack([x - L / 2, A * np.sin(2 * np.pi * x / lam), np.full_like(x, rng.uniform(8, 30))])
        return Mission(f"train_scurve_{i}", [Curve(pts, speed=rng.uniform(3, 8), name="s-curve")])
    names = list(SPRINT1_MISSIONS)
    return SPRINT1_MISSIONS[names[i // 3 % len(names)]]()


def fly_one(i, model=None):
    rng = np.random.default_rng(1000 + i)
    mission, sc = random_mission(i, rng), random_scenario(rng)
    inner = LearnedCompensator(model) if model else DisturbanceObserver()
    rec = RecordingCompensator(inner, FeatureBuilder(DroneParams(), **FEATURES))
    Simulator().run(mission, WindModel(**sc["wind"]), compensator=rec, imu_noise=sc["imu_noise"],
                    payload_kg=sc["payload_kg"], thrust_loss=sc["thrust_loss"], seed=i)
    return mission.name, np.array(rec.X), np.array(rec.r_true), np.array(rec.valid), np.array(rec.d_inner)


def build_dataset(flights, horizon, inputs="plan", stride=2):
    H = int(round(horizon / FEATURES["sample_dt"]))
    Xs, ys = [], []
    for _, X, r, valid, d_obs in flights:
        if len(X) <= H:
            continue
        ok = valid[:-H] & valid[H:]
        idx = np.nonzero(ok)[0][::stride]
        cols = slice(FEATURES["window"], None) if inputs == "plan" else slice(None)
        Xs.append(X[idx][:, :, cols].reshape(-1, X[:, :, cols].shape[2]))   # (ticks*3, features)
        ys.append(((r[idx + H] - d_obs[idx]) / FEATURES["scale"]).reshape(-1, 1))
    return np.concatenate(Xs), np.concatenate(ys)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flights", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--horizon", type=float, default=0.05)
    ap.add_argument("--hidden", type=int, default=48)
    ap.add_argument("--dagger", type=int, default=1, help="rounds of in-the-loop data collection")
    ap.add_argument("--inputs", choices=["plan", "plan+history"], default="plan+history",
                    help="plan: only the upcoming flight plan (default, robust); plan+history: also the residual history")
    ap.add_argument("--cache", default="", help="reuse/save the training flights in this .npz file")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    if args.cache and Path(args.cache).exists():
        z = np.load(args.cache, allow_pickle=True)
        flights = list(z["flights"])
        print(f"Loaded {len(flights)} cached training flights")
    else:
        print(f"Flying {args.flights} randomized training flights ...")
        with Pool(2) as pool:
            flights = pool.map(fly_one, range(args.flights))
        print(f"  done in {time.time() - t0:.0f}s")
        if args.cache:
            np.savez(args.cache, flights=np.array(flights, dtype=object))

    n_val = max(2, args.flights // 7)

    def train(all_flights, val_flights):
        X, y = build_dataset(all_flights, args.horizon, args.inputs)
        Xv, yv = build_dataset(val_flights, args.horizon, args.inputs)
        print(f"Training set {len(X):,} samples, validation {len(Xv):,} (from {len(val_flights)} held-out flights)")
        net = MLP([X.shape[1], args.hidden, args.hidden, 1])
        hist = net.fit(X, y, Xv, yv, epochs=args.epochs, verbose=False)
        print(f"  validation MSE {hist[-1][1]:.4f} (observer alone {float(np.mean(yv ** 2)):.4f})")
        return net, hist, X, Xv, yv

    def save(net):
        DEFAULT_MODEL.parent.mkdir(parents=True, exist_ok=True)
        net.save(DEFAULT_MODEL, inputs=args.inputs, window=FEATURES["window"], sample_dt=FEATURES["sample_dt"],
                 preview=np.array(FEATURES["preview"]), scale=FEATURES["scale"], horizon=args.horizon)

    train_set, val_set = flights[n_val:], flights[:n_val]
    net, hist, X, Xv, yv = train(train_set, val_set)
    save(net)
    for r in range(args.dagger):
        print(f"DAgger round {r + 1}: flying {args.flights} flights with the AI in the loop ...")
        ids = range(10_000 * (r + 1), 10_000 * (r + 1) + args.flights)
        with Pool(2) as pool:
            new = pool.starmap(fly_one, [(i, str(DEFAULT_MODEL)) for i in ids])
        train_set = train_set + new[n_val:]
        val_set = new[:n_val]                      # validate on in-the-loop flights
        net, hist, X, Xv, yv = train(train_set, val_set)
        save(net)
    base_v = float(np.mean(yv ** 2))                   # observer alone (zero correction)

    info = {"dagger_rounds": args.dagger, "flights_per_round": args.flights, "validation_flights": n_val, "train_samples": int(len(X)),
            "val_samples": int(len(Xv)), "n_inputs": int(X.shape[1]), "hidden": [args.hidden, args.hidden],
            "parameters": int(sum(W.size for W in net.W) + sum(b.size for b in net.b)),
            "inputs": args.inputs, "horizon_s": args.horizon, "epochs": args.epochs, "final_train_mse": hist[-1][0],
            "final_val_mse": hist[-1][1], "val_mse_observer_only": base_v,
            "train_time_s": round(time.time() - t0, 1), **{k: v for k, v in FEATURES.items() if k != "preview"},
            "preview_s": list(FEATURES["preview"])}
    (OUT / "training.json").write_text(json.dumps(info, indent=2))

    fig, ax = plt.subplots(figsize=(7, 4))
    h = np.array(hist) * FEATURES["scale"] ** 2
    ax.plot(range(1, len(h) + 1), h[:, 0], label="training flights")
    ax.plot(range(1, len(h) + 1), h[:, 1], label="held-out flights")
    ax.axhline(base_v * FEATURES["scale"] ** 2, color="grey", ls="--", label="observer alone (no AI correction)")
    ax.set_xlabel("epoch"); ax.set_ylabel("prediction error, MSE [(m/s²)²]")
    ax.set_title("AI compensator training"); ax.grid(alpha=.3); ax.legend()
    fig.tight_layout(); fig.savefig(OUT / "training_curve.png", dpi=110); plt.close(fig)
    print(f"Saved model to {DEFAULT_MODEL} ({info['parameters']} parameters), total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
