"""Sprint 3: benchmark PID vs PID + observer vs PID + observer + AI.

Every Sprint 2 flight path (never seen in AI training) is flown in three conditions,
with all three controllers, from the same random seeds:

  calm   no wind, nominal drone, vibrating IMU
  windy  4 m/s wind + 1.5 m/s gusts, 0.15 kg payload, 10% battery sag
  storm  7 m/s wind + 3 m/s fast gusts, 0.3 kg payload, 20% battery sag

Reported per flight: RMS / max distance from the planned path while flying the
path, max tilt, landing, and the *radar truth error*: how far the Doppler the
radar sees differs from the Doppler of the planned path (what a radar test
assumes the target did).

Usage:  python evaluate_ai.py          (about 6 minutes, results in results/sprint3/)
"""
import csv
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from drone_sim import Simulator, WindModel
from drone_sim.paths import PATH_LIBRARY
from drone_sim.radar import PassiveRadar
from drone_sim.compensators import NoCompensation, DisturbanceObserver, LearnedCompensator

OUT = Path(__file__).parent / "results" / "sprint3"
PATHS = ["hover_target", "line_crossing", "circle", "orbit_receiver", "figure_eight", "vertical_loop", "helix",
         "racetrack", "spiral_inbound"]
CONDITIONS = {
    "calm": dict(wind=None, payload_kg=0.0, thrust_loss=0.0, imu_noise=0.8),
    "windy": dict(wind=dict(speed=4.0, gust_std=1.5, gust_tau=1.5), payload_kg=0.15, thrust_loss=0.10, imu_noise=0.8),
    "storm": dict(wind=dict(speed=7.0, gust_std=3.0, gust_tau=0.8), payload_kg=0.30, thrust_loss=0.20, imu_noise=1.0),
}
CONTROLLERS = {"PID": NoCompensation, "PID + observer": DisturbanceObserver, "PID + observer + AI": LearnedCompensator}
COLORS = {"PID": "#9aa0a6", "PID + observer": "#e37400", "PID + observer + AI": "#1a73e8"}


def make_wind(spec, seed):
    if spec is None:
        return None
    ang = np.random.default_rng(seed).uniform(0, 2 * np.pi)
    s = spec["speed"]
    return WindModel(mean=(s * np.cos(ang), s * np.sin(ang), 0.0), gust_std=spec["gust_std"],
                     gust_tau=spec["gust_tau"], seed=seed)


def pattern_mask(log, mission):
    labels = mission.trajectory.labels
    return np.array([not labels[int(s)].startswith(("takeoff", "land", "to ")) for s in log.segment])


def fly(path, cond, ctrl, keep_log=False):
    seed = 100 + PATHS.index(path) * 10 + list(CONDITIONS).index(cond)
    c = CONDITIONS[cond]
    mission = PATH_LIBRARY[path]()
    log = Simulator().run(mission, make_wind(c["wind"], seed), compensator=CONTROLLERS[ctrl](),
                          imu_noise=c["imu_noise"], payload_kg=c["payload_kg"], thrust_loss=c["thrust_loss"], seed=seed)
    k = pattern_mask(log, mission)
    e = np.linalg.norm(log.pos - log.ref_pos, axis=1)
    radar = PassiveRadar()
    _, fd_act, *_ = radar.geometry(log.pos[k], log.vel[k])
    _, fd_ref, *_ = radar.geometry(log.ref_pos[k], log.ref_vel[k])
    m = log.metrics()
    row = {"path": path, "condition": cond, "controller": ctrl,
           "rms_error_cm": 100 * float(np.sqrt(np.mean(e[k] ** 2))), "max_error_cm": 100 * float(e[k].max()),
           "max_tilt_deg": m["max_tilt_deg"], "landed": m["landed"],
           "doppler_truth_error_hz": float(np.sqrt(np.mean((fd_act - fd_ref) ** 2))),
           "range_truth_error_m": float(np.sqrt(np.mean(np.sum((log.pos[k] - log.ref_pos[k]) ** 2, axis=1))))}
    if keep_log:
        return row, log, mission
    return row


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    jobs = [(p, c, k) for p in PATHS for c in CONDITIONS for k in CONTROLLERS]
    print(f"Flying {len(jobs)} benchmark flights ...")
    with Pool(2) as pool:
        rows = pool.starmap(fly, jobs)
    print(f"  done in {time.time() - t0:.0f}s")

    with open(OUT / "benchmark.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    summary = {}
    for cond in CONDITIONS:
        summary[cond] = {}
        for ctrl in CONTROLLERS:
            r = [x for x in rows if x["condition"] == cond and x["controller"] == ctrl]
            summary[cond][ctrl] = {
                "mean_rms_error_cm": float(np.mean([x["rms_error_cm"] for x in r])),
                "worst_max_error_cm": float(np.max([x["max_error_cm"] for x in r])),
                "mean_doppler_truth_error_hz": float(np.mean([x["doppler_truth_error_hz"] for x in r])),
                "all_landed": all(x["landed"] for x in r)}
    (OUT / "benchmark_summary.json").write_text(json.dumps(summary, indent=2))

    print(f"\n{'condition':8s} {'controller':22s} {'mean RMS':>9s} {'worst max':>10s} {'Doppler err':>12s}")
    for cond, d in summary.items():
        for ctrl, s in d.items():
            print(f"{cond:8s} {ctrl:22s} {s['mean_rms_error_cm']:7.1f}cm {s['worst_max_error_cm']:8.1f}cm "
                  f"{s['mean_doppler_truth_error_hz']:9.2f} Hz  landed={s['all_landed']}")

    plot_summary(rows)
    plot_per_path(rows)
    plot_example()
    print(f"\nResults in {OUT}/  ({time.time() - t0:.0f}s)")


def plot_summary(rows):
    fig, ax = plt.subplots(figsize=(9, 4.6))
    w = 0.26
    for j, ctrl in enumerate(CONTROLLERS):
        vals = [np.mean([x["rms_error_cm"] for x in rows if x["condition"] == c and x["controller"] == ctrl])
                for c in CONDITIONS]
        b = ax.bar(np.arange(len(CONDITIONS)) + (j - 1) * w, vals, w, color=COLORS[ctrl], label=ctrl)
        ax.bar_label(b, fmt="%.1f", fontsize=8, padding=2)
    ax.set_xticks(range(len(CONDITIONS)), [f"{c}" for c in CONDITIONS])
    ax.set_ylabel("distance from planned path, RMS [cm]")
    ax.set_title("Path-tracking error on 9 unseen flight paths (mean)", weight="bold")
    ax.legend(); ax.grid(alpha=.3, axis="y")
    fig.tight_layout(); fig.savefig(OUT / "benchmark_summary.png", dpi=110); plt.close(fig)


def plot_per_path(rows):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
    y = np.arange(len(PATHS))
    for ax, cond in zip(axes, CONDITIONS):
        for j, ctrl in enumerate(CONTROLLERS):
            v = [next(x["rms_error_cm"] for x in rows if x["path"] == p and x["condition"] == cond and x["controller"] == ctrl)
                 for p in PATHS]
            ax.barh(y + (j - 1) * 0.27, v, 0.27, color=COLORS[ctrl], label=ctrl)
        ax.set_title(cond, weight="bold"); ax.set_xlabel("RMS error [cm]"); ax.grid(alpha=.3, axis="x")
    axes[0].set_yticks(y, PATHS); axes[0].invert_yaxis()
    axes[-1].legend(fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig(OUT / "benchmark_per_path.png", dpi=110); plt.close(fig)


def plot_example(path="figure_eight", cond="windy"):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5.2))
    for ctrl in CONTROLLERS:
        row, log, mission = fly(path, cond, ctrl, keep_log=True)
        k = pattern_mask(log, mission)
        if ctrl == "PID":
            a1.plot(log.ref_pos[k, 0], log.ref_pos[k, 1], "k--", lw=1, label="planned path")
        a1.plot(log.pos[k, 0], log.pos[k, 1], color=COLORS[ctrl], lw=1.3, label=f"{ctrl} ({row['rms_error_cm']:.1f} cm)")
        e = np.linalg.norm(log.pos - log.ref_pos, axis=1)
        a2.plot(log.t[k], 100 * e[k], color=COLORS[ctrl], lw=1, label=ctrl)
        log.to_csv(OUT / f"{path}_{cond}_{ctrl.replace(' + ', '_').replace(' ', '_').lower()}_flight.csv")
    a1.set_aspect("equal", adjustable="datalim"); a1.grid(alpha=.3); a1.legend(fontsize=8)
    a1.set_title(f"{path} in {cond} conditions: top view", weight="bold"); a1.set_xlabel("East [m]"); a1.set_ylabel("North [m]")
    a2.set_xlabel("t [s]"); a2.set_ylabel("distance from planned path [cm]"); a2.grid(alpha=.3); a2.legend(fontsize=8)
    a2.set_title("Tracking error over time", weight="bold")
    fig.tight_layout(); fig.savefig(OUT / f"example_{path}_{cond}.png", dpi=110); plt.close(fig)


if __name__ == "__main__":
    main()
