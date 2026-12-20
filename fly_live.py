"""LIVE drone simulation window: the physics runs in real time while you watch.

Usage:
    python fly_live.py                       # square mission
    python fly_live.py survey                # Sprint 1 missions: hover, straight_line, square, survey, altitude_steps
    python fly_live.py figure_eight          # Sprint 2 paths: circle, racetrack, helix, vertical_loop, ...
    python fly_live.py square --wind         # gusty wind + 0.15 kg payload + 10% battery sag
    python fly_live.py racetrack --wind --ai        # with the Sprint 3 AI compensator
    python fly_live.py racetrack --wind --observer  # with the classical disturbance observer

Keys:  SPACE pause/resume   + / - speed up / slow down   F toggle camera follow   R restart
"""
import sys
import time
import numpy as np
import matplotlib
for backend in ("TkAgg", "QtAgg", "MacOSX"):
    try:
        matplotlib.use(backend)
        break
    except Exception:
        pass
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

from drone_sim import SPRINT1_MISSIONS, WindModel, QuadrotorDynamics, CascadedPIDController
from drone_sim.config import SimConfig
from drone_sim.dynamics import rotation_matrix
from drone_sim.paths import PATH_LIBRARY
from drone_sim.compensators import NoCompensation, DisturbanceObserver, LearnedCompensator
from drone_sim.config import DroneParams
import dataclasses


class LiveFlight:
    def __init__(self, mission_name="square", wind=False, controller="pid"):
        self.mission_name = mission_name
        self.use_wind = wind
        self.controller = controller
        self.cfg = SimConfig()
        self.speed = 1.0
        self.paused = False
        self.follow = False
        self.reset()

    def reset(self):
        lib = {**SPRINT1_MISSIONS, **PATH_LIBRARY}
        self.mission = lib[self.mission_name]()
        self.traj = self.mission.build()
        payload = 0.15 if self.use_wind else 0.0
        self.drone = QuadrotorDynamics(dataclasses.replace(DroneParams(), mass=DroneParams().mass + payload))
        self.drone.reset(self.mission.start, self.mission.start_yaw)
        self.ctrl = CascadedPIDController()
        self.comp = {"pid": NoCompensation, "observer": DisturbanceObserver, "ai": LearnedCompensator}[self.controller]()
        self.comp.reset(self.traj)
        self.thrust_cmd = 0.0
        self.rng = np.random.default_rng(0)
        self.wind = WindModel(mean=(4, 1, 0), gust_std=1.5, seed=7) if self.use_wind else WindModel()
        self.t = 0.0
        self.trail = [self.drone.p.copy()]
        self.w = np.zeros(3)
        self.ref = self.traj.sample(0.0)
        self.prop_angle = 0.0
        self.last_wall = time.perf_counter()

    def advance(self):
        now = time.perf_counter()
        wall_dt = min(now - self.last_wall, 0.1)
        self.last_wall = now
        if self.paused or self.t > self.traj.total_time + self.cfg.settle_time:
            return
        n = max(1, int(round(wall_dt * self.speed / self.cfg.dt)))
        for _ in range(n):
            self.ref = self.traj.sample(self.t)
            self.w = self.wind.step(self.cfg.dt)
            if self.use_wind:
                self.drone.thrust_scale = 1.0 - 0.10 * min(self.t / self.traj.total_time, 1.0)
            if self.mission.land_at_end and self.t > self.traj.total_time and (self.drone.on_ground or self.drone.p[2] < 0.05):
                self.ctrl.armed = False
            acc = self.drone.acceleration(self.w)
            a_meas = acc + self.rng.standard_normal(3) * 0.8
            d_hat = self.comp.update(self.drone, a_meas, self.cfg.dt, self.thrust_cmd, self.t, acc)
            cmd = self.ctrl.update(self.drone, self.ref, self.cfg.dt, d_hat)
            self.thrust_cmd = float(np.sum(cmd))
            self.drone.step(cmd, self.cfg.dt, self.w)
            self.t += self.cfg.dt
        self.prop_angle += wall_dt * self.speed * 60 * self.drone.motor_thrust.mean()
        self.trail.append(self.drone.p.copy())


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    ctrl = "ai" if "--ai" in sys.argv else "observer" if "--observer" in sys.argv else "pid"
    sim = LiveFlight(args[0] if args else "square", wind="--wind" in sys.argv, controller=ctrl)
    plt.rcParams["keymap.fullscreen"] = []          # free up F and R for our controls
    plt.rcParams["keymap.home"] = ["h", "home"]

    fig = plt.figure(figsize=(12, 7.5))
    fig.canvas.manager.set_window_title("Simulated Drone — live flight")
    ax = fig.add_axes([0.0, 0.0, 0.72, 1.0], projection="3d")
    hud = fig.add_axes([0.72, 0.05, 0.27, 0.9]); hud.axis("off")

    path = sim.traj
    ref_pts = np.array([path.sample(t)["p"] for t in np.linspace(0, path.total_time, 600)])
    lo, hi = ref_pts.min(0) - 4, ref_pts.max(0) + 4
    span = max((hi - lo)[:2].max(), hi[2] + 2)

    L = 0.06 * span                       # drawn arm length (scaled up so drone is visible)
    arm_ends = np.array([[np.cos(a), np.sin(a), 0] for a in np.deg2rad([45, 135, 225, 315])]) * L
    circle = np.array([[np.cos(a), np.sin(a), 0] for a in np.linspace(0, 2 * np.pi, 16)]) * L * 0.45
    colors = ["#d93025", "#d93025", "#1a73e8", "#1a73e8"]  # red = front motors, blue = rear

    hud_text = hud.text(0.0, 1.0, "", va="top", family="monospace", fontsize=10.5)

    def draw(_):
        sim.advance()
        d = sim.drone
        ax.cla()
        ax.set_facecolor("#eef3f8")
        if sim.follow:
            c = d.p
            r = span * 0.25
            ax.set_xlim(c[0] - r, c[0] + r); ax.set_ylim(c[1] - r, c[1] + r); ax.set_zlim(max(0, c[2] - r), c[2] + r)
        else:
            ax.set_xlim(lo[0], lo[0] + span); ax.set_ylim(lo[1], lo[1] + span); ax.set_zlim(0, span * 0.7)
        ax.set_xlabel("East [m]"); ax.set_ylabel("North [m]"); ax.set_zlabel("Up [m]")

        ax.plot(*ref_pts.T, "--", color="#9aa0a6", lw=1, label="planned path")
        tr = np.array(sim.trail[-4000:])
        ax.plot(*tr.T, color="#1a73e8", lw=1.8, label="flown")
        ax.plot(tr[:, 0], tr[:, 1], 0 * tr[:, 2], color="#5f6368", lw=0.6, alpha=0.4)  # ground track
        ax.scatter(*sim.ref["p"], color="#e37400", s=18, label="target point")

        R = rotation_matrix(*d.eul)
        motors = (R @ arm_ends.T).T + d.p
        for i, m in enumerate(motors):
            ax.plot(*np.vstack([d.p, m]).T, color="#202124", lw=3)
            # spinning propeller: a short blade line + disc
            ang = sim.prop_angle * (1 if i % 2 else -1)
            blade = np.array([[np.cos(ang), np.sin(ang), 0], [-np.cos(ang), -np.sin(ang), 0]]) * L * 0.45
            ax.plot(*((R @ blade.T).T + m).T, color=colors[i], lw=2)
            ax.plot(*((R @ circle.T).T + m).T, color=colors[i], lw=0.7, alpha=0.6)
        ax.scatter(*d.p, color="#202124", s=40)
        ax.scatter(d.p[0], d.p[1], 0, color="k", alpha=0.25, s=60)       # shadow
        ax.plot([d.p[0]] * 2, [d.p[1]] * 2, [0, d.p[2]], ":", color="k", lw=0.6, alpha=0.4)
        if np.linalg.norm(sim.w) > 0.1:                                     # wind arrow
            ax.quiver(lo[0] + 2, lo[1] + 2, span * 0.5, *sim.w, length=span * 0.05, color="#188038")
        ax.legend(loc="upper left", fontsize=8)
        ax.set_title(f"{sim.mission.name}: {sim.mission.description}", fontsize=10)

        err = np.linalg.norm(d.p - sim.ref["p"])
        state = "PAUSED" if sim.paused else ("LANDED" if sim.t > path.total_time and d.on_ground else "FLYING")
        roll, pitch, yaw = np.rad2deg(d.eul)
        bars = "\n".join(f"  M{i+1} {'█' * int(f / 6 * 20):<20s} {f:4.2f} N" for i, f in enumerate(d.motor_thrust))
        hud_text.set_text(
            f"  {state}   x{sim.speed:g} speed\n"
            f"  controller: {sim.comp.name}\n\n"
            f"  time      {sim.t:7.1f} / {path.total_time:.0f} s\n"
            f"  phase     {sim.ref['label']}\n\n"
            f"  altitude  {d.p[2]:7.2f} m\n"
            f"  speed     {np.linalg.norm(d.v):7.2f} m/s\n"
            f"  position  ({d.p[0]:.1f}, {d.p[1]:.1f})\n"
            f"  error     {err * 100:7.1f} cm\n\n"
            f"  roll      {roll:7.1f}°\n  pitch     {pitch:7.1f}°\n  yaw       {yaw:7.1f}°\n\n"
            f"  wind      {np.linalg.norm(sim.w):7.2f} m/s\n\n"
            f"  motor thrust\n{bars}\n\n"
            "  SPACE pause   +/- speed\n  F follow cam   R restart"
        )

    def on_key(e):
        if e.key == " ":
            sim.paused = not sim.paused
        elif e.key in ("+", "="):
            sim.speed = min(sim.speed * 2, 16)
        elif e.key == "-":
            sim.speed = max(sim.speed / 2, 0.25)
        elif e.key == "f":
            sim.follow = not sim.follow
        elif e.key == "r":
            sim.reset()

    fig.canvas.mpl_connect("key_press_event", on_key)
    _anim = FuncAnimation(fig, draw, interval=40, cache_frame_data=False)
    plt.show()


if __name__ == "__main__":
    main()
