"""Plots and animation for flight logs."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation

C_REF, C_ACT, C_ERR = "#9aa0a6", "#1a73e8", "#d93025"


def plot_flight(log, mission, path):
    m = log.metrics()
    fig = plt.figure(figsize=(15, 9))
    fig.suptitle(f"Mission: {mission.name} — {mission.description}", fontsize=13, weight="bold")

    ax = fig.add_subplot(2, 3, 1, projection="3d")
    ax.plot(*log.ref_pos.T, "--", color=C_REF, lw=1.5, label="planned")
    ax.plot(*log.pos.T, color=C_ACT, lw=1.6, label="flown")
    ax.scatter(*log.pos[0], color="green", s=30, label="start")
    ax.scatter(*log.pos[-1], color="black", s=30, marker="x", label="end")
    ax.set_xlabel("x east [m]"); ax.set_ylabel("y north [m]"); ax.set_zlabel("z up [m]")
    ax.set_title("3D path"); ax.legend(fontsize=8, loc="upper left")

    ax = fig.add_subplot(2, 3, 2)
    ax.plot(log.ref_pos[:, 0], log.ref_pos[:, 1], "--", color=C_REF, label="planned")
    ax.plot(log.pos[:, 0], log.pos[:, 1], color=C_ACT, label="flown")
    ax.set_aspect("equal", adjustable="datalim"); ax.grid(alpha=.3)
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]"); ax.set_title("Top view"); ax.legend(fontsize=8)

    ax = fig.add_subplot(2, 3, 3)
    for i, (a, c) in enumerate(zip("xyz", ["#1a73e8", "#e37400", "#188038"])):
        ax.plot(log.t, log.ref_pos[:, i], "--", color=c, alpha=.5)
        ax.plot(log.t, log.pos[:, i], color=c, label=a)
    ax.set_xlabel("t [s]"); ax.set_ylabel("position [m]"); ax.set_title("Position vs reference (dashed)")
    ax.grid(alpha=.3); ax.legend(fontsize=8)

    ax = fig.add_subplot(2, 3, 4)
    err = np.linalg.norm(log.pos - log.ref_pos, axis=1)
    ax.plot(log.t, err, color=C_ERR)
    ax.plot(log.t, np.linalg.norm(log.vel, axis=1), color=C_ACT, alpha=.7, label="speed [m/s]")
    ax.set_xlabel("t [s]"); ax.set_title(f"Tracking error [m] (RMS {m['rms_tracking_error_m']:.3f} m)")
    ax.legend(["error [m]", "speed [m/s]"], fontsize=8); ax.grid(alpha=.3)

    ax = fig.add_subplot(2, 3, 5)
    for i, n in enumerate(["roll", "pitch", "yaw"]):
        ax.plot(log.t, np.rad2deg(log.eul[:, i]), label=n)
    ax.set_xlabel("t [s]"); ax.set_ylabel("deg"); ax.set_title("Attitude"); ax.grid(alpha=.3); ax.legend(fontsize=8)

    ax = fig.add_subplot(2, 3, 6)
    for i in range(4):
        ax.plot(log.t, log.motors[:, i], lw=.9, label=f"motor {i+1}")
    ax.axhline(6.0, color="k", ls=":", lw=.8)
    ax.set_xlabel("t [s]"); ax.set_ylabel("thrust [N]"); ax.set_title("Motor thrusts"); ax.grid(alpha=.3)
    ax.legend(fontsize=8, ncol=2)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_overview(logs, path):
    """All missions' top views side by side."""
    fig, axes = plt.subplots(1, len(logs), figsize=(4 * len(logs), 4.2))
    for ax, log in zip(np.atleast_1d(axes), logs):
        if np.ptp(log.pos[:, 0]) + np.ptp(log.pos[:, 1]) < 1:  # vertical-only mission
            ax.plot(log.t, log.ref_pos[:, 2], "--", color=C_REF)
            ax.plot(log.t, log.pos[:, 2], color=C_ACT)
            ax.set_xlabel("t [s]"); ax.set_ylabel("z [m]")
        else:
            ax.plot(log.ref_pos[:, 0], log.ref_pos[:, 1], "--", color=C_REF)
            ax.plot(log.pos[:, 0], log.pos[:, 1], color=C_ACT)
            ax.set_aspect("equal", adjustable="datalim"); ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
        ax.set_title(f"{log.mission_name}\nRMS err {log.metrics()['rms_tracking_error_m']:.2f} m", fontsize=10)
        ax.grid(alpha=.3)
    fig.suptitle("Sprint 1 missions — planned (dashed) vs flown", weight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def animate_flight(log, path, fps=20, speedup=4.0):
    """3D GIF of the drone following its path (drone drawn as an X frame)."""
    from .dynamics import rotation_matrix
    step = max(1, int(round(speedup / (fps * (log.t[1] - log.t[0])))))
    idx = np.arange(0, len(log.t), step)
    fig = plt.figure(figsize=(6, 5))
    ax = fig.add_subplot(projection="3d")
    lo, hi = log.pos.min(0) - 2, log.pos.max(0) + 2
    span = (hi - lo).max()
    ax.set_xlim(lo[0], lo[0] + span); ax.set_ylim(lo[1], lo[1] + span); ax.set_zlim(0, max(hi[2], 5))
    ax.plot(*log.ref_pos.T, "--", color=C_REF, lw=1)
    trail, = ax.plot([], [], [], color=C_ACT, lw=1.5)
    arms = [ax.plot([], [], [], color="k", lw=2)[0] for _ in range(2)]
    title = ax.set_title("")
    L = 0.08 * span
    body = np.array([[L, L, 0], [-L, -L, 0], [L, -L, 0], [-L, L, 0]]) / np.sqrt(2)

    def update(j):
        k = idx[j]
        trail.set_data(log.pos[:k + 1, 0], log.pos[:k + 1, 1]); trail.set_3d_properties(log.pos[:k + 1, 2])
        pts = (rotation_matrix(*log.eul[k]) @ body.T).T + log.pos[k]
        for a, (i0, i1) in zip(arms, [(0, 1), (2, 3)]):
            a.set_data(pts[[i0, i1], 0], pts[[i0, i1], 1]); a.set_3d_properties(pts[[i0, i1], 2])
        title.set_text(f"{log.mission_name}   t = {log.t[k]:5.1f} s")
        return [trail, *arms, title]

    anim = animation.FuncAnimation(fig, update, frames=len(idx), blit=False)
    anim.save(path, writer=animation.PillowWriter(fps=fps))
    plt.close(fig)
