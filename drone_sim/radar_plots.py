"""Figures for passive-radar predictions."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, GREY, RED, ORANGE = "#1a73e8", "#9aa0a6", "#d93025", "#e37400"


def _pick_snapshot(tr):
    ok = tr.airborne & ~tr.in_clutter
    if not ok.any():
        return int(np.argmax(tr.airborne)) if tr.airborne.any() else len(tr.t) // 2
    score = np.where(ok, np.abs(tr.doppler) + 0.01 * tr.snr_db, -1)
    return int(np.argmax(score))


def plot_radar(track, radar, mission, path):
    cfg = radar.cfg
    s = track.summary()
    a = track.airborne
    fig = plt.figure(figsize=(16, 9.2))
    fig.suptitle(f"Passive radar view — {mission.name}: {mission.description}\n"
                 f"{cfg.name}, {cfg.freq_hz / 1e6:.0f} MHz, target RCS {cfg.target_rcs_m2} m²  ·  "
                 f"while flying the path: detected in {s['detection_rate_pattern_pct']:.0f}% of looks, "
                 f"{s['clutter_notch_pattern_pct']:.0f}% of time hidden in the zero-Doppler notch",
                 fontsize=12, weight="bold")

    # 1 geometry
    ax = fig.add_subplot(2, 3, 1)
    rx, tx = np.array(cfg.rx_pos), np.array(cfg.tx_pos)
    ax.plot(track.pos[:, 0], track.pos[:, 1], color=GREY, lw=1, zorder=1)
    det = track.detected
    sc = ax.scatter(track.pos[det, 0], track.pos[det, 1], c=track.snr_db[det], cmap="viridis", s=10,
                    vmin=5, vmax=45, zorder=3, label="detected")
    miss = a & ~det
    ax.scatter(track.pos[miss, 0], track.pos[miss, 1], marker="x", color=RED, s=14, lw=0.8, zorder=2, label="missed")
    ax.scatter(*rx[:2], marker="^", s=120, color="k", zorder=4, label="receiver")
    span = max(np.ptp(np.r_[track.pos[:, 0], rx[0]]), np.ptp(np.r_[track.pos[:, 1], rx[1]]), 80)
    u = (tx[:2] - rx[:2]) / np.linalg.norm(tx[:2] - rx[:2])
    ax.annotate(f"to TV transmitter\n({cfg.baseline / 1000:.1f} km)", xy=rx[:2] + u * span * 0.45,
                xytext=rx[:2], fontsize=8, color=ORANGE, ha="center",
                arrowprops=dict(arrowstyle="->", color=ORANGE))
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("East [m]"); ax.set_ylabel("North [m]"); ax.set_title("Geometry (colour = SNR dB)")
    ax.grid(alpha=.3); ax.legend(fontsize=7, loc="best")
    fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.02)

    # 2 bistatic range
    ax = fig.add_subplot(2, 3, 2)
    ax.plot(track.t, np.where(a, track.bistatic_range, np.nan), color=GREY, lw=1.5, label="true")
    ax.plot(track.t, track.meas_range, ".", color=BLUE, ms=3, label="measured")
    ax.set_xlabel("t [s]"); ax.set_ylabel("bistatic range [m]")
    ax.set_title(f"Bistatic range (resolution {cfg.range_resolution:.0f} m)"); ax.grid(alpha=.3); ax.legend(fontsize=8)

    # 3 Doppler
    ax = fig.add_subplot(2, 3, 3)
    ax.axhspan(-cfg.clutter_notch_hz, cfg.clutter_notch_hz, color=RED, alpha=0.12, label="clutter notch")
    ax.plot(track.t, np.where(a, track.doppler, np.nan), color=GREY, lw=1.5, label="true")
    ax.plot(track.t, track.meas_doppler, ".", color=BLUE, ms=3, label="measured")
    ax.set_xlabel("t [s]"); ax.set_ylabel("Doppler [Hz]")
    ax.set_title(f"Bistatic Doppler (λ = {cfg.wavelength:.2f} m)"); ax.grid(alpha=.3); ax.legend(fontsize=8)

    # 4 SNR / Pd
    ax = fig.add_subplot(2, 3, 4)
    ax.plot(track.t, np.where(a, track.snr_db, np.nan), color=BLUE, label="SNR")
    ax.set_xlabel("t [s]"); ax.set_ylabel("SNR after integration [dB]", color=BLUE)
    ax.grid(alpha=.3)
    ax2 = ax.twinx()
    ax2.fill_between(track.t, 0, np.where(a, track.pd, np.nan), color=ORANGE, alpha=0.25, step="mid")
    ax2.set_ylim(0, 1.05); ax2.set_ylabel("probability of detection", color=ORANGE)
    ax.set_title(f"SNR and Pd (Swerling 1, Pfa = {cfg.pfa:g})")

    # 5 spectrogram
    ax = fig.add_subplot(2, 3, 5)
    t, f, P = radar.spectrogram(track)
    m = ax.pcolormesh(t, f, P.T, cmap="inferno", vmin=0, vmax=40, shading="auto")
    ax.set_xlabel("t [s]"); ax.set_ylabel("Doppler [Hz]")
    ax.set_title("Doppler–time spectrogram (dB over noise)")
    fig.colorbar(m, ax=ax, fraction=0.046, pad=0.02)

    # 6 range-Doppler map
    ax = fig.add_subplot(2, 3, 6)
    k = _pick_snapshot(track)
    r, f, P = radar.range_doppler_map(track, k)
    m = ax.pcolormesh(f, r, P, cmap="viridis", vmin=0, vmax=45, shading="auto")
    ax.plot(track.doppler[k], track.bistatic_range[k], "o", mfc="none", mec="w", ms=16, mew=1.5)
    ax.set_xlabel("Doppler [Hz]"); ax.set_ylabel("bistatic range [m]")
    ax.set_title(f"Range–Doppler map at t = {track.t[k]:.1f} s (drone circled)")
    fig.colorbar(m, ax=ax, fraction=0.046, pad=0.02)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(path, dpi=105)
    plt.close(fig)


def plot_signature_gallery(tracks, path):
    """Doppler-vs-time 'fingerprint' of every path, side by side."""
    n = len(tracks)
    cols = 5
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.4 * cols, 2.9 * rows), squeeze=False)
    for ax, tr in zip(axes.flat, tracks):
        a = tr.airborne
        nh = tr.config.clutter_notch_hz
        ax.axhspan(-nh, nh, color=RED, alpha=0.12)
        ax.plot(tr.t, np.where(a, tr.doppler, np.nan), color=GREY, lw=1)
        ax.plot(tr.t, tr.meas_doppler, ".", color=BLUE, ms=1.8)
        s = tr.summary()
        ax.set_title(f"{tr.mission_name}\ndetected {s['detection_rate_pattern_pct']:.0f}% of path", fontsize=9)
        ax.tick_params(labelsize=7); ax.grid(alpha=.3)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    for ax in axes[:, 0]:
        ax.set_ylabel("Doppler [Hz]", fontsize=8)
    for ax in axes[-1, :]:
        ax.set_xlabel("t [s]", fontsize=8)
    fig.suptitle("Radar Doppler signature of each flight path (grey = true, blue = detections, red band = clutter notch)",
                 weight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=105)
    plt.close(fig)


def plot_detection_summary(tracks, path):
    names = [t.mission_name for t in tracks]
    s = [t.summary() for t in tracks]
    det = np.array([x["detection_rate_pattern_pct"] for x in s])
    clut = np.array([x["clutter_notch_pattern_pct"] for x in s])
    order = np.argsort(det)
    fig, ax = plt.subplots(figsize=(10, 5))
    y = np.arange(len(names))
    ax.barh(y, det[order], color=BLUE, label="detected (% of looks while flying the path)")
    ax.barh(y, -clut[order], color=RED, alpha=0.6, label="hidden in zero-Doppler clutter notch")
    for yi, d, c in zip(y, det[order], clut[order]):
        ax.text(d + 1, yi, f"{d:.0f}%", va="center", fontsize=8)
        if c > 0.5:
            ax.text(-c - 1, yi, f"{c:.0f}%", va="center", ha="right", fontsize=8)
    ax.set_yticks(y, [names[i] for i in order])
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlim(-110, 110)
    ax.set_xticks([-100, -50, 0, 50, 100], ["100", "50", "0", "50", "100"])
    ax.set_xlabel("% of time flying the path (take-off and landing excluded)")
    ax.set_title("How visible is each flight path to the passive radar?", weight="bold")
    ax.legend(fontsize=8, loc="lower right"); ax.grid(alpha=.3, axis="x")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
