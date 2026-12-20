"""Passive bistatic radar prediction: what a passive radar would measure for a simulated flight.

A passive radar has no transmitter of its own. It listens to an existing broadcast
(here a DVB-T digital TV tower), compares the direct signal with the echo off the
drone, and measures:

  * bistatic range   R_b = |Tx->drone| + |drone->Rx| - |Tx->Rx|        (excess path, m)
  * bistatic Doppler f_D = -(1/lambda) * d/dt(|Tx->drone| + |drone->Rx|) (Hz)
  * angle of arrival azimuth / elevation at the receiver array          (deg)
  * signal-to-noise ratio from the bistatic radar equation              (dB)

Detection follows a Swerling-1 target model at a fixed false-alarm rate, and
echoes whose Doppler falls inside the zero-Doppler clutter notch are lost,
because the radar removes everything that is not moving.
"""
from dataclasses import dataclass, field, asdict
import csv
import numpy as np

C = 299_792_458.0        # m/s
K_BOLTZ = 1.380649e-23   # J/K
T0 = 290.0               # K


@dataclass
class PassiveRadarConfig:
    name: str = "DVB-T passive radar"
    tx_pos: tuple = (-5000.0, 3000.0, 250.0)   # TV transmitter tower (m), ~5.8 km away
    rx_pos: tuple = (-120.0, -80.0, 10.0)      # receiver antenna on a rooftop (m)
    freq_hz: float = 650e6                     # UHF DVB-T channel
    tx_erp_w: float = 50e3                     # effective radiated power, Pt*Gt (W)
    rx_gain_dbi: float = 10.0                  # surveillance antenna gain
    bandwidth_hz: float = 7.61e6               # DVB-T signal bandwidth -> range resolution c/B
    cpi_s: float = 0.5                         # coherent processing interval
    update_s: float = 0.25                     # one range-Doppler map every 0.25 s
    noise_figure_db: float = 5.0
    losses_db: float = 40.0                    # processing + residual direct-signal interference
    pfa: float = 1e-6                          # false-alarm probability per cell
    clutter_notch_hz: float = 2.0              # |f_D| below this is removed with the clutter
    rx_beamwidth_deg: float = 30.0             # array beamwidth used for angle accuracy
    target_rcs_m2: float = 0.01                # small quadrotor at UHF (about -20 dBsm)
    rotor_radius_m: float = 0.127              # 10-inch propellers, for micro-Doppler
    rotor_thrust_coeff: float = 8.9e-6         # N/(rad/s)^2: hover ~2.45 N at ~5000 rpm
    seed: int = 3

    @property
    def wavelength(self):
        return C / self.freq_hz

    @property
    def range_resolution(self):
        return C / self.bandwidth_hz

    @property
    def doppler_resolution(self):
        return 1.0 / self.cpi_s

    @property
    def baseline(self):
        return float(np.linalg.norm(np.subtract(self.tx_pos, self.rx_pos)))


@dataclass
class RadarTrack:
    """Predicted radar measurements, one row per range-Doppler map (every update_s)."""
    mission_name: str
    config: PassiveRadarConfig
    t: np.ndarray
    pos: np.ndarray
    bistatic_range: np.ndarray
    doppler: np.ndarray
    range_rate: np.ndarray
    bistatic_angle_deg: np.ndarray
    azimuth_deg: np.ndarray
    elevation_deg: np.ndarray
    rx_range: np.ndarray
    tx_range: np.ndarray
    snr_db: np.ndarray
    pd: np.ndarray
    in_clutter: np.ndarray
    detected: np.ndarray
    meas_range: np.ndarray
    meas_doppler: np.ndarray
    meas_az: np.ndarray
    meas_el: np.ndarray
    micro_doppler_hz: np.ndarray
    airborne: np.ndarray
    pattern: np.ndarray = None   # True while flying the path itself (not take-off, landing or transit to the path)

    COLUMNS = ["t", "x", "y", "z", "bistatic_range_m", "doppler_hz", "range_rate_mps", "bistatic_angle_deg",
               "azimuth_deg", "elevation_deg", "rx_range_m", "tx_range_m", "snr_db", "pd", "in_clutter",
               "detected", "meas_range_m", "meas_doppler_hz", "meas_az_deg", "meas_el_deg",
               "micro_doppler_hz", "airborne", "pattern"]

    def to_csv(self, path):
        cols = [self.t, *self.pos.T, self.bistatic_range, self.doppler, self.range_rate,
                self.bistatic_angle_deg, self.azimuth_deg, self.elevation_deg, self.rx_range,
                self.tx_range, self.snr_db, self.pd, self.in_clutter, self.detected,
                self.meas_range, self.meas_doppler, self.meas_az, self.meas_el,
                self.micro_doppler_hz, self.airborne, self.pattern]
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(self.COLUMNS)
            for row in np.column_stack(cols):
                w.writerow(["" if np.isnan(x) else f"{x:.4f}" for x in row])

    def summary(self) -> dict:
        a = self.airborne
        fl = lambda x: float(x) if np.isfinite(x) else None
        return {
            "path": self.mission_name,
            "flight_time_s": float(self.t[-1]),
            "detection_rate_pct": fl(100 * self.detected[a].mean()) if a.any() else 0.0,
            "detection_rate_pattern_pct": fl(100 * self.detected[self.pattern].mean()) if self.pattern.any() else 0.0,
            "clutter_notch_pattern_pct": fl(100 * self.in_clutter[self.pattern].mean()) if self.pattern.any() else 0.0,
            "mean_pd_pct": fl(100 * self.pd[a].mean()) if a.any() else 0.0,
            "time_in_clutter_notch_pct": fl(100 * self.in_clutter[a].mean()) if a.any() else 0.0,
            "snr_min_db": fl(self.snr_db[a].min()) if a.any() else None,
            "snr_max_db": fl(self.snr_db[a].max()) if a.any() else None,
            "doppler_min_hz": fl(self.doppler[a].min()) if a.any() else None,
            "doppler_max_hz": fl(self.doppler[a].max()) if a.any() else None,
            "bistatic_range_min_m": fl(self.bistatic_range[a].min()) if a.any() else None,
            "bistatic_range_max_m": fl(self.bistatic_range[a].max()) if a.any() else None,
            "max_rx_range_m": fl(self.rx_range[a].max()) if a.any() else None,
            "micro_doppler_hz": fl(np.median(self.micro_doppler_hz[a])) if a.any() else None,
            "range_rmse_m": fl(np.sqrt(np.nanmean((self.meas_range - self.bistatic_range)[self.detected] ** 2))) if self.detected.any() else None,
            "doppler_rmse_hz": fl(np.sqrt(np.nanmean((self.meas_doppler - self.doppler)[self.detected] ** 2))) if self.detected.any() else None,
        }


class PassiveRadar:
    def __init__(self, config: PassiveRadarConfig | None = None):
        self.cfg = config or PassiveRadarConfig()

    # ---- pure geometry / physics (vectorised, also used by the tests) --------------
    def geometry(self, p: np.ndarray, v: np.ndarray):
        cfg = self.cfg
        tx, rx = np.asarray(cfg.tx_pos, float), np.asarray(cfg.rx_pos, float)
        d_t, d_r = p - tx, p - rx
        Rt, Rr = np.linalg.norm(d_t, axis=-1), np.linalg.norm(d_r, axis=-1)
        rb = Rt + Rr - cfg.baseline
        rdot = np.sum(v * d_t, axis=-1) / Rt + np.sum(v * d_r, axis=-1) / Rr
        fd = -rdot / cfg.wavelength
        cosb = np.sum((-d_t) * (-d_r), axis=-1) / (Rt * Rr)
        beta = np.degrees(np.arccos(np.clip(cosb, -1, 1)))
        az = (90.0 - np.degrees(np.arctan2(d_r[..., 1], d_r[..., 0]))) % 360.0   # compass bearing
        el = np.degrees(np.arctan2(d_r[..., 2], np.hypot(d_r[..., 0], d_r[..., 1])))
        return rb, fd, rdot, beta, az, el, Rt, Rr

    def snr_db(self, Rt, Rr, rcs=None):
        cfg = self.cfg
        rcs = cfg.target_rcs_m2 if rcs is None else rcs
        lam = cfg.wavelength
        gr = 10 ** (cfg.rx_gain_dbi / 10)
        num = cfg.tx_erp_w * gr * lam ** 2 * rcs * cfg.cpi_s          # energy after coherent integration
        den = (4 * np.pi) ** 3 * Rt ** 2 * Rr ** 2 * K_BOLTZ * T0 * 10 ** ((cfg.noise_figure_db + cfg.losses_db) / 10)
        return 10 * np.log10(num / den)

    def pd_swerling1(self, snr_db):
        snr = 10 ** (np.asarray(snr_db) / 10)
        return self.cfg.pfa ** (1.0 / (1.0 + snr))

    # ---- full prediction from a flight log -------------------------------------------
    def observe(self, log, mission=None) -> RadarTrack:
        cfg = self.cfg
        rng = np.random.default_rng(cfg.seed)
        dt = log.t[1] - log.t[0]
        t = np.arange(0.0, log.t[-1] + 1e-9, cfg.update_s)
        idx = np.clip(np.round(t / dt).astype(int), 0, len(log.t) - 1)
        p, v, motors = log.pos[idx], log.vel[idx], log.motors[idx]

        rb, fd, rdot, beta, az, el, Rt, Rr = self.geometry(p, v)
        snr = self.snr_db(Rt, Rr)
        airborne = p[:, 2] > 0.3
        in_clutter = np.abs(fd) < cfg.clutter_notch_hz
        pd = np.where(in_clutter | ~airborne, 0.0, self.pd_swerling1(snr))
        detected = rng.random(t.size) < pd

        # measurement noise shrinks with SNR (Cramer-Rao-like scaling)
        s = np.sqrt(2 * 10 ** (snr / 10))
        sig_r = cfg.range_resolution / s
        sig_f = cfg.doppler_resolution / s
        sig_a = cfg.rx_beamwidth_deg / (1.6 * s)
        nan = np.full(t.size, np.nan)
        meas_r = np.where(detected, rb + rng.standard_normal(t.size) * sig_r, nan)
        meas_f = np.where(detected, fd + rng.standard_normal(t.size) * sig_f, nan)
        meas_a = np.where(detected, (az + rng.standard_normal(t.size) * sig_a) % 360, nan)
        meas_e = np.where(detected, el + rng.standard_normal(t.size) * sig_a, nan)

        # rotor micro-Doppler: blade-tip speed from motor thrust T = k * omega^2
        omega = np.sqrt(np.clip(motors.mean(axis=1), 0, None) / cfg.rotor_thrust_coeff)
        v_tip = omega * cfg.rotor_radius_m
        md = 2 * np.cos(np.radians(beta) / 2) * v_tip / cfg.wavelength
        md = np.where(airborne, md, 0.0)

        pattern = airborne.copy()
        if mission is not None:
            labels = mission.trajectory.labels
            seg = log.segment[idx].astype(int)
            pattern &= np.array([not labels[i].startswith(("takeoff", "land", "to ")) for i in seg])
        return RadarTrack(log.mission_name, cfg, t, p, rb, fd, rdot, beta, az, el, Rr, Rt, snr, pd,
                          in_clutter, detected, meas_r, meas_f, meas_a, meas_e, md, airborne, pattern)

    # ---- synthetic radar displays ----------------------------------------------------
    def spectrogram(self, track: RadarTrack, fmax=80.0, df=0.25):
        """Doppler-time intensity (dB over noise) as the radar operator would see it."""
        cfg = self.cfg
        rng = np.random.default_rng(cfg.seed + 1)
        f = np.arange(-fmax, fmax + df / 2, df)
        noise = rng.exponential(1.0, (track.t.size, f.size))
        clutter = 10 ** (20 / 10) * np.exp(-0.5 * (f / 0.35) ** 2)            # residual zero-Doppler clutter
        swer = rng.exponential(1.0, track.t.size)
        amp = np.where(track.airborne, 10 ** (track.snr_db / 10) * swer, 0.0)
        tgt = amp[:, None] * _lobe((f[None, :] - track.doppler[:, None]) * cfg.cpi_s)
        notch = np.abs(f) < cfg.clutter_notch_hz
        tgt[:, notch] *= 10 ** (-25 / 10)                                         # clutter filter suppresses it
        P = noise + clutter[None, :] + tgt
        return track.t, f, 10 * np.log10(P)

    def range_doppler_map(self, track: RadarTrack, k: int, rmax=None, fmax=80.0, df=0.25):
        """One range-Doppler map (dB over noise) at update index k."""
        cfg = self.cfg
        rng = np.random.default_rng(cfg.seed + 2 + k)
        res = cfg.range_resolution
        rmax = rmax or max(600.0, float(np.nanmax(track.bistatic_range)) * 1.3)
        r = np.arange(0.0, rmax, res / 4)
        f = np.arange(-fmax, fmax + df / 2, df)
        P = rng.exponential(1.0, (r.size, f.size))
        clutter_r = 10 ** ((35 - 20 * np.log10(1 + r / 150.0)) / 10)            # ground clutter ridge
        P += clutter_r[:, None] * np.exp(-0.5 * (f[None, :] / 0.35) ** 2)
        if track.airborne[k]:
            a = 10 ** (track.snr_db[k] / 10)
            P += a * _lobe((r[:, None] - track.bistatic_range[k]) / res) * \
                _lobe((f[None, :] - track.doppler[k]) * cfg.cpi_s) * \
                (1.0 if abs(track.doppler[k]) >= cfg.clutter_notch_hz else 10 ** (-25 / 10))
        notch = np.abs(f) < cfg.clutter_notch_hz
        P[:, notch] = P[:, notch] * 10 ** (-25 / 10) + rng.exponential(1.0, (r.size, notch.sum()))
        return r, f, 10 * np.log10(P)


def _lobe(x):
    """Mainlobe of a windowed (Hamming-like) response, x in resolution cells; sidelobes < -40 dB."""
    return np.exp(-0.5 * (x / 0.55) ** 2)


def config_dict(cfg: PassiveRadarConfig) -> dict:
    d = asdict(cfg)
    d.update(wavelength_m=cfg.wavelength, range_resolution_m=cfg.range_resolution,
             doppler_resolution_hz=cfg.doppler_resolution, baseline_m=cfg.baseline)
    return d
