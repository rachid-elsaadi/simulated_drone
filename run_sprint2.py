"""Sprint 2: fly the whole flight-path library and predict what the passive radar sees.

Usage:  python run_sprint2.py              # all paths
        python run_sprint2.py circle helix # some paths
Outputs go to results/sprint2/.
"""
import json
import sys
import time
from pathlib import Path

from drone_sim import Simulator
from drone_sim.paths import PATH_LIBRARY
from drone_sim.radar import PassiveRadar, config_dict
from drone_sim.radar_plots import plot_radar, plot_signature_gallery, plot_detection_summary
from drone_sim.visualize import plot_flight

OUT = Path(__file__).parent / "results" / "sprint2"


def main(names):
    OUT.mkdir(parents=True, exist_ok=True)
    sim, radar = Simulator(), PassiveRadar()
    tracks, rows = [], []
    print(f"Radar: {radar.cfg.name}, {radar.cfg.freq_hz / 1e6:.0f} MHz, baseline {radar.cfg.baseline / 1000:.2f} km, "
          f"range res {radar.cfg.range_resolution:.0f} m, Doppler res {radar.cfg.doppler_resolution:.1f} Hz\n")
    for name in names:
        t0 = time.time()
        mission = PATH_LIBRARY[name]()
        log = sim.run(mission)
        track = radar.observe(log, mission)
        log.to_csv(OUT / f"{name}_flight.csv")
        track.to_csv(OUT / f"{name}_radar.csv")
        plot_flight(log, mission, OUT / f"{name}_flight.png")
        plot_radar(track, radar, mission, OUT / f"{name}_radar.png")
        fm, rs = log.metrics(), track.summary()
        rows.append({"flight": fm, "radar": rs, "description": mission.description})
        tracks.append(track)
        print(f"{name:16s} flight {fm['duration_s']:6.1f}s  RMS err {fm['rms_tracking_error_m']:.2f}m  | "
              f"detected {rs['detection_rate_pattern_pct']:5.1f}% (all {rs['detection_rate_pct']:4.0f}%)  notch {rs['clutter_notch_pattern_pct']:5.1f}%  "
              f"SNR {rs['snr_min_db']:5.1f}..{rs['snr_max_db']:5.1f} dB  "
              f"Doppler {rs['doppler_min_hz']:6.1f}..{rs['doppler_max_hz']:6.1f} Hz  ({time.time() - t0:.0f}s)")

    if len(tracks) > 1:
        plot_signature_gallery(tracks, OUT / "doppler_signatures.png")
        plot_detection_summary(tracks, OUT / "detection_summary.png")
    (OUT / "summary.json").write_text(json.dumps({"radar": config_dict(radar.cfg), "paths": rows}, indent=2))
    print(f"\nResults written to {OUT}/   (run  python make_viewer.py  to update the 3D viewer)")


if __name__ == "__main__":
    main(sys.argv[1:] or list(PATH_LIBRARY))
