"""Run every Sprint 1 mission, save logs (CSV), plots (PNG), a GIF and a metrics table.

Usage:  python run_sprint1.py            # all missions
        python run_sprint1.py square     # one mission
"""
import json
import sys
import time
from pathlib import Path

from drone_sim import Simulator, WindModel, SPRINT1_MISSIONS
from drone_sim.visualize import plot_flight, plot_overview, animate_flight

OUT = Path(__file__).parent / "results"


def main(names):
    OUT.mkdir(exist_ok=True)
    sim = Simulator()
    logs, rows = [], []
    runs = [(n, None) for n in names]
    if "square" in names:  # same square flown in gusty wind to show robustness
        runs.append(("square", WindModel(mean=(3.0, 1.0, 0.0), gust_std=1.5, seed=7)))

    for name, wind in runs:
        mission = SPRINT1_MISSIONS[name]()
        tag = name + ("_wind" if wind else "")
        if wind:
            mission.name = tag
            mission.description += "  Wind 3.2 m/s + 1.5 m/s gusts."
        t0 = time.time()
        log = sim.run(mission, wind)
        m = log.metrics()
        m["wall_time_s"] = round(time.time() - t0, 2)
        rows.append(m)
        log.to_csv(OUT / f"{tag}_log.csv")
        plot_flight(log, mission, OUT / f"{tag}.png")
        if not wind:
            logs.append(log)
        print(f"{tag:16s} dur {m['duration_s']:6.1f}s  path {m['path_length_m']:6.1f}m  "
              f"RMS err {m['rms_tracking_error_m']:.3f}m  max err {m['max_tracking_error_m']:.3f}m  "
              f"tilt {m['max_tilt_deg']:4.1f}°  landed={m['landed']}")
        if name == "square" and not wind:
            animate_flight(log, OUT / "square.gif")

    if len(logs) > 1:
        plot_overview(logs, OUT / "overview.png")
    (OUT / "metrics.json").write_text(json.dumps(rows, indent=2))
    print(f"\nResults written to {OUT}/")


if __name__ == "__main__":
    main(sys.argv[1:] or list(SPRINT1_MISSIONS))
