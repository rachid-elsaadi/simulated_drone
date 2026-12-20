# Simulated Drone Flights as Radar Test Targets

**Programme:** RF, Radar & Wireless

This project simulates drone flights and predicts what a passive radar would see.

A physically modelled quadrotor flies a library of test patterns. A passive bistatic radar model, which uses a DVB-T TV transmitter, predicts the range, Doppler, SNR and detection the radar would report for each flight. A learned AI compensator helps the flight controller follow the planned path in wind, with an unknown payload and with battery sag.

![Square mission in the 3D viewer](docs/figures/s1_square.gif)

| Sprint | Goal | Status |
|---|---|---|
| 1 | Drone simulation and simple missions | ✅ Done |
| 2 | Flight-path library and passive-radar prediction | ✅ Done |
| 3 | AI disturbance handling, tests, demo video, final presentation | ✅ Done |

**Demo video:** [`docs/demo_video.mp4`](docs/demo_video.mp4) (about 80 s).

---

## Headline results

| | Result |
|---|---|
| **Flight simulation** | 6-DOF quadrotor (1 kg, X configuration) flies 15 missions and paths and lands every time. With the plain PID, path error averages 1–30 cm. |
| **Radar prediction** | A moving drone is detected in **67–96 %** of radar looks. A hovering drone is detected in **0 %**: it has zero Doppler, so the clutter filter removes it. Detection falls from about 100 % to about 30 % between 0.2 and 2 km. |
| **Disturbance handling** | In a storm (7 m/s wind, 3 m/s gusts, +0.3 kg payload, 20 % battery sag), average path error falls from **79 cm** (PID) to **8 cm**. |
| **AI** | On 9 paths never seen in training, the AI beats the classical disturbance observer on **all 9 in calm and in wind**, with 7–33 % less error. In storms the two are level. |
| **Tests** | **42 automated tests** pass. |

---

## Quick start

```bash
pip install -r requirements.txt

python run_all.py                 # every result: Sprint 1 + 2 + 3 benchmark + 3D viewer (~20 min)
python make_viewer.py --open      # open the 3D viewer (works offline)
python fly_live.py racetrack --wind --ai    # live simulation window with the AI compensator
python -m pytest -q               # 42 tests (~3 min)
```

Single steps:

| Command | What it does | Time |
|---|---|---|
| `python run_sprint1.py` | 5 basic missions + a windy square, plots and CSV logs in `results/` | ~1.5 min |
| `python run_sprint2.py` | 10-path library + passive-radar prediction in `results/sprint2/` | ~4 min |
| `python train_ai.py` | Retrain the AI compensator (a trained model ships with the repo) | ~12 min |
| `python evaluate_ai.py` | Benchmark: 3 controllers × 9 unseen paths × 3 conditions in `results/sprint3/` | ~9 min |
| `python make_viewer.py` | Build `results/viewer.html` (19 flights, radar view) and open it | ~30 s |
| `python make_video.py` | Re-render `docs/demo_video.mp4` (needs playwright + ffmpeg) | ~8 min |

---

## How it fits together

```mermaid
flowchart LR
    A[Mission / flight-path library] --> B[Trajectory planner<br/>reference p, v, a]
    B --> C[Cascaded PID<br/>flight controller]
    D[Disturbance handling<br/>observer + AI] --> C
    C --> E[6-DOF physics<br/>motors, drag, ground]
    W[Wind, gusts, payload,<br/>battery sag] --> E
    E -- noisy IMU --> D
    E -- state --> C
    E --> L[Flight log 250 Hz]
    L --> R[Passive radar model<br/>range, Doppler, SNR, Pd]
    L --> V[Plots, 3D viewer, video]
    R --> V
```

---

## Sprint 1: drone simulation and simple missions

**Physics (`drone_sim/dynamics.py`)**
- 6-DOF rigid body, integrated with RK4 at 250 Hz.
- 4 motors in X configuration, max 6 N each (thrust-to-weight about 2.4), 30 ms motor lag.
- Linear aerodynamic drag relative to the air, gyroscopic coupling and ground contact.

**Controller (`drone_sim/controller.py`)**
- Cascaded PID with the same structure as PX4 and ArduPilot.
- Position loop with feed-forward, conversion to thrust and attitude (35° tilt limit), then an attitude loop and a motor mixer with saturation handling.

**Missions (`drone_sim/mission.py`, `missions.py`)**
- Waypoints are expanded into take-off, legs, holds and landing.
- Legs use trapezoidal speed profiles.
- The missions are hover, straight line, square, lawn-mower survey and altitude steps.

| Mission | RMS error | Max tilt |
|---|---|---|
| hover | 1.3 cm | 0° |
| straight_line | 8.8 cm | 11° |
| square | 6.9 cm | 11° |
| survey | 11.6 cm | 12° |
| altitude_steps | 2.4 cm | 0° |
| square in wind | 10.5 cm | 13° |

![Sprint 1 missions](docs/figures/s1_missions_overview.png)

## Sprint 2: flight-path library and passive radar

**Curved paths.** A `Curve` mission item flies any 3D curve, parameterised by arc length. It uses a speed profile limited by curvature and centripetal acceleration feed-forward.

**Library (`drone_sim/paths.py`)** has 10 paths: hover, straight crossing, 2 km out-and-back, circle, orbit around the receiver, figure-eight, vertical loop, helix, racetrack and inward spiral.

**Passive bistatic radar (`drone_sim/radar.py`)**

| Parameter | Value |
|---|---|
| Transmitter | DVB-T 650 MHz (λ = 0.46 m), 50 kW ERP, 5.8 km baseline |
| Range resolution | 39 m (7.61 MHz bandwidth) |
| Doppler resolution | 2 Hz (0.5 s coherent processing) |
| Detection | Swerling 1, Pfa = 10⁻⁶; ±2 Hz zero-Doppler clutter notch |
| Target | RCS 0.01 m², rotor micro-Doppler |

For every 0.25 s look, the model computes:
- bistatic range and Doppler;
- angles at the receiver;
- SNR from the bistatic radar equation, and the detection probability;
- noisy measurements;
- the Doppler–time spectrogram and the range–Doppler map.

| Path | Detected | In clutter notch | Doppler |
|---|---|---|---|
| hover_target | 0 % | 100 % | ≈ 0 Hz |
| line_crossing | 90 % | 9 % | −29 to +24 Hz |
| radial_out_back (2 km) | 67 % | 3 % | −53 to +54 Hz |
| circle | 90 % | 10 % | −24 to +22 Hz |
| figure_eight | 92 % | 7 % | −23 to +22 Hz |
| racetrack | 96 % | 3 % | −27 to +26 Hz |

![Doppler signature of every path](docs/figures/s2_doppler_signatures.png)

Findings:
- A hovering drone is invisible to Doppler processing, even at 35 dB SNR. Only rotor micro-Doppler (about 240 Hz) still gives it away.
- Turning paths lose the target for 3–12 % of the time, whenever the Doppler crosses zero.
- Range limits detection: about 50 % at 1.6 km.

## Sprint 3: AI disturbance handling

**The problem.** A flight controller only knows the thrust it *commands*. It doesn't know:
- the wind,
- the drag coefficient,
- an added payload,
- battery sag (20 % thrust loss),
- motor lag.

All of these push the drone off its planned path. In a storm the plain PID drifts 79 cm on average.

**Three controllers are compared (`drone_sim/compensators.py`):**

1. **PID**: the Sprint 1/2 controller.
2. **PID + observer**: a classical disturbance observer. It compares measured acceleration (a noisy IMU) with what the commanded thrust should produce, low-pass filters the difference (τ = 20 ms, tuned) and cancels it.
3. **PID + observer + AI**: a neural network (2 hidden layers × 48, 4,225 parameters, pure numpy) learns what the observer will get wrong 50 ms ahead.
   - It sees the last 0.32 s of the residual and the next 0.2 s of the flight plan.
   - The observer keeps reacting to unpredictable gusts. The network adds the predictable part: turns, braking and motor lag.

**Training (`train_ai.py`)**
- 42 randomized flights: polygons, S-curves and the Sprint 1 missions, with random wind, gusts, payload, battery sag and IMU noise.
- Then **2 DAgger rounds**: 84 more flights flown *with the AI in the loop*, so the network also learns from situations its own corrections create.
- In total 1.36 M training samples. On held-out flights, the network cuts the observer's prediction error by about two-thirds.
- None of the Sprint 2 library shapes were used in training.

![Training](docs/figures/s3_training_curve.png)

**Benchmark (`evaluate_ai.py`):** 9 unseen paths × 3 conditions × 3 controllers, all from the same seeds.

| Condition | PID | PID + observer | PID + observer + AI |
|---|---|---|---|
| calm | 19.9 cm | 4.0 cm | **3.2 cm** |
| windy: 4 m/s + gusts, +0.15 kg, 10 % sag | 27.9 cm | 4.3 cm | **3.6 cm** |
| storm: 7 m/s + 3 m/s gusts, +0.3 kg, 20 % sag | 78.9 cm | **8.0 cm** | **8.0 cm** |

![Benchmark](docs/figures/s3_benchmark_summary.png)
![Figure-eight in wind](docs/figures/s3_figure_eight_windy.png)

What this shows:
- **Disturbance handling is essential.** The observer removes 80–90 % of the error caused by wind, payload and battery sag.
- **The AI is better wherever the disturbance is predictable.** It wins on all 9 paths in calm and windy conditions (7–33 % less error), because it anticipates turns and motor lag.
- **In violent random gusts the AI has nothing to predict**, and its cautious, average-error-minimising estimate is no better than the fast observer: it wins on 3 of 9 paths.
  - The racetrack in a storm reaches the controller's 6 m/s² horizontal-acceleration limit, so every controller deviates by up to about 1.1 m there.
- **For radar testing**, tighter control means the drone is where the test plan says. The Doppler difference between the actual and planned flight falls from 0.54 Hz (PID, storm) to about 0.2 Hz.

**Design notes**
- A first version (network only, no observer) reacted too slowly to gusts.
- A second version (network on top of the observer, trained without DAgger) made hover in gusts worse because of a feedback effect.
- The final design combines residual learning with in-the-loop DAgger training.

---

## Repository layout

```
drone_sim/
  config.py         drone, controller and simulation parameters
  dynamics.py       6-DOF quadrotor physics, mixer, motor lag, battery sag
  controller.py     cascaded PID flight controller
  mission.py        waypoints + curves -> smooth timed trajectory
  missions.py       Sprint 1 missions
  paths.py          Sprint 2 flight-path library
  wind.py           wind + gust model
  simulator.py      closed-loop runner (IMU noise, payload, compensators), flight log, metrics
  radar.py          passive bistatic radar model
  radar_plots.py    radar figures
  compensators.py   disturbance observer, neural network, AI compensator
  visualize.py      flight plots and GIF
  models/disturbance_mlp.npz   trained AI model
run_all.py          re-create every result
run_sprint1.py · run_sprint2.py · train_ai.py · evaluate_ai.py
make_viewer.py      3D browser viewer (three.js embedded, offline)
fly_live.py         live simulation window
make_video.py       demo video renderer
tests/              42 pytest tests (test_sprint1/2/3.py)
docs/               demo video, key figures, result data
vendor/             three.js r160 (MIT)
results/            generated outputs (not in git; re-create with run_all.py)
```

## Limitations and future work
- The radar uses a constant RCS, no multipath, and a fixed 40 dB allowance for processing and interference losses. Validating it against real passive-radar recordings is the natural next step.
- The AI is trained only in simulation, so a real drone would need fine-tuning on flight logs. Its design (a small network, residual learning, DAgger) is chosen to make that transfer realistic.
- A gust-aware blend (trusting the observer more when gusts are strong) could close the storm gap.
- A tracker (Kalman or multi-hypothesis) on the radar detections would complete the radar chain.

## License
MIT; see [LICENSE](LICENSE). three.js © three.js authors, MIT.
