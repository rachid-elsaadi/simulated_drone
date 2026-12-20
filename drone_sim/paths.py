"""Sprint 2 flight-path library: lines, circles, loops and other radar-test patterns.

Every entry is a function returning a ready-to-fly Mission. Each path is chosen
because it produces a distinctive passive-radar signature (see radar.py):

  hover_target      stationary target          -> zero Doppler, hidden in clutter
  line_crossing     straight pass across scene -> Doppler sweeps through zero
  radial_out_back   flies away then returns    -> negative then positive Doppler, SNR vs range
  circle            constant-speed orbit       -> sinusoidal Doppler
  orbit_receiver    circle centred on receiver -> receiver range fixed, Doppler only from the Tx leg
  figure_eight      lemniscate                 -> double-frequency Doppler pattern
  vertical_loop     loop in a vertical plane   -> altitude + Doppler oscillation
  helix             climbing circle            -> sinusoid with slow drift
  racetrack         two straights + two turns  -> Doppler plateaus joined by S-curves
  spiral_inbound    shrinking circle           -> sinusoid with growing frequency
"""
import numpy as np
from .mission import Mission, Waypoint, Curve

# Radar receiver location used to orient some paths (must match radar.PassiveRadarConfig)
RX_XY = np.array([-120.0, -80.0])


def _circle(cx, cy, z, r, laps=1.0, start_angle=0.0, direction=1, n_per_lap=720):
    th = start_angle + direction * np.linspace(0, 2 * np.pi * laps, int(n_per_lap * laps) + 1)
    return np.column_stack([cx + r * np.cos(th), cy + r * np.sin(th), np.full_like(th, z)])


def hover_target(alt=20.0, hold=25.0) -> Mission:
    return Mission("hover_target", [Waypoint(0, 0, alt, hold=hold)],
                   description=f"Hover {hold:.0f} s at {alt:.0f} m (stationary target).")


def line_crossing(length=160.0, alt=30.0, speed=8.0) -> Mission:
    h = length / 2
    return Mission("line_crossing",
                   [Waypoint(-h, 40, alt, hold=1), Waypoint(h, 40, alt, hold=1)],
                   cruise_speed=speed,
                   description=f"Straight {length:.0f} m pass west to east at {speed:.0f} m/s, {alt:.0f} m.")


def radial_out_back(distance=2000.0, alt=40.0, speed=15.0) -> Mission:
    u = -RX_XY / np.linalg.norm(RX_XY)                 # direction pointing away from receiver
    far = u * distance
    return Mission("radial_out_back",
                   [Waypoint(0, 0, alt, hold=2), Waypoint(far[0], far[1], alt, hold=3),
                    Waypoint(0, 0, alt, hold=1)],
                   cruise_speed=speed, max_acc=2.0,
                   description=f"Fly {distance / 1000:.1f} km straight away from the receiver at {speed:.0f} m/s and back.")


def circle(radius=25.0, alt=20.0, speed=6.0, laps=3, center=(40.0, 0.0)) -> Mission:
    pts = _circle(center[0], center[1], alt, radius, laps)
    return Mission("circle", [Curve(pts, speed=speed, name="circle")], cruise_speed=4.0,
                   description=f"{laps} laps of a {radius:.0f} m radius circle at {speed:.0f} m/s, {alt:.0f} m.")


def orbit_receiver(radius=60.0, alt=20.0, speed=7.0, laps=1.5) -> Mission:
    start = np.arctan2(-RX_XY[1], -RX_XY[0])          # start on the side facing the origin
    pts = _circle(RX_XY[0], RX_XY[1], alt, radius, laps, start_angle=start)
    return Mission("orbit_receiver", [Curve(pts, speed=speed, name="orbit")], cruise_speed=5.0,
                   start=(0.0, 0.0, 0.0),
                   description=f"{laps} laps of a {radius:.0f} m circle centred on the radar receiver.")


def figure_eight(a=35.0, alt=20.0, speed=6.0, laps=2, center=(30.0, 20.0)) -> Mission:
    th = np.linspace(0, 2 * np.pi * laps, 1440 * laps + 1)
    d = 1 + np.sin(th) ** 2                             # lemniscate of Bernoulli
    x = center[0] + a * np.cos(th) / d
    y = center[1] + a * np.sin(th) * np.cos(th) / d
    pts = np.column_stack([x, y, np.full_like(x, alt)])
    return Mission("figure_eight", [Curve(pts, speed=speed, name="figure-8")], cruise_speed=4.0,
                   description=f"{laps} figure-eights, {2 * a:.0f} m long, at {speed:.0f} m/s.")


def vertical_loop(radius=8.0, center_alt=16.0, speed=4.0, loops=2, x0=20.0) -> Mission:
    th = -np.pi / 2 + np.linspace(0, 2 * np.pi * loops, 720 * loops + 1)
    x = x0 + radius * np.cos(th)
    z = center_alt + radius * np.sin(th)
    pts = np.column_stack([x, np.zeros_like(x), z])
    return Mission("vertical_loop", [Curve(pts, speed=speed, name="vertical loop")], cruise_speed=3.0,
                   description=f"{loops} loops in a vertical plane, radius {radius:.0f} m, at {speed:.0f} m/s.")


def helix(radius=15.0, z0=5.0, z1=35.0, turns=3, speed=5.0, center=(30.0, 0.0)) -> Mission:
    th = np.linspace(0, 2 * np.pi * turns, 720 * turns + 1)
    pts = np.column_stack([center[0] + radius * np.cos(th), center[1] + radius * np.sin(th),
                           np.linspace(z0, z1, th.size)])
    return Mission("helix", [Curve(pts, speed=speed, name="helix")], cruise_speed=3.0,
                   description=f"{turns}-turn helix climbing {z0:.0f} to {z1:.0f} m, radius {radius:.0f} m.")


def racetrack(straight=60.0, radius=15.0, alt=25.0, speed=7.0, laps=2, center=(30.0, 0.0)) -> Mission:
    pts = []
    for _ in range(laps):
        cx, cy, h = center[0], center[1], straight / 2
        pts.append(np.column_stack([np.linspace(cx - h, cx + h, 200), np.full(200, cy - radius), np.full(200, alt)]))
        th = np.linspace(-np.pi / 2, np.pi / 2, 200)
        pts.append(np.column_stack([cx + h + radius * np.cos(th), cy + radius * np.sin(th), np.full(200, alt)]))
        pts.append(np.column_stack([np.linspace(cx + h, cx - h, 200), np.full(200, cy + radius), np.full(200, alt)]))
        th = np.linspace(np.pi / 2, 3 * np.pi / 2, 200)
        pts.append(np.column_stack([cx - h + radius * np.cos(th), cy + radius * np.sin(th), np.full(200, alt)]))
    return Mission("racetrack", [Curve(np.vstack(pts), speed=speed, name="racetrack")], cruise_speed=4.0,
                   description=f"{laps} laps of a racetrack: {straight:.0f} m straights, {radius:.0f} m turns, {speed:.0f} m/s.")


def spiral_inbound(r0=60.0, r1=10.0, turns=2.5, alt=20.0, speed=6.0, center=(30.0, 0.0)) -> Mission:
    th = np.linspace(0, 2 * np.pi * turns, int(720 * turns) + 1)
    r = np.linspace(r0, r1, th.size)
    pts = np.column_stack([center[0] + r * np.cos(th), center[1] + r * np.sin(th), np.full_like(th, alt)])
    return Mission("spiral_inbound", [Curve(pts, speed=speed, name="spiral")], cruise_speed=5.0,
                   description=f"{turns} turn spiral from {r0:.0f} m to {r1:.0f} m radius at {speed:.0f} m/s.")


PATH_LIBRARY = {
    "hover_target": hover_target,
    "line_crossing": line_crossing,
    "radial_out_back": radial_out_back,
    "circle": circle,
    "orbit_receiver": orbit_receiver,
    "figure_eight": figure_eight,
    "vertical_loop": vertical_loop,
    "helix": helix,
    "racetrack": racetrack,
    "spiral_inbound": spiral_inbound,
}
