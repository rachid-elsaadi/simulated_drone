"""Sprint 1 simple missions. (Sprint 2 adds the full flight-path library: circles, loops, etc.)"""
import numpy as np
from .mission import Mission, Waypoint


def hover_mission(alt=5.0, hold=10.0) -> Mission:
    return Mission(
        name="hover",
        description=f"Take off to {alt} m, hover {hold} s, land.",
        waypoints=[Waypoint(0, 0, alt, hold=hold)],
    )


def straight_line_mission(length=40.0, alt=10.0, speed=4.0) -> Mission:
    return Mission(
        name="straight_line",
        description=f"Take off, fly {length} m east at {speed} m/s, hover, fly back, land.",
        cruise_speed=speed,
        waypoints=[
            Waypoint(0, 0, alt, hold=2),
            Waypoint(length, 0, alt, hold=3),
            Waypoint(0, 0, alt, hold=2),
        ],
    )


def square_mission(side=20.0, alt=10.0, speed=3.0) -> Mission:
    return Mission(
        name="square",
        description=f"{side} m square at {alt} m, {speed} m/s, 1 s pause per corner.",
        cruise_speed=speed,
        waypoints=[
            Waypoint(0, 0, alt, hold=2),
            Waypoint(side, 0, alt, hold=1),
            Waypoint(side, side, alt, hold=1),
            Waypoint(0, side, alt, hold=1),
            Waypoint(0, 0, alt, hold=2),
        ],
    )


def survey_mission(width=30.0, length=40.0, lanes=4, alt=15.0, speed=5.0) -> Mission:
    """Lawn-mower survey with heading changes (yaw faces direction of travel)."""
    wps = [Waypoint(0, 0, alt, hold=2)]
    ys = np.linspace(0, width, lanes)
    for i, y in enumerate(ys):
        xs = (0.0, length) if i % 2 == 0 else (length, 0.0)
        heading = 0.0 if i % 2 == 0 else np.pi
        wps.append(Waypoint(xs[0], y, alt, yaw=heading))
        wps.append(Waypoint(xs[1], y, alt, yaw=heading))
    wps.append(Waypoint(0, 0, alt, hold=2, yaw=0.0))
    return Mission(name="survey", description=f"{lanes}-lane lawn-mower survey {length}x{width} m at {speed} m/s.",
                   cruise_speed=speed, waypoints=wps)


def altitude_steps_mission() -> Mission:
    return Mission(
        name="altitude_steps",
        description="Climb/descend through 5, 15, 8, 20 m steps (vertical-axis test).",
        waypoints=[Waypoint(0, 0, z, speed=2.0, hold=3) for z in (5, 15, 8, 20)],
    )


SPRINT1_MISSIONS = {
    "hover": hover_mission,
    "straight_line": straight_line_mission,
    "square": square_mission,
    "survey": survey_mission,
    "altitude_steps": altitude_steps_mission,
}
