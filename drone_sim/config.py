"""Physical and controller parameters for the simulated quadrotor.

Units are SI throughout. World frame is ENU-like: x east, y north, z up.
Body frame: x forward, y left, z up (thrust direction).
"""
from dataclasses import dataclass, field
import numpy as np

G = 9.81  # m/s^2


@dataclass
class DroneParams:
    """A ~1 kg quadrotor in X configuration (similar to a small DJI/F450 class drone)."""
    mass: float = 1.0                      # kg
    arm_length: float = 0.20               # m, centre to motor
    inertia: np.ndarray = field(default_factory=lambda: np.diag([0.0110, 0.0110, 0.0210]))  # kg m^2
    max_motor_thrust: float = 6.0          # N per motor  (thrust-to-weight ~ 2.4)
    min_motor_thrust: float = 0.0          # N
    yaw_moment_coeff: float = 0.016        # m, reaction torque per N of thrust
    motor_time_constant: float = 0.03      # s, first-order motor/propeller lag
    drag_coeff: float = 0.12               # N/(m/s), linear aerodynamic drag vs. air
    radar_cross_section: float = 0.01      # m^2, placeholder used in Sprint 2


@dataclass
class ControllerGains:
    """Cascaded PID gains (outer position loop, inner attitude loop)."""
    # Position loop (per axis x, y, z)
    kp_pos: np.ndarray = field(default_factory=lambda: np.array([2.4, 2.4, 4.0]))
    kd_pos: np.ndarray = field(default_factory=lambda: np.array([2.8, 2.8, 3.6]))
    ki_pos: np.ndarray = field(default_factory=lambda: np.array([0.35, 0.35, 0.8]))
    integral_limit: float = 2.0            # m*s, anti-windup clamp
    max_tilt_deg: float = 35.0             # max commanded roll/pitch
    max_acc_xy: float = 6.0                # m/s^2 commanded horizontal accel limit
    # Attitude loop (roll, pitch, yaw) -> angular acceleration commands
    kp_att: np.ndarray = field(default_factory=lambda: np.array([220.0, 220.0, 40.0]))
    kd_att: np.ndarray = field(default_factory=lambda: np.array([26.0, 26.0, 12.0]))


@dataclass
class SimConfig:
    dt: float = 0.004                      # s  (250 Hz physics + control)
    settle_time: float = 2.0               # s  extra time after mission ends
    seed: int = 1
