"""6-DOF rigid-body quadrotor dynamics with motor lag, drag, wind and ground contact."""
import numpy as np
from .config import DroneParams, G


def rotation_matrix(phi: float, theta: float, psi: float) -> np.ndarray:
    """Body -> world rotation, ZYX (yaw-pitch-roll) Euler convention."""
    cf, sf = np.cos(phi), np.sin(phi)
    ct, st = np.cos(theta), np.sin(theta)
    cp, sp = np.cos(psi), np.sin(psi)
    return np.array([
        [cp * ct, cp * st * sf - sp * cf, cp * st * cf + sp * sf],
        [sp * ct, sp * st * sf + cp * cf, sp * st * cf - cp * sf],
        [-st,     ct * sf,                ct * cf],
    ])


def euler_rates(eul: np.ndarray, omega: np.ndarray) -> np.ndarray:
    """Convert body angular rates (p, q, r) to Euler angle rates."""
    phi, theta, _ = eul
    p, q, r = omega
    ct = np.cos(theta)
    ct = np.sign(ct) * max(abs(ct), 1e-3)  # avoid gimbal-lock singularity
    tt = np.sin(theta) / ct
    return np.array([
        p + np.sin(phi) * tt * q + np.cos(phi) * tt * r,
        np.cos(phi) * q - np.sin(phi) * r,
        (np.sin(phi) * q + np.cos(phi) * r) / ct,
    ])


def build_mixer(params: DroneParams) -> np.ndarray:
    """Matrix M so that [T, tau_x, tau_y, tau_z] = M @ [f1, f2, f3, f4].

    X configuration: motors at 45, 135, 225, 315 deg; spin directions alternate.
    """
    L = params.arm_length
    angles = np.deg2rad([45, 135, 225, 315])
    spin = np.array([-1, 1, -1, 1])  # +1 = counter-clockwise reaction torque
    xs, ys = L * np.cos(angles), L * np.sin(angles)
    return np.vstack([
        np.ones(4),
        ys,                                # roll torque  = sum(y_i * f_i)
        -xs,                               # pitch torque = sum(-x_i * f_i)
        spin * params.yaw_moment_coeff,    # yaw torque from propeller drag
    ])


class QuadrotorDynamics:
    """State: position p (3), velocity v (3), Euler angles (3), body rates (3), motor thrusts (4)."""

    def __init__(self, params: DroneParams | None = None):
        self.params = params or DroneParams()
        self.mixer = build_mixer(self.params)
        self.mixer_inv = np.linalg.inv(self.mixer)
        self.inertia = self.params.inertia
        self.inertia_inv = np.linalg.inv(self.inertia)
        self.reset()

    def reset(self, position=(0.0, 0.0, 0.0), yaw: float = 0.0):
        self.p = np.array(position, dtype=float)
        self.v = np.zeros(3)
        self.eul = np.array([0.0, 0.0, yaw])
        self.omega = np.zeros(3)
        self.motor_thrust = np.zeros(4)
        self.on_ground = self.p[2] <= 1e-6
        self.thrust_scale = 1.0   # < 1 when the battery sags (Sprint 3); unknown to the controller

    # --- helpers -----------------------------------------------------------
    def allocate(self, thrust: float, torque: np.ndarray) -> np.ndarray:
        """Map total thrust + body torques to per-motor thrust commands, with saturation.

        If saturated, attitude (roll/pitch) authority is preserved by trimming
        collective thrust first, then yaw.
        """
        P = self.params
        f = self.mixer_inv @ np.array([thrust, *torque])
        if f.max() > P.max_motor_thrust or f.min() < P.min_motor_thrust:
            # Retry without yaw torque (yaw is least important)
            f = self.mixer_inv @ np.array([thrust, torque[0], torque[1], 0.0])
            # Shift collective so the roll/pitch spread fits inside the motor limits
            if f.max() > P.max_motor_thrust:
                f -= f.max() - P.max_motor_thrust
            if f.min() < P.min_motor_thrust:
                f += P.min_motor_thrust - f.min()
        return np.clip(f, P.min_motor_thrust, P.max_motor_thrust)

    def _derivatives(self, p, v, eul, omega, f, wind):
        P = self.params
        thrust, tx, ty, tz = self.mixer @ (f * self.thrust_scale)
        R = rotation_matrix(*eul)
        force = R @ np.array([0.0, 0.0, thrust])
        force += P.drag_coeff * (wind - v)          # drag relative to the air mass
        acc = force / P.mass - np.array([0.0, 0.0, G])
        torque = np.array([tx, ty, tz])
        omega_dot = self.inertia_inv @ (torque - np.cross(omega, self.inertia @ omega))
        return v, acc, euler_rates(eul, omega), omega_dot

    # --- integration ---------------------------------------------------------
    def step(self, motor_cmd: np.ndarray, dt: float, wind=np.zeros(3)) -> None:
        P = self.params
        # Exact first-order motor lag discretisation
        alpha = 1.0 - np.exp(-dt / P.motor_time_constant)
        self.motor_thrust += alpha * (np.clip(motor_cmd, P.min_motor_thrust, P.max_motor_thrust) - self.motor_thrust)
        f = self.motor_thrust

        # Ground: drone rests until thrust exceeds weight
        if self.on_ground and f.sum() * self.thrust_scale <= P.mass * G:
            self.v[:] = 0.0
            self.omega[:] = 0.0
            self.eul[:2] = 0.0
            return
        self.on_ground = False

        # RK4 on (p, v, eul, omega)
        s = (self.p, self.v, self.eul, self.omega)
        k1 = self._derivatives(*s, f, wind)
        s2 = tuple(x + 0.5 * dt * k for x, k in zip(s, k1))
        k2 = self._derivatives(*s2, f, wind)
        s3 = tuple(x + 0.5 * dt * k for x, k in zip(s, k2))
        k3 = self._derivatives(*s3, f, wind)
        s4 = tuple(x + dt * k for x, k in zip(s, k3))
        k4 = self._derivatives(*s4, f, wind)
        self.p, self.v, self.eul, self.omega = (
            x + dt / 6.0 * (a + 2 * b + 2 * c + d) for x, a, b, c, d in zip(s, k1, k2, k3, k4)
        )
        self.eul[2] = (self.eul[2] + np.pi) % (2 * np.pi) - np.pi

        # Ground contact
        if self.p[2] < 0.0:
            self.p[2] = 0.0
            if self.v[2] < 0.0:
                self.v[:] = 0.0
                self.omega[:] = 0.0
                self.eul[:2] = 0.0
                self.on_ground = True

    def acceleration(self, wind=np.zeros(3)) -> np.ndarray:
        """Current world-frame acceleration (useful for logging / radar Doppler-rate later)."""
        if self.on_ground:
            return np.zeros(3)
        return self._derivatives(self.p, self.v, self.eul, self.omega, self.motor_thrust, wind)[1]
