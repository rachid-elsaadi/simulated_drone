"""Cascaded PID flight controller: position -> attitude/thrust -> body torques -> motors."""
import numpy as np
from .config import ControllerGains, DroneParams, G
from .dynamics import QuadrotorDynamics


def wrap_angle(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class CascadedPIDController:
    def __init__(self, params: DroneParams | None = None, gains: ControllerGains | None = None):
        self.params = params or DroneParams()
        self.gains = gains or ControllerGains()
        self.reset()

    def reset(self):
        self.int_pos = np.zeros(3)
        self.armed = True
        self.last_att_cmd = np.zeros(3)
        self.last_thrust_cmd = 0.0

    def update(self, drone: QuadrotorDynamics, ref: dict, dt: float, d_hat=None) -> np.ndarray:
        """Return motor thrust commands (4,) for reference dict with keys p, v, a, yaw."""
        P, K = self.params, self.gains
        if not self.armed:
            return np.zeros(4)

        # ---------- outer loop: position ----------
        e_p = ref["p"] - drone.p
        e_v = ref["v"] - drone.v
        if not drone.on_ground:  # no integral wind-up while sitting on the ground
            self.int_pos = np.clip(self.int_pos + e_p * dt, -K.integral_limit, K.integral_limit)
        a_cmd = ref["a"] + K.kp_pos * e_p + K.kd_pos * e_v + K.ki_pos * self.int_pos
        if d_hat is not None:                     # Sprint 3: cancel the estimated disturbance
            a_cmd = a_cmd - d_hat

        # limit horizontal acceleration, keep vertical authority
        a_xy = np.linalg.norm(a_cmd[:2])
        if a_xy > K.max_acc_xy:
            a_cmd[:2] *= K.max_acc_xy / a_xy

        # desired thrust vector in world frame
        f_des = P.mass * (a_cmd + np.array([0.0, 0.0, G]))
        f_des[2] = max(f_des[2], 0.2 * P.mass * G)

        # ---------- convert to attitude + collective thrust ----------
        psi = ref.get("yaw", 0.0)
        cp, sp = np.cos(psi), np.sin(psi)
        # rotate desired horizontal force into the yaw-aligned frame
        fx_h = cp * f_des[0] + sp * f_des[1]
        fy_h = -sp * f_des[0] + cp * f_des[1]
        theta_des = np.arctan2(fx_h, f_des[2])
        phi_des = np.arctan2(-fy_h * np.cos(theta_des), f_des[2])
        max_tilt = np.deg2rad(K.max_tilt_deg)
        theta_des = np.clip(theta_des, -max_tilt, max_tilt)
        phi_des = np.clip(phi_des, -max_tilt, max_tilt)

        # collective thrust projected on the actual body z axis
        phi, theta, _ = drone.eul
        thrust = f_des[2] / max(np.cos(phi) * np.cos(theta), 0.5)
        thrust = min(thrust, 4 * P.max_motor_thrust * 0.95)

        # ---------- inner loop: attitude ----------
        att_des = np.array([phi_des, theta_des, psi])
        e_att = att_des - drone.eul
        e_att[2] = wrap_angle(e_att[2])
        ang_acc = K.kp_att * e_att - K.kd_att * drone.omega
        torque = P.inertia @ ang_acc + np.cross(drone.omega, P.inertia @ drone.omega)

        self.last_att_cmd = att_des
        self.last_thrust_cmd = thrust
        return drone.allocate(thrust, torque)
