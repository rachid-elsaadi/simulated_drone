"""Closed-loop simulation runner, flight log and performance metrics."""
from dataclasses import dataclass
import csv
import numpy as np

from .config import DroneParams, ControllerGains, SimConfig
from .dynamics import QuadrotorDynamics
from .controller import CascadedPIDController
from .mission import Mission
from .wind import WindModel, NoWind
from .compensators import NoCompensation, model_acceleration
import dataclasses


@dataclass
class FlightLog:
    mission_name: str
    t: np.ndarray
    pos: np.ndarray
    vel: np.ndarray
    acc: np.ndarray
    eul: np.ndarray
    omega: np.ndarray
    ref_pos: np.ndarray
    ref_vel: np.ndarray
    ref_yaw: np.ndarray
    motors: np.ndarray
    wind: np.ndarray
    segment: np.ndarray
    dist_true: np.ndarray = None    # Sprint 3: true external disturbance acceleration
    dist_est: np.ndarray = None     # Sprint 3: compensator's estimate
    controller: str = "PID"

    COLUMNS = (["t"] + [f"{n}_{a}" for n in ("pos", "vel", "acc") for a in "xyz"]
               + ["roll", "pitch", "yaw", "p", "q", "r"]
               + [f"ref_{a}" for a in "xyz"] + [f"ref_v{a}" for a in "xyz"] + ["ref_yaw"]
               + [f"motor{i}" for i in range(1, 5)] + [f"wind_{a}" for a in "xyz"] + ["segment"])

    def to_csv(self, path):
        data = np.column_stack([self.t, self.pos, self.vel, self.acc, self.eul, self.omega,
                                self.ref_pos, self.ref_vel, self.ref_yaw, self.motors,
                                self.wind, self.segment])
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(self.COLUMNS)
            for row in data:
                w.writerow([f"{x:.5f}" for x in row])

    def metrics(self) -> dict:
        err = np.linalg.norm(self.pos - self.ref_pos, axis=1)
        airborne = self.pos[:, 2] > 0.05
        steps = np.linalg.norm(np.diff(self.pos, axis=0), axis=1)
        speed = np.linalg.norm(self.vel, axis=1)
        return {
            "mission": self.mission_name,
            "duration_s": float(self.t[-1]),
            "path_length_m": float(steps.sum()),
            "max_speed_mps": float(speed.max()),
            "max_altitude_m": float(self.pos[:, 2].max()),
            "rms_tracking_error_m": float(np.sqrt(np.mean(err[airborne] ** 2))) if airborne.any() else 0.0,
            "max_tracking_error_m": float(err[airborne].max()) if airborne.any() else 0.0,
            "max_tilt_deg": float(np.rad2deg(np.abs(self.eul[:, :2]).max())),
            "final_position_error_m": float(err[-1]),
            "landed": bool(self.pos[-1, 2] < 0.02 and np.linalg.norm(self.vel[-1]) < 0.05),
            "motor_saturation_pct": float(100 * np.mean((self.motors >= 5.99).any(axis=1))),
        }


class Simulator:
    def __init__(self, params: DroneParams | None = None, gains: ControllerGains | None = None,
                 config: SimConfig | None = None):
        self.params = params or DroneParams()
        self.gains = gains or ControllerGains()
        self.config = config or SimConfig()

    def run(self, mission: Mission, wind: WindModel | None = None, compensator=None,
            imu_noise: float = 0.0, payload_kg: float = 0.0, thrust_loss: float = 0.0,
            seed: int = 0) -> FlightLog:
        """Fly a mission.

        Sprint 3 options: `compensator` (see compensators.py), `imu_noise` (std of the
        accelerometer noise in m/s^2, from propeller vibration), `payload_kg` (extra
        mass the controller does not know about), `thrust_loss` (fraction of thrust lost to
        battery sag by the end of the flight, also unknown to the controller).
        """
        cfg = self.config
        wind = wind or NoWind()
        comp = compensator or NoCompensation()
        rng = np.random.default_rng(seed)
        traj = mission.build()
        comp.reset(traj)
        true_params = dataclasses.replace(self.params, mass=self.params.mass + payload_kg)
        drone = QuadrotorDynamics(true_params)
        drone.reset(mission.start, mission.start_yaw)
        ctrl = CascadedPIDController(self.params, self.gains)

        n = int(np.ceil((traj.total_time + cfg.settle_time) / cfg.dt)) + 1
        rec = {k: np.zeros((n, d)) for k, d in
               [("pos", 3), ("vel", 3), ("acc", 3), ("eul", 3), ("omega", 3), ("ref_pos", 3),
                ("ref_vel", 3), ("ref_yaw", 1), ("motors", 4), ("wind", 3), ("segment", 1),
                ("dist_true", 3), ("dist_est", 3)]}
        t_arr = np.arange(n) * cfg.dt

        thrust_cmd = 0.0
        for k, t in enumerate(t_arr):
            ref = traj.sample(t)
            w = wind.step(cfg.dt)
            drone.thrust_scale = 1.0 - thrust_loss * min(t / max(traj.total_time, 1.0), 1.0)
            # landing detection: once the landing leg is over and the drone is within 5 cm of
            # the ground (or touching it), cut the motors, as real autopilots do
            if mission.land_at_end and t > traj.total_time and (drone.on_ground or drone.p[2] < 0.05):
                ctrl.armed = False
            acc = drone.acceleration(w)
            a_meas = acc + rng.standard_normal(3) * imu_noise if imu_noise > 0 else acc
            d_true = np.zeros(3) if drone.on_ground else acc - model_acceleration(drone, self.params)
            d_hat = comp.update(drone, a_meas, cfg.dt, thrust_cmd, t, acc)
            cmd = ctrl.update(drone, ref, cfg.dt, d_hat)
            thrust_cmd = float(np.sum(cmd))          # what the controller told the motors

            rec["pos"][k], rec["vel"][k], rec["eul"][k] = drone.p, drone.v, drone.eul
            rec["omega"][k], rec["motors"][k], rec["wind"][k] = drone.omega, drone.motor_thrust, w
            rec["acc"][k] = acc
            rec["dist_true"][k], rec["dist_est"][k] = d_true, d_hat
            rec["ref_pos"][k], rec["ref_vel"][k] = ref["p"], ref["v"]
            rec["ref_yaw"][k], rec["segment"][k] = ref["yaw"], ref["segment"]

            drone.step(cmd, cfg.dt, w)

        return FlightLog(mission.name, t_arr, rec["pos"], rec["vel"], rec["acc"], rec["eul"],
                         rec["omega"], rec["ref_pos"], rec["ref_vel"], rec["ref_yaw"][:, 0],
                         rec["motors"], rec["wind"], rec["segment"][:, 0],
                         rec["dist_true"], rec["dist_est"], comp.name)
