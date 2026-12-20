"""Mission definition and smooth reference-trajectory generation.

A mission is a list of waypoints. Between waypoints the reference moves along a
straight line with a trapezoidal speed profile (accelerate - cruise - decelerate),
so position, velocity and acceleration references are all continuous enough for
the controller and are known exactly (handy as "ground truth" for radar work).
"""
from dataclasses import dataclass, field
import numpy as np


@dataclass
class Waypoint:
    x: float
    y: float
    z: float
    speed: float | None = None   # cruise speed for the leg *into* this waypoint (m/s)
    hold: float = 0.0            # seconds to hover after arriving
    yaw: float | None = None     # heading (rad) to reach by end of leg; None = keep

    @property
    def pos(self):
        return np.array([self.x, self.y, self.z], dtype=float)


class _Leg:
    """Straight-line segment with trapezoidal velocity profile."""

    def __init__(self, p0, p1, v_max, a_max, yaw0, yaw1, t0):
        self.p0, self.p1, self.t0 = p0, p1, t0
        d = p1 - p0
        self.dist = float(np.linalg.norm(d))
        self.u = d / self.dist if self.dist > 1e-9 else np.zeros(3)
        self.yaw0 = yaw0
        self.dyaw = (yaw1 - yaw0 + np.pi) % (2 * np.pi) - np.pi
        if self.dist < 1e-9:
            self.v, self.a, self.ta, self.tc = 0.0, a_max, 0.0, 0.0
            self.duration = max(abs(self.dyaw) / 0.8, 0.0)  # pure yaw turn at 0.8 rad/s
            return
        # triangular profile if too short to reach cruise speed
        if self.dist < v_max ** 2 / a_max:
            v_max = np.sqrt(self.dist * a_max)
        self.v, self.a = v_max, a_max
        self.ta = v_max / a_max                       # accel time
        self.tc = (self.dist - v_max * self.ta) / v_max  # cruise time
        self.duration = max(2 * self.ta + self.tc, abs(self.dyaw) / 0.8)

    def sample(self, t):
        tau = np.clip(t - self.t0, 0.0, self.duration)
        frac_yaw = tau / self.duration if self.duration > 0 else 1.0
        yaw = self.yaw0 + self.dyaw * frac_yaw
        if self.dist < 1e-9:
            return self.p0.copy(), np.zeros(3), np.zeros(3), yaw
        # time-scale if yaw made this leg longer than the motion profile
        motion_T = 2 * self.ta + self.tc
        tau = min(tau, motion_T)
        ta, tc, v, a = self.ta, self.tc, self.v, self.a
        if tau < ta:
            s, sd, sdd = 0.5 * a * tau ** 2, a * tau, a
        elif tau < ta + tc:
            s, sd, sdd = 0.5 * a * ta ** 2 + v * (tau - ta), v, 0.0
        else:
            tr = motion_T - tau
            s, sd, sdd = self.dist - 0.5 * a * tr ** 2, a * tr, -a
            if tr <= 0:
                s, sd, sdd = self.dist, 0.0, 0.0
        return self.p0 + self.u * s, self.u * sd, self.u * sdd, yaw


@dataclass
class Curve:
    """A curved path item for a Mission: the drone flies along `points` (N x 3, metres).

    Speed is constant along the curve (ramped up/down at the ends) and is
    automatically reduced if the curve is too tight for `max_lateral_acc`.
    """
    points: np.ndarray
    speed: float | None = None
    hold: float = 0.0
    name: str = "curve"
    max_lateral_acc: float = 4.0   # m/s^2, keeps bank angle below ~22 deg

    @property
    def start(self):
        return np.asarray(self.points[0], dtype=float)

    @property
    def end(self):
        return np.asarray(self.points[-1], dtype=float)


class _CurveSeg:
    """Motion along an arbitrary 3D polyline, parameterised by arc length.

    Reference acceleration = tangential (speed change) + centripetal (curvature * v^2),
    so the controller gets correct feed-forward on circles and loops.
    """

    def __init__(self, points, v_max, a_max, a_lat_max, yaw, t0, spacing=0.05):
        pts = np.asarray(points, dtype=float)
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        s_raw = np.concatenate([[0.0], np.cumsum(seg)])
        keep = np.concatenate([[True], seg > 1e-9])
        pts, s_raw = pts[keep], s_raw[keep]
        self.length = float(s_raw[-1])
        n = max(int(self.length / spacing), 8)
        self.s = np.linspace(0.0, self.length, n)
        self.p = np.column_stack([np.interp(self.s, s_raw, pts[:, k]) for k in range(3)])
        ds = self.s[1] - self.s[0]
        k = max(1, int(round(0.5 / ds)))                     # differentiate over ~1 m windows

        def deriv(a):
            i = np.arange(len(a))
            lo, hi = np.clip(i - k, 0, len(a) - 1), np.clip(i + k, 0, len(a) - 1)
            return (a[hi] - a[lo]) / ((hi - lo)[:, None] * ds)

        tan = deriv(self.p)
        tan /= np.linalg.norm(tan, axis=1, keepdims=True)
        self.tan = tan
        self.curv = deriv(tan)                               # curvature vector dT/ds
        kmax = float(np.percentile(np.linalg.norm(self.curv, axis=1), 99))
        if kmax > 1e-6:
            v_max = min(v_max, np.sqrt(a_lat_max / kmax))
        self.yaw, self.t0 = yaw, t0
        if self.length < v_max ** 2 / a_max:
            v_max = np.sqrt(self.length * a_max)
        self.v, self.a = v_max, a_max
        self.ta = v_max / a_max
        self.tc = (self.length - v_max * self.ta) / v_max
        self.duration = 2 * self.ta + self.tc

    def _profile(self, tau):
        ta, tc, v, a = self.ta, self.tc, self.v, self.a
        if tau <= 0:
            return 0.0, 0.0, 0.0
        if tau < ta:
            return 0.5 * a * tau ** 2, a * tau, a
        if tau < ta + tc:
            return 0.5 * a * ta ** 2 + v * (tau - ta), v, 0.0
        tr = self.duration - tau
        if tr <= 0:
            return self.length, 0.0, 0.0
        return self.length - 0.5 * a * tr ** 2, a * tr, -a

    def sample(self, t):
        s, sd, sdd = self._profile(t - self.t0)
        p = np.array([np.interp(s, self.s, self.p[:, k]) for k in range(3)])
        T = np.array([np.interp(s, self.s, self.tan[:, k]) for k in range(3)])
        T /= max(np.linalg.norm(T), 1e-9)
        K = np.array([np.interp(s, self.s, self.curv[:, k]) for k in range(3)])
        return p, T * sd, T * sdd + K * sd * sd, self.yaw


class _Hold:
    def __init__(self, p, yaw, duration, t0):
        self.p, self.yaw, self.duration, self.t0 = p, yaw, duration, t0

    def sample(self, t):
        return self.p.copy(), np.zeros(3), np.zeros(3), self.yaw


class Trajectory:
    def __init__(self, segments, labels):
        self.segments = segments
        self.labels = labels
        self.total_time = segments[-1].t0 + segments[-1].duration if segments else 0.0

    def sample(self, t: float) -> dict:
        seg = self.segments[-1]
        idx = len(self.segments) - 1
        for i, s in enumerate(self.segments):
            if t < s.t0 + s.duration:
                seg, idx = s, i
                break
        p, v, a, yaw = seg.sample(t)
        return {"p": p, "v": v, "a": a, "yaw": yaw, "segment": idx, "label": self.labels[idx]}


@dataclass
class Mission:
    name: str
    waypoints: list
    start: tuple = (0.0, 0.0, 0.0)
    cruise_speed: float = 2.0       # m/s default leg speed
    max_acc: float = 1.5            # m/s^2 along-path acceleration
    start_yaw: float = 0.0
    description: str = ""
    land_at_end: bool = True
    takeoff_speed: float = 1.0
    land_speed: float = 0.6
    _traj: Trajectory | None = field(default=None, repr=False)

    def build(self) -> Trajectory:
        """Expand: takeoff -> waypoints / curves (with holds) -> land, into timed segments."""
        segs, labels = [], []
        t = 0.0
        p = np.array(self.start, dtype=float)
        yaw = self.start_yaw
        items = list(self.waypoints)
        if self.land_at_end and items:
            end = items[-1].end if isinstance(items[-1], Curve) else items[-1].pos
            items.append(Waypoint(end[0], end[1], 0.0, speed=self.land_speed))

        def add(seg, label):
            nonlocal t
            segs.append(seg)
            labels.append(label)
            t += seg.duration

        for i, it in enumerate(items):
            if isinstance(it, Curve):
                start = it.start
                if p[2] <= 1e-6 and start[2] > 0:           # vertical take-off first
                    add(_Leg(p, np.array([p[0], p[1], start[2]]), self.takeoff_speed,
                             min(self.max_acc, 1.0), yaw, yaw, t), "takeoff")
                    p = np.array([p[0], p[1], start[2]])
                if np.linalg.norm(start - p) > 1e-3:        # fly to the curve's entry point
                    add(_Leg(p, start, self.cruise_speed, self.max_acc, yaw, yaw, t), f"to {it.name}")
                v = it.speed or self.cruise_speed
                add(_CurveSeg(it.points, v, self.max_acc, it.max_lateral_acc, yaw, t), it.name)
                p = it.end
                if it.hold > 0:
                    add(_Hold(p, yaw, it.hold, t), f"hold after {it.name}")
                continue
            wp = it
            if p[2] <= 1e-6 and wp.z > 0 and np.linalg.norm(wp.pos[:2] - p[:2]) > 1.0:
                # climb vertically first, then transit at cruise speed
                add(_Leg(p, np.array([p[0], p[1], wp.z]), self.takeoff_speed,
                         min(self.max_acc, 1.0), yaw, yaw, t), "takeoff")
                p = np.array([p[0], p[1], wp.z])
            is_takeoff = p[2] <= 1e-6 and wp.z > 0
            is_land = self.land_at_end and i == len(items) - 1
            v = wp.speed or (self.takeoff_speed if is_takeoff else self.cruise_speed)
            a = min(self.max_acc, 1.0) if (is_takeoff or is_land) else self.max_acc
            yaw1 = yaw if wp.yaw is None else wp.yaw
            add(_Leg(p, wp.pos, v, a, yaw, yaw1, t),
                "takeoff" if is_takeoff else "land" if is_land else f"leg->WP{i}")
            p, yaw = wp.pos, yaw1
            if wp.hold > 0:
                add(_Hold(p, yaw, wp.hold, t), f"hold@WP{i}")
        self._traj = Trajectory(segs, labels)
        return self._traj

    @property
    def trajectory(self) -> Trajectory:
        return self._traj or self.build()
