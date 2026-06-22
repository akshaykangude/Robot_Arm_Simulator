"""
trajectory.py
==============
Joint-space trajectory planning between two robot poses.

Profiles (via motion_profile.py):
  - LINEAR     : constant velocity
  - QUINTIC    : 5th-order polynomial (original)
  - 7-SEGMENT  : jerk-limited S-curve with 7 editable time segments
  - TRAPEZOIDAL: 3-segment accel/cruise/decel
  - S-CURVE 5  : 5-segment smooth S-curve
  - SINUSOIDAL : cycloidal
  - MOD. SINE  : modified sine

Author: Akshay
"""

import numpy as np
from motion_profile import (
    ProfileParams, compute_profile,
    ALL_PROFILES, default_7seg,
)


def quintic_scaling(t_norm: np.ndarray) -> np.ndarray:
    t = t_norm
    return 10 * t**3 - 15 * t**4 + 6 * t**5


def linear_scaling(t_norm: np.ndarray) -> np.ndarray:
    return t_norm


def compute_synchronized_duration(q_start, q_end, links, direction_signs=None):
    per_joint = []
    max_time = 0.0
    limiting_idx = -1

    for i, link in enumerate(links):
        travel = abs(q_end[i] - q_start[i])
        max_speed = link["motor"]["output_rpm"] * 6.0
        t_min = (1.875 * travel) / max_speed if max_speed > 0 else 0.0
        per_joint.append({
            "name": link["name"], "travel_deg": travel,
            "max_speed_deg_s": max_speed, "min_time_s": t_min,
            "is_limiting": False,
        })
        if t_min > max_time:
            max_time = t_min
            limiting_idx = i

    if limiting_idx >= 0:
        per_joint[limiting_idx]["is_limiting"] = True

    return max(max_time, 0.1), per_joint


class TimeOptimalTrajectory:
    def __init__(self, q_start, q_end, links):
        self.q_start = np.array(q_start, dtype=float)
        self.q_end   = np.array(q_end,   dtype=float)
        self.links   = links
        self.n       = len(links)

        self.joint_durations = np.zeros(self.n)
        for i, link in enumerate(links):
            travel = abs(self.q_end[i] - self.q_start[i])
            max_speed = link["motor"]["output_rpm"] * 6.0
            self.joint_durations[i] = (1.875 * travel) / max_speed if max_speed > 0 else 0.1
            self.joint_durations[i] = max(self.joint_durations[i], 0.1)

        self.duration_s = float(np.max(self.joint_durations))

    def sample(self, progress_or_time, by_time=False):
        q = np.zeros(self.n)
        if by_time:
            t = progress_or_time
            for i in range(self.n):
                p = np.clip(t / self.joint_durations[i], 0.0, 1.0)
                s = quintic_scaling(np.array([p]))[0]
                q[i] = self.q_start[i] + s * (self.q_end[i] - self.q_start[i])
        else:
            t = progress_or_time * self.duration_s
            return self.sample(t, by_time=True)
        return q


class JointTrajectory:
    """
    Smooth interpolation between two joint configurations.
    profile can be: "quintic", "linear", or any key in motion_profile.ALL_PROFILES
    with an optional ProfileParams object passed as motion_params.
    """

    def __init__(self, q_start, q_end, duration_s=2.0,
                 profile="quintic", steps=200,
                 motion_params: ProfileParams = None):
        self.q_start    = np.array(q_start, dtype=float)
        self.q_end      = np.array(q_end,   dtype=float)
        self.duration_s = duration_s
        self.profile    = profile
        self.steps      = steps
        self.motion_params = motion_params

        self._t = np.linspace(0, 1, steps)

        # ── Compute scaling array s(t) ──────────────────────────────────────
        if profile == "quintic":
            self._s = quintic_scaling(self._t)
            self._mp_result = None
        elif profile == "linear":
            self._s = linear_scaling(self._t)
            self._mp_result = None
        else:
            # Use motion_profile engine — compute for a representative joint
            # with travel = 1 deg and scale later per joint
            params = motion_params if motion_params is not None else \
                     ALL_PROFILES.get(profile, default_7seg)()
            self._mp_result = compute_profile(params,
                                              total_time=duration_s,
                                              total_dist=1.0)
            # Interpolate s(t) as normalised position
            t_dense   = self._mp_result["t"]
            pos_dense = self._mp_result["pos"]   # 0..1
            self._s   = np.interp(self._t * duration_s, t_dense, pos_dense)

        # Precompute the full path: shape (steps, n_joints)
        self.path = np.array([
            self.q_start + s * (self.q_end - self.q_start) for s in self._s
        ])

    def sample(self, progress: float):
        progress = np.clip(progress, 0.0, 1.0)
        if self.profile == "quintic":
            s = quintic_scaling(np.array([progress]))[0]
        elif self.profile == "linear":
            s = progress
        else:
            s = np.interp(progress, self._t, self._s)
        return self.q_start + s * (self.q_end - self.q_start)

    def velocity_profile(self):
        dt = self.duration_s / (self.steps - 1)
        return np.gradient(self.path, dt, axis=0)

    def acceleration_profile(self):
        vel = self.velocity_profile()
        dt  = self.duration_s / (self.steps - 1)
        return np.gradient(vel, dt, axis=0)

    def max_joint_speed_deg_s(self):
        return np.max(np.abs(self.velocity_profile()), axis=0)

    # ── Per-joint motion profile data (for Graph tab) ──────────────────────
    def per_joint_profiles(self):
        """
        Returns a list of dicts, one per joint:
            { "t", "pos", "vel", "acc", "jerk", "name" }
        where pos is in degrees, vel in deg/s, etc.
        All arrays have length = self.steps.
        """
        t_arr = np.linspace(0, self.duration_s, self.steps)
        dt    = self.duration_s / (self.steps - 1)
        results = []
        for j in range(self.path.shape[1]):
            pos  = self.path[:, j]
            vel  = np.gradient(pos, dt)
            acc  = np.gradient(vel, dt)
            jerk = np.gradient(acc, dt)
            results.append({
                "t": t_arr, "pos": pos,
                "vel": vel, "acc": acc, "jerk": jerk,
            })
        return results


class CartesianTrajectory:
    def __init__(self, robot, q_start, target_end_xyz, duration_s=2.0,
                 profile="quintic", steps=120):
        self.robot      = robot
        self.q_start    = np.array(q_start, dtype=float)
        self.duration_s = duration_s
        self.profile    = profile
        self.steps      = steps

        p_start, _ = robot.end_effector_pose(self.q_start)
        self.p_start = p_start
        self.p_end   = np.array(target_end_xyz, dtype=float)

        t = np.linspace(0, 1, steps)
        s = quintic_scaling(t) if profile == "quintic" else t

        self.cartesian_path = np.array([
            self.p_start + si * (self.p_end - self.p_start) for si in s
        ])

        self.joint_path = []
        q_seed = self.q_start.copy()
        self.reach_ok       = True
        self.max_error_mm   = 0.0
        for p in self.cartesian_path:
            q_sol, reached, err, _ = robot.inverse_kinematics(
                p, q_init=q_seed, max_iters=200, tol=0.5, damping=8.0)
            self.joint_path.append(q_sol)
            q_seed = q_sol
            self.max_error_mm = max(self.max_error_mm, err)
            if not reached:
                self.reach_ok = False
        self.joint_path = np.array(self.joint_path)

    def sample_joint(self, step_index: int):
        step_index = int(np.clip(step_index, 0, self.steps - 1))
        return self.joint_path[step_index]


class TrajectoryPlayer:
    def __init__(self, trajectory):
        self.traj      = trajectory
        self.elapsed   = 0.0
        self.playing   = False
        self.finished  = False
        self.current_q = (trajectory.q_start.copy()
                          if hasattr(trajectory, "q_start")
                          else trajectory.joint_path[0])

    def play(self):
        self.playing  = True
        self.finished = False
        self.elapsed  = 0.0

    def pause(self):
        self.playing = False

    def reset(self):
        self.elapsed  = 0.0
        self.playing  = False
        self.finished = False

    def update(self, dt: float):
        if not self.playing or self.finished:
            return self.current_q
        self.elapsed += dt
        progress = self.elapsed / self.traj.duration_s
        if progress >= 1.0:
            progress  = 1.0
            self.playing  = False
            self.finished = True
        if isinstance(self.traj, JointTrajectory):
            self.current_q = self.traj.sample(progress)
        else:
            idx = int(progress * (self.traj.steps - 1))
            self.current_q = self.traj.sample_joint(idx)
        return self.current_q

    @property
    def progress(self):
        if self.traj.duration_s <= 0:
            return 1.0
        return min(1.0, self.elapsed / self.traj.duration_s)
