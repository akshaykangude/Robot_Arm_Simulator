"""
kinematics.py
==============
Generic N-DOF robot arm kinematics using Denavit-Hartenberg (DH) parameters.

Works for ANY number of revolute joints defined in a config file —
no hardcoded joint count anywhere in this module.

Convention: Standard (Classic) DH parameters per joint i:
    a_i      : link length      (mm)
    alpha_i  : link twist       (degrees)
    d_i      : link offset      (mm)
    theta_i  : joint angle      (degrees) = theta_offset + current joint value

Transform from frame i-1 to frame i:

    T_i = Rot_z(theta_i) * Trans_z(d_i) * Trans_x(a_i) * Rot_x(alpha_i)

Author: Akshay
"""

import numpy as np


def dh_transform(a, alpha_deg, d, theta_deg):
    """Build a single 4x4 homogeneous transform from one set of DH params."""
    alpha = np.radians(alpha_deg)
    theta = np.radians(theta_deg)

    ct, st = np.cos(theta), np.sin(theta)
    ca, sa = np.cos(alpha), np.sin(alpha)

    return np.array([
        [ct, -st * ca,  st * sa, a * ct],
        [st,  ct * ca, -ct * sa, a * st],
        [0,   sa,       ca,      d],
        [0,   0,        0,       1],
    ])


class RobotArm:
    """
    Generic N-joint robot arm driven entirely by a config dict.

    config["links"] is a list of N joint/link definitions, each with:
        dh: {a, alpha, d, theta_offset}   (mm, deg, mm, deg)
        limits_deg: [min, max]
        joint_type: "revolute" (prismatic stubbed for future extension)
    """

    def __init__(self, config: dict):
        self.config = config
        self.base = config.get("base", {"x": 0, "y": 0, "z": 0})
        self.links = config["links"]
        self.n = len(self.links)

        # Current joint values (degrees for revolute, mm for prismatic)
        self.q = np.array([link.get("home_deg", 0.0) for link in self.links], dtype=float)

        # Per-joint lock: locked joints are excluded from IK and trajectory
        # motion (their column in the Jacobian is zeroed and IK steps for
        # them are forced to zero), but FK still uses their current value.
        for link in self.links:
            link.setdefault("locked", False)
            link.setdefault("direction", 1)  # +1 or -1, flips motion sign

        # End effector extra offset along the last link's Z axis (mm)
        self.ee_length = config.get("end_effector", {}).get("length_mm", 0.0)

    # ── LIMITS / LOCKING / DIRECTION ─────────────────────────────────────────

    def clamp(self, q: np.ndarray) -> np.ndarray:
        out = q.copy()
        for i, link in enumerate(self.links):
            lo, hi = link["limits_deg"]
            out[i] = np.clip(out[i], lo, hi)
            if link.get("locked", False):
                out[i] = self.q[i]  # locked joints can't move from current value
        return out

    def set_joint(self, i: int, value_deg: float):
        if self.links[i].get("locked", False):
            return  # locked — ignore the request
        lo, hi = self.links[i]["limits_deg"]
        self.q[i] = np.clip(value_deg, lo, hi)

    def set_lock(self, i: int, locked: bool):
        self.links[i]["locked"] = locked

    def is_locked(self, i: int) -> bool:
        return self.links[i].get("locked", False)

    def free_joint_indices(self):
        """Indices of joints that are NOT locked — these are the only ones
        IK and trajectory planning are allowed to move."""
        return [i for i in range(self.n) if not self.links[i].get("locked", False)]

    # ── FORWARD KINEMATICS ─────────────────────────────────────────────────

    def forward_kinematics(self, q=None):
        """
        Compute the transform of every joint frame (and the end effector).

        Returns
        -------
        frames : list[np.ndarray]  — N+2 homogeneous 4x4 transforms:
                 [base, joint_1, joint_2, ..., joint_N, end_effector]
                 All expressed in the WORLD frame.
        """
        if q is None:
            q = self.q

        base_T = np.eye(4)
        base_T[0, 3] = self.base.get("x", 0)
        base_T[1, 3] = self.base.get("y", 0)
        base_T[2, 3] = self.base.get("z", 0)

        frames = [base_T]
        T = base_T.copy()

        for i, link in enumerate(self.links):
            dh = link["dh"]
            direction = link.get("direction", 1)
            theta = dh["theta_offset"] + direction * q[i]
            Ti = dh_transform(dh["a"], dh["alpha"], dh["d"], theta)
            T = T @ Ti
            frames.append(T.copy())

        # End effector: extend along local +Z of the last joint frame
        if self.ee_length:
            ee_local = np.eye(4)
            ee_local[2, 3] = self.ee_length
            T_ee = T @ ee_local
            frames.append(T_ee)
        else:
            frames.append(T.copy())

        return frames

    def end_effector_pose(self, q=None):
        """Return (position[3], rotation_matrix[3x3]) of the end effector."""
        frames = self.forward_kinematics(q)
        T_ee = frames[-1]
        return T_ee[:3, 3].copy(), T_ee[:3, :3].copy()

    # ── JACOBIAN (numerical, robust to any DH config) ────────────────────────

    def jacobian(self, q=None, eps=0.5):
        """
        Numerical Jacobian (finite differences) mapping joint-angle deltas
        (deg) to end-effector linear velocity (mm/unit).

        Returns 3xN matrix (position-only Jacobian — sufficient for
        position-based IK; orientation control can be added later).

        Locked joints get a ZEROED column — this is what makes IK and
        trajectory planning respect joint locks: a zero column means no
        end-effector motion is attributed to that joint, so the solver
        never tries to move it.
        """
        if q is None:
            q = self.q.copy()

        p0, _ = self.end_effector_pose(q)
        J = np.zeros((3, self.n))

        for i in range(self.n):
            if self.links[i].get("locked", False):
                continue  # leave column zeroed
            dq = q.copy()
            dq[i] += eps
            p1, _ = self.end_effector_pose(dq)
            J[:, i] = (p1 - p0) / eps

        return J

    def geometric_jacobian(self, q=None):
        """
        Analytic 6xN GEOMETRIC Jacobian — the standard robotics-textbook
        construction (Siciliano/Spong convention), built directly from the
        joint axes and positions in the FK chain rather than finite
        differences. Far more numerically exact than jacobian() and is
        what the Calculations tab displays.

        For revolute joint i with axis z_{i-1} (the Z axis of frame i-1,
        in world coordinates) and origin o_{i-1}:

            J_v_i = z_{i-1} x (o_n - o_{i-1})      (linear velocity column)
            J_w_i = z_{i-1}                         (angular velocity column)

        where o_n is the end-effector position.

        Returns
        -------
        J : np.ndarray, shape (6, n)
            Rows 0-2: linear velocity Jacobian (mm per rad/s of joint i)
            Rows 3-5: angular velocity Jacobian (rad/s per rad/s of joint i)
        Units note: columns correspond to RADIANS of joint motion (the
        standard robotics convention), not degrees — see jacobian_deg()
        for the degrees version used elsewhere in the app.
        """
        if q is None:
            q = self.q.copy()

        frames = self.forward_kinematics(q)
        # frames[0] = base, frames[1..n] = joint origins, frames[-1] = ee
        o_n = frames[-1][:3, 3]

        J = np.zeros((6, self.n))
        for i in range(self.n):
            T_prev = frames[i]  # frame BEFORE joint i acts, i.e. frame i-1
            z_axis = T_prev[:3, 2]  # local Z axis of frame i-1, in world coords
            o_prev = T_prev[:3, 3]

            direction = self.links[i].get("direction", 1)
            locked = self.links[i].get("locked", False)
            sign = 0.0 if locked else float(direction)

            J[0:3, i] = sign * np.cross(z_axis, o_n - o_prev)
            J[3:6, i] = sign * z_axis

        return J

    def jacobian_deg(self, q=None):
        """geometric_jacobian() converted to per-DEGREE columns (matches
        the degree-based joint angle convention used throughout the UI)."""
        return self.geometric_jacobian(q) * (np.pi / 180.0)

    # ── VELOCITY / ACCELERATION / FORCE-TORQUE ───────────────────────────────

    def end_effector_velocity(self, q, q_dot_deg_s):
        """
        End-effector linear+angular velocity given joint angles (deg) and
        joint angular velocities (deg/s), via the geometric Jacobian:

            [v; w] = J(q) * q_dot

        Returns (linear_velocity_mm_s[3], angular_velocity_rad_s[3]).
        """
        J = self.geometric_jacobian(q)
        q_dot_rad = np.radians(np.array(q_dot_deg_s, dtype=float))
        twist = J @ q_dot_rad
        return twist[0:3], twist[3:6]

    def max_ee_speed_mm_s(self, q=None):
        """
        Maximum achievable end-effector LINEAR speed (mm/s) at the given
        pose, derived from each joint's configured motor max angular speed
        (output_rpm -> deg/s -> rad/s) and the geometric Jacobian.

        Method: for each joint, the EE speed contribution if ONLY that
        joint moved at its max rated speed is |J_v_i| * qdot_i_max. The
        true max combined speed (all joints moving together) is bounded
        by the sum of individual contributions (triangle inequality) and
        is exactly achieved when all joint velocity vectors in Cartesian
        space point the same direction — which is the standard worst-case
        estimate used in industrial robot datasheets ("max TCP speed").
        We report both the sum (upper bound) and the per-joint breakdown
        so the Calculations tab can show the formula transparently.
        """
        if q is None:
            q = self.q
        J = self.geometric_jacobian(q)  # 6xN, columns per RADIAN
        contributions = []
        for i, link in enumerate(self.links):
            if link.get("locked", False):
                contributions.append(0.0)
                continue
            qdot_max_rad_s = np.radians(link["motor"]["output_rpm"] * 6.0)  # rpm->deg/s->rad/s
            Jv_i = J[0:3, i]
            speed_i = np.linalg.norm(Jv_i) * qdot_max_rad_s
            contributions.append(speed_i)
        return sum(contributions), contributions

    def static_joint_torques(self, q=None, ee_force_N=(0, 0, 0), ee_torque_Nm=(0, 0, 0)):
        """
        Static joint torques required to support a given end-effector
        wrench (force + torque), via the Jacobian transpose method:

            tau = J^T * F

        where F = [Fx, Fy, Fz, Tx, Ty, Tz] is the EE wrench in world
        frame (N and N*m), and tau is the resulting torque at each joint
        (N*m). This is the standard static-equilibrium relation used to
        size robot joint motors against payload + gravity.

        UNITS: geometric_jacobian()'s linear-velocity rows are in mm/rad
        (since this simulator works in millimetres everywhere else), but
        tau = J^T @ F only produces correct N*m results if the Jacobian's
        linear rows are in METRES/rad (N * m/rad = N*m/rad, matching
        torque's N*m unit; using mm/rad here would silently inflate every
        torque value by 1000x). We convert just for this calculation.

        Also adds the GRAVITY torque contribution from each link's own
        mass acting at its midpoint (simplified point-mass-at-link-center
        model — sufficient for sizing checks, not a full rigid-body
        dynamics simulation).
        """
        if q is None:
            q = self.q
        J = self.geometric_jacobian(q).copy()
        J[0:3, :] *= 0.001  # mm/rad -> m/rad for the linear velocity rows
        F = np.array(list(ee_force_N) + list(ee_torque_Nm), dtype=float)
        tau_payload = J.T @ F  # N*m per joint, from the external wrench

        # Gravity contribution: each link's weight acts straight down at
        # (approximately) its midpoint; torque about each joint axis is
        # z_axis . (r x F_gravity) where r is the vector from the joint
        # to that link's midpoint, CONVERTED TO METRES (r is computed from
        # frame positions which are in mm; torque = N * m, so r must be m).
        frames = self.forward_kinematics(q)
        g = 9.81
        tau_gravity = np.zeros(self.n)
        for i, link in enumerate(self.links):
            m = link.get("mass_kg", 0.0)
            if m <= 0:
                continue
            p_joint_start = frames[i][:3, 3]
            p_joint_end = frames[i + 1][:3, 3]
            midpoint = (p_joint_start + p_joint_end) / 2.0
            F_gravity = np.array([0, 0, -m * g])
            for j in range(i + 1):  # this link's weight loads every joint at/before it
                if self.links[j].get("locked", False):
                    continue
                T_prev = frames[j]
                z_axis = T_prev[:3, 2]
                o_prev = T_prev[:3, 3]
                r_mm = midpoint - o_prev
                r_m = r_mm * 0.001  # mm -> m
                tau_gravity[j] += np.dot(z_axis, np.cross(r_m, F_gravity))

        return tau_payload + tau_gravity, tau_payload, tau_gravity

    def motor_torque_margin(self, q=None, ee_force_N=(0, 0, 0), ee_torque_Nm=(0, 0, 0)):
        """
        Compare required static torque (payload + gravity) against each
        joint's configured rated_torque_nm. Returns a list of dicts:
        {name, required_nm, rated_nm, margin_pct, overloaded}
        """
        tau_total, tau_payload, tau_gravity = self.static_joint_torques(
            q, ee_force_N, ee_torque_Nm)
        results = []
        for i, link in enumerate(self.links):
            rated = link["motor"]["rated_torque_nm"]
            required = abs(tau_total[i])
            margin = (rated - required) / rated * 100 if rated > 0 else 0
            results.append({
                "name": link["name"],
                "required_nm": required,
                "payload_nm": abs(tau_payload[i]),
                "gravity_nm": abs(tau_gravity[i]),
                "rated_nm": rated,
                "margin_pct": margin,
                "overloaded": required > rated,
            })
        return results

    # ── INVERSE KINEMATICS (damped least squares / Levenberg-Marquardt) ─────

    def inverse_kinematics(self, target_xyz, q_init=None,
                           max_iters=200, tol=0.5, damping=8.0,
                           step_clip_deg=8.0):
        """
        Solve for joint angles that bring the end effector to target_xyz
        (mm, world frame) using damped least-squares (Levenberg-Marquardt
        style), which is numerically stable near singularities — important
        for a fully generic N-joint arm where some configs may be
        ill-conditioned (e.g. near-straight arm).

        Returns
        -------
        q_solution : np.ndarray (degrees) — best found, NOT guaranteed exact
        reached    : bool — True if final error < tol
        error_mm   : float — final position error
        iterations : int

        Note on unreachable targets: if target_xyz lies outside the arm's
        true reachable workspace (accounting for joint limits — which can
        shrink the workspace well below the naive max_reach_mm sum), the
        solver will converge to the CLOSEST reachable point and report
        reached=False with the residual distance in error_mm. This is
        expected, correct behaviour, not a solver failure.
        """
        q = (q_init if q_init is not None else self.q).copy().astype(float)
        target = np.array(target_xyz, dtype=float)

        for it in range(max_iters):
            p, _ = self.end_effector_pose(q)
            err = target - p
            err_norm = np.linalg.norm(err)

            if err_norm < tol:
                return self.clamp(q), True, err_norm, it

            J = self.jacobian(q)

            # Damped least squares: dq = J^T (J J^T + lambda^2 I)^-1 * err
            JJt = J @ J.T
            lam2 = damping ** 2
            try:
                delta = J.T @ np.linalg.solve(JJt + lam2 * np.eye(3), err)
            except np.linalg.LinAlgError:
                delta = J.T @ err * 0.01  # fallback: tiny gradient step

            # Clip step size to avoid wild oscillation in degrees/iteration
            delta = np.clip(delta, -step_clip_deg, step_clip_deg)

            # Defense in depth: zero out any delta on locked joints even
            # though their Jacobian column is already zero (a zero column
            # times a finite damping term can still produce a tiny nonzero
            # delta numerically — make the lock airtight).
            for li in range(self.n):
                if self.links[li].get("locked", False):
                    delta[li] = 0.0

            q_new = self.clamp(q + delta)

            # If clamping didn't change anything meaningful AND we're not
            # improving, we've stalled against joint limits / workspace
            # boundary — stop early rather than burning iterations.
            if np.allclose(q_new, q, atol=1e-4) and it > 5:
                return q_new, False, err_norm, it

            q = q_new

        p, _ = self.end_effector_pose(q)
        final_err = np.linalg.norm(target - p)
        return q, final_err < tol, final_err, max_iters

    def is_reachable(self, target_xyz, samples=3000, seed=0):
        """
        Rough reachability DIAGNOSTIC via random joint-space sampling.

        IMPORTANT CAVEAT: for arms with 5+ DOF, random sampling covers the
        joint space far too sparsely to reliably confirm reachability —
        the curse of dimensionality means most random samples land nowhere
        near any specific target point. A large closest_dist here does NOT
        reliably mean "unreachable"; it often just means sampling missed
        the relevant region. The IK solver's own convergence (reached=True
        in inverse_kinematics) is a far more trustworthy reachability
        signal, since it actively searches toward the target rather than
        sampling blindly.

        Use this method for a rough sanity check / order-of-magnitude
        distance estimate, not as a strict pass/fail gate.

        Returns (closest_dist_mm, sample_count) — caller decides what
        distance threshold is meaningful for their use case.
        """
        rng = np.random.default_rng(seed)
        target = np.array(target_xyz, dtype=float)
        best = np.inf
        for _ in range(samples):
            q = np.array([rng.uniform(lo, hi) for lo, hi in
                         (link["limits_deg"] for link in self.links)])
            p, _ = self.end_effector_pose(q)
            d = np.linalg.norm(p - target)
            if d < best:
                best = d
        return best, samples

    # ── REACH / WORKSPACE ─────────────────────────────────────────────────

    def max_reach_mm(self):
        """Sum of all link 'a' and 'd' DH terms + end effector — rough upper bound."""
        total = 0.0
        for link in self.links:
            dh = link["dh"]
            total += abs(dh["a"]) + abs(dh["d"])
        return total + self.ee_length

    def reach_limits_mm(self, samples=4000, seed=0):
        """
        Estimate MIN and MAX reach (distance from base origin to the
        end-effector) achievable across the current joint limits —
        accounts for locked joints (held at their CURRENT value, not
        swept across their full range) and joint direction signs.

        This is a sampling-based estimate (see is_reachable() caveat on
        sampling sparsity for high-DOF arms) — reliable for min/max
        magnitude bounds even though it's not reliable for testing
        reachability of one specific point.

        Returns (min_reach_mm, max_reach_mm_actual).
        """
        rng = np.random.default_rng(seed)
        base_pos = np.array([self.base.get("x", 0), self.base.get("y", 0), self.base.get("z", 0)])

        free_idx = self.free_joint_indices()
        best_min, best_max = np.inf, 0.0

        for _ in range(samples):
            q = self.q.copy()
            for i in free_idx:
                lo, hi = self.links[i]["limits_deg"]
                q[i] = rng.uniform(lo, hi)
            p, _ = self.end_effector_pose(q)
            d = np.linalg.norm(p - base_pos)
            best_min = min(best_min, d)
            best_max = max(best_max, d)

        # Also explicitly probe the fully-extended / fully-folded poses,
        # which sampling can miss but which are the textbook min/max cases
        # for a planar-ish arm:
        q_ext = self.q.copy()
        q_fold = self.q.copy()
        for i in free_idx:
            lo, hi = self.links[i]["limits_deg"]
            # Heuristic: home_deg closer to 0 -> try both extremes for both
            q_ext[i] = hi if abs(hi) > abs(lo) else lo
        p_ext, _ = self.end_effector_pose(q_ext)
        d_ext = np.linalg.norm(p_ext - base_pos)
        best_max = max(best_max, d_ext)

        if best_min == np.inf:
            best_min = 0.0
        return best_min, best_max

    def total_mass_kg(self):
        mass = sum(link.get("mass_kg", 0) for link in self.links)
        mass += sum(link.get("motor", {}).get("weight_kg", 0) for link in self.links)
        mass += self.config.get("end_effector", {}).get("mass_kg", 0)
        return mass

    # ── CONFIG EDITING (live, in-app) ─────────────────────────────────────

    def update_link_field(self, i: int, field: str, value):
        """
        Update a single field on joint i and keep dependent state in sync.
        Handles nested 'motor.xxx' field paths too (e.g. 'motor.rated_rpm').
        """
        link = self.links[i]
        if field.startswith("motor."):
            sub = field.split(".", 1)[1]
            link["motor"][sub] = value
        elif field.startswith("dh."):
            sub = field.split(".", 1)[1]
            link["dh"][sub] = value
        elif field == "limits_min":
            link["limits_deg"][0] = value
        elif field == "limits_max":
            link["limits_deg"][1] = value
        else:
            link[field] = value

        # If link_length_mm changed, keep the DH 'a' parameter in sync
        # (the simulator's convention puts the visual link length on the
        # 'a' term for most joints — see configs/*.json design notes).
        if field == "link_length_mm":
            link["dh"]["a"] = value

        # Re-clamp current q in case limits shrank below the live value
        self.q = self.clamp(self.q)

    def add_joint(self, after_index: int = None, name: str = None):
        """
        Insert a new revolute joint after the given index (default: at
        the end). The new joint defaults to a short, light link with a
        modest motor so the arm stays controllable immediately — the user
        can then edit it in the Config Editor.
        """
        if after_index is None:
            after_index = self.n - 1

        new_link = {
            "name": name or f"joint_{self.n + 1}",
            "joint_type": "revolute",
            "dh": {"a": 100, "alpha": 0, "d": 0, "theta_offset": 0},
            "limits_deg": [-150, 150],
            "home_deg": 0,
            "link_length_mm": 100,
            "link_diameter_mm": 30,
            "mass_kg": 0.5,
            "direction": 1,
            "locked": False,
            "motor": {
                "model": "NEMA17-style BLDC",
                "rated_rpm": 4000,
                "gearbox_ratio": 50,
                "output_rpm": 80,
                "rated_torque_nm": 8,
                "diameter_mm": 42,
                "length_mm": 48,
                "weight_kg": 0.35,
            },
        }

        insert_at = after_index + 1
        self.links.insert(insert_at, new_link)
        self.n = len(self.links)
        self.q = np.insert(self.q, insert_at, 0.0)
        return insert_at

    def remove_joint(self, index: int):
        """Remove joint at index. Refuses to go below 1 joint."""
        if self.n <= 1:
            return False
        del self.links[index]
        self.n = len(self.links)
        self.q = np.delete(self.q, index)
        return True


# ─── SELF TEST ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import json

    print("=" * 60)
    print("KINEMATICS SELF-TEST")
    print("=" * 60)

    with open("configs/robot_6dof.json") as f:
        cfg = json.load(f)

    arm = RobotArm(cfg)
    print(f"Loaded: {cfg['robot_name']}  ({arm.n} joints)")
    print(f"Max reach: {arm.max_reach_mm():.1f} mm")
    print(f"Total mass: {arm.total_mass_kg():.2f} kg")

    # Home position FK
    p, R = arm.end_effector_pose()
    print(f"\nHome end-effector position: ({p[0]:.1f}, {p[1]:.1f}, {p[2]:.1f}) mm")

    # Move some joints and re-check FK
    arm.set_joint(1, 30)   # shoulder
    arm.set_joint(2, -45)  # elbow
    p2, _ = arm.end_effector_pose()
    print(f"After shoulder=30°, elbow=-45°: ({p2[0]:.1f}, {p2[1]:.1f}, {p2[2]:.1f}) mm")

    # IK test: try to reach a target point
    target = [300, 200, 400]
    q_sol, reached, err, iters = arm.inverse_kinematics(target)
    print(f"\nIK target {target}:")
    print(f"  Reached: {reached}  |  Error: {err:.3f}mm  |  Iterations: {iters}")
    print(f"  Solution (deg): {np.round(q_sol, 1)}")

    p_check, _ = arm.end_effector_pose(q_sol)
    print(f"  Verify FK(solution): ({p_check[0]:.1f}, {p_check[1]:.1f}, {p_check[2]:.1f}) mm")

    # Test with the 3-DOF config too — proves genuine N-joint generality
    print()
    print("=" * 60)
    print("3-DOF CONFIG TEST (generality check)")
    print("=" * 60)
    with open("configs/robot_3dof.json") as f:
        cfg3 = json.load(f)
    arm3 = RobotArm(cfg3)
    print(f"Loaded: {cfg3['robot_name']}  ({arm3.n} joints)")
    p3, _ = arm3.end_effector_pose()
    print(f"Home position: ({p3[0]:.1f}, {p3[1]:.1f}, {p3[2]:.1f}) mm")
    target3 = [400, 100, 200]
    q3, reached3, err3, iters3 = arm3.inverse_kinematics(target3)
    print(f"IK target {target3}: reached={reached3}, error={err3:.3f}mm, iters={iters3}")
