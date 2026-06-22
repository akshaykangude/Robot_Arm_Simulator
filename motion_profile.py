"""
motion_profile.py
==================
Motion profile engine for the Robot Arm Simulator.

Profiles supported:
  - 7-Segment  (jerk-limited / true S-curve)
  - Trapezoidal (3-segment: accel / cruise / decel)
  - S-Curve 5  (5-segment smooth)
  - Sinusoidal (cycloidal)
  - Modified Sine

Each profile is driven by editable segment time percentages that sum to 100.
compute_profile() returns numpy arrays for position, velocity, acceleration,
and jerk — scaled to real (time, displacement) units by the caller.

Author: Akshay  (motion profile extension)
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List


# ─── Segment definition ──────────────────────────────────────────────────────

@dataclass
class SegmentDef:
    label: str
    pct: float          # percentage of total motion time (0–100), editable
    color: tuple = (0.5, 0.5, 0.5)   # RGB float for graph colouring


# ─── Profile parameter container ─────────────────────────────────────────────

@dataclass
class ProfileParams:
    name: str
    segments: List[SegmentDef]
    n_points: int = 500

    def normalise(self):
        """Clamp negatives and rescale so all percentages sum exactly to 100."""
        for s in self.segments:
            s.pct = max(0.5, s.pct)
        total = sum(s.pct for s in self.segments)
        for s in self.segments:
            s.pct = s.pct * 100.0 / total
        # Float rounding correction on last segment
        diff = 100.0 - sum(s.pct for s in self.segments)
        self.segments[-1].pct += diff

    def fractions(self) -> List[float]:
        self.normalise()
        return [s.pct / 100.0 for s in self.segments]

    def copy(self):
        return ProfileParams(
            name=self.name,
            segments=[SegmentDef(s.label, s.pct, s.color) for s in self.segments],
            n_points=self.n_points,
        )


# ─── Default parameter factories ─────────────────────────────────────────────

def default_7seg() -> ProfileParams:
    return ProfileParams("7-Segment (Jerk-Limited)", [
        SegmentDef("J+ Accel Ramp",   7.5,  (0.98, 0.42, 0.42)),
        SegmentDef("Const Accel",     17.5, (1.00, 0.65, 0.00)),
        SegmentDef("J- Accel End",    7.5,  (1.00, 0.85, 0.00)),
        SegmentDef("Cruise",          36.0, (0.13, 0.77, 0.37)),
        SegmentDef("J- Decel Start",  7.5,  (0.00, 0.74, 0.84)),
        SegmentDef("Const Decel",     17.5, (0.25, 0.32, 0.71)),
        SegmentDef("J+ Decel End",    7.0,  (0.61, 0.15, 0.69)),
    ])

def default_trapezoidal() -> ProfileParams:
    return ProfileParams("Trapezoidal (3-Segment)", [
        SegmentDef("Acceleration",  25.0, (0.98, 0.42, 0.42)),
        SegmentDef("Cruise",        50.0, (0.13, 0.77, 0.37)),
        SegmentDef("Deceleration",  25.0, (0.25, 0.32, 0.71)),
    ])

def default_scurve5() -> ProfileParams:
    return ProfileParams("S-Curve (5-Segment)", [
        SegmentDef("Jerk Up",    15.0, (0.98, 0.42, 0.42)),
        SegmentDef("Accel",      20.0, (1.00, 0.65, 0.00)),
        SegmentDef("Cruise",     30.0, (0.13, 0.77, 0.37)),
        SegmentDef("Decel",      20.0, (0.25, 0.32, 0.71)),
        SegmentDef("Jerk Down",  15.0, (0.61, 0.15, 0.69)),
    ])

def default_sinusoidal() -> ProfileParams:
    return ProfileParams("Sinusoidal (Cycloidal)", [
        SegmentDef("Accel Half", 50.0, (0.98, 0.42, 0.42)),
        SegmentDef("Decel Half", 50.0, (0.25, 0.32, 0.71)),
    ])

def default_modsine() -> ProfileParams:
    return ProfileParams("Modified Sine", [
        SegmentDef("Rise", 50.0, (0.98, 0.42, 0.42)),
        SegmentDef("Fall", 50.0, (0.25, 0.32, 0.71)),
    ])

ALL_PROFILES = {
    "7-Segment":   default_7seg,
    "Trapezoidal": default_trapezoidal,
    "S-Curve 5":   default_scurve5,
    "Sinusoidal":  default_sinusoidal,
    "Mod. Sine":   default_modsine,
}


# ─── Core compute function ────────────────────────────────────────────────────

def compute_profile(params: ProfileParams,
                    total_time: float = 1.0,
                    total_dist: float = 1.0) -> dict:
    """
    Compute position/velocity/acceleration/jerk arrays for a motion profile.

    Returns
    -------
    dict with keys:
        t, pos, vel, acc, jerk  – numpy arrays (length = params.n_points)
        segment_times           – list of float, boundary times in seconds
        fracs                   – list of float, boundary fractions
        params                  – the ProfileParams used
    All arrays are scaled to real [0..total_time] / [0..total_dist] units.
    """
    n = params.n_points
    fracs = params.fractions()
    name  = params.name

    if "7-Segment" in name:
        raw = _compute_7seg(fracs, n)
    elif "Trapezoidal" in name:
        raw = _compute_trapezoidal(fracs, n)
    elif "S-Curve 5" in name:
        raw = _compute_scurve5(fracs, n)
    elif "Sinusoidal" in name:
        raw = _compute_sinusoidal(n)
    elif "Modified Sine" in name:
        raw = _compute_modsine(n)
    else:
        raw = _compute_trapezoidal(fracs, n)

    t_n, pos_n, vel_n, acc_n, jerk_n = (
        raw["t"], raw["pos"], raw["vel"], raw["acc"], raw["jerk"]
    )

    # Scale to real units
    pos_scale  = total_dist / (pos_n[-1] if pos_n[-1] != 0 else 1.0)
    vel_scale  = pos_scale / total_time
    acc_scale  = vel_scale / total_time
    jerk_scale = acc_scale / total_time

    cum = 0.0
    seg_times = []
    for f in fracs:
        cum += f * total_time
        seg_times.append(cum)

    return {
        "t":             t_n * total_time,
        "pos":           pos_n * pos_scale,
        "vel":           vel_n * vel_scale,
        "acc":           acc_n * acc_scale,
        "jerk":          jerk_n * jerk_scale,
        "segment_times": seg_times,
        "fracs":         fracs,
        "params":        params,
    }


# ─── Profile implementations (normalised [0,1] domain) ───────────────────────

def _cumulative(fracs):
    out, s = [0.0], 0.0
    for f in fracs:
        s += f
        out.append(s)
    return out


def _compute_7seg(fracs, n):
    """Jerk pattern: +J  0  -J  0  -J  0  +J"""
    signs  = [+1, 0, -1, 0, -1, 0, +1]
    bounds = _cumulative(fracs)
    t      = np.linspace(0, 1, n)

    jerk = np.zeros(n)
    for i, js in enumerate(signs):
        mask = (t >= bounds[i]) & (t <= bounds[i+1])
        jerk[mask] = float(js)

    dt   = t[1] - t[0]
    acc  = np.cumsum(jerk) * dt
    # Remove residual (numerical integration drift in acc at end)
    acc -= np.linspace(0, acc[-1], n)
    vel  = np.cumsum(acc) * dt
    vel -= np.linspace(0, vel[-1], n)
    pos  = np.cumsum(vel) * dt
    return {"t": t, "pos": pos, "vel": vel, "acc": acc, "jerk": jerk}


def _compute_trapezoidal(fracs, n):
    ta, tc, td = fracs[0], fracs[1], fracs[2]
    t = np.linspace(0, 1, n)

    # Peak velocity so that integral of trapezoid = 1
    denom = ta / 2.0 + tc + td / 2.0
    v_pk  = 1.0 / denom if denom > 0 else 1.0
    a_val = v_pk / ta if ta > 0 else 0.0
    d_val = v_pk / td if td > 0 else 0.0

    t1 = ta
    t2 = ta + tc

    vel = np.where(t <= t1,
                   a_val * t,
          np.where(t <= t2,
                   v_pk,
                   np.clip(v_pk - d_val * (t - t2), 0, None)))
    acc  = np.gradient(vel, t)
    pos  = np.cumsum(vel) * (t[1] - t[0])
    jerk = np.gradient(acc, t)
    return {"t": t, "pos": pos, "vel": vel, "acc": acc, "jerk": jerk}


def _compute_scurve5(fracs, n):
    bounds = _cumulative(fracs)
    t      = np.linspace(0, 1, n)
    acc    = np.zeros(n)

    for i in range(len(fracs)):
        ts, te = bounds[i], bounds[i+1]
        mask   = (t >= ts) & (t < te)
        dt_seg = te - ts
        tau    = (t[mask] - ts) / (dt_seg if dt_seg > 0 else 1.0)
        if   i == 0: acc[mask] =  np.sin(tau * np.pi / 2)
        elif i == 1: acc[mask] =  1.0
        elif i == 2: acc[mask] =  0.0
        elif i == 3: acc[mask] = -1.0
        elif i == 4: acc[mask] = -np.cos(tau * np.pi / 2)

    dt   = t[1] - t[0]
    vel  = np.cumsum(acc) * dt
    vel -= np.linspace(0, vel[-1], n)
    pos  = np.cumsum(vel) * dt
    jerk = np.gradient(acc, t)
    return {"t": t, "pos": pos, "vel": vel, "acc": acc, "jerk": jerk}


def _compute_sinusoidal(n):
    t    = np.linspace(0, 1, n)
    pos  = t - np.sin(2 * np.pi * t) / (2 * np.pi)
    pos /= pos[-1] if pos[-1] != 0 else 1.0
    vel  = np.gradient(pos, t)
    acc  = np.gradient(vel, t)
    jerk = np.gradient(acc, t)
    return {"t": t, "pos": pos, "vel": vel, "acc": acc, "jerk": jerk}


def _compute_modsine(n):
    t    = np.linspace(0, 1, n)
    # Freudenstein modified sine — lower peak acceleration than pure sine
    pos  = t - np.sin(4 * np.pi * t / 3) * (3 / (4 * np.pi))
    pos  = np.clip(pos, 0, None)
    pos /= pos[-1] if pos[-1] != 0 else 1.0
    vel  = np.gradient(pos, t)
    acc  = np.gradient(vel, t)
    jerk = np.gradient(acc, t)
    return {"t": t, "pos": pos, "vel": vel, "acc": acc, "jerk": jerk}
