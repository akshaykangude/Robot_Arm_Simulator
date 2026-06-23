# Robot Arm Simulator — N-DOF Kinematics, Trajectory & Motion Profiles  V02

A real-time 3D robot arm simulator built with **Python + Pygame + PyOpenGL**.  
Fully configurable from a JSON file — change link lengths, motor specs, joint limits, DH parameters, and joint count without touching any code.  
Includes forward kinematics, inverse kinematics, smooth trajectory planning, 5 motion profile types, live Pos/Vel/Acc graphs, and a full DH matrix + force/torque analysis panel.

![status](https://img.shields.io/badge/status-tested-brightgreen)
![python](https://img.shields.io/badge/python-3.9%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)
![version](https://img.shields.io/badge/version-V02-orange)

---

## What's New in V02

| Feature | Details |
|---------|---------|
| **Plane Preset (Edit tab)** | Per-joint dropdown cycles XY / XZ(-90°) / XZ(+90°) / YZ / Custom — directly sets `alpha` and live-updates the 3D arm |
| **DH parameter editing** | `a`, `d`, and `alpha` are now directly editable TextBoxes in the Edit tab per joint |
| **"This joint rotates in" label** | Each joint shows the plane it rotates in (derived from previous joint's alpha) |
| **DH Matrix display (Calc tab)** | Full DH parameter table + per-joint 4×4 T_i matrices + cumulative T_0→N |
| **Gravity torque analysis** | `tau = J^T × F_gravity` per joint, with % of rated torque and colour-coded margins |
| **Motor torque margins** | Required vs. rated torque with overload warnings |
| **Force distribution (J^T)** | How EE forces distribute to each joint torque |
| **Fixed base posture** | Base joint `a=0` so the arm rises straight from the mount |

---

## Features

### Core Simulation
- **Fully configurable N-joint arm** — define any number of revolute joints in a JSON config: link length, diameter, mass, DH parameters, and full motor specs (RPM, gearbox ratio, torque, weight). Comes with 3-DOF and 6-DOF example configs.
- **Forward kinematics** — generic Denavit-Hartenberg (DH) implementation, works for any joint count.
- **Inverse kinematics** — damped least-squares (Levenberg-Marquardt) numerical solver, robust near singularities.
- **Real-time 3D rendering** — orbit/pan/zoom camera, smooth-shaded cylinders and spheres, ground grid, world axes, trajectory path preview, target marker.

### Motion Profiles
- **5 profile types**: 7-Segment Jerk-Limited, Trapezoidal, S-Curve 5-Segment, Sinusoidal (Cycloidal), Modified Sine
- **Editable segment percentages** — drag sliders to reshape each profile in real time; segments auto-normalise to always sum to 100%
- **Live Pos/Vel/Acc mini-preview** updates as you edit

### Trajectory Planning
- **3 timing modes**: Synchronized (all joints finish together), Time-Optimal (each joint at its own max speed), Manual (pick your own duration)
- **3 profile modes**: Quintic polynomial, Linear, or any selected Motion Profile

### Calculations (Calc Tab — V02 Expanded)
- Per-joint DH parameter table (a, alpha, d, theta_offset, theta_effective)
- Per-joint 4×4 DH transform matrix T_i
- Cumulative FK chain T_0→N (world-frame EE transform)
- Full 6×N geometric Jacobian
- Gravity torque per joint via `tau = J^T × F`
- Link weight distribution (mass, F_g, midpoint world position)
- Motor torque margins (gravity-only and with payload)
- Force distribution matrix (J^T columns)
- End-effector max TCP speed at rated motor speeds
- Reach limits (min/max mm from base, sampled)
- Singularity check (Jacobian rank, condition number)

### Edit Tab (V02)
- Edit link length, diameter, mass live
- Edit DH parameters: a (link length offset), d (link offset), alpha (link twist)
- **Plane Preset** button — cycles through standard rotation planes and auto-sets alpha
- "This joint rotates in: [plane]" label — shows the current joint's own rotation plane
- Joint direction toggle (Dir: +/−)
- Motor output RPM, rated torque, weight
- Add / Remove joints live
- Save config to JSON

### Graphs
- 3 stacked subgraphs — Position (°), Velocity (°/s), Acceleration (°/s²)
- One coloured line per joint, toggle individual joints on/off
- Vertical segment boundary markers matching profile segment colours
- Hover cursor crosshair for reading values at any time point

---

## Install & Run

```bash
# Clone the repo
git clone https://github.com/akshaykangude/Robot_Arm_Simulator.git
cd Robot_Arm_Simulator

# Install dependencies
pip install pygame numpy PyOpenGL PyOpenGL_accelerate

# Run
python main.py
```

**Requirements:** Python 3.9+ · pygame >= 2.5 · PyOpenGL >= 3.1.6 · numpy >= 1.24

> **Note on GLU:** The renderer deliberately avoids `gluPerspective`, `gluLookAt`, and `gluNewQuadric`, implementing equivalent matrix math by hand. This simulator has zero dependency on `libGLU`.

---

## Controls

| Input | Action |
|-------|--------|
| Left-drag (3D viewport) | Orbit camera |
| Right-drag | Pan camera |
| Scroll wheel (viewport) | Zoom |
| Scroll wheel (panel) | Scroll panel content |
| `R` | Reset all joints to home pose |
| `ESC` | Quit |
| **CONTROL / EDIT / CALC / MOTION / GRAPH** tabs | Switch panel mode |
| Joint sliders | Manually move each joint (forward kinematics) |
| Lock checkbox | Exclude joint from IK & trajectory motion |
| IK Target X/Y/Z + **Solve IK** | Inverse kinematics to a 3D point |
| **Quintic / Linear / Motion** toggle | Trajectory velocity profile |
| **Synced / Time-Opt / Manual** toggle | Trajectory timing mode |
| Duration slider | Trajectory duration (Manual mode only) |
| **Play** | Animate from current pose to last IK solution |
| **Reset Home** | Return all joints to configured home position |
| **Next Config →** | Cycle through all `configs/*.json` files |

---

## Project Structure

```
Robot_Arm_Simulator/
├── main.py              ← App entry point — 5-tab UI, game loop, camera, rendering
├── kinematics.py        ← N-DOF FK/IK, Jacobian, torque/velocity/force calculations
├── trajectory.py        ← Trajectory planning (Quintic / Linear / Motion profiles)
├── motion_profile.py    ← Motion profile engine (7-Seg, Trap, S-Curve, Sine, ModSine)
├── renderer.py          ← GLU-free OpenGL renderer: cylinders, spheres, camera
├── ui.py                ← 2D UI overlay via OpenGL: sliders, buttons, textboxes
├── requirements.txt
├── README.md
├── docs/
│   └── Robot_Arm_Simulator_User_Manual.pdf
└── configs/
    ├── robot_6dof.json  ← 6-DOF industrial-style articulated arm
    └── robot_3dof.json  ← 3-DOF simple arm
```

---

## DH Parameter Convention (Standard / Classic)

```
Joint i: T_i = Rz(theta_i) * Tz(d_i) * Tx(a_i) * Rx(alpha_i)

Where:
  a_i     : link length (mm)         — offset along X_i
  alpha_i : link twist (degrees)     — rotation about X_i  ← SETS NEXT JOINT'S PLANE
  d_i     : link offset (mm)         — offset along Z_{i-1}
  theta_i : joint angle (degrees)    = theta_offset + direction * q_i
```

**Understanding alpha (link twist):**

| alpha value | Effect on next joint's rotation plane |
|-------------|---------------------------------------|
| 0° | Next joint rotates in XY plane (parallel joints) |
| −90° | Next joint rotates in XZ plane (shoulder/elbow style) |
| +90° | Next joint rotates in XZ plane (flipped) |
| 180° | Next joint rotates in YZ plane (roll axis) |

> `alpha_i` of joint `i` controls which plane joint `i+1` rotates in — not joint `i` itself. This is standard DH convention. The Edit tab shows "This joint rotates in: [plane]" for clarity, derived from the previous joint's alpha.

---

## Configuring Your Own Robot

Edit or copy a config file — every joint is a self-contained block:

```json
{
  "name": "J2:shoulder",
  "joint_type": "revolute",
  "dh": { "a": 250, "alpha": -90, "d": 0, "theta_offset": 0 },
  "limits_deg": [-95, 95],
  "home_deg": 0,
  "link_length_mm": 250,
  "link_diameter_mm": 55,
  "mass_kg": 5.6,
  "direction": 1,
  "locked": false,
  "motor": {
    "model": "BLDC-B",
    "rated_rpm": 3000,
    "gearbox_ratio": 120,
    "output_rpm": 25,
    "rated_torque_nm": 60,
    "weight_kg": 2.1
  }
}
```

**Key fields:**
- `dh.a` — link length in mm (horizontal offset along X of current frame)
- `dh.alpha` — link twist in degrees (sets the rotation plane of the **next** joint)
- `dh.d` — link offset in mm (vertical rise along previous Z axis — use for base height)
- `dh.theta_offset` — constant angle offset added to the joint angle
- `direction` — `+1` or `-1` to flip the joint rotation direction
- `limits_deg` — `[min, max]` joint angle limits in degrees
- `home_deg` — starting angle when Reset Home is pressed

**No joint count limit** — `kinematics.py` has no hardcoded assumptions; 1-joint and 12-joint configs work identically.

---

## Motion Profile Types

| Profile | Segments | Characteristic |
|---------|----------|----------------|
| 7-Segment Jerk-Limited | 7 | True S-curve; zero jerk at start/end; lowest vibration |
| Trapezoidal | 3 | Simple accel/cruise/decel; industry standard |
| S-Curve 5-Segment | 5 | Smooth jerk transitions; good balance |
| Sinusoidal (Cycloidal) | 2 | Sinusoidal velocity; very smooth |
| Modified Sine | 2 | Lower peak acceleration than pure sine |

All segment time percentages are editable and normalise automatically.

---

## Workflow: Motion Profile

```
1. Go to MOTION tab
2. Click a profile type (7-Segment / Trapezoidal / S-Curve 5 / Sinusoidal / Mod. Sine)
3. Drag segment % sliders to reshape — live preview updates instantly
4. Go to CONTROL tab — select "Motion" profile button
5. Set IK target → Solve IK → Play
6. Go to GRAPH tab — see Pos/Vel/Acc for every joint
```

---

## Workflow: Editing Joint DH Parameters

```
1. Go to EDIT tab
2. Select joint by clicking J1 / J2 / J3 ... buttons at top
3. Edit DH a(mm), DH d(mm), alpha(deg) fields directly
4. OR click "alpha sets next-joint plane: [preset]" button to cycle presets
5. The 3D arm updates live as you type / click
6. Check "This joint rotates in: [plane]" label to confirm the rotation plane
7. Save Config to File when satisfied
```

---

## Author

**Akshay Kangude** — Motion Control & Robotics Engineer  
GitHub: [github.com/akshaykangude](https://github.com/akshaykangude)

---

## License

MIT License — see `LICENSE` for details.
