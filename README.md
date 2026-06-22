# Robot Arm Simulator — N-DOF Kinematics, Trajectory & Motion Profiles

A real-time 3D robot arm simulator built with **Python + Pygame + OpenGL**.  
Fully configurable from a JSON file — change link lengths, motor specs, joint limits,  
and joint count without touching any code.  
Includes forward kinematics, inverse kinematics, smooth trajectory planning,  
**5 motion profile types with editable segment percentages**, and live Pos/Vel/Acc graphs.

![status](https://img.shields.io/badge/status-tested-brightgreen)
![python](https://img.shields.io/badge/python-3.9%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

---

## Features

### Core Simulation
- **Fully configurable N-joint arm** — define any number of revolute joints in a JSON config: link length, diameter, mass, and full motor specs (model, rated RPM, gearbox ratio, output RPM, torque, weight, dimensions). Comes with a 3-DOF and a 6-DOF example config.
- **Forward kinematics** — generic Denavit-Hartenberg (DH) implementation, works for any joint count.
- **Inverse kinematics** — damped least-squares (Levenberg-Marquardt) numerical solver, robust near singularities. Converges to the closest reachable point for out-of-workspace targets.
- **Real-time 3D rendering** — orbit/pan/zoom camera, smooth-shaded cylinders and spheres for links/joints, ground grid, world axes, trajectory path preview, target marker.

### Motion Profiles *(new)*
- **5 profile types**: 7-Segment Jerk-Limited, Trapezoidal, S-Curve 5-Segment, Sinusoidal (Cycloidal), Modified Sine
- **Editable segment percentages** — drag sliders to reshape each profile in real time; segments auto-normalise to always sum to 100%
- **Live Pos/Vel/Acc mini-preview** with colour-coded segment shading updates as you edit
- **Instant activation** — selecting a profile or editing sliders immediately activates it; no separate Apply step needed

### Trajectory Planning
- **3 timing modes**: Synchronized (all joints finish together), Time-Optimal (each joint at its own max speed), Manual (pick your own duration)
- **3 profile modes**: Quintic, Linear, or any selected Motion Profile
- Per-joint motor speed limit checking during playback

### Graphs *(new)*
- **3 stacked subgraphs** — Position (°), Velocity (°/s), Acceleration (°/s²)
- **One coloured line per joint** — toggle individual joints on/off
- **Vertical segment boundary markers** matching profile segment colours
- **Hover cursor crosshair** for reading values at any time point
- Auto-updates after every Play

### UI Tabs
| Tab | Purpose |
|-----|---------|
| **Control** | Joint sliders, IK target, trajectory timing & profile selection, live stats |
| **Edit** | Add/remove joints, edit link/motor specs live, save config to JSON |
| **Calc** | Live Jacobian matrix, FK/IK formulas, max EE speed, reach limits, static torque |
| **Motion** | Profile type selector, per-segment % sliders, live waveform preview |
| **Graph** | Full Pos/Vel/Acc graphs for all joints with segment markers |

---

## Install & Run

```bash
# Clone the repo
git clone https://github.com/<your-username>/robot_arm_simulator.git
cd robot_arm_simulator

# Install dependencies
pip install -r requirements.txt

# Run
python main.py
```

**Requirements:** Python 3.9+ · pygame ≥ 2.5 · PyOpenGL ≥ 3.1.6 · numpy ≥ 1.26

> **Note on GLU:** the renderer deliberately avoids `gluPerspective`, `gluLookAt`, and `gluNewQuadric`, implementing equivalent matrix math by hand. Some minimal Python/OpenGL installs are missing `libGLU` even when core OpenGL works — this simulator has zero dependency on it.

---

## Controls

| Input | Action |
|-------|--------|
| Left-drag (3D viewport) | Orbit camera |
| Right-drag | Pan camera |
| Scroll wheel (viewport) | Zoom |
| Scroll wheel (panel) | Scroll panel content |
| **Control / Edit / Calc / Motion / Graph** tabs | Switch panel mode |
| Joint sliders | Manually move each joint (forward kinematics) |
| Lock checkbox | Exclude joint from IK & trajectory motion |
| IK Target X/Y/Z + **Solve IK** | Inverse kinematics to a 3D point |
| **Quintic / Linear / Motion** toggle | Trajectory velocity profile |
| **Synced / Time-Opt / Manual** toggle | Trajectory timing mode |
| Duration slider | Trajectory duration (Manual mode only) |
| **Play** | Animate from current pose to last IK solution |
| **Reset Home** | Return all joints to configured home position |
| **Next Config →** | Cycle through all `configs/*.json` files |
| `R` | Reset to home pose |
| `ESC` | Quit |

### Motion Profile Workflow

```
1. Go to Motion tab
2. Click a profile type  (7-Segment / Trapezoidal / S-Curve 5 / Sinusoidal / Mod. Sine)
3. Drag segment % sliders to reshape  →  live preview updates instantly
4. Go to Control tab  →  "Motion" button is now active
5. Press Play  →  trajectory runs with your exact profile shape
6. Go to Graph tab  →  see Pos/Vel/Acc for every joint
```

### Trajectory Timing Modes

- **Synchronized** *(default)*: all joints follow the same profile, scaled so they all finish at the same instant. The joint needing the longest travel relative to its own motor speed sets the pace — exactly like a real industrial robot controller.
- **Time-Optimal**: each joint moves at its own maximum speed independently. Faster/shorter-travel joints finish first and hold position.
- **Manual**: ignore motor speeds; pick any duration with the slider.

---

## Project Structure

```
robot_arm_simulator/
├── main.py              ← App entry point — 5-tab UI, game loop, camera
├── kinematics.py        ← N-DOF FK/IK, Jacobian, torque/velocity calculations
├── trajectory.py        ← Trajectory planning (Quintic/Linear/Motion profiles)
├── motion_profile.py    ← Motion profile engine (7-Seg, Trap, S-Curve, Sine, ModSine)
├── renderer.py          ← GLU-free OpenGL renderer: cylinders, spheres, camera
├── ui.py                ← 2D UI overlay: sliders, buttons, textboxes, checkboxes
├── requirements.txt
└── configs/
    ├── robot_6dof.json  ← 6-DOF industrial-style articulated arm
    └── robot_3dof.json  ← 3-DOF simple arm
```

Each module has a `if __name__ == "__main__":` self-test:

```bash
python kinematics.py     # FK/IK self-test on both configs
python trajectory.py     # Trajectory profile + motor-speed-limit checks
```

---

## Configuring Your Own Robot

Edit or copy a config file — every joint is a self-contained block:

```json
{
  "name": "shoulder",
  "joint_type": "revolute",
  "dh": { "a": 250, "alpha": 0, "d": 0, "theta_offset": 0 },
  "limits_deg": [-95, 95],
  "home_deg": 0,
  "link_length_mm": 250,
  "link_diameter_mm": 60,
  "mass_kg": 5.6,
  "motor": {
    "model": "NEMA34-style BLDC",
    "rated_rpm": 3000,
    "gearbox_ratio": 120,
    "output_rpm": 25,
    "rated_torque_nm": 60,
    "weight_kg": 2.1
  }
}
```

- **`dh`** — standard Denavit-Hartenberg parameters (`a`, `alpha`, `d` in mm/degrees)
- **`limits_deg`** — min/max joint travel
- **No joint count limit** — `kinematics.py` has no hardcoded assumptions; 1-joint and 12-joint configs work identically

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

## Author

**Akshay Kangude** — Motion Control & Robotics Engineer  
GitHub: [github.com/akshaykangude](https://github.com/akshaykangude)

---

## License

MIT License — see `LICENSE` for details.
