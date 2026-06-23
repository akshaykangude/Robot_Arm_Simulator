"""
main.py
========
Robot Arm Simulator — full interactive 3D application.

Tabs (left edge of the side panel):
  CONTROL   — joint sliders, IK target, trajectory playback, joint locks
  EDIT      — add/remove joints, edit link length/diameter/mass/motor
              specs/direction live; save back to a JSON config file
  CALC      — Jacobian matrix, FK/IK formulas with live numbers,
              velocity/torque/force calculations, reach limits, max EE speed
  MOTION    — motion profile selector (7-Seg, Trap, S-Curve, Sinusoidal,
              Mod-Sine) with per-segment % sliders; live mini preview of
              normalised Pos/Vel/Acc waveform
  GRAPH     — full Pos / Vel / Acc graphs for every joint, with coloured
              lines, segment boundary markers, and zoom/pan controls

Controls:
  Left-drag canvas       : orbit camera
  Right-drag canvas      : pan camera
  Scroll (in 3D viewport): zoom
  Sliders                : manually move each joint
  Target X/Y/Z + Solve IK: inverse kinematics
  Play Trajectory         : animate from current pose to last IK solution
  Lock checkbox per joint : exclude that joint from IK/trajectory motion
  R                       : reset to home pose
  ESC                     : quit

Run:
  pip install pygame numpy PyOpenGL PyOpenGL_accelerate matplotlib
  python main.py

Author: Akshay
"""

import os
import sys
import json
import glob
import copy
import threading
import numpy as np
import pygame
from pygame.locals import DOUBLEBUF, OPENGL, RESIZABLE

import renderer
import ui
from kinematics import RobotArm
from trajectory import (JointTrajectory, TrajectoryPlayer,
                        TimeOptimalTrajectory, compute_synchronized_duration)
from motion_profile import (ALL_PROFILES, ProfileParams, SegmentDef,
                             compute_profile, default_7seg)

WIN_W, WIN_H = 1400, 860
PANEL_W = 360
TAB_H   = 36

# Joint colours for graph lines (matches industrial HMI palette)
JOINT_GRAPH_COLORS = [
    (0.35, 0.65, 1.00),   # J1 blue
    (0.13, 0.77, 0.37),   # J2 green
    (0.98, 0.48, 0.45),   # J3 coral
    (1.00, 0.65, 0.00),   # J4 orange
    (0.76, 0.40, 0.98),   # J5 purple
    (0.47, 0.75, 1.00),   # J6 sky
    (0.34, 0.87, 0.54),   # J7 lime
    (1.00, 0.60, 0.60),   # J8 salmon
]


def jc(i):
    return JOINT_GRAPH_COLORS[i % len(JOINT_GRAPH_COLORS)]


class App:
    def __init__(self):
        pygame.init()
        pygame.display.set_caption(
            "Robot Arm Simulator — N-DOF Kinematics, Trajectory & Motion Profiles")
        self.screen = pygame.display.set_mode(
            (WIN_W, WIN_H), DOUBLEBUF | OPENGL | RESIZABLE)
        renderer.init_gl(WIN_W, WIN_H)

        self.font              = pygame.font.SysFont("consolas", 13)
        self.font_bold         = pygame.font.SysFont("consolas", 14, bold=True)
        self.font_small        = pygame.font.SysFont("consolas", 11)
        self.font_mono_formula = pygame.font.SysFont("consolas", 12)
        self.text_cache         = ui.TextCache(self.font)
        self.text_cache_bold    = ui.TextCache(self.font_bold)
        self.text_cache_small   = ui.TextCache(self.font_small)
        self.text_cache_formula = ui.TextCache(self.font_mono_formula)

        self.clock = pygame.time.Clock()

        # ── Config ──
        self.config_files = sorted(glob.glob("configs/*.json"))
        if not self.config_files:
            raise FileNotFoundError("No config files found in configs/")
        self.config_idx = 0
        self.load_config(self.config_files[self.config_idx])

        # ── Camera ──
        self.camera = renderer.Camera(
            target=(0, 0, 2.0), distance=14, yaw=40, pitch=22)
        self.dragging_orbit = False
        self.dragging_pan   = False
        self.last_mouse     = (0, 0)

        # ── IK ──
        self.ik_target        = list(self.arm.end_effector_pose()[0])
        self.last_ik_solution = self.arm.q.copy()
        self.ik_reached       = True
        self.ik_error         = 0.0

        # ── Trajectory ──
        # "quintic" | "linear" | "motion"  ("motion" = use mp_params)
        self.trajectory_profile  = "motion"
        self.trajectory_duration = 2.5
        self.timing_mode         = "synchronized"
        self.player              = None
        self.time_optimal_traj   = None
        self.time_optimal_elapsed = 0.0
        self.time_optimal_playing = False

        # ── Motion profile state ──
        self.mp_profile_key = "7-Segment"
        self.mp_params: ProfileParams = default_7seg()
        self.mp_preview_surf = None     # pygame Surface for mini-preview
        self.mp_preview_dirty = True    # redraw needed

        # ── Graph state ──
        self.graph_data        = []     # list of per-joint dicts
        self.graph_surf        = None   # pygame Surface for graphs
        self.graph_dirty       = True
        self.graph_joint_vis   = []     # bool per joint (show/hide toggle)
        self.graph_view        = "pos"  # "pos" | "vel" | "acc"
        self.graph_zoom        = 1.0
        self.graph_pan_t       = 0.0
        self._graph_hover_x    = -1     # hover cursor time (normalised)

        # ── Tabs ──
        self.tab = "CONTROL"
        self.control_scroll = ui.ScrollPanel(WIN_H - TAB_H - 60)
        self.edit_scroll    = ui.ScrollPanel(WIN_H - TAB_H - 60)
        self.calc_scroll    = ui.ScrollPanel(WIN_H - TAB_H - 60)
        self.motion_scroll  = ui.ScrollPanel(WIN_H - TAB_H - 60)

        self.status_msg      = "Ready. Adjust sliders or solve IK, then Play Trajectory."
        self.save_filename   = "configs/edited_robot.json"
        self._calc_payload_kg = 0.0
        self.sl_payload      = ui.Slider(0, 0, 1, 8, 0.0, 20.0, 0.0,
                                          "Payload (kg)", fmt="{:.1f}")

        self._build_ui()

    # ── CONFIG ───────────────────────────────────────────────────────────────

    def load_config(self, path):
        with open(path) as f:
            cfg = json.load(f)
        self.config     = cfg
        self.arm        = RobotArm(cfg)
        self.config_path = path

    def next_config(self):
        self.config_idx = (self.config_idx + 1) % len(self.config_files)
        self.load_config(self.config_files[self.config_idx])
        self.ik_target        = list(self.arm.end_effector_pose()[0])
        self.player           = None
        self.time_optimal_traj = None
        self._build_ui()
        self.status_msg = f"Loaded {os.path.basename(self.config_path)}"

    # ── UI CONSTRUCTION ───────────────────────────────────────────────────────

    def _build_ui(self):
        self._build_control_ui()
        self._build_edit_ui()
        self._build_motion_ui()
        # graph_joint_vis needs to match joint count
        self.graph_joint_vis = [True] * self.arm.n
        self.graph_dirty     = True

    def _build_control_ui(self):
        x0 = WIN_W - PANEL_W + 16
        y  = 86

        self.joint_sliders = []
        self.joint_locks   = []
        for i, link in enumerate(self.arm.links):
            lo, hi = link["limits_deg"]
            s  = ui.Slider(x0, y, PANEL_W - 130, 8, lo, hi, self.arm.q[i],
                           f"{i+1}. {link['name']}", fmt="{:.0f}°")
            cb = ui.Checkbox(x0 + PANEL_W - 60, y - 2, 14,
                             checked=link.get("locked", False))
            self.joint_sliders.append(s)
            self.joint_locks.append(cb)
            y += 38

        y += 14
        self.ik_label_y = y;  y += 22
        self.tx_x = ui.TextBox(x0,      y, 70, 22, f"{self.ik_target[0]:.0f}")
        self.tx_y = ui.TextBox(x0 + 80, y, 70, 22, f"{self.ik_target[1]:.0f}")
        self.tx_z = ui.TextBox(x0 + 160,y, 70, 22, f"{self.ik_target[2]:.0f}")
        y += 32
        self.btn_solve_ik = ui.Button(x0, y, PANEL_W - 32, 28,
                                       "Solve IK", color=ui.COL_ACCENT);  y += 38

        self.btn_profile     = ui.Button(x0, y, (PANEL_W - 46)//3, 26, "Quintic",
                                          color=ui.COL_GREEN,
                                          active=(self.trajectory_profile == "quintic"))
        self.btn_profile_lin = ui.Button(x0 + (PANEL_W - 46)//3 + 6, y,
                                          (PANEL_W - 46)//3, 26, "Linear",
                                          color=ui.COL_AMBER,
                                          active=(self.trajectory_profile == "linear"))
        self.btn_profile_mp  = ui.Button(x0 + 2*((PANEL_W - 46)//3 + 6), y,
                                          (PANEL_W - 46)//3, 26, "Motion",
                                          color=ui.COL_ACCENT,
                                          active=(self.trajectory_profile == "motion"))
        y += 34

        self.ti_label_y = y;  y += 18
        tw = (PANEL_W - 44)//3
        self.btn_sync     = ui.Button(x0, y, tw, 24, "Synced",
                                       color=ui.COL_ACCENT, active=(self.timing_mode == "synchronized"))
        self.btn_topt     = ui.Button(x0 + tw + 6, y, tw, 24, "Time-Opt",
                                       color=ui.COL_AMBER, active=(self.timing_mode == "time_optimal"))
        self.btn_manual_t = ui.Button(x0 + 2*(tw+6), y, tw, 24, "Manual",
                                       color=ui.COL_GREEN, active=(self.timing_mode == "manual"))
        y += 32
        self.sl_duration = ui.Slider(x0, y + 16, PANEL_W - 90, 8, 0.2, 8.0,
                                      self.trajectory_duration, "Duration (s)", fmt="{:.2f}")
        y += 50
        self.btn_play  = ui.Button(x0, y, (PANEL_W - 38)//2, 30,
                                    "Play", color=ui.COL_GREEN)
        self.btn_reset = ui.Button(x0 + (PANEL_W - 38)//2 + 6, y,
                                    (PANEL_W - 38)//2, 30, "Reset Home", color=ui.COL_RED)
        y += 42
        self.btn_next_config = ui.Button(x0, y, PANEL_W - 32, 26,
                                          "Next Config ->", color=ui.COL_BG_RAISED)
        y += 36
        self._stats_y0 = y;  y += 180
        self.control_content_h = y

    def _build_edit_ui(self):
        x0    = WIN_W - PANEL_W + 16
        y     = 36
        ROW_W = PANEL_W - 32

        self.edit_joint_rows = []
        for i, link in enumerate(self.arm.links):
            card_top = y
            row = {"card_top": card_top, "index": i}
            y += 24
            row["btn_remove"] = ui.Button(x0 + ROW_W - 40, card_top, 40, 20, "Del",
                                           color=ui.COL_RED)
            row["lbl1_y"] = y;  y += 14
            row["tx_length"]   = ui.TextBox(x0,       y, 78, 20, f"{link['link_length_mm']:.0f}")
            row["tx_diameter"] = ui.TextBox(x0 + 86,  y, 68, 20, f"{link['link_diameter_mm']:.0f}")
            row["tx_mass"]     = ui.TextBox(x0 + 162, y, 68, 20, f"{link.get('mass_kg',0):.2f}")
            y += 28
            row["lbl2_y"] = y;  y += 14
            row["tx_lim_lo"] = ui.TextBox(x0,      y, 68, 20, f"{link['limits_deg'][0]:.0f}")
            row["tx_lim_hi"] = ui.TextBox(x0 + 76, y, 68, 20, f"{link['limits_deg'][1]:.0f}")
            row["btn_dir"]   = ui.Button(x0 + 152, y, 78, 20,
                                          "Dir: +" if link.get("direction",1) >= 0 else "Dir: -",
                                          color=ui.COL_BG_RAISED)
            y += 28
            # ── DH PARAMETERS + PLANE PRESET (V02) ──────────────────────────
            # DH alpha_i sets the rotation plane of joint i+1 (next joint).
            # What plane does THIS joint (i) rotate in? -> set by joint (i-1)'s alpha.
            row["lbdh_y"] = y;  y += 14
            row["tx_a"]     = ui.TextBox(x0,       y, 68, 20, f"{link['dh']['a']:.1f}")
            row["tx_d"]     = ui.TextBox(x0 + 76,  y, 68, 20, f"{link['dh']['d']:.1f}")
            row["tx_alpha"] = ui.TextBox(x0 + 152, y, 68, 20, f"{link['dh']['alpha']:.1f}")
            y += 28
            # Show which plane THIS joint rotates in (from previous joint's alpha)
            prev_alpha = self.arm.links[i-1]["dh"]["alpha"] if i > 0 else 0.0
            def _alpha_to_plane(a):
                if abs(a - 0)   < 0.5: return "XY plane (parallel joints)"
                if abs(a + 90)  < 0.5: return "XZ plane (shoulder/elbow)"
                if abs(a - 90)  < 0.5: return "XZ plane (flipped)"
                if abs(a - 180) < 0.5 or abs(a + 180) < 0.5: return "YZ plane (roll)"
                return f"custom (prev alpha={a:.0f}deg)"
            row["this_plane_y"] = y
            row["this_plane"]   = _alpha_to_plane(prev_alpha) if i > 0 else "base frame (Z up)"
            y += 14
            # Plane preset button: sets alpha_i which controls NEXT joint's rotation plane
            PLANE_PRESETS = [
                ("XY plane -> next joint parallel",      0.0),
                ("XZ plane -> next joint shoulder/elbow", -90.0),
                ("XZ plane -> next joint flipped",        90.0),
                ("YZ plane -> next joint roll axis",      180.0),
                ("Custom alpha",                          None),
            ]
            alpha_val = link["dh"]["alpha"]
            pidx = len(PLANE_PRESETS) - 1
            for pi, (_, pv) in enumerate(PLANE_PRESETS[:-1]):
                if pv is not None and abs(alpha_val - pv) < 0.5:
                    pidx = pi; break
            row["plane_presets"] = PLANE_PRESETS
            row["plane_idx"]     = pidx
            row["btn_plane"] = ui.Button(x0, y, ROW_W, 22,
                               f"alpha sets next-joint plane: {PLANE_PRESETS[pidx][0]}",
                               color=ui.COL_BG_RAISED)
            y += 30
            # ── MOTOR ────────────────────────────────────────────────────────
            row["lbl3_y"] = y;  y += 14
            row["tx_rpm"]     = ui.TextBox(x0,       y, 78, 20, f"{link['motor']['output_rpm']:.1f}")
            row["tx_torque"]  = ui.TextBox(x0 + 86,  y, 68, 20, f"{link['motor']['rated_torque_nm']:.1f}")
            row["tx_motor_w"] = ui.TextBox(x0 + 162, y, 68, 20, f"{link['motor']['weight_kg']:.2f}")
            y += 30
            row["card_bottom"] = y;  y += 14
            self.edit_joint_rows.append(row)

        self.edit_add_btn_y = y
        self.btn_add_joint  = ui.Button(x0, y, ROW_W, 26, "+ Add Joint", color=ui.COL_GREEN)
        y += 40
        self.edit_save_label_y = y;  y += 16
        self.tx_save_filename  = ui.TextBox(x0, y, ROW_W, 22,
                                             os.path.basename(self.save_filename))
        y += 30
        self.btn_save_config = ui.Button(x0, y, ROW_W, 28,
                                          "Save Config to File", color=ui.COL_ACCENT)
        y += 44
        self.edit_content_h = y

    def _build_motion_ui(self):
        """Build all motion-profile slider widgets (one per segment)."""
        x0 = WIN_W - PANEL_W + 16
        y  = 60

        # Profile type buttons (one per key)
        self._mp_type_btns = {}
        keys = list(ALL_PROFILES.keys())
        btn_w = (PANEL_W - 32 - (len(keys)-1)*4) // len(keys)
        for i, k in enumerate(keys):
            bx = x0 + i*(btn_w+4)
            btn = ui.Button(bx, y, btn_w, 24, k[:5],
                            color=ui.COL_ACCENT, active=(k == self.mp_profile_key))
            self._mp_type_btns[k] = btn
        y += 34

        # Per-segment sliders
        self._seg_sliders = []
        for seg in self.mp_params.segments:
            sl = ui.Slider(x0, y + 16, PANEL_W - 90, 8,
                           0.5, 90.0, round(seg.pct, 1),
                           seg.label, fmt="{:.1f}%")
            self._seg_sliders.append(sl)
            y += 42

        # Apply button
        y += 8
        self.btn_mp_apply = ui.Button(x0, y, (PANEL_W-38)//2, 28,
                                       "▶ Apply to Trajectory", color=ui.COL_ACCENT)
        self.btn_mp_reset = ui.Button(x0 + (PANEL_W-38)//2 + 6, y,
                                       (PANEL_W-38)//2, 28, "↺ Reset", color=ui.COL_BG_RAISED)
        y += 40

        self._mp_preview_y0 = y      # where the mini-preview starts
        self._mp_preview_h  = 160    # pixel height of the preview area
        y += self._mp_preview_h + 16

        self.motion_content_h = y
        self.mp_preview_dirty = True

    # ── EVENTS ───────────────────────────────────────────────────────────────

    def handle_events(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            if event.type == pygame.VIDEORESIZE:
                global WIN_W, WIN_H
                WIN_W, WIN_H = max(900, event.w), max(600, event.h)
                self.screen = pygame.display.set_mode(
                    (WIN_W, WIN_H), DOUBLEBUF | OPENGL | RESIZABLE)
                renderer.resize_viewport(WIN_W, WIN_H)
                self._build_ui()

            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return False
                if event.key == pygame.K_r:
                    self._reset_home()

            panel_rect = (WIN_W - PANEL_W, TAB_H, PANEL_W, WIN_H - TAB_H)

            # Tab bar clicks
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                mx, my = event.pos
                if mx >= WIN_W - PANEL_W and my < TAB_H:
                    n_tabs = 5
                    tab_w  = PANEL_W // n_tabs
                    idx    = (mx - (WIN_W - PANEL_W)) // tab_w
                    self.tab = ["CONTROL", "EDIT", "CALC", "MOTION", "GRAPH"][min(idx, n_tabs-1)]
                    continue

            # Scroll wheel
            scroll_map = {
                "CONTROL": self.control_scroll,
                "EDIT":    self.edit_scroll,
                "CALC":    self.calc_scroll,
                "MOTION":  self.motion_scroll,
            }
            sp = scroll_map.get(self.tab)
            if sp and sp.handle_scroll(event, panel_rect):
                continue

            ui_consumed = False
            if   self.tab == "CONTROL": ui_consumed = self._handle_control_events(event)
            elif self.tab == "EDIT":    ui_consumed = self._handle_edit_events(event)
            elif self.tab == "CALC":    ui_consumed = self._handle_calc_events(event)
            elif self.tab == "MOTION":  ui_consumed = self._handle_motion_events(event)
            elif self.tab == "GRAPH":   ui_consumed = self._handle_graph_events(event)

            if ui_consumed:
                continue

            # Camera
            if event.type == pygame.MOUSEBUTTONDOWN:
                mx, my = event.pos
                if mx < WIN_W - PANEL_W:
                    if   event.button == 1: self.dragging_orbit = True
                    elif event.button == 3: self.dragging_pan   = True
                    elif event.button == 4: self.camera.zoom(-1.0)
                    elif event.button == 5: self.camera.zoom(1.0)
                self.last_mouse = event.pos
            if event.type == pygame.MOUSEBUTTONUP:
                self.dragging_orbit = False
                self.dragging_pan   = False
            if event.type == pygame.MOUSEMOTION:
                mx, my = event.pos
                dx = mx - self.last_mouse[0]
                dy = my - self.last_mouse[1]
                if self.dragging_orbit: self.camera.orbit(dx*0.4, -dy*0.4)
                if self.dragging_pan:   self.camera.pan(-dx*0.02, dy*0.02)
                self.last_mouse = event.pos

        return True

    def _offset_event(self, event, dy):
        if event.type in (pygame.MOUSEBUTTONDOWN, pygame.MOUSEBUTTONUP, pygame.MOUSEMOTION):
            new_event = pygame.event.Event(event.type, dict(event.__dict__))
            new_event.pos = (event.pos[0], event.pos[1] + dy)
            return new_event
        return event

    # ── CONTROL TAB EVENTS ───────────────────────────────────────────────────

    def _handle_control_events(self, event):
        dy = self.control_scroll.offset - TAB_H
        ev = self._offset_event(event, dy)
        consumed = False

        for i, s in enumerate(self.joint_sliders):
            if s.handle_event(ev):
                consumed = True
                self.arm.set_joint(i, s.value)
                self.player = None
                self.time_optimal_playing = False
        for i, cb in enumerate(self.joint_locks):
            if cb.handle_event(ev):
                consumed = True
                self.arm.set_lock(i, cb.checked)

        if self.tx_x.handle_event(ev): consumed = True
        if self.tx_y.handle_event(ev): consumed = True
        if self.tx_z.handle_event(ev): consumed = True

        if self.btn_solve_ik.handle_event(ev):
            consumed = True; self._solve_ik()
        if self.btn_profile.handle_event(ev):
            consumed = True
            self.trajectory_profile = "quintic"
            self.btn_profile.active     = True
            self.btn_profile_lin.active = False
            self.btn_profile_mp.active  = False
        if self.btn_profile_lin.handle_event(ev):
            consumed = True
            self.trajectory_profile = "linear"
            self.btn_profile_lin.active = True
            self.btn_profile.active     = False
            self.btn_profile_mp.active  = False
        if self.btn_profile_mp.handle_event(ev):
            consumed = True
            self.trajectory_profile = "motion"
            self.btn_profile_mp.active  = True
            self.btn_profile.active     = False
            self.btn_profile_lin.active = False
        if self.btn_sync.handle_event(ev):
            consumed = True; self.timing_mode = "synchronized"; self._sync_timing_buttons()
        if self.btn_topt.handle_event(ev):
            consumed = True; self.timing_mode = "time_optimal"; self._sync_timing_buttons()
        if self.btn_manual_t.handle_event(ev):
            consumed = True; self.timing_mode = "manual"; self._sync_timing_buttons()
        if self.sl_duration.handle_event(ev):
            consumed = True; self.trajectory_duration = self.sl_duration.value
        if self.btn_play.handle_event(ev):
            consumed = True; self._start_trajectory()
        if self.btn_reset.handle_event(ev):
            consumed = True; self._reset_home()
        if self.btn_next_config.handle_event(ev):
            consumed = True; self.next_config()

        return consumed

    def _sync_timing_buttons(self):
        self.btn_sync.active     = (self.timing_mode == "synchronized")
        self.btn_topt.active     = (self.timing_mode == "time_optimal")
        self.btn_manual_t.active = (self.timing_mode == "manual")

    # ── EDIT TAB EVENTS ──────────────────────────────────────────────────────

    def _handle_edit_events(self, event):
        dy = self.edit_scroll.offset - TAB_H
        ev = self._offset_event(event, dy)
        consumed = False

        for row in list(self.edit_joint_rows):
            i = row["index"]
            if i >= self.arm.n:
                continue
            link = self.arm.links[i]

            for field, attr in [
                ("tx_length",   "link_length_mm"),
                ("tx_diameter", "link_diameter_mm"),
                ("tx_mass",     "mass_kg"),
            ]:
                if row[field].handle_event(ev):
                    consumed = True
                    try:
                        self.arm.update_link_field(i, attr, float(row[field].value))
                    except ValueError:
                        pass

            if row["tx_lim_lo"].handle_event(ev):
                consumed = True
                try: self.arm.update_link_field(i, "limits_min", float(row["tx_lim_lo"].value))
                except ValueError: pass
            if row["tx_lim_hi"].handle_event(ev):
                consumed = True
                try: self.arm.update_link_field(i, "limits_max", float(row["tx_lim_hi"].value))
                except ValueError: pass
            if row["btn_dir"].handle_event(ev):
                consumed = True
                new_dir = -1 if link.get("direction", 1) >= 0 else 1
                self.arm.update_link_field(i, "direction", new_dir)
                row["btn_dir"].label = "Dir: +" if new_dir >= 0 else "Dir: -"
            for field, attr in [
                ("tx_rpm",     "motor.output_rpm"),
                ("tx_torque",  "motor.rated_torque_nm"),
                ("tx_motor_w", "motor.weight_kg"),
            ]:
                if row[field].handle_event(ev):
                    consumed = True
                    try: self.arm.update_link_field(i, attr, float(row[field].value))
                    except ValueError: pass
            # DH fields (V02)
            for field, dhkey in [("tx_a","dh.a"),("tx_d","dh.d"),("tx_alpha","dh.alpha")]:
                if row[field].handle_event(ev):
                    consumed = True
                    try: self.arm.update_link_field(i, dhkey, float(row[field].value))
                    except ValueError: pass
            # Plane preset cycle button (V02)
            if row["btn_plane"].handle_event(ev):
                consumed = True
                presets = row["plane_presets"]
                row["plane_idx"] = (row["plane_idx"] + 1) % len(presets)
                lbl, pval = presets[row["plane_idx"]]
                row["btn_plane"].label = f"alpha sets next-joint plane: {lbl}"
                if pval is not None:
                    self.arm.update_link_field(i, "dh.alpha", pval)
                    row["tx_alpha"].value = f"{pval:.1f}"
                    # Update the "this joint rotates in" label for the NEXT joint
                    # by rebuilding the next row's this_plane if it exists
                    for nr in self.edit_joint_rows:
                        if nr["index"] == i + 1:
                            def _a2p(a):
                                if abs(a-0)<0.5:   return "XY plane (parallel joints)"
                                if abs(a+90)<0.5:  return "XZ plane (shoulder/elbow)"
                                if abs(a-90)<0.5:  return "XZ plane (flipped)"
                                if abs(abs(a)-180)<0.5: return "YZ plane (roll)"
                                return f"custom (prev alpha={a:.0f}deg)"
                            nr["this_plane"] = _a2p(pval)

            if row["btn_remove"].handle_event(ev):
                consumed = True
                if self.arm.remove_joint(i):
                    self.status_msg = f"Removed joint {i+1}."
                    self._build_ui()
                else:
                    self.status_msg = "Cannot remove the last remaining joint."
                return consumed

        if self.btn_add_joint.handle_event(ev):
            consumed = True
            self.arm.add_joint()
            self._build_ui()
            self.status_msg = "Joint added."
            return consumed

        if self.tx_save_filename.handle_event(ev): consumed = True
        if self.btn_save_config.handle_event(ev):
            consumed = True; self._save_config()

        return consumed

    # ── CALC TAB EVENTS ──────────────────────────────────────────────────────

    def _handle_calc_events(self, event):
        if self.sl_payload.handle_event(event):
            self._calc_payload_kg = self.sl_payload.value
            return True
        return False

    # ── MOTION TAB EVENTS ────────────────────────────────────────────────────

    def _handle_motion_events(self, event):
        dy = self.motion_scroll.offset - TAB_H
        ev = self._offset_event(event, dy)
        consumed = False

        # Profile type buttons
        for key, btn in self._mp_type_btns.items():
            if btn.handle_event(ev):
                consumed = True
                self.mp_profile_key = key
                self.mp_params = ALL_PROFILES[key]()
                for b in self._mp_type_btns.values():
                    b.active = False
                btn.active = True
                self._build_motion_ui()   # rebuild sliders for new segment count
                self._apply_motion_profile()   # auto-activate motion mode
                return consumed           # layout changed

        # Segment sliders
        for i, sl in enumerate(self._seg_sliders):
            if sl.handle_event(ev):
                consumed = True
                self.mp_params.segments[i].pct = sl.value
                self.mp_params.normalise()
                # Push back normalised values to all other sliders
                for j, s2 in enumerate(self._seg_sliders):
                    if j != i:
                        s2.value = round(self.mp_params.segments[j].pct, 1)
                self._apply_motion_profile()   # auto-activate motion mode

        if self.btn_mp_apply.handle_event(ev):
            consumed = True
            self._apply_motion_profile()

        if self.btn_mp_reset.handle_event(ev):
            consumed = True
            self.mp_params = ALL_PROFILES[self.mp_profile_key]()
            self._build_motion_ui()
            self._apply_motion_profile()

        return consumed

    # ── GRAPH TAB EVENTS ─────────────────────────────────────────────────────

    def _handle_graph_events(self, event):
        px = WIN_W - PANEL_W
        consumed = False

        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            mx, my = event.pos
            if px <= mx <= px + PANEL_W:
                # Joint toggle buttons (row at top of graph tab)
                btn_y = TAB_H + 6
                for i in range(self.arm.n):
                    bx = px + 12 + i * 34
                    if bx <= mx <= bx + 30 and btn_y <= my <= btn_y + 20:
                        self.graph_joint_vis[i] = not self.graph_joint_vis[i]
                        self.graph_dirty = True
                        consumed = True

                # View toggle buttons (pos / vel / acc)
                vy = TAB_H + 32
                for idx, lbl in enumerate(["Pos", "Vel", "Acc"]):
                    bx = px + 12 + idx * 54
                    if bx <= mx <= bx + 48 and vy <= my <= vy + 20:
                        self.graph_view = ["pos", "vel", "acc"][idx]
                        self.graph_dirty = True
                        consumed = True

                # Refresh button
                rbx = px + PANEL_W - 80
                if rbx <= mx <= rbx + 72 and vy <= my <= vy + 20:
                    self._rebuild_graph_data()
                    consumed = True

        # Hover cursor
        if event.type == pygame.MOUSEMOTION:
            mx, my = event.pos
            graph_top = TAB_H + 60
            graph_h   = WIN_H - graph_top - 20
            graph_x   = WIN_W - PANEL_W + 8
            graph_w   = PANEL_W - 16
            if graph_x <= mx <= graph_x + graph_w and graph_top <= my <= graph_top + graph_h:
                self._graph_hover_x = (mx - graph_x) / graph_w
            else:
                self._graph_hover_x = -1

        # Zoom
        if event.type == pygame.MOUSEBUTTONDOWN:
            if event.button == 4: self.graph_zoom = min(5.0, self.graph_zoom * 1.2)
            if event.button == 5: self.graph_zoom = max(1.0, self.graph_zoom / 1.2)
            if event.button in (4, 5):
                self.graph_dirty = True
                consumed = True

        return consumed

    # ── ACTIONS ──────────────────────────────────────────────────────────────

    def _reset_home(self):
        self.arm.q = np.array([link.get("home_deg", 0.0) for link in self.arm.links])
        for i, s in enumerate(self.joint_sliders):
            s.value = self.arm.q[i]
        self.player = None
        self.time_optimal_playing = False
        self.status_msg = "Reset to home pose."

    def _solve_ik(self):
        target = [self.tx_x.get_float(), self.tx_y.get_float(), self.tx_z.get_float()]
        self.ik_target = target
        q_sol, reached, err, iters = self.arm.inverse_kinematics(
            target, q_init=self.arm.q)
        self.last_ik_solution = q_sol
        self.ik_reached = reached
        self.ik_error   = err
        status = "reached" if reached else f"closest approach (residual {err:.1f}mm)"
        self.status_msg = f"IK {status} in {iters} iterations."

    def _save_config(self):
        fname = self.tx_save_filename.value.strip() or "edited_robot.json"
        if not fname.endswith(".json"):
            fname += ".json"
        path = os.path.join("configs", fname) if not fname.startswith("configs/") else fname
        try:
            out_cfg = copy.deepcopy(self.config)
            out_cfg["links"]      = self.arm.links
            out_cfg["robot_name"] = self.config.get("robot_name", "Edited") + " (edited)"
            with open(path, "w") as f:
                json.dump(out_cfg, f, indent=2)
            self.status_msg = f"Saved -> {path}"
            if path not in self.config_files:
                self.config_files = sorted(glob.glob("configs/*.json"))
        except Exception as e:
            self.status_msg = f"Save failed: {e}"

    def _start_trajectory(self):
        q_start = self.arm.q.copy()
        q_end   = self.last_ik_solution.copy()

        # ── Resolve which profile to use ──────────────────────────────────
        # self.trajectory_profile is "quintic" | "linear" | "motion"
        # "motion" means: use whatever is currently selected in the Motion tab
        if self.trajectory_profile == "motion":
            traj_prof  = self.mp_profile_key   # e.g. "7-Segment"
            mp         = self.mp_params         # with all user-edited segment %
            prof_label = self.mp_params.name
        else:
            traj_prof  = self.trajectory_profile   # "quintic" or "linear"
            mp         = None
            prof_label = self.trajectory_profile.capitalize()

        if self.timing_mode == "synchronized":
            duration, _ = compute_synchronized_duration(q_start, q_end, self.arm.links)
            self.trajectory_duration = duration
            self.sl_duration.value   = min(duration, self.sl_duration.vmax)
            traj = JointTrajectory(q_start, q_end, duration_s=duration,
                                   profile=traj_prof, motion_params=mp)
            self.player = TrajectoryPlayer(traj)
            self.player.play()
            self.time_optimal_playing = False
            self.status_msg = f"Playing: {prof_label}  |  {duration:.2f}s  |  Synchronized"

        elif self.timing_mode == "time_optimal":
            self.time_optimal_traj    = TimeOptimalTrajectory(q_start, q_end, self.arm.links)
            self.time_optimal_elapsed = 0.0
            self.time_optimal_playing = True
            self.player = None
            self.status_msg = (f"Time-optimal ({prof_label}): "
                               f"longest={self.time_optimal_traj.duration_s:.2f}s.")

        else:  # manual
            traj = JointTrajectory(q_start, q_end,
                                   duration_s=self.trajectory_duration,
                                   profile=traj_prof, motion_params=mp)
            self.player = TrajectoryPlayer(traj)
            self.player.play()
            self.time_optimal_playing = False
            self.status_msg = (f"Playing: {prof_label}  |  "
                               f"{self.trajectory_duration:.2f}s  |  Manual")

        # Always rebuild graph from the live trajectory
        self._rebuild_graph_data()

    def _apply_motion_profile(self):
        """
        Selecting a profile in the Motion tab immediately activates it.
        Switches the Control tab to 'Motion' mode so Play uses it automatically.
        No separate Apply step needed — this is called on every profile/slider change.
        """
        self.trajectory_profile     = "motion"
        self.btn_profile.active     = False
        self.btn_profile_lin.active = False
        self.btn_profile_mp.active  = True
        self.mp_preview_dirty       = True
        self.status_msg = (f"Profile: {self.mp_params.name}  "
                           f"({len(self.mp_params.segments)} segs)  —  Press Play to run.")

    def _rebuild_graph_data(self):
        """Compute per-joint pos/vel/acc arrays from the active trajectory."""
        if self.player and hasattr(self.player.traj, "per_joint_profiles"):
            self.graph_data  = self.player.traj.per_joint_profiles()
        elif self.time_optimal_traj:
            # Build synthetic profiles for time-optimal
            n   = 200
            tot = self.time_optimal_traj.duration_s
            t   = np.linspace(0, tot, n)
            self.graph_data = []
            for j in range(self.arm.n):
                pos  = np.array([self.time_optimal_traj.sample(ti, by_time=True)[j] for ti in t])
                dt   = tot / (n - 1)
                vel  = np.gradient(pos, dt)
                acc  = np.gradient(vel, dt)
                jerk = np.gradient(acc, dt)
                self.graph_data.append({"t": t, "pos": pos, "vel": vel,
                                        "acc": acc, "jerk": jerk})
        else:
            # Compute from current motion profile params (no trajectory yet)
            self.graph_data = []
            for j in range(self.arm.n):
                travel = abs(self.last_ik_solution[j] - self.arm.q[j])
                res = compute_profile(self.mp_params,
                                      total_time=self.trajectory_duration,
                                      total_dist=max(travel, 0.01))
                self.graph_data.append(res)

        self.graph_dirty = True
        if len(self.graph_joint_vis) != self.arm.n:
            self.graph_joint_vis = [True] * self.arm.n

    # ── UPDATE / RENDER ───────────────────────────────────────────────────────

    def update(self, dt):
        if self.player and self.player.playing:
            q = self.player.update(dt)
            self.arm.q = q
            for i, s in enumerate(self.joint_sliders):
                s.value = q[i]
            if self.player.finished:
                self.status_msg = "Trajectory complete."

        if self.time_optimal_playing and self.time_optimal_traj:
            self.time_optimal_elapsed += dt
            q = self.time_optimal_traj.sample(self.time_optimal_elapsed, by_time=True)
            self.arm.q = q
            for i, s in enumerate(self.joint_sliders):
                s.value = q[i]
            if self.time_optimal_elapsed >= self.time_optimal_traj.duration_s:
                self.time_optimal_playing = False
                self.status_msg = "Time-optimal trajectory complete."

    def render(self):
        renderer.begin_frame(self.camera)
        renderer.draw_ground_grid(size=8, step=1.0)
        renderer.draw_world_axes(length=1.2)

        frames    = self.arm.forward_kinematics()
        diameters = [link["link_diameter_mm"] for link in self.arm.links]
        renderer.draw_robot(frames, self.config["base"], diameters,
                            self.config.get("end_effector", {}).get("length_mm", 0))
        renderer.draw_target_marker(
            self.ik_target,
            color=(0.3, 0.85, 0.4) if self.ik_reached else (0.93, 0.3, 0.3))

        if self.player:
            pts = []
            traj = self.player.traj
            for p in np.linspace(0, 1, 40):
                q_p = traj.sample(p)
                pos, _ = self.arm.end_effector_pose(q_p)
                pts.append(pos)
            renderer.draw_path_polyline(pts, color=(1.0, 0.65, 0.0), width=2.0)
        elif self.time_optimal_traj:
            pts = []
            for t in np.linspace(0, self.time_optimal_traj.duration_s, 40):
                q_p = self.time_optimal_traj.sample(t, by_time=True)
                pos, _ = self.arm.end_effector_pose(q_p)
                pts.append(pos)
            renderer.draw_path_polyline(pts, color=(1.0, 0.45, 0.85), width=2.0)

        self._render_ui()
        pygame.display.flip()

    # ── UI RENDERING ─────────────────────────────────────────────────────────

    def _render_ui(self):
        ui.begin_2d(WIN_W, WIN_H)
        px = WIN_W - PANEL_W

        ui.draw_rect(px, 0, PANEL_W, WIN_H, ui.COL_BG_PANEL, alpha=0.97)
        ui.draw_line(px, 0, px, WIN_H, ui.COL_LINE, width=1.5)

        self._render_tab_bar(px)

        if   self.tab == "CONTROL": self._render_control_tab(px)
        elif self.tab == "EDIT":    self._render_edit_tab(px)
        elif self.tab == "CALC":    self._render_calc_tab(px)
        elif self.tab == "MOTION":  self._render_motion_tab(px)
        elif self.tab == "GRAPH":   self._render_graph_tab(px)

        # Viewport hint
        ui.draw_rect(8, 8, 340, 22, ui.COL_BG_PANEL, alpha=0.7)
        ui.draw_text(self.text_cache_small,
                     "L-drag: orbit   R-drag: pan   Scroll: zoom   R: reset",
                     14, 12, ui.COL_TEXT_DIM)
        self._render_viewport_readout()
        ui.end_2d()

    def _render_tab_bar(self, px):
        n_tabs = 5
        tab_w  = PANEL_W // n_tabs
        tabs   = [("CONTROL","Ctrl"), ("EDIT","Edit"),
                  ("CALC","Calc"),    ("MOTION","Motion"), ("GRAPH","Graph")]
        for i, (key, label) in enumerate(tabs):
            tx     = px + i * tab_w
            active = (self.tab == key)
            ui.draw_rect(tx, 0, tab_w, TAB_H,
                         ui.COL_BG_RAISED if active else ui.COL_BG_PANEL)
            col = ui.COL_ACCENT if active else ui.COL_TEXT_DIM
            _, tw, _ = self.text_cache_small.get_texture(label, col)
            ui.draw_text(self.text_cache_small, label,
                         tx + (tab_w - tw) / 2, 12, col)
            if active:
                ui.draw_rect(tx, TAB_H - 2, tab_w, 2, ui.COL_ACCENT)
            if i > 0:
                ui.draw_line(tx, 4, tx, TAB_H - 4, ui.COL_LINE)
        ui.draw_line(px, TAB_H, px + PANEL_W, TAB_H, ui.COL_LINE, width=1.5)

    # ── CONTROL TAB RENDER ───────────────────────────────────────────────────

    def _render_control_tab(self, px):
        self.control_scroll.clamp(self.control_content_h)
        dy = TAB_H - self.control_scroll.offset

        clip_top, clip_h = TAB_H, WIN_H - TAB_H - 56
        self._begin_clip(px, clip_top, PANEL_W, clip_h)

        ui.draw_text(self.text_cache_bold, self.config["robot_name"],
                     px + 16, dy + 8, ui.COL_TEXT)
        ui.draw_text(self.text_cache_small,
                     f"{self.arm.n} joints  |  {os.path.basename(self.config_path)}",
                     px + 16, dy + 28, ui.COL_TEXT_DIM)
        ui.draw_text(self.text_cache_small, "JOINT ANGLES  (check = locked)",
                     px + 16, dy + 50, ui.COL_TEXT_DIM)

        self._draw_offset_widgets(self.joint_sliders, dy, self.text_cache_small)
        self._draw_offset_widgets(self.joint_locks,   dy, self.text_cache_small)

        ik_y = dy + self.ik_label_y
        ui.draw_text(self.text_cache_small, "IK TARGET (mm)", px + 16, ik_y, ui.COL_TEXT_DIM)
        self._draw_offset_widgets([self.tx_x, self.tx_y, self.tx_z], dy, self.text_cache_small)
        self._draw_offset_widgets([self.btn_solve_ik], dy, self.text_cache)

        ui.draw_text(self.text_cache_small, "TRAJECTORY PROFILE",
                     px + 16, dy + self.btn_profile.y - 16, ui.COL_TEXT_DIM)
        self._draw_offset_widgets([self.btn_profile, self.btn_profile_lin, self.btn_profile_mp],
                                   dy, self.text_cache_small)

        ui.draw_text(self.text_cache_small, "TIMING MODE",
                     px + 16, dy + self.ti_label_y, ui.COL_TEXT_DIM)
        self._draw_offset_widgets([self.btn_sync, self.btn_topt, self.btn_manual_t],
                                   dy, self.text_cache_small)

        sl_d     = self.sl_duration
        disabled = (self.timing_mode != "manual")
        self._draw_offset_widgets([sl_d], dy, self.text_cache_small)
        if disabled:
            ui.draw_rect(px + 14, dy + sl_d.y - 4,
                         PANEL_W - 28, 36, (0.05, 0.06, 0.09), alpha=0.55)

        self._draw_offset_widgets([self.btn_play, self.btn_reset], dy, self.text_cache)
        self._draw_offset_widgets([self.btn_next_config],          dy, self.text_cache_small)

        # Live stats
        y = dy + self._stats_y0
        ee_pos, _     = self.arm.end_effector_pose()
        max_speed, _  = self.arm.max_ee_speed_mm_s()
        min_r, max_r  = self.arm.reach_limits_mm(samples=600)
        active_prof = self.mp_params.name if self.trajectory_profile == "motion" else self.trajectory_profile.capitalize()
        stats = [
            ("End effector",  f"({ee_pos[0]:.0f}, {ee_pos[1]:.0f}, {ee_pos[2]:.0f}) mm"),
            ("Reach (min-max)", f"{min_r:.0f} - {max_r:.0f} mm"),
            ("Max EE speed",   f"{max_speed/1000:.2f} m/s"),
            ("Total mass",     f"{self.arm.total_mass_kg():.2f} kg"),
            ("IK error",       f"{self.ik_error:.2f} mm" if self.ik_error else "-"),
            ("Active profile", active_prof[:26]),
        ]
        ui.draw_text(self.text_cache_small, "LIVE STATS", px + 16, y, ui.COL_TEXT_DIM)
        y += 18
        for k, v in stats:
            ui.draw_text(self.text_cache_small, k,  px + 16,  y, ui.COL_TEXT_DIM)
            ui.draw_text(self.text_cache_small, v,  px + 150, y, ui.COL_TEXT)
            y += 16

        if (self.player and self.player.playing) or self.time_optimal_playing:
            y += 6
            ui.draw_text(self.text_cache_small, "MOTOR LOAD (live)", px+16, y, ui.COL_TEXT_DIM)
            y += 16
            cur_speeds = self._current_joint_speeds()
            for i, link in enumerate(self.arm.links):
                motor_max = link["motor"]["output_rpm"] * 6
                frac      = min(1.0, abs(cur_speeds[i]) / max(1, motor_max))
                bar_col   = ui.COL_GREEN if frac < 0.8 else ui.COL_RED
                ui.draw_rect(px + 16, y, 140, 6, ui.COL_BG_RAISED)
                ui.draw_rect(px + 16, y, 140 * frac, 6, bar_col)
                y += 12

        self._end_clip()
        self._draw_status_bar(px)

    def _current_joint_speeds(self):
        if self.player and self.player.playing:
            vel = np.abs(self.player.traj.velocity_profile())
            idx = min(int(self.player.progress * (self.player.traj.steps - 1)),
                      self.player.traj.steps - 1)
            return vel[idx] if idx < len(vel) else np.zeros(self.arm.n)
        if self.time_optimal_playing and self.time_optimal_traj:
            t  = self.time_optimal_elapsed
            dt = 0.02
            q0 = self.time_optimal_traj.sample(max(0, t - dt), by_time=True)
            q1 = self.time_optimal_traj.sample(t, by_time=True)
            return np.abs((q1 - q0) / dt)
        return np.zeros(self.arm.n)

    # ── EDIT TAB RENDER ──────────────────────────────────────────────────────

    def _render_edit_tab(self, px):
        self.edit_scroll.clamp(self.edit_content_h)
        dy = TAB_H - self.edit_scroll.offset

        clip_top, clip_h = TAB_H, WIN_H - TAB_H - 56
        self._begin_clip(px, clip_top, PANEL_W, clip_h)

        ui.draw_text(self.text_cache_small,
                     "Edit link/motor specs. Changes apply live.",
                     px + 16, dy + 12, ui.COL_TEXT_DIM)

        for row in self.edit_joint_rows:
            i = row["index"]
            if i >= self.arm.n:
                continue
            link = self.arm.links[i]
            card_top    = dy + row["card_top"]
            card_bottom = dy + row["card_bottom"]
            ui.draw_rect(px + 8, card_top - 4, PANEL_W - 16,
                         card_bottom - card_top + 4, ui.COL_BG_RAISED, alpha=0.45)
            ui.draw_text(self.text_cache_bold, f"{i+1}. {link['name']}",
                         px + 16, card_top, ui.COL_ACCENT)
            self._draw_offset_widgets([row["btn_remove"]], dy, self.text_cache_small)

            ui.draw_text(self.text_cache_small, "length(mm)   diam(mm)   mass(kg)",
                         px + 16, dy + row["lbl1_y"], ui.COL_TEXT_DIM)
            self._draw_offset_widgets(
                [row["tx_length"], row["tx_diameter"], row["tx_mass"]], dy, self.text_cache_small)

            ui.draw_text(self.text_cache_small, "limit min      limit max    direction",
                         px + 16, dy + row["lbl2_y"], ui.COL_TEXT_DIM)
            self._draw_offset_widgets(
                [row["tx_lim_lo"], row["tx_lim_hi"], row["btn_dir"]], dy, self.text_cache_small)

            # DH params + plane preset (V02)
            ui.draw_text(self.text_cache_small, "DH a(mm)       DH d(mm)     alpha(deg)",
                         px + 16, dy + row["lbdh_y"], ui.COL_TEXT_DIM)
            self._draw_offset_widgets(
                [row["tx_a"], row["tx_d"], row["tx_alpha"]], dy, self.text_cache_small)
            # Show what plane THIS joint rotates in (from prev joint's alpha)
            this_plane_y = dy + row["this_plane_y"]
            ui.draw_text(self.text_cache_small,
                         f"  This joint rotates in: {row['this_plane']}",
                         px + 16, this_plane_y, ui.COL_GREEN)
            # Plane preset button sets alpha -> controls NEXT joint's plane
            self._draw_offset_widgets([row["btn_plane"]], dy, self.text_cache_small)

            ui.draw_text(self.text_cache_small, "out RPM      torque(Nm)   weight(kg)",
                         px + 16, dy + row["lbl3_y"], ui.COL_TEXT_DIM)
            self._draw_offset_widgets(
                [row["tx_rpm"], row["tx_torque"], row["tx_motor_w"]], dy, self.text_cache_small)

        self._draw_offset_widgets([self.btn_add_joint], dy, self.text_cache)
        ui.draw_text(self.text_cache_small, "Save as (inside configs/):",
                     px + 16, dy + self.edit_save_label_y, ui.COL_TEXT_DIM)
        self._draw_offset_widgets([self.tx_save_filename], dy, self.text_cache_small)
        self._draw_offset_widgets([self.btn_save_config],  dy, self.text_cache)

        self._end_clip()
        self._draw_status_bar(px)

    # ── CALC TAB RENDER ──────────────────────────────────────────────────────

    def _render_calc_tab(self, px):
        n = self.arm.n
        content_h = 380 + n * 18 + 420
        self.calc_scroll.clamp(content_h)
        dy = TAB_H - self.calc_scroll.offset

        clip_top, clip_h = TAB_H, WIN_H - TAB_H - 20
        self._begin_clip(px, clip_top, PANEL_W, clip_h)

        y  = dy + 12
        fc = self.text_cache_formula
        sc = self.text_cache_small

        def line(text, color=ui.COL_TEXT, font=None, indent=0):
            nonlocal y
            cache = font or sc
            ui.draw_text(cache, text, px + 16 + indent, y, color)
            y += 15

        def header(text):
            nonlocal y
            y += 6
            ui.draw_line(px + 10, y, px + PANEL_W - 10, y, ui.COL_LINE)
            y += 6
            line(text, ui.COL_ACCENT, sc)
            y += 4

        header("FORWARD KINEMATICS")
        line("T_i = Rz(th_i) Tz(d_i) Tx(a_i) Rx(al_i)", ui.COL_TEXT_DIM, fc)
        line("EE = T_base * T_1 * T_2 * ... * T_n", ui.COL_TEXT_DIM, fc)
        ee_pos, _ = self.arm.end_effector_pose()
        line(f"Current EE = ({ee_pos[0]:.1f}, {ee_pos[1]:.1f}, {ee_pos[2]:.1f}) mm")

        header("INVERSE KINEMATICS (damped least squares)")
        line("dq = J^T (J J^T + lam^2 I)^-1 * (target - EE)", ui.COL_TEXT_DIM, fc)
        line(f"Last: err={self.ik_error:.3f}mm  reached={self.ik_reached}")

        header(f"GEOMETRIC JACOBIAN  J (6 x {n})")
        line("col_i = [ z_(i-1) x (EE - o_(i-1)) ; z_(i-1) ]", ui.COL_TEXT_DIM, fc)
        J = self.arm.geometric_jacobian()
        labels = ["vx", "vy", "vz", "wx", "wy", "wz"]
        col_w  = min(46, (PANEL_W - 60) // max(1, n))
        hx     = px + 50
        for i in range(n):
            ui.draw_text(fc, f"J{i+1}", hx + i * col_w, y, ui.COL_TEXT_DIM)
        y += 14
        for r in range(6):
            ui.draw_text(fc, labels[r], px + 16, y, ui.COL_TEXT_DIM)
            for c in range(n):
                val = J[r, c]
                txt = f"{val:6.1f}" if r < 3 else f"{val:6.3f}"
                ui.draw_text(fc, txt, hx + c * col_w, y, ui.COL_TEXT)
            y += 14
        y += 4

        header("MAX END-EFFECTOR SPEED")
        max_speed, contributions = self.arm.max_ee_speed_mm_s()
        line(f"v_max = {max_speed:.1f} mm/s = {max_speed/1000:.3f} m/s", ui.COL_GREEN)
        for i, link in enumerate(self.arm.links):
            line(f"  {link['name']}: {contributions[i]:.0f} mm/s", ui.COL_TEXT_DIM, indent=4)

        header("REACH LIMITS")
        min_r, max_r = self.arm.reach_limits_mm(samples=1500)
        line(f"Min reach: {min_r:.1f} mm")
        line(f"Max reach: {max_r:.1f} mm")

        header("STATIC TORQUE (tau = J^T F)")
        y += 18
        self.sl_payload.x = px + 16
        self.sl_payload.y = y
        self.sl_payload.w = PANEL_W - 90
        self.sl_payload.draw(sc)
        y += 26
        F       = (0, 0, -self._calc_payload_kg * 9.81)
        results = self.arm.motor_torque_margin(ee_force_N=F)
        for r in results:
            col = ui.COL_RED if r["overloaded"] else ui.COL_GREEN
            line(f"  {r['name']}: {r['required_nm']:.2f}/{r['rated_nm']:.1f} Nm"
                 f" ({r['margin_pct']:+.0f}%)", col, indent=4)

        header("VELOCITY / ACCEL (if playing)")
        if self.player and self.player.playing:
            vel = self.player.traj.velocity_profile()
            idx = min(int(self.player.progress * (self.player.traj.steps - 1)),
                      self.player.traj.steps - 1)
            v_now = vel[idx] if idx < len(vel) else np.zeros(n)
            ee_v, ee_w = self.arm.end_effector_velocity(self.arm.q, v_now)
            line(f"EE linear:  {np.linalg.norm(ee_v):.1f} mm/s")
            line(f"EE angular: {np.linalg.norm(ee_w):.3f} rad/s")
        else:
            line("(no trajectory playing)", ui.COL_TEXT_DIM)

        # ── V02 ADDITIONS ────────────────────────────────────────────────────
        # NOTE: line() signature = line(text, color=COL_TEXT, font=None, indent=0)
        #       font must be passed as keyword arg when using indent too.
        from kinematics import dh_transform
        frames = self.arm.forward_kinematics()

        header("DH PARAMETER TABLE")
        line("#   a(mm)  alpha(d)  d(mm)  th_off  th_eff", ui.COL_TEXT_DIM)
        for i, lk in enumerate(self.arm.links):
            dh = lk["dh"]; ds = lk.get("direction", 1)
            th = dh["theta_offset"] + ds * self.arm.q[i]
            line(f"{i+1}  {dh['a']:6.1f}  {dh['alpha']:7.1f}  {dh['d']:6.1f}"
                 f"  {dh['theta_offset']:5.1f}  {th:6.2f}", ui.COL_TEXT, fc)

        header("PER-JOINT T_i  (4x4 DH transforms)")
        line("T = Rz(th) Tz(d) Tx(a) Rx(alpha)   [n o a p]", ui.COL_TEXT_DIM)
        for i, lk in enumerate(self.arm.links):
            dh = lk["dh"]; ds = lk.get("direction", 1)
            th = dh["theta_offset"] + ds * self.arm.q[i]
            Ti = dh_transform(dh["a"], dh["alpha"], dh["d"], th)
            # Joint origin in world frame = frames[i+1] origin
            orig = frames[i+1][:3, 3]
            line(f"T{i+1} {lk['name']}  origin=({orig[0]:.0f},{orig[1]:.0f},{orig[2]:.0f})mm",
                 ui.COL_ACCENT, fc)
            for r in range(4):
                parts = "  ".join(f"{Ti[r,c]:7.3f}" for c in range(4))
                line(parts, ui.COL_TEXT, fc, indent=4)
            y += 4

        header("CUMULATIVE EE TRANSFORM  T_0->N")
        T_ee = frames[-1]
        line("T_0->N = T1 * T2 * ... * TN  (world-frame EE)", ui.COL_TEXT_DIM)
        for r in range(4):
            parts = "  ".join(f"{T_ee[r,c]:7.3f}" for c in range(4))
            line(parts, ui.COL_TEXT, fc, indent=4)
        line(f"EE origin: ({T_ee[0,3]:.2f}, {T_ee[1,3]:.2f}, {T_ee[2,3]:.2f}) mm",
             ui.COL_GREEN, fc)

        header("GRAVITY TORQUE  tau = J^T * F_gravity")
        line("tau_g = J^T * [0, 0, -mg]  per joint axis", ui.COL_TEXT_DIM)
        tau_tot, tau_pay, tau_grav = self.arm.static_joint_torques(
            self.arm.q, ee_force_N=(0, 0, 0), ee_torque_Nm=(0, 0, 0))
        g = 9.81
        for i, lk in enumerate(self.arm.links):
            m = lk.get("mass_kg", 0)
            Fg = m * g
            # Link midpoint in world frame
            p0 = frames[i][:3, 3]; p1 = frames[i+1][:3, 3]
            mid = (p0 + p1) / 2
            rated = lk["motor"]["rated_torque_nm"]
            pct   = abs(tau_grav[i]) / max(rated, 1e-6) * 100
            col   = ui.COL_RED if pct > 80 else (ui.COL_AMBER if pct > 60 else ui.COL_GREEN)
            line(f"{lk['name']}:  m={m:.2f}kg  Fg={Fg:.1f}N", ui.COL_TEXT_DIM, fc)
            line(f"  mid=({mid[0]:.0f},{mid[1]:.0f},{mid[2]:.0f})mm"
                 f"  tau_g={tau_grav[i]:+.3f}Nm  load={pct:.0f}%", col, fc)

        header("MOTOR TORQUE MARGINS  (gravity-only)")
        line("margin=(rated-required)/rated x 100%", ui.COL_TEXT_DIM)
        margins = self.arm.motor_torque_margin(ee_force_N=(0, 0, 0))
        for r in margins:
            col = ui.COL_RED if r["overloaded"] else (
                  ui.COL_AMBER if r["margin_pct"] < 20 else ui.COL_GREEN)
            tag = " OVERLOAD" if r["overloaded"] else ""
            line(f"  {r['name']}: req={r['required_nm']:.2f} "
                 f"rated={r['rated_nm']:.1f}Nm  {r['margin_pct']:+.0f}%{tag}", col, fc)

        header("FORCE DISTRIBUTION  J^T  [Fx Fy Fz Tx Ty Tz]")
        line("J^T row i = how EE forces load joint i", ui.COL_TEXT_DIM)
        JT = J.T   # shape (n, 6)
        for i, lk in enumerate(self.arm.links):
            row_str = " ".join(f"{JT[i,c]:6.2f}" for c in range(6))
            line(f"J{i+1}^T: {row_str}", ui.COL_TEXT, fc)
        line("        [Fx    Fy    Fz    Tx    Ty    Tz]", ui.COL_TEXT_DIM, fc)
        # ─────────────────────────────────────────────────────────────────────

        # Grow content height dynamically
        self.calc_scroll.clamp(y - dy + 40)

        self._end_clip()
        self._draw_status_bar(px)

    # ── MOTION TAB RENDER ────────────────────────────────────────────────────

    def _render_motion_tab(self, px):
        self.motion_scroll.clamp(self.motion_content_h)
        dy = TAB_H - self.motion_scroll.offset

        clip_top, clip_h = TAB_H, WIN_H - TAB_H - 56
        self._begin_clip(px, clip_top, PANEL_W, clip_h)

        # Header
        ui.draw_text(self.text_cache_bold, "MOTION PROFILE EDITOR",
                     px + 16, dy + 12, ui.COL_ACCENT)
        ui.draw_text(self.text_cache_small,
                     "Edit segment % then Apply to trajectory.",
                     px + 16, dy + 28, ui.COL_TEXT_DIM)

        # Profile type buttons
        for key, btn in self._mp_type_btns.items():
            self._draw_offset_widgets([btn], dy, self.text_cache_small)

        # Segment sliders with colour swatches
        for i, (sl, seg) in enumerate(zip(self._seg_sliders,
                                           self.mp_params.segments)):
            # Colour swatch box left of slider
            sx = sl.x - 12
            sy = sl.y + dy - 2
            r, g, b = seg.color
            ui.draw_rect(sx - 8, sy, 6, 10, (r, g, b))
            self._draw_offset_widgets([sl], dy, self.text_cache_small)

        # Sum indicator
        total = sum(s.pct for s in self.mp_params.segments)
        sum_col = ui.COL_GREEN if abs(total - 100) < 0.1 else ui.COL_AMBER
        sum_y   = dy + (self._seg_sliders[-1].y + 24 if self._seg_sliders else 200)
        ui.draw_text(self.text_cache_small,
                     f"Sum: {total:.1f}%  (must = 100%)", px + 16, sum_y, sum_col)

        self._draw_offset_widgets([self.btn_mp_apply, self.btn_mp_reset],
                                   dy, self.text_cache)

        # ── Mini preview (normalised waveform) ───────────────────────────
        prev_y = dy + self._mp_preview_y0
        pw     = PANEL_W - 24
        ph     = self._mp_preview_h
        px2    = px + 12

        if self.mp_preview_dirty:
            self._cached_mp_preview = compute_profile(
                self.mp_params, total_time=1.0, total_dist=1.0)
            self.mp_preview_dirty = False

        res    = self._cached_mp_preview
        pdata  = {
            "Jerk": (res["jerk"],  (1.00, 0.65, 0.00)),
            "Vel":  (res["vel"],   (0.35, 0.65, 1.00)),
            "Pos":  (res["pos"],   (0.13, 0.77, 0.37)),
        }
        sub_h  = (ph - 20) // 3

        ui.draw_rect(px2 - 4, prev_y - 4, pw + 8, ph + 8, ui.COL_BG_RAISED, alpha=0.5)
        ui.draw_text(self.text_cache_small, "Live Preview (normalised)",
                     px2, prev_y - 2, ui.COL_TEXT_DIM)

        for row_i, (lbl, (data, col)) in enumerate(pdata.items()):
            gy0   = prev_y + 14 + row_i * (sub_h + 4)
            gy_h  = sub_h
            dmin  = float(np.min(data))
            dmax  = float(np.max(data))
            dspan = dmax - dmin if dmax != dmin else 1.0

            ui.draw_rect(px2, gy0, pw, gy_h, (0.04, 0.06, 0.10))
            # Segment shading
            fracs   = res["fracs"]
            seg_cols = [s.color for s in self.mp_params.segments]
            cum = 0.0
            for fi, (f, sc_) in enumerate(zip(fracs, seg_cols)):
                sx0 = px2 + cum * pw
                sw  = f * pw
                r, g, b = sc_
                ui.draw_rect(sx0, gy0, sw, gy_h, (r, g, b), alpha=0.08)
                ui.draw_line(sx0 + sw, gy0, sx0 + sw, gy0 + gy_h,
                             (r*0.6, g*0.6, b*0.6), alpha=0.5)
                cum += f

            # Waveform polyline
            n_pts = len(data)
            for k in range(n_pts - 1):
                x0_ = px2 + (k / (n_pts - 1)) * pw
                x1_ = px2 + ((k+1) / (n_pts - 1)) * pw
                y0_ = gy0 + gy_h - ((data[k]   - dmin) / dspan) * gy_h
                y1_ = gy0 + gy_h - ((data[k+1] - dmin) / dspan) * gy_h
                r, g, b = col
                ui.draw_line(x0_, y0_, x1_, y1_, (r, g, b), alpha=0.95, width=1.5)

            # Label
            ui.draw_text(self.text_cache_small, lbl, px2 + 2, gy0 + 2, col)

        self._end_clip()
        self._draw_status_bar(px)

    # ── GRAPH TAB RENDER ─────────────────────────────────────────────────────

    def _render_graph_tab(self, px):
        """
        Full Pos / Vel / Acc graph panel drawn with raw GL primitives.
        Three stacked sub-panels, one line per joint, coloured individually.
        """
        if not self.graph_data:
            self._rebuild_graph_data()

        panel_x = px + 8
        panel_w = PANEL_W - 16

        # ── Top controls ──────────────────────────────────────────────────
        ctrl_y = TAB_H + 4

        # Joint visibility toggles
        ui.draw_text(self.text_cache_small, "Joints:", px + 10, ctrl_y, ui.COL_TEXT_DIM)
        for i in range(self.arm.n):
            bx  = px + 55 + i * 32
            vis = self.graph_joint_vis[i] if i < len(self.graph_joint_vis) else True
            col = jc(i) if vis else ui.COL_BG_RAISED
            ui.draw_rect(bx, ctrl_y - 1, 28, 16, col if vis else ui.COL_BG_RAISED,
                         alpha=0.9 if vis else 0.5)
            ui.draw_rect_outline(bx, ctrl_y - 1, 28, 16, col)
            ui.draw_text(self.text_cache_small, f"J{i+1}", bx + 3, ctrl_y, ui.COL_TEXT)

        # View toggles
        view_y = ctrl_y + 22
        views  = [("Pos", "pos"), ("Vel", "vel"), ("Acc", "acc")]
        for idx, (lbl, key) in enumerate(views):
            bx    = px + 10 + idx * 54
            active = (self.graph_view == key)
            bcol   = ui.COL_ACCENT if active else ui.COL_BG_RAISED
            ui.draw_rect(bx, view_y, 48, 18, bcol, alpha=0.9)
            ui.draw_rect_outline(bx, view_y, 48, 18,
                                  ui.COL_ACCENT if active else ui.COL_LINE)
            tcol = (0.05, 0.05, 0.1) if active else ui.COL_TEXT
            ui.draw_text(self.text_cache_small, lbl, bx + 10, view_y + 2, tcol)

        # Refresh button
        rbx = px + PANEL_W - 74
        ui.draw_rect(rbx, view_y, 66, 18, ui.COL_GREEN, alpha=0.85)
        ui.draw_text(self.text_cache_small, "Refresh", rbx + 6, view_y + 2, ui.COL_TEXT)

        # ── Three graph sub-panels ─────────────────────────────────────────
        graph_top  = TAB_H + 50
        avail_h    = WIN_H - graph_top - 52   # leave room for status bar
        sub_h      = avail_h // 3
        graph_keys = ["pos", "vel", "acc"]
        graph_lbls = ["Position (°)", "Velocity (°/s)", "Accel (°/s²)"]

        for gi, (gkey, glbl) in enumerate(zip(graph_keys, graph_lbls)):
            gy0   = graph_top + gi * sub_h
            gy1   = gy0 + sub_h - 4
            gh    = gy1 - gy0

            # Background
            ui.draw_rect(panel_x, gy0, panel_w, gh, (0.04, 0.055, 0.085))
            ui.draw_rect_outline(panel_x, gy0, panel_w, gh, ui.COL_LINE)

            # Y-axis label
            ui.draw_text(self.text_cache_small, glbl,
                         panel_x + 4, gy0 + 2, ui.COL_TEXT_DIM)

            # Gather y-range across all visible joints
            all_vals = []
            for j, jdata in enumerate(self.graph_data):
                if j < len(self.graph_joint_vis) and not self.graph_joint_vis[j]:
                    continue
                all_vals.extend(jdata.get(gkey, []))
            if not all_vals:
                continue
            y_min = float(np.min(all_vals))
            y_max = float(np.max(all_vals))
            y_span = (y_max - y_min) if y_max != y_min else 1.0

            # Grid lines (5 horizontal)
            n_grid = 5
            for gi2 in range(n_grid + 1):
                gy_frac  = gi2 / n_grid
                gy_pixel = gy0 + (1 - gy_frac) * (gh - 14)
                val      = y_min + gy_frac * y_span
                ui.draw_line(panel_x, gy_pixel, panel_x + panel_w, gy_pixel,
                             ui.COL_LINE, alpha=0.4)
                ui.draw_text(self.text_cache_small, f"{val:.1f}",
                             panel_x + 2, gy_pixel - 8, ui.COL_TEXT_DIM)

            # T range
            if self.graph_data:
                t_max_data = float(max(jd["t"][-1] for jd in self.graph_data
                                        if len(jd.get("t", [])) > 0))
            else:
                t_max_data = self.trajectory_duration

            # Draw each joint line
            for j, jdata in enumerate(self.graph_data):
                if j >= self.arm.n:
                    break
                if j < len(self.graph_joint_vis) and not self.graph_joint_vis[j]:
                    continue
                t_arr  = jdata.get("t", [])
                d_arr  = jdata.get(gkey, [])
                if len(t_arr) < 2:
                    continue
                col = jc(j)
                n_pts = len(t_arr)
                plot_w = panel_w - 30   # leave margin for y labels
                plot_x = panel_x + 30
                plot_h = gh - 18
                plot_y = gy0 + 12

                for k in range(n_pts - 1):
                    t0_ = float(t_arr[k])   / t_max_data
                    t1_ = float(t_arr[k+1]) / t_max_data
                    v0  = float(d_arr[k])
                    v1  = float(d_arr[k+1])
                    x0_ = plot_x + t0_ * plot_w
                    x1_ = plot_x + t1_ * plot_w
                    py0_ = plot_y + plot_h - ((v0 - y_min) / y_span) * plot_h
                    py1_ = plot_y + plot_h - ((v1 - y_min) / y_span) * plot_h
                    py0_ = max(plot_y, min(plot_y + plot_h, py0_))
                    py1_ = max(plot_y, min(plot_y + plot_h, py1_))
                    r, g, b = col
                    ui.draw_line(x0_, py0_, x1_, py1_, (r, g, b), alpha=0.9, width=1.8)

                # Joint label at end of line
                last_v  = float(d_arr[-1])
                label_y = plot_y + plot_h - ((last_v - y_min) / y_span) * plot_h
                label_y = max(plot_y + 2, min(plot_y + plot_h - 14, label_y))
                r, g, b = col
                ui.draw_text(self.text_cache_small, f"J{j+1}",
                             panel_x + panel_w - 26, label_y, (r, g, b))

            # Segment boundary markers (from first visible joint)
            if self.graph_data and hasattr(self, '_cached_mp_preview'):
                res      = self._cached_mp_preview
                fracs    = res["fracs"]
                t_max_b  = t_max_data
                seg_cols = [s.color for s in self.mp_params.segments]
                cum = 0.0
                for fi, (f, sc_) in enumerate(zip(fracs, seg_cols)):
                    cum += f
                    bx  = panel_x + 30 + (cum * t_max_b / t_max_b) * (panel_w - 30)
                    if bx > panel_x + panel_w:
                        break
                    r, g, b = sc_
                    ui.draw_line(bx, gy0 + 12, bx, gy0 + gh - 6,
                                 (r*0.8, g*0.8, b*0.8), alpha=0.6, width=0.9)

            # Hover cursor
            if self._graph_hover_x >= 0:
                hx = panel_x + 30 + self._graph_hover_x * (panel_w - 30)
                ui.draw_line(hx, gy0, hx, gy0 + gh,
                             ui.COL_ACCENT, alpha=0.6, width=1.0)

            # Time axis ticks at bottom
            for ti in range(6):
                tx   = panel_x + 30 + (ti / 5) * (panel_w - 30)
                tval = (ti / 5) * t_max_data
                ui.draw_text(self.text_cache_small, f"{tval:.1f}s",
                             tx - 8, gy0 + gh - 12, ui.COL_TEXT_DIM)

        # Legend strip
        leg_y = WIN_H - 50
        ui.draw_rect(px, leg_y, PANEL_W, 12, ui.COL_BG_RAISED, alpha=0.8)
        for j in range(self.arm.n):
            col = jc(j)
            ui.draw_rect(px + 12 + j * 54, leg_y + 1, 22, 10, col)
            ui.draw_text(self.text_cache_small,
                         self.arm.links[j]["name"][:5] if j < self.arm.n else f"J{j+1}",
                         px + 36 + j * 54, leg_y, ui.COL_TEXT_DIM)

        self._draw_status_bar(px)

    # ── SHARED RENDER HELPERS ────────────────────────────────────────────────

    def _draw_offset_widgets(self, widgets, dy, cache):
        saved = [w.y for w in widgets]
        for w in widgets:
            w.y = w.y + dy
        for w in widgets:
            w.draw(cache)
        for w, y0 in zip(widgets, saved):
            w.y = y0

    def _begin_clip(self, x, y, w, h):
        from OpenGL.GL import glEnable, glScissor, GL_SCISSOR_TEST
        glEnable(GL_SCISSOR_TEST)
        glScissor(int(x), int(WIN_H - y - h), int(w), int(h))

    def _end_clip(self):
        from OpenGL.GL import glDisable, GL_SCISSOR_TEST
        glDisable(GL_SCISSOR_TEST)

    def _draw_status_bar(self, px):
        ui.draw_rect(px, WIN_H - 50, PANEL_W, 50, ui.COL_BG_RAISED, alpha=0.97)
        ui.draw_text(self.text_cache_small, "Status:", px + 16, WIN_H - 44, ui.COL_TEXT_DIM)
        msg = self.status_msg
        max_c = 42
        ui.draw_text(self.text_cache_small, msg[:max_c],     px + 16, WIN_H - 28, ui.COL_TEXT)
        if len(msg) > max_c:
            ui.draw_text(self.text_cache_small, msg[max_c:max_c*2], px + 16, WIN_H - 14, ui.COL_TEXT)

    def _render_viewport_readout(self):
        ee_pos, _  = self.arm.end_effector_pose()
        lock_count = sum(1 for l in self.arm.links if l.get("locked", False))
        active_prof = (self.mp_params.name if self.trajectory_profile == "motion"
                       else self.trajectory_profile.capitalize())
        lines = [
            f"EE: ({ee_pos[0]:.0f}, {ee_pos[1]:.0f}, {ee_pos[2]:.0f}) mm",
            f"Locked: {lock_count}/{self.arm.n}   Timing: {self.timing_mode}",
            f"Profile: {active_prof}",
        ]
        w  = 300
        h  = 18 * len(lines) + 12
        y0 = WIN_H - h - 12
        ui.draw_rect(8, y0, w, h, ui.COL_BG_PANEL, alpha=0.75)
        for i, ln in enumerate(lines):
            ui.draw_text(self.text_cache_small, ln, 14, y0 + 8 + i * 18, ui.COL_TEXT_DIM)

    # ── MAIN LOOP ─────────────────────────────────────────────────────────────

    def run(self):
        running = True
        while running:
            dt      = self.clock.tick(60) / 1000.0
            running = self.handle_events()
            self.update(dt)
            self.render()
        pygame.quit()
        sys.exit()


if __name__ == "__main__":
    print("Robot Arm Simulator — N-DOF Kinematics, Trajectory & Motion Profiles")
    print("pip install pygame numpy PyOpenGL PyOpenGL_accelerate")
    print()
    App().run()
