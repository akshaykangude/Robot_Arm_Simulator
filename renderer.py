"""
renderer.py
============
Real-time OpenGL renderer for the robot arm: draws each link as a 3D
cylinder, each joint as a sphere, a ground grid, world axes, and an
orbiting camera.

Deliberately GLU-free: uses manual perspective/lookAt matrix construction
and hand-rolled cylinder/sphere/disk tessellation instead of gluPerspective/
gluLookAt/gluNewQuadric. This removes a dependency on the system having
libGLU installed separately from PyOpenGL — on some platforms (and some
minimal Python installs) GLU is missing even when core OpenGL works fine,
so avoiding it makes this script more portable out of the box.

Author: Akshay
"""

import math
import numpy as np
from OpenGL.GL import *


# Scale factor: kinematics works in millimetres, OpenGL world units here
# are treated as "decimetres" (1 unit = 100mm) purely for a sane camera
# distance / clipping range. Multiply by MM_TO_UNIT to convert.
MM_TO_UNIT = 1.0 / 100.0


def mm(v):
    return v * MM_TO_UNIT


# ─── MANUAL PROJECTION / VIEW MATRICES (replaces gluPerspective/gluLookAt) ──

def perspective(fovy_deg, aspect, znear, zfar):
    """Equivalent to gluPerspective, built by hand — loads onto GL_PROJECTION."""
    f = 1.0 / math.tan(math.radians(fovy_deg) / 2.0)
    m = np.zeros((4, 4), dtype=np.float64)
    m[0, 0] = f / aspect
    m[1, 1] = f
    m[2, 2] = (zfar + znear) / (znear - zfar)
    m[2, 3] = (2 * zfar * znear) / (znear - zfar)
    m[3, 2] = -1.0
    # OpenGL expects column-major; glLoadMatrixd reads column-major too,
    # so we feed it the transpose of this row-major construction.
    glLoadMatrixd(m.T.flatten())


def look_at(eye, center, up):
    """Equivalent to gluLookAt, built by hand — loads onto current matrix."""
    eye = np.array(eye, dtype=np.float64)
    center = np.array(center, dtype=np.float64)
    up = np.array(up, dtype=np.float64)

    f = center - eye
    f = f / np.linalg.norm(f)
    u = up / np.linalg.norm(up)
    s = np.cross(f, u)
    s = s / np.linalg.norm(s)
    u2 = np.cross(s, f)

    M = np.eye(4, dtype=np.float64)
    M[0, 0:3] = s
    M[1, 0:3] = u2
    M[2, 0:3] = -f

    T = np.eye(4, dtype=np.float64)
    T[0:3, 3] = -eye

    view = M @ T
    glLoadMatrixd(view.T.flatten())


class Camera:
    """Simple orbit camera: yaw/pitch around a target point, with zoom."""

    def __init__(self, target=(0, 0, 1.5), distance=12.0, yaw=45.0, pitch=25.0):
        self.target = list(target)
        self.distance = distance
        self.yaw = yaw      # degrees, around world Z (up)
        self.pitch = pitch  # degrees, elevation
        self.min_pitch, self.max_pitch = -85, 85
        self.min_dist, self.max_dist = 2.0, 40.0

    def orbit(self, dyaw, dpitch):
        self.yaw = (self.yaw + dyaw) % 360
        self.pitch = max(self.min_pitch, min(self.max_pitch, self.pitch + dpitch))

    def zoom(self, delta):
        self.distance = max(self.min_dist, min(self.max_dist, self.distance + delta))

    def pan(self, dx, dy):
        yaw_r = math.radians(self.yaw)
        right = np.array([math.sin(yaw_r), -math.cos(yaw_r), 0])
        up = np.array([0, 0, 1])
        self.target[0] += right[0] * dx + up[0] * dy
        self.target[1] += right[1] * dx + up[1] * dy
        self.target[2] += right[2] * dx + up[2] * dy

    def eye_position(self):
        yaw_r = math.radians(self.yaw)
        pitch_r = math.radians(self.pitch)
        ex = self.target[0] + self.distance * math.cos(pitch_r) * math.cos(yaw_r)
        ey = self.target[1] + self.distance * math.cos(pitch_r) * math.sin(yaw_r)
        ez = self.target[2] + self.distance * math.sin(pitch_r)
        return ex, ey, ez

    def apply(self):
        eye = self.eye_position()
        look_at(eye, self.target, (0, 0, 1))


def init_gl(width, height):
    glEnable(GL_DEPTH_TEST)
    glEnable(GL_LIGHTING)
    glEnable(GL_LIGHT0)
    glEnable(GL_COLOR_MATERIAL)
    glColorMaterial(GL_FRONT_AND_BACK, GL_AMBIENT_AND_DIFFUSE)
    glEnable(GL_NORMALIZE)
    glShadeModel(GL_SMOOTH)

    glLightfv(GL_LIGHT0, GL_POSITION, [6.0, -6.0, 10.0, 1.0])
    glLightfv(GL_LIGHT0, GL_AMBIENT, [0.35, 0.35, 0.38, 1.0])
    glLightfv(GL_LIGHT0, GL_DIFFUSE, [0.85, 0.85, 0.82, 1.0])
    glLightfv(GL_LIGHT0, GL_SPECULAR, [0.4, 0.4, 0.4, 1.0])

    glClearColor(0.055, 0.063, 0.078, 1.0)  # dark navy background

    resize_viewport(width, height)


def resize_viewport(width, height):
    height = max(1, height)
    glViewport(0, 0, width, height)
    glMatrixMode(GL_PROJECTION)
    glLoadIdentity()
    perspective(45.0, width / height, 0.1, 200.0)
    glMatrixMode(GL_MODELVIEW)


def begin_frame(camera: "Camera"):
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
    glMatrixMode(GL_MODELVIEW)
    glLoadIdentity()
    camera.apply()


# ─── HAND-ROLLED PRIMITIVES (replaces GLU quadrics) ─────────────────────────

def _cylinder_geometry(radius_bottom, radius_top, height, segments):
    """
    Build vertex/normal arrays for a cylinder along local +Z, base at z=0.
    Returns (side_vertices, side_normals, bottom_vertices, top_vertices)
    as flat lists ready for glBegin(GL_QUADS) / GL_TRIANGLE_FAN.
    """
    angles = [2 * math.pi * i / segments for i in range(segments + 1)]
    bottom = [(radius_bottom * math.cos(a), radius_bottom * math.sin(a), 0.0) for a in angles]
    top = [(radius_top * math.cos(a), radius_top * math.sin(a), height) for a in angles]
    return bottom, top, angles


def draw_cylinder_local(radius_bottom, radius_top, height, segments=16):
    """Draw a cylinder along local +Z, base centered at local origin."""
    bottom, top, angles = _cylinder_geometry(radius_bottom, radius_top, height, segments)

    # Side surface (smooth-shaded quads)
    glBegin(GL_QUAD_STRIP)
    for i in range(segments + 1):
        a = angles[i]
        nx, ny = math.cos(a), math.sin(a)
        glNormal3f(nx, ny, 0.0)
        glVertex3f(*bottom[i])
        glVertex3f(*top[i])
    glEnd()

    # Bottom cap
    glBegin(GL_TRIANGLE_FAN)
    glNormal3f(0, 0, -1)
    glVertex3f(0, 0, 0)
    for i in range(segments, -1, -1):
        glVertex3f(*bottom[i])
    glEnd()

    # Top cap
    glBegin(GL_TRIANGLE_FAN)
    glNormal3f(0, 0, 1)
    glVertex3f(0, 0, height)
    for i in range(segments + 1):
        glVertex3f(*top[i])
    glEnd()


def draw_sphere_local(radius, segments=16):
    """Draw a UV sphere centered at local origin."""
    rings = segments
    for i in range(rings):
        lat0 = math.pi * (-0.5 + i / rings)
        lat1 = math.pi * (-0.5 + (i + 1) / rings)
        z0, zr0 = math.sin(lat0), math.cos(lat0)
        z1, zr1 = math.sin(lat1), math.cos(lat1)

        glBegin(GL_QUAD_STRIP)
        for j in range(segments + 1):
            lng = 2 * math.pi * j / segments
            x, y = math.cos(lng), math.sin(lng)

            nx0, ny0, nz0 = x * zr0, y * zr0, z0
            glNormal3f(nx0, ny0, nz0)
            glVertex3f(radius * nx0, radius * ny0, radius * nz0)

            nx1, ny1, nz1 = x * zr1, y * zr1, z1
            glNormal3f(nx1, ny1, nz1)
            glVertex3f(radius * nx1, radius * ny1, radius * nz1)
        glEnd()


def draw_disk_local(radius, segments=16):
    """Flat disk in the local XY plane, centered at origin, facing +Z."""
    glBegin(GL_TRIANGLE_FAN)
    glNormal3f(0, 0, 1)
    glVertex3f(0, 0, 0)
    for i in range(segments + 1):
        a = 2 * math.pi * i / segments
        glVertex3f(radius * math.cos(a), radius * math.sin(a), 0)
    glEnd()


def draw_cylinder_between(p0_mm, p1_mm, radius_mm, color, segments=16):
    """Draw a 3D cylinder from p0 to p1 (both in mm), with given radius (mm)."""
    p0 = np.array(p0_mm) * MM_TO_UNIT
    p1 = np.array(p1_mm) * MM_TO_UNIT
    r = radius_mm * MM_TO_UNIT

    v = p1 - p0
    length = np.linalg.norm(v)
    if length < 1e-6:
        return

    glPushMatrix()
    glTranslatef(*p0)

    z_axis = np.array([0, 0, 1])
    v_norm = v / length
    axis = np.cross(z_axis, v_norm)
    angle = math.degrees(math.acos(np.clip(np.dot(z_axis, v_norm), -1, 1)))
    if np.linalg.norm(axis) > 1e-8:
        glRotatef(angle, *axis)
    elif np.dot(z_axis, v_norm) < 0:
        glRotatef(180, 1, 0, 0)

    glColor3f(*color)
    draw_cylinder_local(r, r * 0.85, length, segments)

    glPopMatrix()


def draw_sphere_at(p_mm, radius_mm, color, segments=16):
    p = np.array(p_mm) * MM_TO_UNIT
    r = radius_mm * MM_TO_UNIT
    glPushMatrix()
    glTranslatef(*p)
    glColor3f(*color)
    draw_sphere_local(r, segments)
    glPopMatrix()


def draw_box_at(center_mm, size_mm, color):
    """Axis-aligned box centered at center_mm with full extents size_mm (sx,sy,sz)."""
    cx, cy, cz = np.array(center_mm) * MM_TO_UNIT
    sx, sy, sz = np.array(size_mm) * MM_TO_UNIT
    hx, hy, hz = sx / 2, sy / 2, sz / 2

    glColor3f(*color)
    glPushMatrix()
    glTranslatef(cx, cy, cz)
    glBegin(GL_QUADS)
    glNormal3f(1, 0, 0)
    glVertex3f(hx, -hy, -hz); glVertex3f(hx, hy, -hz); glVertex3f(hx, hy, hz); glVertex3f(hx, -hy, hz)
    glNormal3f(-1, 0, 0)
    glVertex3f(-hx, -hy, hz); glVertex3f(-hx, hy, hz); glVertex3f(-hx, hy, -hz); glVertex3f(-hx, -hy, -hz)
    glNormal3f(0, 1, 0)
    glVertex3f(-hx, hy, -hz); glVertex3f(hx, hy, -hz); glVertex3f(hx, hy, hz); glVertex3f(-hx, hy, hz)
    glNormal3f(0, -1, 0)
    glVertex3f(-hx, -hy, hz); glVertex3f(hx, -hy, hz); glVertex3f(hx, -hy, -hz); glVertex3f(-hx, -hy, -hz)
    glNormal3f(0, 0, 1)
    glVertex3f(-hx, -hy, hz); glVertex3f(hx, -hy, hz); glVertex3f(hx, hy, hz); glVertex3f(-hx, hy, hz)
    glNormal3f(0, 0, -1)
    glVertex3f(-hx, -hy, -hz); glVertex3f(hx, -hy, -hz); glVertex3f(hx, hy, -hz); glVertex3f(-hx, hy, -hz)
    glEnd()
    glPopMatrix()


def draw_ground_grid(size=10, step=1.0, color=(0.16, 0.18, 0.22)):
    glDisable(GL_LIGHTING)
    glColor3f(*color)
    glBegin(GL_LINES)
    n = int(size / step)
    for i in range(-n, n + 1):
        glVertex3f(i * step, -size, 0)
        glVertex3f(i * step, size, 0)
        glVertex3f(-size, i * step, 0)
        glVertex3f(size, i * step, 0)
    glEnd()
    glEnable(GL_LIGHTING)


def draw_world_axes(length=1.5):
    glDisable(GL_LIGHTING)
    glLineWidth(2.5)
    glBegin(GL_LINES)
    glColor3f(0.85, 0.25, 0.25); glVertex3f(0, 0, 0); glVertex3f(length, 0, 0)  # X red
    glColor3f(0.25, 0.85, 0.35); glVertex3f(0, 0, 0); glVertex3f(0, length, 0)  # Y green
    glColor3f(0.25, 0.55, 0.95); glVertex3f(0, 0, 0); glVertex3f(0, 0, length)  # Z blue
    glEnd()
    glLineWidth(1.0)
    glEnable(GL_LIGHTING)


def draw_path_polyline(points_mm, color=(1.0, 0.65, 0.0), width=2.5):
    """Draw a sequence of 3D points (mm) as a connected line, e.g. trajectory preview."""
    if len(points_mm) < 2:
        return
    glDisable(GL_LIGHTING)
    glColor3f(*color)
    glLineWidth(width)
    glBegin(GL_LINE_STRIP)
    for p in points_mm:
        pp = np.array(p) * MM_TO_UNIT
        glVertex3f(*pp)
    glEnd()
    glLineWidth(1.0)
    glEnable(GL_LIGHTING)


def draw_target_marker(p_mm, color=(0.93, 0.3, 0.3), size_mm=40):
    """Draw a 3D crosshair marker at a target point."""
    p = np.array(p_mm) * MM_TO_UNIT
    s = size_mm * MM_TO_UNIT
    glDisable(GL_LIGHTING)
    glColor3f(*color)
    glLineWidth(2.0)
    glBegin(GL_LINES)
    glVertex3f(p[0]-s, p[1], p[2]); glVertex3f(p[0]+s, p[1], p[2])
    glVertex3f(p[0], p[1]-s, p[2]); glVertex3f(p[0], p[1]+s, p[2])
    glVertex3f(p[0], p[1], p[2]-s); glVertex3f(p[0], p[1], p[2]+s)
    glEnd()
    glLineWidth(1.0)
    glEnable(GL_LIGHTING)


# ─── ROBOT RENDERING ────────────────────────────────────────────────────────

LINK_COLOR = (0.30, 0.55, 0.95)     # link cylinders — blue
JOINT_COLOR = (0.95, 0.65, 0.15)    # joint spheres — orange
BASE_COLOR = (0.45, 0.48, 0.52)     # base mount — grey
EE_COLOR = (0.85, 0.25, 0.30)       # end effector — red


def draw_robot(frames_mm, base_info, joint_diameters_mm, ee_length_mm):
    """
    Draw the full robot arm given its forward-kinematics frame chain.

    frames_mm : list of 4x4 transforms (world frame, in mm) — output of
                RobotArm.forward_kinematics(): [base, joint_1...joint_N, ee]
    joint_diameters_mm : list of per-link diameters (for cylinder radius)
    """
    base_r = base_info.get("mount_radius_mm", 80)
    base_h = base_info.get("mount_height_mm", 40)
    base_pos = frames_mm[0][:3, 3]
    draw_cylinder_between(
        base_pos - np.array([0, 0, base_h]), base_pos, base_r, BASE_COLOR)

    n_joints = len(frames_mm) - 2  # exclude base and ee

    for i in range(len(frames_mm) - 1):
        p0 = frames_mm[i][:3, 3]
        p1 = frames_mm[i + 1][:3, 3]
        is_ee_segment = (i == len(frames_mm) - 2)

        diam = joint_diameters_mm[min(i, len(joint_diameters_mm) - 1)]
        color = EE_COLOR if is_ee_segment else LINK_COLOR
        draw_cylinder_between(p0, p1, diam / 2.0, color)

        if 0 < i <= n_joints:
            draw_sphere_at(p0, diam / 2.0 * 1.3, JOINT_COLOR)

    draw_sphere_at(frames_mm[-1][:3, 3], 18, EE_COLOR)
