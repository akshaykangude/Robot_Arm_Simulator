"""
ui.py
======
2D on-screen UI overlay drawn with pygame's own Surface/blit (NOT OpenGL) —
rendered as a separate orthographic pass after the 3D scene each frame.
This is the standard pattern for "UI overlay on top of 3D OpenGL scene"
in pygame: draw 3D with GL, then switch to 2D pygame surface blit using
glDrawPixels/texture, OR (simpler and what we use here) render UI text/
shapes onto a pygame Surface and composite it via a textured fullscreen
quad. We use the simpler/safer technique: render 2D UI elements directly
with OpenGL primitives + pygame.font-rendered text-as-texture, so there's
only one rendering API in play per frame (avoids pygame/GL surface sync
issues that are a common source of flicker bugs).

Author: Akshay
"""

import pygame
from OpenGL.GL import *


class TextCache:
    """Caches rendered text->OpenGL texture so we don't re-render every frame."""

    def __init__(self, font):
        self.font = font
        self._cache = {}

    def get_texture(self, text, color):
        # Auto-normalise colour: this codebase uses 0-1 float tuples for
        # OpenGL draw calls (COL_GREEN, COL_RED, etc. in this module) but
        # pygame.font.render() requires 0-255 integers — silently producing
        # near-black/invisible text if given floats directly (each channel
        # truncates to 0). Detect and convert automatically so callers can
        # keep passing the same float-tuple palette constants everywhere.
        if all(isinstance(c, float) and c <= 1.0 for c in color[:3]):
            color = tuple(int(round(c * 255)) for c in color[:3])

        key = (text, color)
        if key in self._cache:
            return self._cache[key]

        surf = self.font.render(text, True, color)
        w, h = surf.get_size()
        data = pygame.image.tostring(surf, "RGBA", True)

        tex_id = glGenTextures(1)
        glBindTexture(GL_TEXTURE_2D, tex_id)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, data)

        entry = (tex_id, w, h)
        self._cache[key] = entry
        return entry

    def clear(self):
        for tex_id, _, _ in self._cache.values():
            glDeleteTextures([tex_id])
        self._cache.clear()


def begin_2d(width, height):
    """Switch to 2D orthographic projection for UI rendering."""
    glMatrixMode(GL_PROJECTION)
    glPushMatrix()
    glLoadIdentity()
    glOrtho(0, width, height, 0, -1, 1)
    glMatrixMode(GL_MODELVIEW)
    glPushMatrix()
    glLoadIdentity()
    glDisable(GL_DEPTH_TEST)
    glDisable(GL_LIGHTING)
    glEnable(GL_BLEND)
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)


def end_2d():
    glDisable(GL_BLEND)
    glEnable(GL_LIGHTING)
    glEnable(GL_DEPTH_TEST)
    glMatrixMode(GL_PROJECTION)
    glPopMatrix()
    glMatrixMode(GL_MODELVIEW)
    glPopMatrix()


def draw_rect(x, y, w, h, color, alpha=1.0):
    glColor4f(color[0], color[1], color[2], alpha)
    glBegin(GL_QUADS)
    glVertex2f(x, y)
    glVertex2f(x + w, y)
    glVertex2f(x + w, y + h)
    glVertex2f(x, y + h)
    glEnd()


def draw_rect_outline(x, y, w, h, color, alpha=1.0, line_width=1.0):
    glLineWidth(line_width)
    glColor4f(color[0], color[1], color[2], alpha)
    glBegin(GL_LINE_LOOP)
    glVertex2f(x, y)
    glVertex2f(x + w, y)
    glVertex2f(x + w, y + h)
    glVertex2f(x, y + h)
    glEnd()
    glLineWidth(1.0)


def draw_line(x1, y1, x2, y2, color, alpha=1.0, width=1.0):
    glLineWidth(width)
    glColor4f(color[0], color[1], color[2], alpha)
    glBegin(GL_LINES)
    glVertex2f(x1, y1)
    glVertex2f(x2, y2)
    glEnd()
    glLineWidth(1.0)


def draw_circle(cx, cy, r, color, alpha=1.0, segments=20):
    glColor4f(color[0], color[1], color[2], alpha)
    glBegin(GL_TRIANGLE_FAN)
    glVertex2f(cx, cy)
    import math
    for i in range(segments + 1):
        a = 2 * math.pi * i / segments
        glVertex2f(cx + r * math.cos(a), cy + r * math.sin(a))
    glEnd()


def draw_text(text_cache: TextCache, text, x, y, color=(230, 230, 230)):
    if not text:
        return 0
    tex_id, w, h = text_cache.get_texture(text, color)
    glEnable(GL_TEXTURE_2D)
    glBindTexture(GL_TEXTURE_2D, tex_id)
    glColor4f(1, 1, 1, 1)
    glBegin(GL_QUADS)
    # Texture V coordinates flipped (0 at bottom -> top of quad) because
    # pygame.image.tostring() with flipped=True already inverted the row
    # order once; mapping V the "normal" way here double-flips it back to
    # match pygame's top-down 2D coordinate system used by begin_2d/glOrtho.
    glTexCoord2f(0, 1); glVertex2f(x, y)
    glTexCoord2f(1, 1); glVertex2f(x + w, y)
    glTexCoord2f(1, 0); glVertex2f(x + w, y + h)
    glTexCoord2f(0, 0); glVertex2f(x, y + h)
    glEnd()
    glDisable(GL_TEXTURE_2D)
    return w


# ─── PALETTE (matches the portfolio site's dark HMI aesthetic) ─────────────
COL_BG_PANEL = (0.063, 0.082, 0.122)
COL_BG_RAISED = (0.086, 0.114, 0.169)
COL_LINE = (0.122, 0.157, 0.220)
COL_ACCENT = (0.345, 0.651, 1.0)
COL_GREEN = (0.133, 0.773, 0.369)
COL_AMBER = (0.961, 0.620, 0.043)
COL_RED = (0.937, 0.267, 0.267)
COL_TEXT = (220, 230, 248)
COL_TEXT_DIM = (124, 138, 158)


class Slider:
    """A horizontal slider with a label, drawn via raw GL + cached text."""

    def __init__(self, x, y, w, h, vmin, vmax, value, label, fmt="{:.1f}"):
        self.x, self.y, self.w, self.h = x, y, w, h
        self.vmin, self.vmax = vmin, vmax
        self.value = value
        self.label = label
        self.fmt = fmt
        self.dragging = False

    def handle_event(self, event):
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            mx, my = event.pos
            thumb_x = self.x + (self.value - self.vmin) / (self.vmax - self.vmin) * self.w
            if abs(mx - thumb_x) < 10 and abs(my - (self.y + self.h / 2)) < 10:
                self.dragging = True
                return True
            elif self.x <= mx <= self.x + self.w and self.y - 4 <= my <= self.y + self.h + 4:
                # Click on track: jump to that value
                frac = (mx - self.x) / self.w
                self.value = self.vmin + frac * (self.vmax - self.vmin)
                self.value = max(self.vmin, min(self.vmax, self.value))
                self.dragging = True
                return True
        if event.type == pygame.MOUSEBUTTONUP:
            self.dragging = False
        if event.type == pygame.MOUSEMOTION and self.dragging:
            mx, my = event.pos
            frac = (mx - self.x) / self.w
            self.value = self.vmin + frac * (self.vmax - self.vmin)
            self.value = max(self.vmin, min(self.vmax, self.value))
            return True
        return False

    def draw(self, text_cache):
        draw_text(text_cache, self.label, self.x, self.y - 16, COL_TEXT_DIM)
        draw_rect(self.x, self.y, self.w, self.h, COL_BG_RAISED)
        frac = (self.value - self.vmin) / (self.vmax - self.vmin)
        draw_rect(self.x, self.y, max(2, frac * self.w), self.h, COL_ACCENT)
        thumb_x = self.x + frac * self.w
        draw_circle(thumb_x, self.y + self.h / 2, 6, (1, 1, 1))
        val_text = self.fmt.format(self.value)
        draw_text(text_cache, val_text, self.x + self.w + 8, self.y - 2, COL_TEXT)


class Button:
    def __init__(self, x, y, w, h, label, color=COL_ACCENT, active=False, toggle=False):
        self.x, self.y, self.w, self.h = x, y, w, h
        self.label = label
        self.color = color
        self.active = active
        self.toggle = toggle
        self.hover = False

    def contains(self, mx, my):
        return self.x <= mx <= self.x + self.w and self.y <= my <= self.y + self.h

    def handle_event(self, event):
        if event.type == pygame.MOUSEMOTION:
            self.hover = self.contains(*event.pos)
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.contains(*event.pos):
                if self.toggle:
                    self.active = not self.active
                return True
        return False

    def draw(self, text_cache):
        bg = self.color if self.active else (COL_BG_RAISED if self.hover else COL_BG_PANEL)
        draw_rect(self.x, self.y, self.w, self.h, bg, alpha=0.95)
        draw_rect_outline(self.x, self.y, self.w, self.h,
                          self.color if self.active else COL_LINE, line_width=1.2)
        tw = self.font_width_estimate(text_cache)
        tx = self.x + (self.w - tw) / 2
        ty = self.y + (self.h - 14) / 2
        draw_text(text_cache, self.label, tx, ty,
                  COL_TEXT if not self.active else (10, 14, 20))

    def font_width_estimate(self, text_cache):
        _, w, _ = text_cache.get_texture(self.label, COL_TEXT)
        return w


class Checkbox:
    def __init__(self, x, y, size, checked=False, label=""):
        self.x, self.y, self.size = x, y, size
        self.checked = checked
        self.label = label

    def handle_event(self, event):
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            mx, my = event.pos
            # Hit area includes the label text for easier clicking
            if self.x - 2 <= mx <= self.x + self.size + 150 and \
               self.y - 2 <= my <= self.y + self.size + 2:
                self.checked = not self.checked
                return True
        return False

    def draw(self, text_cache):
        draw_rect_outline(self.x, self.y, self.size, self.size,
                          COL_GREEN if self.checked else COL_LINE, line_width=1.5)
        if self.checked:
            draw_rect(self.x + 3, self.y + 3, self.size - 6, self.size - 6, COL_GREEN)
        if self.label:
            draw_text(text_cache, self.label, self.x + self.size + 8, self.y - 2, COL_TEXT)


class ScrollPanel:
    """
    Tracks a vertical scroll offset for a tall content region clipped to
    a fixed-height viewport. Doesn't draw anything itself — callers
    subtract .offset from each widget's y position before drawing/hit
    testing, and call clamp(content_height) after laying out content so
    the scroll range stays valid as content changes (e.g. joints added).
    """

    def __init__(self, viewport_h):
        self.offset = 0.0
        self.viewport_h = viewport_h
        self.content_h = viewport_h

    def handle_scroll(self, event, region_rect=None):
        if event.type == pygame.MOUSEBUTTONDOWN and event.button in (4, 5):
            if region_rect:
                mx, my = event.pos
                rx, ry, rw, rh = region_rect
                if not (rx <= mx <= rx + rw and ry <= my <= ry + rh):
                    return False
            self.offset += -30 if event.button == 4 else 30
            self.clamp()
            return True
        return False

    def clamp(self, content_h=None):
        if content_h is not None:
            self.content_h = content_h
        max_off = max(0, self.content_h - self.viewport_h)
        self.offset = max(0, min(self.offset, max_off))


class TextBox:
    """Simple single-line numeric text input (for IK target X/Y/Z)."""

    def __init__(self, x, y, w, h, value="0"):
        self.x, self.y, self.w, self.h = x, y, w, h
        self.value = value
        self.focused = False

    def handle_event(self, event):
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            mx, my = event.pos
            self.focused = (self.x <= mx <= self.x + self.w and self.y <= my <= self.y + self.h)
        if self.focused and event.type == pygame.KEYDOWN:
            if event.key == pygame.K_BACKSPACE:
                self.value = self.value[:-1]
            elif event.key == pygame.K_RETURN:
                self.focused = False
            elif event.unicode and (event.unicode.isdigit() or event.unicode in "-."):
                self.value += event.unicode
            return True
        return False

    def draw(self, text_cache):
        bg = COL_BG_RAISED if self.focused else COL_BG_PANEL
        draw_rect(self.x, self.y, self.w, self.h, bg)
        draw_rect_outline(self.x, self.y, self.w, self.h,
                          COL_ACCENT if self.focused else COL_LINE)
        draw_text(text_cache, self.value or "0", self.x + 6, self.y + 4, COL_TEXT)

    def get_float(self, default=0.0):
        try:
            return float(self.value)
        except ValueError:
            return default
