"""QUBASIC devices: the graphics framebuffer and statements, sound,
screen control and files.
"""

from __future__ import annotations

import codecs
import colorsys
import fnmatch
import io
import math
import os
import re
import shutil
import struct
import sys
import time
import wave
import zlib
from collections.abc import Iterator, MutableMapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import IO, Any, Callable

import numpy as np

from qubasic_core.engine import NullIO, explain
from qubasic_core.expression import (
    CP437,
    ELEMENT_FORMAT,
    Double,
    LValue,
    Record,
    _asc,
    array_bytes,
    bytes_of,
    fixed_length,
    is_string_kind,
    next_column,
    round_half_even,
    store_bytes,
    text_of,
)
from qubasic_core.host import LanguageHost
from qubasic_core.parser import PrintUsingStmt, _top_split, parse_stmt

# ---------------------------------------------------------------------------
# QUBASIC graphics as a framebuffer: the SCREEN modes, their palettes, and the
# drawing operations PSET, LINE, CIRCLE, PAINT, DRAW, POINT, VIEW, WINDOW,
# PMAP, GET and PUT, with the picture shown as terminal text or saved as PNG.
#
# Physical pixels count from the top left of the screen; VIEW restricts drawing
# to a viewport, and WINDOW gives logical coordinates that map onto it (y grows
# upward unless WINDOW SCREEN). The graphics cursor is the last point
# referenced, the origin of STEP and of DRAW.
# ---------------------------------------------------------------------------

# mode -> (width, height, colours)
MODES: dict[int, tuple[int, int, int]] = {
    1: (320, 200, 4), 2: (640, 200, 2), 7: (320, 200, 16), 8: (640, 200, 16),
    9: (640, 350, 16), 10: (640, 350, 4), 11: (640, 480, 2), 12: (640, 480, 16),
    13: (320, 200, 256),
}

EGA16: list[tuple[int, int, int]] = [
    (0, 0, 0), (0, 0, 170), (0, 170, 0), (0, 170, 170), (170, 0, 0), (170, 0, 170),
    (170, 85, 0), (170, 170, 170), (85, 85, 85), (85, 85, 255), (85, 255, 85),
    (85, 255, 255), (255, 85, 85), (255, 85, 255), (255, 255, 85), (255, 255, 255),
]


def _vga256() -> list[tuple[int, int, int]]:
    """The VGA default palette: the 16 EGA colours, 16 greys, 216 hues at
    three brightnesses and saturations, then black."""
    pal = list(EGA16)
    for k in range(16):
        grey = round(255 * k / 15)
        pal.append((grey, grey, grey))
    for value in (1.0, 0.45, 0.25):
        for sat in (1.0, 0.55, 0.3):
            for h in range(24):
                r, g, b = colorsys.hsv_to_rgb((2 / 3 + h / 24) % 1.0, sat, value)
                pal.append((round(r * 255), round(g * 255), round(b * 255)))
    pal += [(0, 0, 0)] * (256 - len(pal))
    return pal


def default_palette(mode: int) -> list[tuple[int, int, int]]:
    if mode == 13:
        return _vga256()
    if mode == 1:
        return [EGA16[0], EGA16[3], EGA16[5], EGA16[7]]
    if mode in (2, 11):
        return [EGA16[0], EGA16[15]]
    if mode == 10:
        return [EGA16[0], EGA16[8], EGA16[7], EGA16[15]]
    return list(EGA16)


def ega64(n: int) -> tuple[int, int, int]:
    """An EGA colour number 0-63 (bits rgbRGB) as RGB."""
    def level(hi: int, lo: int) -> int:
        return 170 * hi + 85 * lo
    return (level((n >> 2) & 1, (n >> 5) & 1), level((n >> 1) & 1, (n >> 4) & 1),
            level(n & 1, (n >> 3) & 1))


def vga_long(c: int) -> tuple[int, int, int]:
    """A PALETTE value 65536*blue + 256*green + red, components 0-63, as RGB."""
    r, g, b = c & 0x3F, (c >> 8) & 0x3F, (c >> 16) & 0x3F
    return (round(r * 255 / 63), round(g * 255 / 63), round(b * 255 / 63))



# The font PRINT uses on a graphics SCREEN: printable ASCII, eight bytes a
# character, top row first, the high bit the leftmost pixel, and code page
# 437's shades, blocks and box drawings (_block_glyphs). Other characters print
# as a hollow box.
FONT_8X8 = bytes.fromhex(
    '0000000000000000183c3c18180018006c6c4800000000006c6cfe6cfe6c6c00307cc0780cf8300000c6cc183066c600'
    '386c3876dccc76006060c000000000001830606060301800603018181830600000663cff3c660000003030fc30300000'
    '0000000000303060000000fc000000000000000000303000060c183060c080007cc6cedef6e67c00307030303030fc00'
    '78cc0c3860ccfc0078cc0c380ccc78001c3c6cccfe0c1e00fcc0f80c0ccc78003860c0f8cccc7800fccc0c1830303000'
    '78cccc78cccc780078cccc7c0c18700000303000003030000030300000303060183060c0603018000000fc0000fc0000'
    '6030180c1830600078cc0c18300030007cc6dededec078003078ccccfccccc00fc66667c6666fc003c66c0c0c0663c00'
    'f86c6666666cf800fe6268786862fe00fe6268786860f0003c66c0c0ce663e00ccccccfccccccc007830303030307800'
    '1e0c0c0ccccc7800e6666c786c66e600f06060606266fe00c6eefefed6c6c600c6e6f6decec6c600386cc6c6c66c3800'
    'fc66667c6060f00078ccccccdc781c00fc66667c6c66e60078cce0701ccc7800fcb4303030307800ccccccccccccfc00'
    'cccccccccc783000c6c6c6d6feeec600c6c66c38386cc600cccccc7830307800fec68c183266fe007860606060607800'
    'c06030180c060200781818181818780010386cc60000000000000000000000ff30301800000000000000780c7ccc7600'
    'e060607c6666dc00000078ccc0cc78001c0c0c7ccccc7600000078ccfcc07800386c60f06060f000000076cccc7c0cf8'
    'e0606c766666e60030007030303078000c000c0c0ccccc78e060666c786ce60070303030303078000000ccfefed6c600'
    '0000f8cccccccc00000078cccccc78000000dc66667c60f0000076cccc7c0c1e0000dc766660f00000007cc0780cf800'
    '10307c30303418000000cccccccc76000000cccccc7830000000c6d6fefe6c000000c66c386cc6000000cccccc7c0cf8'
    '0000fc983064fc001c3030e030301c001818180018181800e030301c3030e00076dc000000000000'
)
_MISSING_GLYPH = bytes.fromhex('7e42424242427e00')


def _box_glyph(up: int, right: int, down: int, left: int) -> bytes:
    """A box-drawing character from the weight of its four arms (0 none, 1
    single, 2 double). A double line is the outline of a channel, so channels
    that meet open into each other; a single line stops at a double one it
    meets and passes through one it crosses."""
    channel = {(y, x) for y in range(8) for x in range(8)
               if 2 <= x <= 6 and (up == 2 and y <= 4 or down == 2 and y >= 2)
               or 2 <= y <= 4 and (left == 2 and x <= 6 or right == 2 and x >= 2)}

    def inside(y: int, x: int) -> bool:
        return (min(max(y, 0), 7), min(max(x, 0), 7)) in channel

    ink = {(y, x) for y, x in channel
           if not all(inside(y + dy, x + dx) for dy, dx in ((-1, 0), (1, 0), (0, -2), (0, -1), (0, 1), (0, 2)))}
    crossed = 2 in (left, right)
    if up == 1 or down == 1:
        top = 0 if up == 1 else 4 if crossed else 3
        bottom = 7 if down == 1 else 2 if crossed else 3
        ink |= {(y, x) for y in range(top, bottom + 1) for x in (3, 4)}
    crossed = 2 in (up, down)
    if left == 1 or right == 1:
        first = 0 if left == 1 else 5 if crossed else 3
        last = 7 if right == 1 else 3 if crossed else 4
        ink |= {(3, x) for x in range(first, last + 1)}
    return bytes(sum(0x80 >> x for x in range(8) if (y, x) in ink) for y in range(8))


def _block_glyphs() -> dict[str, bytes]:
    """The glyphs of code page 437's shades, blocks and box drawings."""
    import unicodedata
    glyphs = {'\u2591': bytes.fromhex('2288228822882288'), '\u2592': bytes.fromhex('55aa55aa55aa55aa'),
              '\u2593': bytes.fromhex('db77dbeedb77dbee'), '\u2588': b'\xff' * 8, '\u2584': bytes(4) + b'\xff' * 4,
              '\u2580': b'\xff' * 4 + bytes(4), '\u258c': b'\xf0' * 8, '\u2590': b'\x0f' * 8,
              '\u25a0': bytes.fromhex('00003c3c3c3c0000')}
    arms = {'UP': (0,), 'RIGHT': (1,), 'DOWN': (2,), 'LEFT': (3,), 'VERTICAL': (0, 2), 'HORIZONTAL': (1, 3)}
    for ch in CP437[179:219]:
        words = unicodedata.name(ch, '').removeprefix('BOX DRAWINGS ').split()
        if not words or ch in glyphs:
            continue
        weight = 2 if words[0] == 'DOUBLE' else 1
        weights = [0, 0, 0, 0]
        for k, word in enumerate(words):
            after = words[k + 1] if k + 1 < len(words) else ''
            for arm in arms.get(word, ()):
                weights[arm] = {'SINGLE': 1, 'DOUBLE': 2}.get(after, weight)
        glyphs[ch] = _box_glyph(*weights)
    return glyphs


_BLOCKS = _block_glyphs()


def glyph(ch: str) -> bytes:
    """The eight rows of a character."""
    code = ord(ch)
    if 32 <= code < 127:
        return FONT_8X8[(code - 32) * 8:(code - 31) * 8]
    return _BLOCKS.get(ch, _MISSING_GLYPH)


# What the screen shows for the control codes PRINT does not act on.
CONTROL_GLYPHS = str.maketrans({1: '\u263a', 2: '\u263b', 3: '\u2665', 4: '\u2666', 5: '\u2663', 6: '\u2660',
                                14: '\u266b', 15: '\u263c', 16: '\u25ba', 17: '\u25c4', 18: '\u2195', 19: '\u203c',
                                20: '\u00b6', 21: '\u00a7', 22: '\u25ac', 23: '\u21a8', 24: '\u2191', 25: '\u2193',
                                26: '\u2192'})


# mode -> (bits a pixel takes in each plane, planes): how GET lays a picture out
# in its array and PAINT reads a pattern.
_DEPTH = {1: (2, 1), 2: (1, 1), 7: (1, 4), 8: (1, 4), 9: (1, 4), 10: (1, 2), 11: (1, 1), 12: (1, 4), 13: (8, 1)}


def image_size(width: int, height: int, mode: int) -> int:
    """The bytes of a picture after its header; `width` counts the bits of a row."""
    return (width + 7) // 8 * _DEPTH[mode][1] * height


def _packed(pixels: np.ndarray, mode: int) -> bytes:
    """Rows of colour numbers as the bytes of the mode: plane after plane for
    each row, blue first, the leftmost pixel in the highest bits."""
    bits, planes = _DEPTH[mode]
    rows, width = pixels.shape
    if bits == 8:
        return pixels.astype(np.uint8).tobytes()
    if bits == 2:
        return np.packbits(np.stack([pixels >> 1 & 1, pixels & 1], axis=2).reshape(rows, 2 * width), axis=1).tobytes()
    return np.packbits(pixels[:, None, :] >> np.arange(planes)[None, :, None] & 1, axis=2).tobytes()


def _unpacked(data: bytes, width: int, rows: int, mode: int) -> np.ndarray:
    """The colour numbers of rows `width` bits wide (_packed's inverse)."""
    bits, planes = _DEPTH[mode]
    raw = np.frombuffer(data, dtype=np.uint8)
    if bits == 8:
        return raw.reshape(rows, width // 8).astype(int)
    flat = np.unpackbits(raw.reshape(rows, planes, -1), axis=2)[:, :, :width].astype(int)
    if bits == 2:
        return flat[:, 0, 0:width // 2 * 2:2] * 2 + flat[:, 0, 1:width // 2 * 2:2]
    return (flat << np.arange(planes)[None, :, None]).sum(axis=1)


def image_bytes(block: np.ndarray, mode: int) -> bytes:
    """What GET stores: the bits of a row, the number of rows, the rows."""
    rows, width = block.shape
    return struct.pack('<HH', width * _DEPTH[mode][0], rows) + _packed(block.astype(int), mode)


def image_of(data: bytes, width: int, height: int, mode: int) -> np.ndarray:
    """The picture PUT draws from the rows GET stored."""
    return _unpacked(data, width, height, mode)


def tile_of(data: bytes, mode: int) -> np.ndarray:
    """PAINT's pattern: rows of eight pixels (four in SCREEN 1), a byte for
    each plane of a row; in SCREEN 13 a byte is the colour of a whole row."""
    planes = _DEPTH[mode][1]
    data = data.ljust(-(-len(data) // planes) * planes, b'\0')
    return _unpacked(data, 8, len(data) // planes, mode)


class Canvas:
    """One SCREEN's framebuffer and drawing state."""

    def __init__(self, mode: int) -> None:
        if mode not in MODES:
            raise ValueError(f"SCREEN {mode} is not a graphics mode ({', '.join(map(str, sorted(MODES)))})")
        self.mode = mode
        self.width, self.height, self.colors = MODES[mode]
        self.pixels = np.zeros((self.height, self.width), dtype=np.uint16)
        self.palette = default_palette(mode)
        self.fg = self.colors - 1 if mode != 13 else 15
        self.bg = 0
        self.view = (0, 0, self.width - 1, self.height - 1)
        self.view_screen = False         # VIEW SCREEN: coordinates stay absolute
        self.window: tuple[float, float, float, float] | None = None
        self.window_screen = False       # WINDOW SCREEN: y grows downward
        self.last = (float(self.width // 2), float(self.height // 2))   # logical
        self.draw_angle = 0.0            # DRAW A/TA, degrees counterclockwise
        self.draw_scale = 4              # DRAW S: units of 1/4 pixel
        self.text_lines = 30 if self.height == 480 else 25
        self.drawn = False

    # ── coordinates ─────────────────────────────────────────────────────

    def to_physical(self, x: float, y: float) -> tuple[float, float]:
        vx1, vy1, vx2, vy2 = self.view
        if self.window is not None:
            wx1, wy1, wx2, wy2 = self.window
            px = vx1 + (x - wx1) * (vx2 - vx1) / (wx2 - wx1)
            if self.window_screen:
                py = vy1 + (y - wy1) * (vy2 - vy1) / (wy2 - wy1)
            else:
                py = vy2 - (y - wy1) * (vy2 - vy1) / (wy2 - wy1)
            return px, py
        if self.view_screen:
            return x, y
        return vx1 + x, vy1 + y

    def to_logical(self, px: float, py: float) -> tuple[float, float]:
        vx1, vy1, vx2, vy2 = self.view
        if self.window is not None:
            wx1, wy1, wx2, wy2 = self.window
            x = wx1 + (px - vx1) * (wx2 - wx1) / (vx2 - vx1)
            if self.window_screen:
                y = wy1 + (py - vy1) * (wy2 - wy1) / (vy2 - vy1)
            else:
                y = wy1 + (vy2 - py) * (wy2 - wy1) / (vy2 - vy1)
            return x, y
        if self.view_screen:
            return px, py
        return px - vx1, py - vy1

    def scale_x(self) -> float:
        """Physical pixels per logical unit along x."""
        if self.window is None:
            return 1.0
        wx1, _, wx2, _ = self.window
        vx1, _, vx2, _ = self.view
        return abs((vx2 - vx1) / (wx2 - wx1))

    def pmap(self, value: float, fn: int) -> float:
        if fn == 0:
            return round(self.to_physical(value, 0)[0])
        if fn == 1:
            return round(self.to_physical(0, value)[1])
        if fn == 2:
            return self.to_logical(value, 0)[0]
        if fn == 3:
            return self.to_logical(0, value)[1]
        raise ValueError("PMAP function must be 0-3")

    def set_view(self, box: tuple[int, int, int, int] | None, screen: bool = False,
                 fill: int | None = None, border: int | None = None) -> None:
        if box is None:
            self.view, self.view_screen = (0, 0, self.width - 1, self.height - 1), False
            return
        x1, y1, x2, y2 = box
        x1, x2 = sorted((max(0, x1), min(self.width - 1, x2)))
        y1, y2 = sorted((max(0, y1), min(self.height - 1, y2)))
        if border is not None:
            self._rect_physical(x1 - 1, y1 - 1, x2 + 1, y2 + 1, border, fill=False, clip=False)
        if fill is not None:
            self.pixels[y1:y2 + 1, x1:x2 + 1] = fill
        self.view, self.view_screen = (x1, y1, x2, y2), screen

    def set_window(self, box: tuple[float, float, float, float] | None, screen: bool = False) -> None:
        if box is None:
            self.window = None
            return
        x1, y1, x2, y2 = box
        if x1 == x2 or y1 == y2:
            raise ValueError("WINDOW needs a non-empty rectangle")
        x1, x2 = sorted((x1, x2))
        y1, y2 = sorted((y1, y2))
        self.window, self.window_screen = (x1, y1, x2, y2), screen

    # ── pixels ──────────────────────────────────────────────────────────

    def _plot(self, px: int, py: int, c: int, clip: bool = True) -> None:
        if clip:
            vx1, vy1, vx2, vy2 = self.view
            if not (vx1 <= px <= vx2 and vy1 <= py <= vy2):
                return
        if 0 <= px < self.width and 0 <= py < self.height:
            self.pixels[py, px] = c % self.colors if self.colors < 256 else c & 0xFF
            self.drawn = True

    def color_or_fg(self, c: int | None) -> int:
        return self.fg if c is None else int(c)

    def pset(self, x: float, y: float, c: int | None = None) -> None:
        px, py = self.to_physical(x, y)
        self._plot(round(px), round(py), self.color_or_fg(c))
        self.last = (x, y)

    def preset(self, x: float, y: float, c: int | None = None) -> None:
        self.pset(x, y, self.bg if c is None else c)

    def point(self, x: float, y: float) -> int:
        px, py = (round(v) for v in self.to_physical(x, y))
        vx1, vy1, vx2, vy2 = self.view
        if not (vx1 <= px <= vx2 and vy1 <= py <= vy2):
            return -1
        return int(self.pixels[py, px])

    def cursor(self, n: int) -> float:
        """POINT(n): 0/1 the physical, 2/3 the logical graphics cursor."""
        if n in (2, 3):
            return self.last[n - 2]
        if n in (0, 1):
            return round(self.to_physical(*self.last)[n])
        raise ValueError("POINT(n) takes 0-3")

    # ── lines and boxes ─────────────────────────────────────────────────

    def _line_physical(self, x1: int, y1: int, x2: int, y2: int, c: int,
                       style: int | None = None, clip: bool = True) -> None:
        dx, dy = abs(x2 - x1), -abs(y2 - y1)
        sx, sy = (1 if x1 < x2 else -1), (1 if y1 < y2 else -1)
        err = dx + dy
        bit = 0
        while True:
            if style is None or (style >> (15 - bit % 16)) & 1:
                self._plot(x1, y1, c, clip)
            bit += 1
            if x1 == x2 and y1 == y2:
                break
            e2 = 2 * err
            if e2 >= dy:
                err += dy
                x1 += sx
            if e2 <= dx:
                err += dx
                y1 += sy

    def _rect_physical(self, x1: int, y1: int, x2: int, y2: int, c: int, fill: bool,
                       style: int | None = None, clip: bool = True) -> None:
        x1, x2 = sorted((x1, x2))
        y1, y2 = sorted((y1, y2))
        if fill:
            if clip:
                vx1, vy1, vx2, vy2 = self.view
                x1, x2, y1, y2 = max(x1, vx1), min(x2, vx2), max(y1, vy1), min(y2, vy2)
            x1, x2 = max(x1, 0), min(x2, self.width - 1)
            y1, y2 = max(y1, 0), min(y2, self.height - 1)
            if x1 <= x2 and y1 <= y2:
                self.pixels[y1:y2 + 1, x1:x2 + 1] = c % self.colors if self.colors < 256 else c & 0xFF
                self.drawn = True
            return
        for a, b, cc, d in ((x1, y1, x2, y1), (x2, y1, x2, y2), (x2, y2, x1, y2), (x1, y2, x1, y1)):
            self._line_physical(a, b, cc, d, c, style, clip)

    def line(self, x1: float, y1: float, x2: float, y2: float, c: int | None = None,
             box: str | None = None, style: int | None = None) -> None:
        p1 = [round(v) for v in self.to_physical(x1, y1)]
        p2 = [round(v) for v in self.to_physical(x2, y2)]
        col = self.color_or_fg(c)
        if box in ('B', 'BF'):
            self._rect_physical(p1[0], p1[1], p2[0], p2[1], col, box == 'BF', style)
        else:
            self._line_physical(p1[0], p1[1], p2[0], p2[1], col, style)
        self.last = (x2, y2)

    # ── circles ─────────────────────────────────────────────────────────

    def default_aspect(self) -> float:
        return 4 / 3 * self.height / self.width

    def circle(self, x: float, y: float, r: float, c: int | None = None,
               start: float | None = None, end: float | None = None,
               aspect: float | None = None) -> None:
        col = self.color_or_fg(c)
        cx, cy = self.to_physical(x, y)
        rp = abs(r) * self.scale_x()
        asp = self.default_aspect() if aspect is None else float(aspect)
        if asp <= 1:
            rx, ry = rp, rp * asp
        else:
            rx, ry = rp / asp, rp
        a0 = 0.0 if start is None else start
        a1 = 2 * math.pi if end is None else end
        for a in (a0, a1):
            if abs(a) > 2 * math.pi + 1e-6:             # a SINGLE holds 2 * PI to 7 digits
                raise ValueError("CIRCLE angles must lie in -2*PI to 2*PI")
        radius0, radius1 = a0 < 0, a1 < 0
        a0, a1 = abs(a0), abs(a1)
        if a1 <= a0:
            a1 += 2 * math.pi
        steps = max(16, int(2 * math.pi * max(rx, ry) * (a1 - a0) / (2 * math.pi)) * 2 + 8)
        prev = None
        for k in range(steps + 1):
            t = a0 + (a1 - a0) * k / steps
            p = (round(cx + rx * math.cos(t)), round(cy - ry * math.sin(t)))
            if prev is None:
                self._plot(p[0], p[1], col)
            else:
                self._line_physical(prev[0], prev[1], p[0], p[1], col)
            prev = p
        centre = (round(cx), round(cy))
        if radius0:
            self._line_physical(centre[0], centre[1], round(cx + rx * math.cos(a0)),
                                round(cy - ry * math.sin(a0)), col)
        if radius1:
            self._line_physical(centre[0], centre[1], round(cx + rx * math.cos(a1)),
                                round(cy - ry * math.sin(a1)), col)
        self.last = (x, y)

    # ── PAINT ───────────────────────────────────────────────────────────

    def paint(self, x: float, y: float, c: int | None = None, border: int | None = None,
              pattern: np.ndarray | None = None) -> None:
        """Flood-fill from (x, y) up to pixels of the border colour, with a
        colour or with a pattern repeated from the screen's corner."""
        from scipy import ndimage
        col = self.color_or_fg(c)
        edge = col if border is None else int(border)
        px, py = (round(v) for v in self.to_physical(x, y))
        vx1, vy1, vx2, vy2 = self.view
        self.last = (x, y)
        if not (vx1 <= px <= vx2 and vy1 <= py <= vy2):
            return
        region = self.pixels[vy1:vy2 + 1, vx1:vx2 + 1]
        if region[py - vy1, px - vx1] == edge:
            return
        labels, _ = ndimage.label(region != edge)
        mask = labels == labels[py - vy1, px - vx1]
        if pattern is None:
            region[mask] = col
        else:
            ys, xs = np.nonzero(mask)
            region[ys, xs] = pattern[(ys + vy1) % pattern.shape[0], (xs + vx1) % pattern.shape[1]]
        self.drawn = True

    # ── DRAW ────────────────────────────────────────────────────────────

    _RE_DRAW_N = re.compile(r'\s*([+-]?\d+(?:\.\d+)?)?')
    _RE_DRAW_M = re.compile(r'\s*([+-]?)\s*(\d+(?:\.\d+)?)\s*,\s*([+-]?)\s*(\d+(?:\.\d+)?)')

    def draw(self, commands: str) -> None:
        """The DRAW macro language: U D L R E F G H [n], M [+|-]x,[+|-]y,
        B (move without drawing) and N (return afterwards) prefixes, A n,
        TA n, C n, S n and P paint,border."""
        pos = 0
        blind = back = False
        text = commands.replace(';', ' ')
        while pos < len(text):
            if text[pos].isspace():
                pos += 1
                continue
            letter = text[pos].upper()
            pos += 1
            if letter in 'BN':
                if letter == 'B':
                    blind = True
                else:
                    back = True
                continue
            if letter == 'T' and pos < len(text) and text[pos].upper() == 'A':
                letter, pos = 'TA', pos + 1
            if letter == 'M':
                m2 = self._RE_DRAW_M.match(text, pos)
                if not m2:
                    raise ValueError(f"DRAW: M needs x,y at {text[pos:pos + 12]!r}")
                pos = m2.end()
                sx, xv, sy, yv = m2.groups()
                if sx or sy:
                    dx = float(xv) * (-1 if sx == '-' else 1)
                    dy = float(yv) * (-1 if sy == '-' else 1)
                    self._draw_move(dx, dy, blind, back, rotate=False)
                else:
                    self._draw_to(float(xv), float(yv), blind, back)
                blind = back = False
                continue
            m = self._RE_DRAW_N.match(text, pos)
            num_text = m.group(1) if m else None
            pos = m.end() if m else pos
            n = float(num_text) if num_text else None
            if letter in 'UDLREFGH':
                units = 1.0 if n is None else n
                step = units * self.draw_scale / 4
                dx, dy = {'U': (0, -1), 'D': (0, 1), 'L': (-1, 0), 'R': (1, 0), 'E': (1, -1),
                          'F': (1, 1), 'G': (-1, 1), 'H': (-1, -1)}[letter]
                self._draw_move(dx * step, dy * step, blind, back, rotate=True)
                blind = back = False
            elif letter == 'A':
                if n is None or int(n) not in (0, 1, 2, 3):
                    raise ValueError("DRAW: A takes 0-3")
                self.draw_angle = 90.0 * int(n)
            elif letter == 'TA':
                if n is None or not -360 <= n <= 360:
                    raise ValueError("DRAW: TA takes -360 to 360")
                self.draw_angle = float(n)
            elif letter == 'C':
                self.fg = int(n or 0)
            elif letter == 'S':
                if n is None or not 1 <= n <= 255:
                    raise ValueError("DRAW: S takes 1-255")
                self.draw_scale = int(n)
            elif letter == 'P':
                m3 = re.match(r'\s*,\s*(\d+)', text[pos:])
                if n is None or not m3:
                    raise ValueError("DRAW: P needs paint,border")
                pos += m3.end()
                self.paint(*self.last, int(n), int(m3.group(1)))
            else:
                raise ValueError(f"DRAW: unknown command {letter!r}")

    def _draw_move(self, dx: float, dy: float, blind: bool, back: bool, rotate: bool) -> None:
        if rotate and self.draw_angle:
            a = math.radians(self.draw_angle)
            dx, dy = dx * math.cos(a) + dy * math.sin(a), -dx * math.sin(a) + dy * math.cos(a)
        px, py = self.to_physical(*self.last)
        self._draw_to_physical(px + dx, py + dy, blind, back)

    def _draw_to(self, x: float, y: float, blind: bool, back: bool) -> None:
        px, py = self.to_physical(x, y)
        self._draw_to_physical(px, py, blind, back)

    def _draw_to_physical(self, px: float, py: float, blind: bool, back: bool) -> None:
        sx, sy = self.to_physical(*self.last)
        if not blind:
            self._line_physical(round(sx), round(sy), round(px), round(py), self.fg)
        if not back:
            self.last = self.to_logical(px, py)

    # ── GET / PUT ───────────────────────────────────────────────────────

    def get_block(self, x1: float, y1: float, x2: float, y2: float) -> np.ndarray:
        p1 = [round(v) for v in self.to_physical(x1, y1)]
        p2 = [round(v) for v in self.to_physical(x2, y2)]
        xa, xb = sorted((p1[0], p2[0]))
        ya, yb = sorted((p1[1], p2[1]))
        if xa < 0 or ya < 0 or xb >= self.width or yb >= self.height:
            raise ValueError("GET: the rectangle leaves the screen")
        return self.pixels[ya:yb + 1, xa:xb + 1].copy()

    def put_block(self, x: float, y: float, block: np.ndarray, action: str = 'XOR') -> None:
        px, py = (round(v) for v in self.to_physical(x, y))
        h, w = block.shape
        if px < 0 or py < 0 or px + w > self.width or py + h > self.height:
            raise ValueError("PUT: the image leaves the screen")
        target = self.pixels[py:py + h, px:px + w]
        block = block.astype(target.dtype)
        top = self.colors - 1
        if action == 'PSET':
            target[:] = block
        elif action == 'PRESET':
            target[:] = top - block
        elif action == 'AND':
            target &= block
        elif action == 'OR':
            target |= block
        elif action == 'XOR':
            target ^= block
        else:
            raise ValueError(f"PUT action {action!r} is not PSET, PRESET, AND, OR or XOR")
        self.drawn = True

    # ── screen ──────────────────────────────────────────────────────────

    def cls(self) -> None:
        vx1, vy1, vx2, vy2 = self.view
        self.pixels[vy1:vy2 + 1, vx1:vx2 + 1] = self.bg
        self.last = self.to_logical((vx1 + vx2) / 2, (vy1 + vy2) / 2)

    # ── text ────────────────────────────────────────────────────────────

    def text_grid(self) -> tuple[int, int, int]:
        """(columns, rows, cell height) of the text in this mode: 8-pixel wide
        cells, 25 rows on 200- and 350-line screens and 30 on 480 lines unless
        WIDTH chose others."""
        return self.width // 8, self.text_lines, self.height // self.text_lines

    def set_text_rows(self, rows: int | None) -> None:
        """WIDTH , rows: 43 rows on 350 lines and 60 on 480 fit 8-line cells."""
        if rows is not None and rows not in {200: (25,), 350: (25, 43), 480: (30, 60)}.get(self.height, (25,)):
            raise ValueError(f"ILLEGAL FUNCTION CALL: {rows} text rows on SCREEN {self.mode}")
        self.text_lines = rows or self.text_lines

    def draw_char(self, ch: str, col: int, row: int) -> None:
        """Draw a character in text cell (col, row), counted from 0, in the
        foreground colour on the background colour."""
        _, _, cell = self.text_grid()
        x0, y0 = col * 8, row * cell
        if x0 + 8 > self.width or y0 + cell > self.height:
            return
        rows = glyph(ch)
        bits = np.array([[(rows[r * 8 // cell] >> (7 - c)) & 1 for c in range(8)] for r in range(cell)],
                        dtype=bool)
        fg = self.fg % self.colors if self.colors < 256 else self.fg & 0xFF
        self.pixels[y0:y0 + cell, x0:x0 + 8] = np.where(bits, fg, self.bg)
        self.drawn = True

    def scroll_text(self, top: int = 1, bottom: int | None = None) -> None:
        """Scroll text rows top..bottom (counted from 1) up one row, clearing
        the bottom one."""
        _, rows, cell = self.text_grid()
        y0, y1 = (top - 1) * cell, (bottom or rows) * cell
        self.pixels[y0:y1 - cell] = self.pixels[y0 + cell:y1].copy()
        self.pixels[y1 - cell:y1] = self.bg

    def char_at(self, col: int, row: int) -> int:
        """The code of the character drawn in text cell (col, row), counted
        from 0, or 0 when the cell holds no character of the font."""
        _, _, cell = self.text_grid()
        block = self.pixels[row * cell:(row + 1) * cell, col * 8:col * 8 + 8] != self.bg
        if not block.any():
            return 32
        rows = [int(''.join('1' if v else '0' for v in block[r * cell // 8]), 2) for r in range(8)]
        found = FONT_8X8.find(bytes(rows))
        while found >= 0 and found % 8:
            found = FONT_8X8.find(bytes(rows), found + 1)
        if found < 0:
            return next((_asc(ch) for ch, shape in _BLOCKS.items() if shape == bytes(rows)), 0)
        return 32 + found // 8

    def set_palette(self, attribute: int | None = None, color: int | None = None) -> None:
        if attribute is None:
            self.palette = default_palette(self.mode)
            return
        if not 0 <= attribute < len(self.palette):
            raise ValueError(f"PALETTE attribute {attribute} out of range")
        assert color is not None
        if self.mode in (12, 13):
            self.palette[attribute] = vga_long(int(color))
        else:
            self.palette[attribute] = ega64(int(color) & 63)

    def rgb(self) -> np.ndarray:
        """The picture as an RGB array (height, width, 3)."""
        lut = np.array(self.palette, dtype=np.uint8)
        return lut[np.clip(self.pixels, 0, len(lut) - 1)]

    # ── output ──────────────────────────────────────────────────────────

    def text_rows(self, max_cols: int = 100, color: bool = True) -> list[str]:
        """The picture as terminal rows of half-block cells (each cell two
        pixels high), shrunk by a whole factor to fit max_cols. Each sample
        shows the pixel of its block that differs most from the background."""
        f = max(1, math.ceil(self.width / max_cols))
        rgb = self.rgb().astype(np.int32)
        bg = np.array(self.palette[self.bg], dtype=np.int32)
        h = (self.height // f) * f
        w = (self.width // f) * f
        blocks = rgb[:h, :w].reshape(h // f, f, w // f, f, 3).transpose(0, 2, 1, 3, 4).reshape(h // f, w // f, f * f, 3)
        dist = np.abs(blocks - bg).sum(axis=3)
        pick = dist.argmax(axis=2)
        small = np.take_along_axis(blocks, pick[:, :, None, None], axis=2)[:, :, 0, :]
        if small.shape[0] % 2:
            small = np.concatenate([small, np.broadcast_to(bg, (1, small.shape[1], 3))], axis=0)
        rows = []
        for top, bottom in zip(small[0::2], small[1::2]):
            if color:
                parts, prev = [], None
                for a, b in zip(top, bottom):
                    key = (tuple(a), tuple(b))
                    if key != prev:
                        parts.append(f"\x1b[38;2;{a[0]};{a[1]};{a[2]}m\x1b[48;2;{b[0]};{b[1]};{b[2]}m")
                        prev = key
                    parts.append('▀')
                rows.append(''.join(parts) + '\x1b[0m')
            else:
                ramp = ' .:-=+*#%@'
                lum = (0.299 * (top + bottom)[:, 0] + 0.587 * (top + bottom)[:, 1]
                       + 0.114 * (top + bottom)[:, 2]) / 2
                bgl = 0.299 * bg[0] + 0.587 * bg[1] + 0.114 * bg[2]
                level = np.abs(lum - bgl) / 255 * (len(ramp) - 1)
                rows.append(''.join(ramp[int(round(v))] for v in level).rstrip())
        return rows


def png_bytes(rgb: np.ndarray) -> bytes:
    """An RGB array (height, width, 3) of uint8 as a PNG file."""
    h, w, _ = rgb.shape
    raw = b''.join(b'\x00' + row.tobytes() for row in np.ascontiguousarray(rgb, dtype=np.uint8))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (struct.pack('>I', len(data)) + tag + data
                + struct.pack('>I', zlib.crc32(tag + data) & 0xFFFFFFFF))

    header = struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0)
    return b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', header) + chunk(b'IDAT', zlib.compress(raw, 9)) + chunk(b'IEND', b'')


def parse_png(data: bytes) -> np.ndarray:
    """Decode a PNG written by png_bytes (8-bit RGB, filter 0) back to an array."""
    assert data[:8] == b'\x89PNG\r\n\x1a\n'
    pos, w, h, idat = 8, 0, 0, b''
    while pos < len(data):
        n = struct.unpack('>I', data[pos:pos + 4])[0]
        tag, body = data[pos + 4:pos + 8], data[pos + 8:pos + 8 + n]
        if tag == b'IHDR':
            w, h = struct.unpack('>II', body[:8])
        elif tag == b'IDAT':
            idat += body
        pos += 12 + n
    raw = zlib.decompress(idat)
    stride = 1 + 3 * w
    rows = [np.frombuffer(raw[k * stride + 1:(k + 1) * stride], dtype=np.uint8).reshape(w, 3)
            for k in range(h)]
    return np.stack(rows)


# ---------------------------------------------------------------------------
# QUBASIC graphics statements: SCREEN modes 1, 2 and 7-13 with PSET, PRESET,
# LINE, CIRCLE, PAINT, DRAW, VIEW, WINDOW, PALETTE, GET and PUT on images,
# PCOPY, and the POINT and PMAP functions (the framebuffer is Canvas, above),
# with PRINT, LOCATE, CLS and INPUT text drawn in the screen's character cells.
#
# A program's picture is drawn as colour half-block cells on a terminal and
# as text shading elsewhere. On a terminal it is redrawn in place while the
# program runs, once the program waits for time or a key or has run for half a
# second; otherwise it is shown when RUN ends. SHOW redraws it and SAVEPNG
# <file> SCREEN writes it as a PNG.
# ---------------------------------------------------------------------------

_RE_STEP_PAREN = re.compile(r'\s*(STEP\b)?\s*\(', re.IGNORECASE)
_PUT_ACTIONS = ('PSET', 'PRESET', 'AND', 'OR', 'XOR')


def _match_paren(text: str, start: int) -> int:
    """Index of the ')' closing the '(' at text[start]."""
    depth, quote = 0, False
    for k in range(start, len(text)):
        ch = text[k]
        if ch == '"':
            quote = not quote
        elif not quote:
            if ch == '(':
                depth += 1
            elif ch == ')':
                depth -= 1
                if depth == 0:
                    return k
    raise ValueError("unbalanced parentheses")


@dataclass
class GraphicsState:
    """A graphics SCREEN's state: the canvas, the text cursor on
    the canvas, the VGA palette ports, and how this run's frames are drawn."""

    canvas: Canvas | None = None                                              # the SCREEN's pixels, None in text mode
    row: int = 1                                                              # the text cursor on a graphics screen,
    col: int = 1                                                              # counted from 1 as LOCATE counts
    dac_index: int = 0                                                        # the VGA palette ports' state
    dac_read: int = 0
    dac_rgb: list[int] = field(default_factory=list)
    live: bool = False                                                        # this run draws its frames in place
    frame_at: float = 0.0                                                     # when the last frame was drawn
    shown: tuple[bytes, bytes] | None = None                                  # that frame's pixels and palette
    run_start: float = 0.0


# X or = and the type byte and two place bytes VARPTR$ gives.
_RE_POINTER = re.compile('([Xx=])[\x02\x03\x04\x08\x14](.)(.)', re.DOTALL)


class GraphicsMixin(LanguageHost):
    """The graphics statements, on a Canvas."""

    def _init_graphics(self) -> None:
        self.graphics = GraphicsState()
        self._def_seg: int | None = None            # DEF SEG: the segment PEEK and POKE address
        self._array_segments: dict[int, tuple[Any, str]] = {}      # VARSEG's segments: (array, element type)
        self._pointers: dict[tuple[Any, ...], tuple[int, LValue]] = {}     # what VARPTR$ has pointed at

    # ── helpers ─────────────────────────────────────────────────────────

    def _gfx(self) -> Canvas:
        if self.graphics.canvas is None:
            raise ValueError("ILLEGAL FUNCTION CALL: graphics need SCREEN 1, 2 or 7-13")
        return self.graphics.canvas

    def _gfx_num(self, expr: str, run_vars: MutableMapping[str, Any]) -> float:
        return float(self._eval_with_vars(expr.strip(), run_vars))

    def _gfx_opt(self, fields: list[str], k: int, run_vars: MutableMapping[str, Any]) -> float | None:
        if k < len(fields) and fields[k].strip():
            return self._gfx_num(fields[k], run_vars)
        return None

    def _gfx_coord(self, text: str, pos: int, run_vars: MutableMapping[str, Any]) -> tuple[float, float, int]:
        """[STEP](x, y) at text[pos:]: the logical point and the index after it."""
        m = _RE_STEP_PAREN.match(text, pos)
        if not m:
            raise ValueError(f"SYNTAX ERROR: expected (x, y) at {text[pos:pos + 16]!r}")
        open_at = m.end() - 1
        close = _match_paren(text, open_at)
        parts = _top_split(text[open_at + 1:close])
        if len(parts) != 2:
            raise ValueError("SYNTAX ERROR: a point is (x, y)")
        x, y = self._gfx_num(parts[0], run_vars), self._gfx_num(parts[1], run_vars)
        if m.group(1):
            lx, ly = self._gfx().last
            x, y = lx + x, ly + y
        return x, y, close + 1

    @staticmethod
    def _gfx_rest(text: str, pos: int) -> list[str]:
        """The comma-separated fields after a point ([] when none)."""
        rest = text[pos:].strip()
        if not rest:
            return []
        if not rest.startswith(','):
            raise ValueError(f"SYNTAX ERROR near {rest[:16]!r}")
        return _top_split(rest[1:])

    # ── SCREEN ──────────────────────────────────────────────────────────

    def _gfx_screen(self, mode: int) -> None:
        """Open a graphics mode with a cleared screen (SCREEN 0 closes it)."""
        if mode == 0:
            self.graphics.canvas = None
            return
        self.graphics.canvas = Canvas(mode)
        self.graphics.row = self.graphics.col = 1

    def _gfx_begin_run(self) -> None:
        if self.graphics.canvas is not None:
            self.graphics.canvas.drawn = False
        self.graphics.live = False
        self.graphics.shown = None
        self.graphics.run_start = time.monotonic()

    def _gfx_present(self) -> None:
        """Show the picture a run drew (on a terminal in colour): in place when
        the run drew frames, else after its output."""
        c = self.graphics.canvas
        if c is None or not c.drawn or isinstance(self.io, NullIO):
            return
        if self.graphics.live:
            self._gfx_draw_in_place(c)
            return
        self._gfx_show()

    def _gfx_frame(self, *, start: bool = False, force: bool = False) -> None:
        """During a run on a terminal, redraw the graphics screen in place when
        it has changed, so an animation shows as it runs. Frames begin when the
        program waits for time or a key (start), or after half a second of
        running, and come at most 15 times a second unless the program is
        about to wait (force)."""
        c = self.graphics.canvas
        if c is None or not c.drawn or getattr(self.io, 'replay', False) or not self._on_terminal():
            return
        now = time.monotonic()
        if not (self.graphics.live or start or now - self.graphics.run_start >= 0.5):
            return
        if self.graphics.live and not force and now - self.graphics.frame_at < 1 / 15:
            return
        frame = (c.pixels.tobytes(), np.asarray(c.palette).tobytes())
        if frame == self.graphics.shown:
            return
        self._gfx_draw_in_place(c)
        self.graphics.shown = frame
        self.graphics.frame_at = now

    def _gfx_draw_in_place(self, c: Canvas) -> None:
        """Draw the screen at the top of the terminal and put the cursor back
        where the program's text output left it; the first frame scrolls the
        text down to make room."""
        cols = min(160, shutil.get_terminal_size((100, 40)).columns - 1)
        rows = [f"SCREEN {c.mode} ({c.width}x{c.height}, {c.colors} colours):"]
        rows += c.text_rows(max(8, cols), color=True)
        if not self.graphics.live:
            self.io.write('\n' * len(rows))
            self.graphics.live = True
        self.io.write('\x1b7\x1b[H' + ('\x1b[K\n').join(rows) + '\x1b[K\x1b8')

    def _gfx_show(self, cols: int | None = None) -> None:
        c = self._gfx()
        color = self._on_terminal()
        if cols is None:
            cols = min(160, shutil.get_terminal_size((100, 40)).columns - 1) if color else 80
        self.io.writeln(f"SCREEN {c.mode} ({c.width}x{c.height}, {c.colors} colours):")
        for row in c.text_rows(max(8, cols), color=color):
            self.io.writeln(row)

    def _gfx_print(self, text: str, newline: bool) -> None:
        """Draw printed text on the graphics screen at its text cursor, wrapping
        at the right edge and scrolling the screen up past the bottom row."""
        c = self.graphics.canvas
        if c is None:
            return
        cols, rows, _ = c.text_grid()
        for ch in text:
            if ch == '\n':
                self._gfx_newline(rows)
                continue
            if ch in '\r\a':
                continue
            if self.graphics.col > cols:
                self._gfx_newline(rows)
            c.draw_char(ch, self.graphics.col - 1, self.graphics.row - 1)
            self.graphics.col += 1
        if newline:
            self._gfx_newline(rows)

    def _gfx_newline(self, rows: int) -> None:
        self.graphics.col = 1
        self.graphics.row += 1
        bottom = min(self.screen.bottom, rows)
        if self.graphics.row > bottom:
            assert self.graphics.canvas is not None
            self.graphics.canvas.scroll_text(self.screen.top, bottom)
            self.graphics.row = bottom

    # ── memory, ports and the BIOS clock ────────────────────────────────

    def _stmt_def_seg(self, stmt: str, run_vars: MutableMapping[str, Any]) -> bool:
        """DEF SEG [= segment] — the segment PEEK, POKE, BSAVE and BLOAD
        address: &HA000 is SCREEN 13's pixels, &HB800 the text screen's
        character and colour bytes, 0 and &H40 the BIOS clock; DEF SEG alone
        returns PEEK and POKE to the memory map."""
        m = re.match(r'DEF\s+SEG\b\s*(?:=\s*(.+))?$', stmt.strip(), re.IGNORECASE)
        if not m:
            return False
        self._def_seg = None if m.group(1) is None else int(self._eval_with_vars(m.group(1), run_vars)) & 0xFFFF
        return True

    def _array_segment(self, name: str) -> int:
        """VARSEG of an array: the segment through which PEEK, POKE, BSAVE and
        BLOAD reach its memory."""
        array = self.arrays[name]
        for seg, (held, _) in self._array_segments.items():
            if held is array:
                return seg
        seg = 0x4000 + len(self._array_segments)
        self._array_segments[seg] = (array, self._array_kind(name))
        return seg

    def _segment_read(self, offset: int) -> int:
        """PEEK under DEF SEG: a byte of the emulated PC memory."""
        seg = self._def_seg or 0
        if seg in self._array_segments:
            return array_bytes(*self._array_segments[seg], offset, 1)[0]
        linear = seg * 16 + offset
        if seg == 0xA000:
            c = self._video13()
            return int(c.pixels.flat[offset]) if c is not None and 0 <= offset < c.pixels.size else 0
        if seg in (0xB800, 0xB000):
            cell, attr = divmod(offset, 2)
            row, col = divmod(cell, self.screen.width)
            if 0 <= row < self.screen.rows:
                return self.screen.attrs[row][col] if attr else _asc(self.screen.cells[row][col]) & 0xFF
            return 0
        if 0x46C <= linear <= 0x46F:                     # BIOS ticks since midnight
            ticks = int(self._seconds_since_midnight() * 18.2065)
            return (ticks >> (8 * (linear - 0x46C))) & 0xFF
        return 0

    def _segment_write(self, offset: int, value: int) -> None:
        """POKE under DEF SEG."""
        seg = self._def_seg or 0
        value = int(value) & 0xFF
        if seg in self._array_segments:
            store_bytes(*self._array_segments[seg], offset, bytes([value]))
        elif seg == 0xA000:
            c = self._video13()
            if c is not None and 0 <= offset < c.pixels.size:
                c.pixels.flat[offset] = value
                c.drawn = True
        elif seg in (0xB800, 0xB000):
            cell, attr = divmod(offset, 2)
            row, col = divmod(cell, self.screen.width)
            if 0 <= row < self.screen.rows:
                if attr:
                    self.screen.attrs[row][col] = value
                else:
                    ch = self.screen.cells[row][col] = CP437[value]
                    if self._on_terminal() and not getattr(self.io, 'replay', False):
                        self.io.write(f'\x1b7\x1b[{row + 1};{col + 1}H{ch.translate(CONTROL_GLYPHS)}\x1b8')

    def _video13(self) -> Canvas | None:
        """SCREEN 13's canvas, whose pixels are the bytes at &HA000; in other
        modes those bytes read 0 and take no writes."""
        c = self.graphics.canvas
        return c if c is not None and c.mode == 13 else None

    @staticmethod
    def _seconds_since_midnight() -> float:
        import datetime
        now = datetime.datetime.now()
        return now.hour * 3600 + now.minute * 60 + now.second + now.microsecond / 1e6

    def _inp(self, port: float) -> int:
        """INP(port): the VGA status (&H3DA, vertical retrace at 70 Hz), palette
        data (&H3C9), the keyboard (&H60, the scan code of the last key); other
        ports read 0."""
        p = int(port) & 0xFFFF
        if p == 0x3DA:
            phase = (time.monotonic() * 70) % 1
            return 9 if phase < 0.15 else 0
        if p == 0x3C9:
            c = self.graphics.canvas
            entry = self.graphics.dac_read // 3
            rgb = c.palette[entry] if c is not None and entry < len(c.palette) else (0, 0, 0)
            self.graphics.dac_read += 1
            return round(rgb[(self.graphics.dac_read - 1) % 3] * 63 / 255)
        if p == 0x60:
            key = self.events.key_buffer[-1] if self.events.key_buffer else ''
            return ord(key[-1]) if key.startswith('\x00') else 0
        return 0

    def _stmt_out(self, stmt: str, run_vars: MutableMapping[str, Any]) -> bool:
        """OUT port, value — &H3C8 picks the palette entry to write, &H3C7 the
        one to read, and three writes to &H3C9 set its red, green and blue
        (0-63); other ports take the value and do nothing."""
        m = re.match(r'OUT\s+(.+)$', stmt.strip(), re.IGNORECASE)
        if not m:
            return False
        parts = _top_split(m.group(1))
        if len(parts) != 2:
            raise ValueError("SYNTAX ERROR: OUT port, value")
        port = int(self._eval_with_vars(parts[0], run_vars)) & 0xFFFF
        value = int(self._eval_with_vars(parts[1], run_vars)) & 0xFF
        if port == 0x3C8:
            self.graphics.dac_index, self.graphics.dac_rgb = value, []
        elif port == 0x3C7:
            self.graphics.dac_read = value * 3
        elif port == 0x3C9:
            self.graphics.dac_rgb.append(value & 63)
            if len(self.graphics.dac_rgb) == 3:
                c = self.graphics.canvas
                if c is not None and self.graphics.dac_index < len(c.palette):
                    r, g, b = (round(v * 255 / 63) for v in self.graphics.dac_rgb)
                    c.palette[self.graphics.dac_index] = (r, g, b)
                    c.drawn = True
                self.graphics.dac_index, self.graphics.dac_rgb = (self.graphics.dac_index + 1) & 0xFF, []
        return True

    def _port_wait(self, port: int, mask: int, xor: int = 0) -> None:
        """WAIT on a port: hold until (INP(port) XOR xor) AND mask is not 0.
        The retrace bit of &H3DA comes 70 times a second at a terminal and at
        once elsewhere; any other port is read once."""
        def ready() -> bool:
            return bool((self._inp(port) ^ xor) & mask)
        if port != 0x3DA or not self._on_terminal():
            return
        deadline = time.monotonic() + 0.1
        while not ready() and time.monotonic() < deadline:
            time.sleep(0.001)

    def _stmt_bsave(self, stmt: str, run_vars: MutableMapping[str, Any]) -> bool:
        """BSAVE file$, offset, length — write bytes of the DEF SEG segment
        after a 7-byte header: a marker, the segment, the offset and the
        length."""
        m = re.match(r'BSAVE\s+(.+)$', stmt.strip(), re.IGNORECASE)
        if not m:
            return False
        parts = _top_split(m.group(1))
        if len(parts) != 3:
            raise ValueError("SYNTAX ERROR: BSAVE file$, offset, length")
        path = self._basic_path(self._file_name_value(parts[0], run_vars), 'BSAVE')
        offset = int(self._eval_with_vars(parts[1], run_vars)) & 0xFFFF
        length = int(self._eval_with_vars(parts[2], run_vars)) & 0xFFFF
        if self._def_seg is None:
            raise ValueError("ILLEGAL FUNCTION CALL: BSAVE needs DEF SEG")
        held = self._array_segments.get(self._def_seg)
        data = array_bytes(*held, offset, length) if held and length else bytes(
            self._segment_read(offset + k) for k in range(length))
        header = bytes([0xFD]) + struct.pack('<HHH', self._def_seg, offset & 0xFFFF, length & 0xFFFF)
        with open(path, 'wb') as fh:
            fh.write(header + data)
        return True

    def _stmt_bload(self, stmt: str, run_vars: MutableMapping[str, Any]) -> bool:
        """BLOAD file$[, offset] — read a BSAVE file into memory at its own
        segment and offset, or at offset in the DEF SEG segment."""
        m = re.match(r'BLOAD\s+(.+)$', stmt.strip(), re.IGNORECASE)
        if not m:
            return False
        parts = _top_split(m.group(1))
        path = self._basic_path(self._file_name_value(parts[0], run_vars), 'BLOAD')
        try:
            raw = open(path, 'rb').read()
        except FileNotFoundError:
            raise RuntimeError(f"FILE NOT FOUND: {parts[0]}") from None
        if len(raw) < 7 or raw[0] != 0xFD:
            raise RuntimeError("BAD FILE FORMAT: not a BSAVE file")
        seg, offset, length = struct.unpack('<HHH', raw[1:7])
        if len(parts) > 1:
            if self._def_seg is None:
                raise ValueError("ILLEGAL FUNCTION CALL: BLOAD to an offset needs DEF SEG")
            seg, offset = self._def_seg, int(self._eval_with_vars(parts[1], run_vars)) & 0xFFFF
        if seg in self._array_segments:
            store_bytes(*self._array_segments[seg], offset, raw[7:7 + length])
            return True
        saved, self._def_seg = self._def_seg, seg
        try:
            for k, b in enumerate(raw[7:7 + length]):
                self._segment_write(offset + k, b)
        finally:
            self._def_seg = saved
        return True

    def _gfx_locate(self, row: int | None, col: int | None) -> None:
        """LOCATE on a graphics screen: move its text cursor."""
        c = self._gfx()
        cols, rows, _ = c.text_grid()
        if row is not None:
            if not 1 <= row <= rows:
                raise ValueError(f"ILLEGAL FUNCTION CALL: LOCATE row {row} (1-{rows})")
            self.graphics.row = row
        if col is not None:
            if not 1 <= col <= cols:
                raise ValueError(f"ILLEGAL FUNCTION CALL: LOCATE column {col} (1-{cols})")
            self.graphics.col = col

    def cmd_show(self, rest: str = '') -> None:
        """SHOW [columns] — draw the graphics screen in the terminal."""
        try:
            self._gfx_show(int(rest) if rest.strip() else None)
        except ValueError as e:
            self.io.writeln(f"?{explain(e)}")

    def _gfx_png(self) -> bytes:
        return png_bytes(self._gfx().rgb())

    # ── statements ──────────────────────────────────────────────────────

    def _gfx_pset(self, stmt: str, run_vars: MutableMapping[str, Any]) -> bool:
        m = re.match(r'\s*(PSET|PRESET)\b', stmt, re.IGNORECASE)
        if not m:
            return False
        c = self._gfx()
        x, y, pos = self._gfx_coord(stmt, m.end(), run_vars)
        fields = self._gfx_rest(stmt, pos)
        col = self._gfx_opt(fields, 0, run_vars)
        colour = None if col is None else int(col)
        if m.group(1).upper() == 'PSET':
            c.pset(x, y, colour)
        else:
            c.preset(x, y, colour)
        return True

    def _gfx_line(self, stmt: str, run_vars: MutableMapping[str, Any]) -> bool:
        m = re.match(r'\s*LINE\b\s*', stmt, re.IGNORECASE)
        if not m or re.match(r'\s*LINE\s+INPUT\b', stmt, re.IGNORECASE):
            return False
        c = self._gfx()
        pos = m.end()
        if stmt[pos:pos + 1] == '-':
            x1, y1 = c.last
            pos += 1
        else:
            x1, y1, pos = self._gfx_coord(stmt, pos, run_vars)
            dash = re.match(r'\s*-', stmt[pos:])
            if not dash:
                raise ValueError("SYNTAX ERROR: LINE (x1, y1)-(x2, y2)")
            pos += dash.end()
        c.last = (x1, y1)
        x2, y2, pos = self._gfx_coord(stmt, pos, run_vars)
        fields = self._gfx_rest(stmt, pos)
        col = self._gfx_opt(fields, 0, run_vars)
        box = fields[1].strip().upper() if len(fields) > 1 and fields[1].strip() else None
        if box not in (None, 'B', 'BF'):
            raise ValueError(f"SYNTAX ERROR: LINE takes B or BF, not {box}")
        style = self._gfx_opt(fields, 2, run_vars)
        c.line(x1, y1, x2, y2, None if col is None else int(col), box,
               None if style is None else int(style) & 0xFFFF)
        return True

    def _gfx_circle(self, stmt: str, run_vars: MutableMapping[str, Any]) -> bool:
        m = re.match(r'\s*CIRCLE\b', stmt, re.IGNORECASE)
        if not m:
            return False
        c = self._gfx()
        x, y, pos = self._gfx_coord(stmt, m.end(), run_vars)
        fields = self._gfx_rest(stmt, pos)
        if not fields or not fields[0].strip():
            raise ValueError("SYNTAX ERROR: CIRCLE (x, y), radius")
        r = self._gfx_num(fields[0], run_vars)
        col = self._gfx_opt(fields, 1, run_vars)
        c.circle(x, y, r, None if col is None else int(col), self._gfx_opt(fields, 2, run_vars),
                 self._gfx_opt(fields, 3, run_vars), self._gfx_opt(fields, 4, run_vars))
        return True

    def _gfx_paint(self, stmt: str, run_vars: MutableMapping[str, Any]) -> bool:
        m = re.match(r'\s*PAINT\b', stmt, re.IGNORECASE)
        if not m:
            return False
        c = self._gfx()
        x, y, pos = self._gfx_coord(stmt, m.end(), run_vars)
        fields = self._gfx_rest(stmt, pos)
        fill = self._safe_eval(fields[0], extra_ns=run_vars) if fields and fields[0].strip() else None
        border = self._gfx_opt(fields, 1, run_vars)
        edge = None if border is None else int(border)
        if isinstance(fill, str):
            if not fill:
                raise ValueError("ILLEGAL FUNCTION CALL: PAINT with an empty pattern")
            c.paint(x, y, None, edge, pattern=tile_of(bytes_of(fill), c.mode))
        else:
            c.paint(x, y, None if fill is None else round_half_even(fill), edge)
        return True

    def _gfx_draw(self, stmt: str, run_vars: MutableMapping[str, Any]) -> bool:
        m = re.match(r'\s*DRAW\b\s*(.*)$', stmt, re.IGNORECASE)
        if not m or not m.group(1).strip():
            return False
        commands = self._safe_eval(m.group(1), extra_ns=run_vars)
        if not isinstance(commands, str):
            raise ValueError("TYPE MISMATCH: DRAW takes a string")
        self._gfx().draw(self._follow_pointers(commands, run_vars))
        return True

    def _follow_pointers(self, commands: str, run_vars: MutableMapping[str, Any]) -> str:
        """A DRAW or PLAY string with what VARPTR$ stands for in its place:
        the commands of the string after X, the number after =."""
        def value(m: re.Match) -> str:
            at = _asc(m.group(2)) + 256 * _asc(m.group(3))
            held = next((lv for n, lv in self._pointers.values() if n == at), None)
            if held is None:
                raise ValueError("ILLEGAL FUNCTION CALL: no variable there (use VARPTR$)")
            v = self._read_lvalue(held, run_vars)
            if isinstance(v, str) != (m.group(1) in 'Xx'):
                raise ValueError("TYPE MISMATCH: X takes a string's VARPTR$ and = a number's")
            return self._follow_pointers(v, run_vars) if isinstance(v, str) else f'{v:g}'
        return _RE_POINTER.sub(value, commands)

    def _gfx_view(self, stmt: str, run_vars: MutableMapping[str, Any]) -> bool:
        m = re.match(r'\s*VIEW\b\s*(SCREEN\b)?\s*', stmt, re.IGNORECASE)
        if not m:
            return False
        vp = re.match(r'\s*VIEW\s+PRINT\b\s*(?:(.+?)\s+TO\s+(.+))?$', stmt, re.IGNORECASE)
        if vp:
            rows = self.graphics.canvas.text_grid()[1] if self.graphics.canvas is not None else self.screen.rows
            if vp.group(1) is None:
                self.screen.top, self.screen.bottom = 1, rows
            else:
                top = int(self._eval_with_vars(vp.group(1), run_vars))
                bottom = int(self._eval_with_vars(vp.group(2), run_vars))
                if not 1 <= top <= bottom <= rows:
                    raise ValueError(f"ILLEGAL FUNCTION CALL: VIEW PRINT {top} TO {bottom}")
                self.screen.top, self.screen.bottom = top, bottom
            return True
        c = self._gfx()
        pos = m.end()
        if not stmt[pos:].strip():
            c.set_view(None)
            return True
        x1, y1, pos = self._gfx_coord(stmt, pos, run_vars)
        dash = re.match(r'\s*-', stmt[pos:])
        if not dash:
            raise ValueError("SYNTAX ERROR: VIEW (x1, y1)-(x2, y2)")
        x2, y2, pos = self._gfx_coord(stmt, pos + dash.end(), run_vars)
        fields = self._gfx_rest(stmt, pos)
        fill = self._gfx_opt(fields, 0, run_vars)
        border = self._gfx_opt(fields, 1, run_vars)
        c.set_view((round(x1), round(y1), round(x2), round(y2)), screen=bool(m.group(1)),
                   fill=None if fill is None else int(fill),
                   border=None if border is None else int(border))
        return True

    def _gfx_window(self, stmt: str, run_vars: MutableMapping[str, Any]) -> bool:
        m = re.match(r'\s*WINDOW\b\s*(SCREEN\b)?\s*', stmt, re.IGNORECASE)
        if not m:
            return False
        c = self._gfx()
        pos = m.end()
        if not stmt[pos:].strip():
            c.set_window(None)
            return True
        saved, c.window = c.window, None      # the corners are plain numbers
        try:
            x1, y1, pos = self._gfx_coord(stmt, pos, run_vars)
            dash = re.match(r'\s*-', stmt[pos:])
            if not dash:
                raise ValueError("SYNTAX ERROR: WINDOW (x1, y1)-(x2, y2)")
            x2, y2, pos = self._gfx_coord(stmt, pos + dash.end(), run_vars)
        except ValueError:
            c.window = saved
            raise
        c.set_window((x1, y1, x2, y2), screen=bool(m.group(1)))
        return True

    def _gfx_palette(self, stmt: str, run_vars: MutableMapping[str, Any]) -> bool:
        m = re.match(r'\s*PALETTE\b\s*(USING\b)?\s*(.*)$', stmt, re.IGNORECASE)
        if not m:
            return False
        if self.graphics.canvas is None:           # the text screen's colours are the terminal's
            return True
        c = self._gfx()
        if m.group(1):
            name = re.match(r'([A-Za-z_][\w.]*[%&!#]?)', m.group(2).strip())
            if not name or name.group(1) not in self.arrays:
                raise ValueError("PALETTE USING needs an array")
            values = list(self.arrays[name.group(1)])
            for attr, colour in enumerate(values[:len(c.palette)]):
                if int(colour) >= 0:
                    c.set_palette(attr, int(colour))
            return True
        fields = _top_split(m.group(2)) if m.group(2).strip() else []
        if not fields:
            c.set_palette()
        elif len(fields) == 2:
            c.set_palette(int(self._gfx_num(fields[0], run_vars)), int(self._gfx_num(fields[1], run_vars)))
        else:
            raise ValueError("SYNTAX ERROR: PALETTE [attribute, colour]")
        return True

    def _gfx_pcopy(self, stmt: str, run_vars: MutableMapping[str, Any]) -> bool:
        """PCOPY source, destination: one display page here, so nothing moves."""
        return bool(re.match(r'\s*PCOPY\b', stmt, re.IGNORECASE))

    def _gfx_array_target(self, text: str, run_vars: MutableMapping[str, Any]) -> tuple[Any, int, str]:
        """(array, byte offset, element type) of the array, or the element a
        picture starts at, that GET or PUT names."""
        m = re.match(r'\s*([A-Za-z_][\w.]*[%&!#]?)\s*(?:\((.*)\))?\s*$', text)
        if not m:
            raise ValueError(f"SYNTAX ERROR: expected an array, got {text.strip()!r}")
        subs = [self._gfx_num(s, run_vars) for s in self._split_arg_list(m.group(2))] if (m.group(2) or '').strip() else []
        return self._memory_index(m.group(1), subs)

    def _gfx_get(self, stmt: str, run_vars: MutableMapping[str, Any]) -> bool:
        m = re.match(r'\s*GET\b\s*(?=STEP\b|\()', stmt, re.IGNORECASE)
        if not m:
            return False
        c = self._gfx()
        x1, y1, pos = self._gfx_coord(stmt, m.end(), run_vars)
        dash = re.match(r'\s*-', stmt[pos:])
        if not dash:
            raise ValueError("SYNTAX ERROR: GET (x1, y1)-(x2, y2), array")
        c.last = (x1, y1)
        x2, y2, pos = self._gfx_coord(stmt, pos + dash.end(), run_vars)
        fields = self._gfx_rest(stmt, pos)
        if len(fields) != 1:
            raise ValueError("SYNTAX ERROR: GET (x1, y1)-(x2, y2), array")
        array, offset, kind = self._gfx_array_target(fields[0], run_vars)
        store_bytes(array, kind, offset, image_bytes(c.get_block(x1, y1, x2, y2), c.mode))
        return True

    def _gfx_put(self, stmt: str, run_vars: MutableMapping[str, Any]) -> bool:
        m = re.match(r'\s*PUT\b\s*(?=STEP\b|\()', stmt, re.IGNORECASE)
        if not m:
            return False
        c = self._gfx()
        x, y, pos = self._gfx_coord(stmt, m.end(), run_vars)
        fields = self._gfx_rest(stmt, pos)
        if not fields:
            raise ValueError("SYNTAX ERROR: PUT (x, y), array[, action]")
        array, offset, kind = self._gfx_array_target(fields[0], run_vars)
        action = fields[1].strip().upper() if len(fields) > 1 and fields[1].strip() else 'XOR'
        if action not in _PUT_ACTIONS:
            raise ValueError(f"SYNTAX ERROR: PUT action {action}")
        width, height = struct.unpack('<HH', array_bytes(array, kind, offset, 4))
        room = max(len(array) * struct.calcsize('<' + ELEMENT_FORMAT[kind]) - offset - 4, 0)
        need = image_size(width, height, c.mode)
        if not width or not height or need > room:
            raise ValueError(f"ILLEGAL FUNCTION CALL: {fields[0].strip()} holds no image (use GET first)")
        block = image_of(array_bytes(array, kind, offset + 4, need), width, height, c.mode)
        c.put_block(x, y, block, action)
        c.last = (x, y)
        return True

    # ── functions ───────────────────────────────────────────────────────

    def _gfx_point(self, *args: float) -> float:
        """POINT(x, y): the colour there (-1 outside the viewport); POINT(n):
        the graphics cursor, 0/1 physical and 2/3 logical coordinates."""
        c = self._gfx()
        if len(args) == 2:
            return float(c.point(args[0], args[1]))
        if len(args) == 1:
            return float(c.cursor(int(args[0])))
        raise ValueError("POINT takes (x, y) or (n)")

    def _gfx_pmap(self, value: float, fn: float) -> float:
        """PMAP(coordinate, n): 0/1 logical to physical x/y, 2/3 back."""
        return float(self._gfx().pmap(value, int(fn)))

    @staticmethod
    def _gfx_modes() -> str:
        return ', '.join(str(m) for m in sorted(MODES))


# ---------------------------------------------------------------------------
# QUBASIC sound: PLAY's music macro language, SOUND and BEEP. At an
# interactive terminal with AUDIO ON they play through the speaker, foreground
# music (MF, the default) holding the program until it ends and background
# music (MB) queueing behind what is playing; everywhere they are
# also gathered into a waveform that SAVEWAV writes as a WAV file.
#
# PLAY takes notes A-G with # or + (sharp) and - (flat), N n (note
# number 0-84, 0 a rest), O n (octave 0-6, middle C starts octave 3), < and >,
# L n (default length 1-64), T n (tempo, quarter notes a minute, 32-255),
# P n or R n (pause), dots (each adds half the previous value), MN, ML and
# MS (normal, legato, staccato) and MF, MB (foreground or background). SOUND
# frequency, duration takes the duration in clock ticks (18.2 a second);
# frequency 32767 is silence.
# ---------------------------------------------------------------------------

TICKS_PER_SECOND = 18.2
SAMPLE_RATE = 22050
_NOTE_SEMITONE = {'C': 0, 'D': 2, 'E': 4, 'F': 5, 'G': 7, 'A': 9, 'B': 11}


def note_frequency(n: int) -> float:
    """Hz of note number n (1-84); N 37 is middle C, the C of octave 3."""
    return 261.6255653 * 2 ** ((n - 37) / 12)


@dataclass
class PlayState:
    """What PLAY remembers from one string to the next."""
    tempo: int = 120
    length: int = 4
    octave: int = 4
    articulation: float = 7 / 8
    background: bool = False             # MB: queue behind the music playing


def parse_play(text: str, state: PlayState) -> list[tuple[float, float]]:
    """(frequency, seconds) events for a PLAY string; frequency 0 is silence."""
    events: list[tuple[float, float]] = []
    s = text.upper().replace(' ', '')
    pos = 0

    def number() -> int | None:
        nonlocal pos
        m = re.match(r'\d+', s[pos:])
        if not m:
            return None
        pos += m.end()
        return int(m.group())

    def dots(base: float) -> float:
        nonlocal pos
        total, add = base, base
        while pos < len(s) and s[pos] == '.':
            add /= 2
            total += add
            pos += 1
        return total

    def whole() -> float:
        return 4 * 60.0 / state.tempo

    while pos < len(s):
        ch = s[pos]
        pos += 1
        if ch in _NOTE_SEMITONE:
            semitone = _NOTE_SEMITONE[ch]
            if pos < len(s) and s[pos] in '#+':
                semitone += 1
                pos += 1
            elif pos < len(s) and s[pos] == '-':
                semitone -= 1
                pos += 1
            n = number()
            if n is not None and not 1 <= n <= 64:
                raise ValueError(f"PLAY: note length {n} is not 1-64")
            seconds = dots(whole() / (n or state.length))
            note = 12 * state.octave + semitone + 1
            freq = note_frequency(note)
            events.append((freq, seconds * state.articulation))
            if state.articulation < 1:
                events.append((0.0, seconds * (1 - state.articulation)))
        elif ch == 'N':
            n = number()
            if n is None or not 0 <= n <= 84:
                raise ValueError("PLAY: N takes 0-84")
            seconds = dots(whole() / state.length)
            if n == 0:
                events.append((0.0, seconds))
            else:
                events.append((note_frequency(n), seconds * state.articulation))
                if state.articulation < 1:
                    events.append((0.0, seconds * (1 - state.articulation)))
        elif ch == 'O':
            n = number()
            if n is None or not 0 <= n <= 6:
                raise ValueError("PLAY: O takes 0-6")
            state.octave = n
        elif ch == '<':
            state.octave = max(0, state.octave - 1)
        elif ch == '>':
            state.octave = min(6, state.octave + 1)
        elif ch == 'L':
            n = number()
            if n is None or not 1 <= n <= 64:
                raise ValueError("PLAY: L takes 1-64")
            state.length = n
        elif ch == 'T':
            n = number()
            if n is None or not 32 <= n <= 255:
                raise ValueError("PLAY: T takes 32-255")
            state.tempo = n
        elif ch in 'PR':
            n = number()
            if n is None or not 1 <= n <= 64:
                raise ValueError(f"PLAY: {ch} takes 1-64")
            events.append((0.0, dots(whole() / n)))
        elif ch == 'M':
            kind = s[pos:pos + 1]
            pos += 1
            if kind == 'N':
                state.articulation = 7 / 8
            elif kind == 'L':
                state.articulation = 1.0
            elif kind == 'S':
                state.articulation = 3 / 4
            elif kind in ('F', 'B'):
                state.background = kind == 'B'
            else:
                raise ValueError(f"PLAY: unknown M{kind}")
        elif ch == ';':
            continue
        else:
            raise ValueError(f"PLAY: unknown command {ch!r}")
    return events


def synthesize(events: list[tuple[float, float]], rate: int = SAMPLE_RATE) -> np.ndarray:
    """A mono 16-bit waveform: each tone a softened square wave."""
    chunks = []
    for freq, seconds in events:
        n = max(0, int(round(seconds * rate)))
        if n == 0:
            continue
        if freq <= 0:
            chunks.append(np.zeros(n))
            continue
        t = np.arange(n) / rate
        wave_ = np.sign(np.sin(2 * np.pi * freq * t)) * 0.3
        ramp = min(n // 2, int(0.004 * rate))
        if ramp:
            env = np.ones(n)
            env[:ramp] = np.linspace(0, 1, ramp)
            env[-ramp:] = np.linspace(1, 0, ramp)
            wave_ *= env
        chunks.append(wave_)
    if not chunks:
        return np.zeros(0, dtype=np.int16)
    return (np.concatenate(chunks) * 32767).astype(np.int16)


def wav_bytes(samples: np.ndarray, rate: int = SAMPLE_RATE) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(samples.astype('<i2').tobytes())
    return buf.getvalue()


# ---------------------------------------------------------------------------
# The keyboard, as INKEY$ and the event traps see it: a key with a
# character reads as that character, any other key as CHR$(0) followed by its
# scan code. KEY(1)-KEY(10) trap F1-F10, KEY(11)-KEY(14) the up, left, right
# and down arrows, KEY(30) and KEY(31) F11 and F12, and KEY(15)-KEY(25) the
# keys a program defines with KEY n, CHR$(flags) + CHR$(scan code).
# ---------------------------------------------------------------------------

_SCAN = {'F1': 59, 'F2': 60, 'F3': 61, 'F4': 62, 'F5': 63, 'F6': 64, 'F7': 65, 'F8': 66,
         'F9': 67, 'F10': 68, 'F11': 133, 'F12': 134, 'UP': 72, 'LEFT': 75, 'RIGHT': 77,
         'DOWN': 80, 'HOME': 71, 'END': 79, 'PGUP': 73, 'PGDN': 81, 'INS': 82, 'DEL': 83}
# The escape sequences terminals send for those keys (after ESC).
_ESCAPES = {'[A': 'UP', '[B': 'DOWN', '[C': 'RIGHT', '[D': 'LEFT', 'OA': 'UP', 'OB': 'DOWN',
            'OC': 'RIGHT', 'OD': 'LEFT', 'OP': 'F1', 'OQ': 'F2', 'OR': 'F3', 'OS': 'F4',
            '[11~': 'F1', '[12~': 'F2', '[13~': 'F3', '[14~': 'F4', '[15~': 'F5', '[17~': 'F6',
            '[18~': 'F7', '[19~': 'F8', '[20~': 'F9', '[21~': 'F10', '[23~': 'F11', '[24~': 'F12',
            '[H': 'HOME', '[F': 'END', 'OH': 'HOME', 'OF': 'END', '[1~': 'HOME', '[4~': 'END',
            '[5~': 'PGUP', '[6~': 'PGDN', '[2~': 'INS', '[3~': 'DEL'}
# Scan codes of the character keys, for the keys KEY 15-25 define.
_SCAN_CHARS = {1: '\x1b', 2: '1!', 3: '2@', 4: '3#', 5: '4$', 6: '5%', 7: '6^', 8: '7&', 9: '8*',
               10: '9(', 11: '0)', 12: '-_', 13: '=+', 14: '\x08', 15: '\t', 16: 'qQ', 17: 'wW',
               18: 'eE', 19: 'rR', 20: 'tT', 21: 'yY', 22: 'uU', 23: 'iI', 24: 'oO', 25: 'pP',
               28: '\r\n', 30: 'aA', 31: 'sS', 32: 'dD', 33: 'fF', 34: 'gG', 35: 'hH', 36: 'jJ',
               37: 'kK', 38: 'lL', 44: 'zZ', 45: 'xX', 46: 'cC', 47: 'vV', 48: 'bB', 49: 'nN',
               50: 'mM', 57: ' '}


def special_key(name: str) -> str:
    """INKEY$'s two-character code for a key without a character."""
    return '\x00' + chr(_SCAN[name])


KEY_TRAP_KEYS = {**{n: special_key(f'F{n}') for n in range(1, 11)},
                 11: special_key('UP'), 12: special_key('LEFT'), 13: special_key('RIGHT'),
                 14: special_key('DOWN'), 30: special_key('F11'), 31: special_key('F12')}


def defined_keys(code: str) -> set[str]:
    """The keys a KEY 15-25 definition (shift flags, then a scan code) matches."""
    if len(code) != 2:
        raise ValueError("ILLEGAL FUNCTION CALL: KEY n, CHR$(flags) + CHR$(scan code)")
    scan = ord(code[1])
    keys = set(_SCAN_CHARS.get(scan, ''))
    keys |= {'\x00' + chr(scan)}
    return keys


def split_keys(data: str) -> list[str]:
    """Characters and terminal escape sequences, as INKEY$ keys."""
    keys: list[str] = []
    i = 0
    by_length = sorted(_ESCAPES, key=len, reverse=True)
    while i < len(data):
        if data[i] == '\x1b' and i + 1 < len(data):
            seq = next((s for s in by_length if data.startswith(s, i + 1)), None)
            if seq is not None:
                keys.append(special_key(_ESCAPES[seq]))
                i += 1 + len(seq)
                continue
        keys.append(data[i])
        i += 1
    return keys


def read_terminal_keys(wait: bool = False) -> list[str]:
    """The keys waiting at an interactive terminal (at least one when wait is
    set), in INKEY$'s form; none when input is not a terminal."""
    try:
        if not (sys.stdin and sys.stdin.isatty()):
            return []
        if sys.platform == 'win32':
            import msvcrt
            keys: list[str] = []
            while wait or msvcrt.kbhit():
                ch = msvcrt.getwch()
                keys.append('\x00' + msvcrt.getwch() if ch in ('\x00', '\xe0') else ch)
                wait = False
            return keys
        import select
        import termios
        import tty
        fd = sys.stdin.fileno()
        old = termios.tcgetattr(fd)
        try:
            tty.setcbreak(fd)
            data = ''
            while select.select([fd], [], [], None if wait and not data else 0)[0]:
                data += os.read(fd, 64).decode('utf-8', 'replace')
                wait = False
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)
        return split_keys(data)
    except (OSError, ValueError, ImportError):
        return []


class Speaker:
    """Plays a waveform through the system's audio: winsound on Windows,
    afplay, paplay or aplay elsewhere; silent when there is none."""

    def __init__(self) -> None:
        self._proc: Any = None
        self._files: list[str] = []
        self._player: str | None = None
        if sys.platform != 'win32':
            self._player = next((p for p in (shutil.which(n) for n in ('afplay', 'paplay', 'aplay')) if p), None)

    def available(self) -> bool:
        return sys.platform == 'win32' or self._player is not None

    def _temp_wav(self, data: bytes) -> str:
        import tempfile
        for old in self._files[:-1]:
            try:
                os.remove(old)
                self._files.remove(old)
            except OSError:
                pass
        fd, path = tempfile.mkstemp(suffix='.wav', prefix='qubasic-')
        with os.fdopen(fd, 'wb') as fh:
            fh.write(data)
        self._files.append(path)
        return path

    def play(self, samples: np.ndarray, *, wait: bool) -> bool:
        """Play samples, waiting until they finish or not; False when no player
        is available."""
        if not self.available():
            return False
        data = wav_bytes(samples)
        self.stop()
        if sys.platform == 'win32':
            import winsound
            if wait:
                winsound.PlaySound(data, winsound.SND_MEMORY)
            else:
                winsound.PlaySound(self._temp_wav(data), winsound.SND_FILENAME | winsound.SND_ASYNC)
            return True
        import subprocess
        assert self._player is not None
        proc = subprocess.Popen([self._player, self._temp_wav(data)],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if wait:
            proc.wait()
        else:
            self._proc = proc
        return True

    def stop(self) -> None:
        """Stop background playback."""
        if self._proc is not None:
            self._proc.terminate()
            self._proc = None
        elif sys.platform == 'win32':
            import winsound
            winsound.PlaySound(None, winsound.SND_PURGE)


@dataclass
class SoundState:
    """PLAY, SOUND and BEEP: PLAY's settings, the notes this run made, whether
    they sound (AUDIO), the speaker, and the background music queue on the
    clock's time."""

    play: PlayState = field(default_factory=lambda: PlayState())           # octave, length, tempo, style
    events: list[tuple[float, float]] = field(default_factory=list)        # (frequency, seconds), for SAVEWAV
    audio: bool = True                                                     # AUDIO ON | OFF
    speaker: Speaker = field(default_factory=lambda: Speaker())
    queue: list[tuple[float, float, float]] = field(default_factory=list)  # background music: (frequency, start, end)
    clock: Callable[[], float] = time.monotonic


class SoundMixin(LanguageHost):
    """PLAY, SOUND and BEEP: played at a terminal, gathered for SAVEWAV."""

    def _init_sound(self) -> None:
        self.sound = SoundState()

    def _audio_on(self) -> bool:
        """Whether sound plays through the speaker: AUDIO ON, at an interactive
        terminal, outside agent mode and the replayed shots of a live run."""
        return (self.sound.audio and self._on_terminal() and not self.agent_mode
                and not getattr(self.io, 'replay', False))

    def _sound_out(self, events: list[tuple[float, float]], background: bool) -> None:
        """Queue tones behind the background music (MB), or play them now and
        hold the program until they end (MF); off the speaker only the
        background queue's timing is kept, for ON PLAY."""
        if background:
            now = self.sound.clock()
            self.sound.queue = [e for e in self.sound.queue if e[2] > now]
            start = self.sound.queue[-1][2] if self.sound.queue else now
            for freq, seconds in events:
                self.sound.queue.append((freq, start, start + seconds))
                start += seconds
            if self._audio_on():
                self.sound.speaker.play(synthesize([(f, e - max(s, now)) for f, s, e in self.sound.queue]),
                                   wait=False)
            return
        if not self._audio_on() or not events:
            return
        samples = synthesize(events)
        if not self.sound.speaker.play(samples, wait=True):
            time.sleep(len(samples) / SAMPLE_RATE)

    def _bg_remaining(self) -> int:
        """Notes still to play in the background music queue."""
        now = self.sound.clock()
        return sum(1 for freq, _, end in self.sound.queue if end > now and freq > 0)

    def cmd_audio(self, rest: str = '') -> None:
        """AUDIO [ON | OFF] — play PLAY, SOUND and BEEP through the speaker at an interactive terminal (on by default), or only gather them for SAVEWAV; no argument shows the setting."""
        arg = rest.strip().upper()
        if arg in ('ON', 'OFF'):
            self.sound.audio = arg == 'ON'
        elif arg:
            self.io.writeln("?USAGE: AUDIO [ON | OFF]")
            return
        where = '' if self.sound.speaker.available() else ' (no audio player found)'
        self.io.writeln(f"AUDIO {'ON' if self.sound.audio else 'OFF'}{where}")

    def _sound_seconds(self) -> float:
        return sum(seconds for _, seconds in self.sound.events)

    def _stmt_play(self, stmt: str, run_vars: MutableMapping[str, Any]) -> bool:
        """PLAY string: queue its notes."""
        m = re.match(r'\s*PLAY\b\s*(.*)$', stmt, re.IGNORECASE)
        if not m or not m.group(1).strip():
            return False
        if re.match(r'(ON|OFF|STOP)\s*$', m.group(1).strip(), re.IGNORECASE):
            self._set_play_trap(m.group(1).strip().upper())
            return True
        text = self._safe_eval(m.group(1), extra_ns=run_vars)
        if not isinstance(text, str):
            raise ValueError("TYPE MISMATCH: PLAY takes a string")
        events = parse_play(self._follow_pointers(text, run_vars), self.sound.play)
        self.sound.events.extend(events)
        self._sound_out(events, self.sound.play.background)
        return True

    def _stmt_sound(self, stmt: str, run_vars: MutableMapping[str, Any]) -> bool:
        """SOUND frequency, duration: a tone of duration clock ticks."""
        m = re.match(r'\s*SOUND\b\s*(.*)$', stmt, re.IGNORECASE)
        if not m:
            return False
        parts = [p.strip() for p in _top_split(m.group(1))]
        if len(parts) != 2 or not all(parts):
            raise ValueError("SYNTAX ERROR: SOUND frequency, duration")
        freq = float(self._eval_with_vars(parts[0], run_vars))
        ticks = float(self._eval_with_vars(parts[1], run_vars))
        if not (37 <= freq <= 32767 or freq == 0) or not 0 <= ticks <= 65535:
            raise ValueError(f"ILLEGAL FUNCTION CALL: SOUND {freq:g}, {ticks:g}")
        tone = (0.0 if freq >= 32767 else freq, ticks / TICKS_PER_SECOND)      # 0 and 32767 are a rest
        self.sound.events.append(tone)
        self._sound_out([tone], self.sound.play.background)
        return True

    def _sound_beep(self) -> None:
        self.sound.events.append((800.0, 0.25))
        self._sound_out([(800.0, 0.25)], False)

    def cmd_savewav(self, rest: str) -> None:
        """SAVEWAV <file> [CLEAR] — write the sound PLAY, SOUND and BEEP made as a
        WAV file (22050 Hz, mono); CLEAR starts the next recording afresh."""
        parts = rest.split()
        if not parts:
            self.io.writeln("?USAGE: SAVEWAV <file> [CLEAR]")
            return
        try:
            path = self._sanitize_path(parts[0])
        except ValueError as e:
            self.io.writeln(f"?SAVEWAV ERROR: {explain(e)}")
            return
        checked = self._check_agent_path(path, "SAVEWAV")
        if checked is None:
            return
        path = checked if checked.lower().endswith('.wav') else checked + '.wav'
        if not self.sound.events:
            self.io.writeln("?NO SOUND — PLAY, SOUND or BEEP first")
            return
        try:
            with open(path, 'wb') as fh:
                fh.write(wav_bytes(synthesize(self.sound.events)))
        except OSError as e:
            self.io.writeln(f"?SAVEWAV ERROR: {explain(e)}")
            return
        self.io.writeln(f"SAVED {self._sound_seconds():.2f} s of sound to {path}")
        if len(parts) > 1 and parts[1].upper() == 'CLEAR':
            self.sound.events.clear()


# ---------------------------------------------------------------------------
# QUBASIC screen control — SCREEN, COLOR, CLS, LOCATE, PLAY, prompt.
# ---------------------------------------------------------------------------

@dataclass
class TextScreen:
    """The text screen, 80x25 unless WIDTH changes it, kept beside the
    terminal for SCREEN(), CSRLIN and the text video memory at &HB800: its
    characters and attributes, the cursor, the rows VIEW PRINT scrolls, and the
    COLOR codes."""

    width: int = 80
    rows: int = 25
    cells: list[list[str]] = field(default_factory=lambda: [[' '] * 80 for _ in range(25)])  # characters by row
    attrs: list[list[int]] = field(default_factory=lambda: [[7] * 80 for _ in range(25)])    # attributes by row
    row: int = 1                                                                             # cursor row (CSRLIN), counted from 1
    col: int = 0                                                                             # cursor column (POS), counted from 0
    top: int = 1                                                                             # VIEW PRINT: the first row that scrolls
    bottom: int = 25                                                                         # and the last
    fg: str = ''                                                                             # COLOR foreground escape
    bg: str = ''                                                                             # COLOR background escape


class ScreenMixin(LanguageHost):
    """Screen control commands for the terminal."""

    def _init_screen(self) -> None:
        self.screen = TextScreen()
        self._prompt: str = '] '

    def _text_put(self, text: str, newline: bool) -> None:
        """Copy printed text onto the text screen at the cursor, wrapping at
        its right edge and scrolling the VIEW PRINT rows, and leave the cursor
        after it."""
        s = self.screen
        for ch in text:
            if ch == '\n' or s.col >= s.width:
                self._text_newline()
                if ch == '\n':
                    continue
            if ch in '\r\a':
                continue
            s.cells[s.row - 1][s.col] = ch
            s.col += 1
        if newline:
            self._text_newline()

    def _text_newline(self) -> None:
        s = self.screen
        s.col = 0
        s.row += 1
        if s.row > s.bottom:
            top, bottom = s.top - 1, s.bottom
            s.cells[top:bottom] = s.cells[top + 1:bottom] + [[' '] * s.width]
            s.attrs[top:bottom] = s.attrs[top + 1:bottom] + [[7] * s.width]
            s.row = s.bottom

    def _text_clear(self) -> None:
        s = self.screen
        for r in range(s.top - 1, s.bottom):
            s.cells[r] = [' '] * s.width
            s.attrs[r] = [7] * s.width
        s.row, s.col = s.top, 0

    def _text_resize(self, width: int, rows: int) -> None:
        """WIDTH: a cleared text screen of another size."""
        s = self.screen
        s.width, s.rows = width, rows
        s.cells = [[' '] * width for _ in range(rows)]
        s.attrs = [[7] * width for _ in range(rows)]
        s.top, s.bottom, s.row, s.col = 1, rows, 1, 0

    def _csrlin(self) -> int:
        """CSRLIN: the cursor's row."""
        return self.graphics.row if self.graphics.canvas is not None else self.screen.row

    def _screen_fn(self, row: float, col: float, colorflag: float = 0) -> int:
        """SCREEN(row, column[, 1]): the character code at a text position,
        or with 1 its colour attribute."""
        r, c = round_half_even(row), round_half_even(col)
        canvas = self.graphics.canvas
        if canvas is not None:
            cols, rows, _ = canvas.text_grid()
            if not (1 <= r <= rows and 1 <= c <= cols):
                raise ValueError(f"ILLEGAL FUNCTION CALL: SCREEN({r}, {c})")
            return canvas.fg if colorflag else canvas.char_at(c - 1, r - 1)
        if not (1 <= r <= self.screen.rows and 1 <= c <= self.screen.width):
            raise ValueError(f"ILLEGAL FUNCTION CALL: SCREEN({r}, {c})")
        return self.screen.attrs[r - 1][c - 1] if colorflag else _asc(self.screen.cells[r - 1][c - 1])

    _DISPLAY_NAMES = {0: 'text', 1: 'histogram', 2: 'statevector', 3: 'Bloch',
                      4: 'density', 5: 'circuit'}
    _DISPLAY_WORDS = {'TEXT': 0, 'HIST': 1, 'HISTOGRAM': 1, 'STATE': 2, 'STATEVECTOR': 2,
                      'BLOCH': 3, 'DENSITY': 4, 'CIRCUIT': 5}

    def cmd_screen(self, rest: str) -> None:
        """SCREEN [mode] — open a graphics mode (1, 2, 7-13) or return to
        text (0); 3-5 also choose how RUN shows results, as DISPLAY does."""
        arg = rest.split(',')[0].strip()
        if not arg:
            canvas = self.graphics.canvas
            if canvas is not None:
                self.io.writeln(f"SCREEN {canvas.mode} ({canvas.width}x{canvas.height}, "
                                f"{canvas.colors} colours)")
            else:
                self.io.writeln(f"SCREEN 0 (text); DISPLAY {self._DISPLAY_NAMES[self._screen_mode]}")
            return
        try:
            mode = int(arg)
        except ValueError:
            self.io.writeln("?USAGE: SCREEN <mode>")
            return
        if mode == 0 or mode in self._GRAPHICS_MODES:
            self._gfx_screen(mode)
            if mode:
                c = self.graphics.canvas
                assert c is not None
                self.io.writeln(f"SCREEN {mode} ({c.width}x{c.height}, {c.colors} colours)")
            else:
                self.io.writeln("SCREEN 0 (text)")
        elif 3 <= mode <= 5:
            self.cmd_display(str(mode))
        else:
            self.io.writeln(f"?SCREEN {mode}: use 0, {self._gfx_modes()} (3-5 set DISPLAY)")

    _GRAPHICS_MODES = (1, 2, 7, 8, 9, 10, 11, 12, 13)

    def cmd_display(self, rest: str) -> None:
        """DISPLAY [TEXT|HIST|STATE|BLOCH|DENSITY|CIRCUIT | 0-5] — what RUN shows
        after the histogram (the statevector, Bloch spheres, density matrix or
        circuit), or nothing extra."""
        arg = rest.strip().upper()
        if not arg:
            self.io.writeln(f"DISPLAY {self._DISPLAY_NAMES[self._screen_mode]}")
            return
        mode = self._DISPLAY_WORDS.get(arg)
        if mode is None and arg.isdigit() and 0 <= int(arg) <= 5:
            mode = int(arg)
        if mode is None:
            self.io.writeln("?USAGE: DISPLAY TEXT|HIST|STATE|BLOCH|DENSITY|CIRCUIT")
            return
        self._screen_mode = mode
        self.io.writeln(f"DISPLAY {self._DISPLAY_NAMES[mode]}")


    def cmd_color(self, rest: str) -> None:
        """COLOR foreground[, background] — set terminal colors (on a graphics
        SCREEN, the drawing and background colour numbers)."""
        if self.graphics.canvas is not None:
            self._stmt_color('COLOR ' + rest, self.variables)
            return
        from qubasic_core.parser import RE_COLOR
        m = RE_COLOR.match(f"COLOR {rest}")
        if not m:
            self.io.writeln("?USAGE: COLOR <fg>[, <bg>]")
            return
        self.screen.fg = m.group(1).lower()
        self.screen.bg = m.group(2).lower() if m.group(2) else ''
        # Apply via ANSI if Rich is not available
        colors = {
            'black': 30, 'red': 31, 'green': 32, 'yellow': 33,
            'blue': 34, 'magenta': 35, 'cyan': 36, 'white': 37,
        }
        fg_code = colors.get(self.screen.fg, 37)
        if self.screen.bg:
            bg_code = colors.get(self.screen.bg, 40) + 10
            self.io.write(f"\033[{fg_code};{bg_code}m")
        else:
            self.io.write(f"\033[{fg_code}m")
        self.io.writeln(f"COLOR {self.screen.fg}" + (f", {self.screen.bg}" if self.screen.bg else ""))

    def cmd_cls(self) -> None:
        """CLS — clear the screen (on a graphics SCREEN, the picture)."""
        if self.graphics.canvas is not None:
            self.graphics.canvas.cls()
            return
        self.io.write('\033[2J\033[H')

    def cmd_locate(self, rest: str) -> None:
        """LOCATE row, col — position cursor."""
        from qubasic_core.parser import RE_LOCATE
        m = RE_LOCATE.match(f"LOCATE {rest}")
        if not m:
            self.io.writeln("?USAGE: LOCATE <row>, <col>")
            return
        row, col = int(m.group(1)), int(m.group(2))
        self.io.write(f"\033[{row};{col}H")

    def cmd_play(self, rest: str = '') -> None:
        """PLAY ["music"] — queue a PLAY string for SAVEWAV, or ring the terminal
        bell (PLAY n rings it n times)."""
        if rest.strip() and not rest.strip().isdigit():
            self._stmt_play('PLAY ' + rest, self.variables)
            self.io.writeln(f"PLAY: {self._sound_seconds():.2f} s queued (SAVEWAV <file> saves it)")
            return
        count = 1
        if rest.strip():
            try:
                count = int(rest.strip())
            except ValueError:
                pass
        for _ in range(count):
            self.io.write('\a')

    def cmd_prompt(self, rest: str) -> None:
        """PROMPT <string> — set the REPL prompt."""
        if not rest.strip():
            self.io.writeln(f"PROMPT = {self._prompt!r}")
            return
        text = rest.strip()
        if (text.startswith('"') and text.endswith('"')) or \
           (text.startswith("'") and text.endswith("'")):
            text = text[1:-1]
        self._prompt = text
        self.io.writeln(f"PROMPT = {self._prompt!r}")


# ---------------------------------------------------------------------------
# QUBASIC file statements: OPEN (INPUT, OUTPUT, APPEND, RANDOM, BINARY),
# CLOSE, PRINT #, WRITE # (StatementMixin), INPUT #, LINE INPUT #, FIELD, LSET,
# RSET, GET #, PUT #, SEEK, LPRINT; the FREEFILE, LOF, EOF, LOC, SEEK and
# INPUT$ functions; and KILL, NAME, MKDIR, RMDIR, CHDIR and FILES.
#
# File numbers are expressions (OPEN f$ FOR INPUT AS #fn). A RANDOM file holds
# records of LEN bytes (128 by default), read and written whole: through the
# variables a FIELD statement lays over the record buffer (set with LSET and
# RSET), or as one variable (a number, a string or a TYPE record). A BINARY
# file reads and writes variables at byte positions. In both, an INTEGER takes
# 2 bytes, a LONG or SINGLE 4 and a DOUBLE 8, little endian, and a string one
# byte per character (code page 437). Sequential files are UTF-8 text (see
# TextFile). SCRN:, CONS:, KYBD:, LPTn: and NUL open as devices (DeviceFile).
#
# Paths are relative to the directory CHDIR sets (the working directory at
# first) and stay inside the working directory.
# ---------------------------------------------------------------------------

_RE_OPEN = re.compile(
    r'OPEN\s+(?P<file>.+?)\s+FOR\s+(?P<mode>INPUT|OUTPUT|APPEND|RANDOM|BINARY)\b'
    r'(?:\s+ACCESS\s+(?:READ\s+WRITE|READ|WRITE))?'
    r'(?:\s+(?:SHARED|LOCK\s+READ\s+WRITE|LOCK\s+READ|LOCK\s+WRITE))?'
    r'\s+AS\s+#?\s*(?P<num>.+?)'
    r'(?:\s+LEN\s*=\s*(?P<len>.+?))?'
    r'(?:\s+ENCODING\s+"?(?P<enc>[^"]*)"?)?\s*$', re.IGNORECASE)
# The short form: OPEN mode$, [#]n, file$[, reclen]
_RE_OPEN_OLD = re.compile(r'OPEN\s+(?P<mode>"[IOARB]"|\w+\$?)\s*,\s*#?\s*(?P<rest>.+)$', re.IGNORECASE)
_OLD_MODES = {'I': 'INPUT', 'O': 'OUTPUT', 'A': 'APPEND', 'R': 'RANDOM', 'B': 'BINARY'}
_NUM_FORMATS = {'INTEGER': '<h', 'LONG': '<i', 'SINGLE': '<f', 'DOUBLE': '<d'}


@dataclass
class RecordFile:
    """A RANDOM or BINARY file's state beyond the open handle."""
    mode: str                         # 'RANDOM' or 'BINARY'
    reclen: int = 128
    fields: list[tuple[str, int]] = field(default_factory=list)   # (variable, width)
    last: int = 0                     # LOC: last record (RANDOM) or byte (BINARY)
    next: int = 1                     # SEEK: next record or byte position
    past_end: bool = False            # the last GET read beyond the end


def file_encoding(path: str) -> str:
    """How a text file is written: UTF-8 when it reads as that, else code page 437."""
    try:
        with open(path, encoding='utf-8') as f:
            while f.read(1 << 16):
                pass
    except UnicodeDecodeError:
        return 'cp437'
    return 'utf-8'


# INPUT #'s items: blanks and line ends before one are passed over. A number
# (True) ends at a blank, a comma or the line's end; a string in quotes at the
# closing quote and any other at a comma or the line's end.
_RE_ITEM = {True: re.compile(rb'[ \t\r\n]*([^ \t\r\n,]*)[ \t]*(?:,|\r\n?|\n)?'),
            False: re.compile(rb'[ \t\r\n]*(?:"([^"]*)"?[ \t]*|([^\r\n,]*))(?:,|\r\n?|\n)?')}
_BLANK = b' \t\r\n'


class TextFile:
    """A file opened FOR INPUT, OUTPUT or APPEND: UTF-8 text, or code page 437
    when the file to read or add to is not UTF-8. ENCODING names another
    encoding, or binary (a byte a character, LF at the end of a line)."""

    def __init__(self, path: str, mode: str, encoding: str = '') -> None:
        self.name, self.mode = path, {'INPUT': 'r', 'OUTPUT': 'w', 'APPEND': 'a'}[mode]
        binary = encoding.lower() == 'binary'
        self.newline = b'\n' if binary else os.linesep.encode()
        self.encoding = 'cp437' if binary else encoding or (
            file_encoding(path) if mode != 'OUTPUT' and os.path.isfile(path) else 'utf-8')
        codecs.lookup(self.encoding)
        self.raw: IO[bytes] = open(path, self.mode + 'b')
        self.end = self.size()
        if mode == 'INPUT' and self.raw.read(3) != b'\xef\xbb\xbf':       # past a UTF-8 file's mark
            self.raw.seek(0)

    @classmethod
    def over(cls, raw: IO[bytes], position: int) -> TextFile:
        """The text of an open BINARY file from a byte position on."""
        text = cls.__new__(cls)
        text.name, text.mode, text.encoding, text.raw = raw.name, 'r', 'cp437', raw
        text.end = text.size()
        text.seek(position)
        return text

    # ── writing ─────────────────────────────────────────────────────────

    def write(self, text: str, newline: bool = False) -> None:
        """Add text, and a line end after it when asked."""
        self.raw.write(text.encode(self.encoding, 'replace') + (self.newline if newline else b''))
        self.raw.flush()

    # ── reading ─────────────────────────────────────────────────────────

    def ahead(self, count: int) -> bytes:
        """Up to `count` bytes from here on, without moving."""
        at = self.raw.tell()
        data = self.raw.read(max(0, min(count, self.end - at)))
        self.raw.seek(at)
        return data

    def skip(self, count: int) -> None:
        self.raw.seek(count, os.SEEK_CUR)

    def _take(self, pattern: re.Pattern[bytes]) -> re.Match[bytes]:
        """Match what comes next, however far it reaches, and move past it."""
        count = 256
        while True:
            data = self.ahead(count)
            m = pattern.match(data)
            assert m is not None                       # both patterns match anything
            if len(data) < count or m.end() < len(data):
                self.skip(m.end())
                return m
            count *= 4

    def item(self, number: bool) -> str | None:
        """INPUT #'s next number or string; None at the end of the file."""
        m = self._take(_RE_ITEM[number])
        if not m.group().strip(_BLANK) and self.at_end():
            return None
        return next((g for g in m.groups() if g is not None), b'').decode(self.encoding, 'replace')

    def line(self) -> str | None:
        """The next line without its end; None at the end of the file."""
        if self.at_end():
            return None
        return self._take(_RE_LINE).group(1).decode(self.encoding, 'replace')

    def read(self, count: int = sys.maxsize) -> str:
        """The next `count` characters, fewer at the end."""
        decoder, text = codecs.getincrementaldecoder(self.encoding)('replace'), ''
        while len(text) < count:                       # a character takes a byte or more
            data = self.ahead(count - len(text))
            if not data:
                break
            self.skip(len(data))
            text += decoder.decode(data)
        return text

    def at_end(self) -> bool:
        return self.raw.tell() >= self.end

    # ── position ────────────────────────────────────────────────────────

    def tell(self) -> int:
        return self.raw.tell()

    def seek(self, position: int) -> None:
        self.raw.seek(position)

    def size(self) -> int:
        self.raw.flush()
        return os.fstat(self.raw.fileno()).st_size

    def flush(self) -> None:
        self.raw.flush()

    def close(self) -> None:
        self.raw.close()


_RE_LINE = re.compile(rb'([^\r\n]*)(?:\r\n?|\n)?')


@dataclass
class FileState:
    """The numbered files a program has open and the printer: the handles and
    their OPEN modes, record bookkeeping, PRINT # columns, CHDIR's directory,
    and LPRINT's file and column."""

    handles: dict[int, Any] = field(default_factory=dict)         # open files by number: TextFile, or raw with a record
    modes: dict[int, str] = field(default_factory=dict)           # OPEN mode by number (FILEATTR)
    records: dict[int, RecordFile] = field(default_factory=dict)  # RANDOM and BINARY bookkeeping
    cols: dict[int, int] = field(default_factory=dict)            # PRINT # cursor column by number
    cwd: str = ''                                                 # CHDIR: relative to the working directory
    printer: str | None = None                                    # LPRINT's file (None: the screen)
    printer_col: int = 0                                          # printer column (LPOS)


_RE_DEVICE = re.compile(r'(SCRN|CONS|KYBD|LPT[1-3]|COM[1-4]):.*$|(CON|PRN|NUL|LPT[1-3])$', re.IGNORECASE)


class DeviceFile(TextFile):
    """A device OPEN names as a file: what is written goes to `put`, and `ask`
    gives the lines typed (None where there are none)."""

    def __init__(self, name: str, mode: str, put: Callable[[str, bool], None], ask: Callable[[], str] | None) -> None:
        self.name, self.mode, self.encoding = name, 'r' if mode == 'INPUT' else 'w', 'utf-8'
        self.put, self.ask = put, ask
        self.typed = b''

    def write(self, text: str, newline: bool = False) -> None:
        self.put(text, newline)

    def ahead(self, count: int) -> bytes:
        if not self.typed and self.ask is not None:
            self.typed = self.ask().encode() + b'\n'
        return self.typed[:count]

    def skip(self, count: int) -> None:
        self.typed = self.typed[count:]

    def read(self, count: int = 1) -> str:
        text = ''
        while len(text) < count and (more := super().read(count - len(text))):
            text += more
        return text

    def at_end(self) -> bool:
        return self.ask is None

    def tell(self) -> int:
        return 0

    def seek(self, position: int) -> None:
        raise RuntimeError(f"BAD FILE MODE: {self.name} has no positions")

    def size(self) -> int:
        return 0

    def flush(self) -> None:
        """Everything is written at once."""

    def close(self) -> None:
        """A device stays as it is."""


class FileIOMixin(LanguageHost):
    """Numbered file handles."""

    def _init_file_handles(self) -> None:
        self.files = FileState()

    # ── paths and numbers ───────────────────────────────────────────────

    def _basic_path(self, name: str, cmd: str) -> str:
        """A file name from a BASIC statement, resolved against CHDIR's
        directory; it may not leave the working directory."""
        if not name or not name.strip():
            raise RuntimeError("BAD FILE NAME: empty")
        if any(ord(c) < 32 for c in name):
            raise RuntimeError("BAD FILE NAME: control characters")
        name = name.strip()
        if name.startswith('\\\\') or os.path.isabs(name) or re.match(r'^[A-Za-z]:', name) or name.startswith(('//', '\\')):
            raise RuntimeError(f"PERMISSION DENIED: {name} is an absolute path")
        path = os.path.normpath(os.path.join(self.files.cwd or '.', name.replace('\\', '/')))
        if path == '..' or path.startswith('..' + os.sep):
            raise RuntimeError(f"PERMISSION DENIED: {name} is outside the working directory")
        if self.agent_mode:
            checked = self._check_agent_path(path, cmd)
            if checked is None:
                raise RuntimeError(f"PERMISSION DENIED: {name} is outside the working directory")
            path = checked
        return path

    def _file_name_value(self, text: str, run_vars: MutableMapping[str, Any]) -> str:
        """A file-name expression; a bare unquoted name stands for itself."""
        text = text.strip()
        try:
            value = self._safe_eval(text, extra_ns=run_vars)
        except Exception:
            return text
        return value if isinstance(value, str) else text

    def _file_number(self, text: str, run_vars: MutableMapping[str, Any]) -> int:
        n = int(round(float(self._safe_eval(text.strip().lstrip('#').strip(), extra_ns=run_vars))))
        if not 1 <= n <= 255:
            raise RuntimeError(f"BAD FILE NAME OR NUMBER: #{n}")
        return n

    # ── OPEN and CLOSE ──────────────────────────────────────────────────

    def _parse_open(self, stmt: str, run_vars: MutableMapping[str, Any]) -> tuple[str, str, int, int, str]:
        """(file name, mode, number, record length, encoding) of an OPEN."""
        text = stmt.strip()
        m = _RE_OPEN.match(text)
        if m:
            name = self._file_name_value(m.group('file'), run_vars)
            mode = m.group('mode').upper()
            num = self._file_number(m.group('num'), run_vars)
            reclen = int(round(float(self._safe_eval(m.group('len'), extra_ns=run_vars)))) if m.group('len') else 128
            return name, mode, num, reclen, (m.group('enc') or '').strip()
        m = _RE_OPEN_OLD.match(text)
        if m:
            letter = str(self._safe_eval(m.group('mode'), extra_ns=run_vars)).strip().upper()[:1]
            parts = _top_split(m.group('rest'))
            if letter not in _OLD_MODES or len(parts) not in (2, 3):
                raise ValueError('SYNTAX ERROR: OPEN mode$, #n, file$[, reclen]')
            num = self._file_number(parts[0], run_vars)
            name = self._file_name_value(parts[1], run_vars)
            reclen = int(round(float(self._safe_eval(parts[2], extra_ns=run_vars)))) if len(parts) == 3 else 128
            return name, _OLD_MODES[letter], num, reclen, ''
        raise ValueError('SYNTAX ERROR: OPEN "file" FOR INPUT|OUTPUT|APPEND|RANDOM|BINARY AS #n [LEN = n]')

    def _open_file(self, rest: str, run_vars: MutableMapping[str, Any] | None = None) -> tuple[int, str, str]:
        """Open `file FOR mode AS #n ...` (the text after OPEN); returns
        (number, path, mode) or raises the error ON ERROR traps."""
        rv = self.variables if run_vars is None else run_vars
        name, mode, num, reclen, enc = self._parse_open('OPEN ' + rest, rv)
        if num in self.files.handles:
            raise RuntimeError(f"FILE ALREADY OPEN: #{num}")
        device = _RE_DEVICE.match(name.strip())
        if device:
            self.files.handles[num] = self._device_file((device.group(1) or device.group(2)).upper(), mode)
            self.files.modes[num] = mode
            return num, name.strip(), mode
        path = self._basic_path(name, 'OPEN')
        if mode == 'INPUT' and not os.path.isfile(path):
            raise RuntimeError(f"FILE NOT FOUND: {name}")
        folder = os.path.dirname(path)
        if folder and not os.path.isdir(folder):
            raise RuntimeError(f"PATH NOT FOUND: {name}")
        if os.path.isdir(path):
            raise RuntimeError(f"PATH/FILE ACCESS ERROR: {name} is a directory")
        if mode in ('RANDOM', 'BINARY'):
            if not 1 <= reclen <= 32767:
                raise RuntimeError(f"BAD RECORD LENGTH: {reclen}")
            if not os.path.isfile(path):
                open(path, 'wb').close()
            self.files.handles[num] = open(path, 'r+b')
            self.files.records[num] = RecordFile(mode, reclen)
        else:
            self.files.handles[num] = TextFile(path, mode, enc)
        self.files.modes[num] = mode
        return num, path, mode

    def _device_file(self, device: str, mode: str) -> DeviceFile:
        """SCRN:, CONS: and CON are the screen, KYBD: and CON (read) the
        keyboard, LPTn: and PRN the printer, and NUL nothing at all."""
        if device.startswith('COM'):
            raise RuntimeError(f"DEVICE UNAVAILABLE: {device}:")
        if mode in ('RANDOM', 'BINARY') or device == 'KYBD' and mode != 'INPUT' or mode == 'INPUT' and device not in (
                'KYBD', 'CON', 'CONS', 'NUL'):
            raise RuntimeError(f"BAD FILE MODE: {device} FOR {mode}")

        def printed(text: str, newline: bool) -> None:
            self._to_printer(text + ('\n' if newline else ''))

        def shown(text: str, newline: bool) -> None:
            if device != 'NUL':
                self._emit_text(text, newline)
        return DeviceFile(device, mode, printed if device.startswith(('LPT', 'PRN')) else shown,
                          None if device == 'NUL' else lambda: self.io.read_line(''))

    def cmd_open(self, rest: str) -> None:
        """OPEN file FOR INPUT|OUTPUT|APPEND|RANDOM|BINARY AS #n [LEN = n] — open a file."""
        try:
            handle, path, mode_str = self._open_file(rest)
        except Exception as e:
            self.io.writeln(f"?OPEN ERROR: {explain(e)}")
            return
        self.io.writeln(f"OPENED #{handle} ({path}, {mode_str})")

    def _close_file(self, handle: int) -> bool:
        f = self.files.handles.pop(handle, None)
        self.files.cols.pop(handle, None)
        self.files.records.pop(handle, None)
        self.files.modes.pop(handle, None)
        if f is None:
            return False
        f.close()
        return True

    _FILE_MODE_NUMBERS = {'INPUT': 1, 'OUTPUT': 2, 'RANDOM': 4, 'APPEND': 8, 'BINARY': 32}

    def _fileattr(self, handle: float, attribute: float) -> int:
        """FILEATTR(n, 1) is file n's mode (1 INPUT, 2 OUTPUT, 4 RANDOM, 8
        APPEND, 32 BINARY); FILEATTR(n, 2) its handle number."""
        n = int(handle)
        if n not in self.files.handles:
            raise RuntimeError(f"BAD FILE NAME OR NUMBER: #{n}")
        if int(attribute) == 1:
            return self._FILE_MODE_NUMBERS[self.files.modes.get(n, 'OUTPUT')]
        if int(attribute) == 2:
            return n + 4
        raise ValueError(f"ILLEGAL FUNCTION CALL: FILEATTR({n}, {attribute})")

    def _stmt_lock(self, stmt: str, run_vars: MutableMapping[str, Any]) -> bool:
        """LOCK | UNLOCK [#]n[, record | [start] TO end] — accepted for an open
        file; one program holds its files alone."""
        m = re.match(r'(?:UN)?LOCK\s+#?\s*([^,]+)', stmt.strip(), re.IGNORECASE)
        if not m:
            return False
        n = int(self._eval_with_vars(m.group(1), run_vars))
        if n not in self.files.handles:
            raise RuntimeError(f"BAD FILE NAME OR NUMBER: #{n}")
        return True

    def _stmt_reset_files(self, stmt: str) -> bool:
        """RESET with nothing after it closes every file (RESET q resets a
        qubit)."""
        if stmt.strip().upper() != 'RESET':
            return False
        for handle in list(self.files.handles):
            self._close_file(handle)
        return True

    def _stmt_shell(self, stmt: str, run_vars: MutableMapping[str, Any]) -> bool:
        """SHELL [command$] — run a command in the system shell and print its
        output; refused in agent mode."""
        m = re.match(r'SHELL\b\s*(.*)$', stmt.strip(), re.IGNORECASE)
        if not m:
            return False
        if self.agent_mode:
            raise RuntimeError("PERMISSION DENIED: SHELL is off in agent mode")
        command = self._safe_eval(m.group(1), extra_ns=run_vars) if m.group(1).strip() else ''
        if not isinstance(command, str):
            raise ValueError("TYPE MISMATCH: SHELL takes a string")
        if not command:
            raise ValueError("ILLEGAL FUNCTION CALL: SHELL needs a command here")
        import subprocess
        done = subprocess.run(command, shell=True, capture_output=True, text=True,
                              cwd=os.path.join(os.getcwd(), self.files.cwd) if self.files.cwd else None)
        for line in (done.stdout + done.stderr).splitlines():
            self.io.writeln(line)
        return True

    def _environ_fn(self, key: Any) -> str:
        """ENVIRON$(name$) is that environment variable ("" when unset);
        ENVIRON$(n) the nth NAME=value entry. Agent mode reads none."""
        if self.agent_mode:
            return ''
        if isinstance(key, str):
            return os.environ.get(key.upper(), os.environ.get(key, ''))
        entries = [f'{k}={v}' for k, v in os.environ.items()]
        n = int(key)
        return entries[n - 1] if 1 <= n <= len(entries) else ''

    def _stmt_environ(self, stmt: str, run_vars: MutableMapping[str, Any]) -> bool:
        """ENVIRON "NAME=value" — set an environment variable for this
        session and what it runs; refused in agent mode."""
        m = re.match(r'ENVIRON\s+(.+)$', stmt.strip(), re.IGNORECASE)
        if not m:
            return False
        if self.agent_mode:
            raise RuntimeError("PERMISSION DENIED: ENVIRON is off in agent mode")
        text = self._safe_eval(m.group(1), extra_ns=run_vars)
        if not isinstance(text, str) or '=' not in text:
            raise ValueError('ILLEGAL FUNCTION CALL: ENVIRON "NAME=value"')
        name, value = text.split('=', 1)
        if value:
            os.environ[name.strip().upper()] = value
        else:
            os.environ.pop(name.strip().upper(), None)
        return True

    @staticmethod
    def _erdev() -> int:
        """ERDEV: the last device error (none occur here)."""
        return 0

    @staticmethod
    def _erdev_str() -> str:
        """ERDEV$: the device of the last device error."""
        return ''

    def _close_list(self, text: str, run_vars: MutableMapping[str, Any]) -> list[int]:
        if not text.strip():
            closed = list(self.files.handles)
            for h in closed:
                self._close_file(h)
            return closed
        closed = []
        for tok in _top_split(text):
            if tok.strip():
                h = self._file_number(tok, run_vars)
                self._close_file(h)
                closed.append(h)
        return closed

    def cmd_close(self, rest: str) -> None:
        """CLOSE [#n[, #m ...]] — close files (every file with no number)."""
        try:
            closed = self._close_list(rest, self.variables)
        except Exception as e:
            self.io.writeln(f"?CLOSE ERROR: {explain(e)}")
            return
        self.io.writeln("CLOSED ALL" if not rest.strip() else
                        "CLOSED " + ', '.join(f"#{h}" for h in closed))

    def _stmt_open_close(self, stmt: str, run_vars: MutableMapping[str, Any]) -> bool:
        """OPEN and CLOSE in a program: silent, failures raised for ON ERROR."""
        word = stmt.strip().split(None, 1)
        if not word:
            return False
        if word[0].upper() == 'OPEN':
            if getattr(self.io, 'replay', False):
                _, mode, _, _, _ = self._parse_open(stmt, run_vars)
                if mode != 'INPUT':
                    return True     # later live shots leave the first shot's file alone
            self._open_file(stmt.strip()[4:].strip(), run_vars)
            return True
        if word[0].upper() == 'CLOSE':
            self._close_list(word[1] if len(word) > 1 else '', run_vars)
            return True
        return False

    # ── sequential files ────────────────────────────────────────────────

    def _writable(self, handle: int) -> TextFile:
        """The open file for handle; BAD FILE NAME OR NUMBER (52) when it is
        not open and BAD FILE MODE (54) when it cannot be written."""
        if handle not in self.files.handles:
            raise RuntimeError(f"BAD FILE NAME OR NUMBER: #{handle} is not open")
        if handle in self.files.records:
            raise RuntimeError(f"BAD FILE MODE: #{handle} is a {self.files.records[handle].mode} file")
        f = self.files.handles[handle]
        if f.mode == 'r':
            raise RuntimeError(f"BAD FILE MODE: #{handle} is open for input")
        return f

    def _write_to_handle(self, handle: int, text: str, newline: bool = True) -> bool:
        if getattr(self.io, 'replay', False):
            return True     # later live shots write nothing; the first shot did
        self._writable(handle).write(text, newline)
        return True

    def _split_handle(self, text: str) -> tuple[str, str] | None:
        """'#n, rest' -> ('n', 'rest'): the file number before the first
        top-level comma."""
        parts = _top_split(text, ',')
        if len(parts) < 2:
            return None
        return parts[0].strip(), ','.join(parts[1:])

    def _exec_print_file(self, stmt: str, run_vars: MutableMapping[str, Any]) -> bool:
        """PRINT #n, list — what PRINT would show, written to the file
        (PRINT #n, USING fmt$; values formats as PRINT USING)."""
        m = re.match(r'\s*PRINT\s*#\s*(.+)$', stmt, re.IGNORECASE)
        if not m:
            return False
        split = self._split_handle(m.group(1))
        if split is None:
            raise ValueError("SYNTAX ERROR: PRINT #n, list")
        handle = self._file_number(split[0], run_vars)
        data = split[1].strip()
        um = re.match(r'USING\s+(.+)$', data, re.IGNORECASE)
        col = self.files.cols.get(handle, 0)
        if um:
            head, *tail = _top_split(um.group(1), ';')
            text, newline = self._using_text(head.strip(), ';'.join(tail), run_vars)
        else:
            text, newline = self._format_print(data, run_vars, start=col)
        self.files.cols[handle] = 0 if newline else next_column(col, text)
        return self._write_to_handle(handle, text, newline)

    @contextmanager
    def _reading(self, handle: int) -> Iterator[TextFile]:
        """The open file to read text from: BAD FILE NAME OR NUMBER (52) when
        it is not open, BAD FILE MODE (54) when it cannot be read. A BINARY
        file is read from the position GET would read, and moves it on."""
        if handle not in self.files.handles:
            raise RuntimeError(f"BAD FILE NAME OR NUMBER: #{handle} is not open")
        f, info = self.files.handles[handle], self.files.records.get(handle)
        if info is None and f.mode != 'r' or info is not None and info.mode == 'RANDOM':
            raise RuntimeError(f"BAD FILE MODE: #{handle} is not open for input")
        if info is None:
            yield f
            return
        text = TextFile.over(f, info.next - 1)
        try:
            yield text
        finally:
            info.last = text.tell()
            info.next = info.last + 1

    def _exec_input_file(self, stmt: str, run_vars: MutableMapping[str, Any]) -> bool:
        """INPUT #n, var[, var ...] — read comma- or line-separated values;
        reading past the end of the file is an error (test EOF(n) first)."""
        m = re.match(r'\s*INPUT\s*#\s*(.+)$', stmt, re.IGNORECASE)
        if not m:
            return False
        split = self._split_handle(m.group(1))
        if split is None:
            raise ValueError("SYNTAX ERROR: INPUT #n, variable")
        handle = self._file_number(split[0], run_vars)
        from qubasic_core.interpreter import _parse_input_number
        for target in self._split_arg_list(split[1]):
            lv = self._lvalue(target, run_vars)
            number = not is_string_kind(self._lvalue_kind(lv))
            with self._reading(handle) as f:
                item = f.item(number)
            if item is None:
                raise RuntimeError("INPUT PAST END OF FILE")
            value: Any = item
            if number:
                value = _parse_input_number(item) if item else 0
                if value is None:
                    from qubasic_core.expression import _val_fn
                    value = _val_fn(item)
            self._write_lvalue(lv, value, run_vars)
        return True

    def _exec_line_input_file(self, stmt: str, run_vars: MutableMapping[str, Any]) -> bool:
        """LINE INPUT #n, var$ — the next whole line of the file."""
        m = re.match(r'\s*LINE\s+INPUT\s*#\s*(.+)$', stmt, re.IGNORECASE)
        if not m:
            return False
        split = self._split_handle(m.group(1))
        if split is None:
            raise ValueError("SYNTAX ERROR: LINE INPUT #n, variable$")
        handle = self._file_number(split[0], run_vars)
        with self._reading(handle) as f:
            line = f.line()
        if line is None:
            raise RuntimeError("INPUT PAST END OF FILE")
        self._write_lvalue(self._lvalue(split[1], run_vars), line, run_vars)
        return True

    def _input_chars(self, n: Any, handle: Any = None) -> str:
        """INPUT$(n[, #f]): n characters from the file, or typed at the keyboard."""
        count = int(n)
        if count < 0:
            raise ValueError("ILLEGAL FUNCTION CALL: INPUT$ count")
        if handle is None:
            text = ''
            while len(text) < count:
                try:
                    text += self.io.read_line('')
                except EOFError:
                    break
            return text[:count]
        with self._reading(int(handle)) as f:
            before = f.tell()
            text = f.read(count)
            if len(text) < count and f.tell() - before < count:       # LOF counts bytes, and asks for them all
                raise RuntimeError("INPUT PAST END OF FILE")
        return text

    # ── RANDOM and BINARY files ─────────────────────────────────────────

    def _record_file(self, handle: int) -> tuple[Any, RecordFile]:
        if handle not in self.files.handles:
            raise RuntimeError(f"BAD FILE NAME OR NUMBER: #{handle} is not open")
        info = self.files.records.get(handle)
        if info is None:
            raise RuntimeError(f"BAD FILE MODE: #{handle} is not a RANDOM or BINARY file")
        return self.files.handles[handle], info

    def _stmt_field(self, stmt: str, run_vars: MutableMapping[str, Any]) -> bool:
        """FIELD #n, width AS var$[, width AS var$ ...] — lay string variables
        over the record buffer."""
        m = re.match(r'\s*FIELD\s*#?\s*(.+)$', stmt, re.IGNORECASE)
        if not m:
            return False
        split = self._split_handle(m.group(1))
        if split is None:
            raise ValueError("SYNTAX ERROR: FIELD #n, width AS var$")
        handle = self._file_number(split[0], run_vars)
        _, info = self._record_file(handle)
        fields: list[tuple[str, int]] = []
        total = 0
        for part in _top_split(split[1]):
            fm = re.match(r'\s*(.+?)\s+AS\s+([A-Za-z_]\w*\$)\s*$', part, re.IGNORECASE)
            if not fm:
                raise ValueError(f"SYNTAX ERROR: FIELD needs width AS name$, got {part.strip()!r}")
            width = int(round(float(self._safe_eval(fm.group(1), extra_ns=run_vars))))
            total += width
            if width < 0 or total > info.reclen:
                raise RuntimeError(f"FIELD OVERFLOW: {total} bytes in a {info.reclen}-byte record")
            fields.append((fm.group(2), width))
            run_vars[fm.group(2)] = ' ' * width
            self.variables[fm.group(2)] = ' ' * width
        info.fields = fields
        return True

    def _field_width(self, name: str) -> int | None:
        for info in self.files.records.values():
            for var, width in info.fields:
                if var.upper() == name.upper():
                    return width
        return None

    def _stmt_lset_rset(self, stmt: str, run_vars: MutableMapping[str, Any]) -> bool:
        """LSET var$ = value (left-justified) and RSET var$ = value (right):
        the value fills the variable's width (its FIELD width, or its length)."""
        m = re.match(r'\s*(LSET|RSET)\s+(.+?)\s*=\s*(.+)$', stmt, re.IGNORECASE)
        if not m:
            return False
        lv = self._lvalue(m.group(2), run_vars)
        value = self._safe_eval(m.group(3), extra_ns=run_vars)
        if isinstance(value, Record):
            self._write_lvalue(lv, value, run_vars)
            return True
        if not isinstance(value, str):
            raise ValueError("TYPE MISMATCH: LSET and RSET take strings")
        width = self._field_width(lv.name) if not lv.subs and not lv.field else None
        if width is None:
            current = self._read_lvalue(lv, run_vars)
            width = len(current) if isinstance(current, str) else len(value)
        text = value[:width]
        text = text.ljust(width) if m.group(1).upper() == 'LSET' else text.rjust(width)
        self._write_lvalue(lv, text, run_vars)
        return True

    def _kind_size(self, kind: str, value: Any) -> int:
        if kind in _NUM_FORMATS:
            return struct.calcsize(_NUM_FORMATS[kind])
        n = fixed_length(kind)
        if n:
            return n
        if kind == 'STRING':
            return len(value) if isinstance(value, str) else 0
        fields = self._type_fields(kind)
        return sum(self._kind_size(k, None if not isinstance(value, Record) else value.get(f))
                   for f, k in fields)

    def _pack(self, kind: str, value: Any) -> bytes:
        if kind in _NUM_FORMATS:
            fmt = _NUM_FORMATS[kind]
            v = int(round(value)) if fmt in ('<h', '<i') else float(value)
            try:
                return struct.pack(fmt, v)
            except struct.error:
                raise RuntimeError(f"OVERFLOW: {value} does not fit a {kind}") from None
        n = fixed_length(kind)
        if n:
            return bytes_of(str(value)[:n].ljust(n))
        if kind == 'STRING':
            return bytes_of(str(value))
        fields = self._type_fields(kind)
        if not isinstance(value, Record):
            raise ValueError(f"TYPE MISMATCH: {kind}")
        return b''.join(self._pack(k, value[f]) for f, k in fields)

    def _unpack(self, kind: str, data: bytes, template: Any) -> Any:
        if kind in _NUM_FORMATS:
            v = struct.unpack(_NUM_FORMATS[kind], data)[0]
            return Double(v) if kind == 'DOUBLE' else v
        if is_string_kind(kind):
            return text_of(data)
        fields = self._type_fields(kind)
        rec = self._new_record(kind)
        pos = 0
        for f, k in fields:
            size = self._kind_size(k, rec[f])
            rec[f] = self._unpack(k, data[pos:pos + size], rec[f])
            pos += size
        return rec

    def _record_args(self, text: str, run_vars: MutableMapping[str, Any]) -> tuple[int, int | None, str | None]:
        """'#n[, [record][, variable]]' -> (number, record or None, variable or None)."""
        parts = _top_split(text)
        handle = self._file_number(parts[0], run_vars)
        rec = None
        if len(parts) > 1 and parts[1].strip():
            rec = int(round(float(self._safe_eval(parts[1], extra_ns=run_vars))))
        var = parts[2].strip() if len(parts) > 2 and parts[2].strip() else None
        if len(parts) > 3:
            raise ValueError("SYNTAX ERROR: GET/PUT #n[, record][, variable]")
        return handle, rec, var

    def _stmt_get_put_file(self, stmt: str, run_vars: MutableMapping[str, Any]) -> bool:
        """GET [#]n[, record][, variable] and PUT [#]n[, record][, variable]."""
        m = re.match(r'\s*(GET|PUT)\b\s*(.+)$', stmt, re.IGNORECASE)
        if not m:
            return False
        is_get = m.group(1).upper() == 'GET'
        if is_get and not re.match(r'[#\d]', m.group(2)) and len(_top_split(m.group(2))) < 2:
            return False                                # GET k$ reads a key
        handle, rec, var = self._record_args(m.group(2), run_vars)
        f, info = self._record_file(handle)
        position = info.next if rec is None else rec
        if position < 1:
            raise RuntimeError(f"BAD RECORD NUMBER: {position}")
        if info.mode == 'RANDOM':
            offset = (position - 1) * info.reclen
        else:
            offset = position - 1
        if var is None:
            if info.mode != 'RANDOM' or not info.fields:
                raise ValueError("SYNTAX ERROR: GET/PUT needs a variable (no FIELD buffer)")
            if is_get:
                f.seek(offset)
                data = f.read(info.reclen)
                info.past_end = len(data) < info.reclen
                data = data.ljust(info.reclen, b'\x00')
                pos = 0
                for name, width in info.fields:
                    text = text_of(data[pos:pos + width])
                    run_vars[name] = text
                    self.variables[name] = text
                    pos += width
            else:
                buf = b''.join(bytes_of(str(run_vars.get(name, '')))[:width].ljust(width)
                               for name, width in info.fields)
                f.seek(offset)
                f.write(buf.ljust(info.reclen, b' '))
                f.flush()
            info.last = position
            info.next = position + 1
            return True
        lv = self._lvalue(var, run_vars)
        kind = self._lvalue_kind(lv)
        current = self._read_lvalue(lv, run_vars)
        size = info.reclen if info.mode == 'RANDOM' and kind == 'STRING' else self._kind_size(kind, current)
        if info.mode == 'RANDOM' and size > info.reclen:
            raise RuntimeError(f"FIELD OVERFLOW: a {size}-byte variable in a {info.reclen}-byte record")
        f.seek(offset)
        if is_get:
            data = f.read(size)
            info.past_end = len(data) < size
            data = data.ljust(size, b'\x00')
            self._write_lvalue(lv, self._unpack(kind, data, current), run_vars)
        else:
            data = self._pack(kind, current)
            if info.mode == 'RANDOM':
                data = data[:info.reclen].ljust(info.reclen, b'\x00')
            f.write(data)
            f.flush()
        if info.mode == 'RANDOM':
            info.last, info.next = position, position + 1
        else:
            info.last, info.next = position + size - 1, position + size
        return True

    def _stmt_seek(self, stmt: str, run_vars: MutableMapping[str, Any]) -> bool:
        """SEEK #n, position — the next record (RANDOM) or byte (others) read or written."""
        m = re.match(r'\s*SEEK\s*#?\s*(.+)$', stmt, re.IGNORECASE)
        if not m:
            return False
        parts = _top_split(m.group(1))
        if len(parts) != 2:
            raise ValueError("SYNTAX ERROR: SEEK #n, position")
        handle = self._file_number(parts[0], run_vars)
        pos = int(round(float(self._safe_eval(parts[1], extra_ns=run_vars))))
        if pos < 1:
            raise RuntimeError(f"BAD RECORD NUMBER: {pos}")
        if handle in self.files.records:
            self.files.records[handle].next = pos
        else:
            with self._reading(handle) as f:
                f.seek(pos - 1)
        return True

    def _seek_fn(self, handle: Any) -> int:
        """SEEK(n): the next record (RANDOM) or byte position."""
        h = int(handle)
        if h in self.files.records:
            return self.files.records[h].next
        if h not in self.files.handles:
            raise RuntimeError(f"BAD FILE NAME OR NUMBER: #{h} is not open")
        return int(self.files.handles[h].tell()) + 1

    def _loc_fn(self, handle: Any) -> int:
        """LOC(n): the last record (RANDOM) or byte (BINARY) read or written;
        for sequential files the position in 128-byte blocks."""
        h = int(handle)
        if h in self.files.records:
            return self.files.records[h].last
        if h not in self.files.handles:
            raise RuntimeError(f"BAD FILE NAME OR NUMBER: #{h} is not open")
        return int(self.files.handles[h].tell()) // 128

    def _freefile(self) -> int:
        """FREEFILE: the lowest file number not in use."""
        n = 1
        while n in self.files.handles:
            n += 1
        return n

    def _lof(self, handle: Any) -> int:
        """LOF(n): length of the open file in bytes."""
        h = int(handle)
        if h not in self.files.handles:
            raise RuntimeError(f"BAD FILE NAME OR NUMBER: #{h} is not open")
        f = self.files.handles[h]
        if isinstance(f, TextFile):
            return f.size()
        f.flush()
        return os.fstat(f.fileno()).st_size

    def _eof(self, handle: float) -> int:
        """EOF(n) — -1 (true) at the end of the file (for RANDOM, after a GET
        past the last record), else 0."""
        h = int(handle)
        if h not in self.files.handles:
            return -1
        info = self.files.records.get(h)
        f = self.files.handles[h]
        if info is not None:
            if info.mode == 'RANDOM':
                return -1 if info.past_end else 0
            return -1 if info.next - 1 >= self._lof(h) else 0
        return -1 if f.mode != 'r' or f.at_end() else 0

    # ── LPRINT ──────────────────────────────────────────────────────────

    def _exec_lprint(self, stmt: str, run_vars: MutableMapping[str, Any]) -> bool:
        """LPRINT [USING fmt$;] items — PRINT to the printer: the file the
        printer is set to, else the screen."""
        m = re.match(r'LPRINT\b\s*(.*)$', stmt.strip(), re.IGNORECASE)
        if not m:
            return False
        if getattr(self.io, 'replay', False):
            return True
        rest = m.group(1)
        if re.match(r'USING\b', rest, re.IGNORECASE):
            parsed = parse_stmt('PRINT ' + rest)
            if not isinstance(parsed, PrintUsingStmt):
                raise ValueError("SYNTAX ERROR: LPRINT USING fmt$; values")
            text, newline = self._using_text(parsed.fmt, parsed.values, run_vars)
        else:
            text, newline = self._format_print(rest, run_vars, start=self.files.printer_col)
        self._to_printer(text + ('\n' if newline else ''))
        self.files.printer_col = 0 if newline else next_column(self.files.printer_col, text)
        return True

    def _to_printer(self, text: str) -> None:
        if self.files.printer:
            with open(self.files.printer, 'a', encoding='utf-8') as f:
                f.write(text)
        else:
            self.io.write(text)

    # ── the file system ─────────────────────────────────────────────────

    def _stmt_filesystem(self, stmt: str, run_vars: MutableMapping[str, Any]) -> bool:
        """KILL spec, NAME old AS new, MKDIR, RMDIR, CHDIR path and FILES [spec]."""
        m = re.match(r'\s*(KILL|MKDIR|RMDIR|CHDIR|FILES|NAME)\b\s*(.*)$', stmt, re.IGNORECASE)
        if not m:
            return False
        word, arg = m.group(1).upper(), m.group(2).strip()
        if word == 'NAME':
            nm = re.match(r'(.+?)\s+AS\s+(.+)$', arg, re.IGNORECASE)
            if not nm:
                raise ValueError("SYNTAX ERROR: NAME old AS new")
            old = self._basic_path(self._file_name_value(nm.group(1), run_vars), 'NAME')
            new = self._basic_path(self._file_name_value(nm.group(2), run_vars), 'NAME')
            if not os.path.exists(old):
                raise RuntimeError(f"FILE NOT FOUND: {nm.group(1).strip()}")
            if os.path.exists(new):
                raise RuntimeError(f"FILE ALREADY EXISTS: {nm.group(2).strip()}")
            os.rename(old, new)
            return True
        if word == 'FILES':
            spec = self._file_name_value(arg, run_vars) if arg else '*'
            self._files_listing(spec)
            return True
        if not arg:
            raise ValueError(f"SYNTAX ERROR: {word} path")
        name = self._file_name_value(arg, run_vars)
        if word == 'KILL':
            folder, pattern = os.path.split(name)
            base = self._basic_path(folder or '.', 'KILL')
            if any(ch in pattern for ch in '*?'):
                matches = [os.path.join(base, f) for f in sorted(os.listdir(base))
                           if fnmatch.fnmatch(f.upper(), pattern.upper())
                           and os.path.isfile(os.path.join(base, f))]
            else:
                target = os.path.join(base, pattern)
                matches = [target] if os.path.isfile(target) else []
            if not matches:
                raise RuntimeError(f"FILE NOT FOUND: {name}")
            open_paths = {os.path.realpath(getattr(f, 'name', '')) for f in self.files.handles.values()}
            for path in matches:
                if os.path.realpath(path) in open_paths:
                    raise RuntimeError(f"FILE ALREADY OPEN: {os.path.basename(path)}")
            for path in matches:
                os.remove(path)
            return True
        path = self._basic_path(name, word)
        try:
            if word == 'MKDIR':
                os.mkdir(path)
            elif word == 'RMDIR':
                os.rmdir(path)
            else:
                if not os.path.isdir(path):
                    raise RuntimeError(f"PATH NOT FOUND: {name}")
                self.files.cwd = '' if path == '.' else path
        except FileNotFoundError:
            raise RuntimeError(f"PATH NOT FOUND: {name}") from None
        except FileExistsError:
            raise RuntimeError(f"PATH/FILE ACCESS ERROR: {name} exists") from None
        except OSError as e:
            raise RuntimeError(f"PATH/FILE ACCESS ERROR: {e.strerror or e}") from None
        return True

    def _files_listing(self, spec: str) -> None:
        folder, pattern = os.path.split(spec)
        base = self._basic_path(folder or '.', 'FILES')
        if not os.path.isdir(base):
            raise RuntimeError(f"PATH NOT FOUND: {folder}")
        names = [f + ('\\' if os.path.isdir(os.path.join(base, f)) else '')
                 for f in sorted(os.listdir(base)) if fnmatch.fnmatch(f.upper(), (pattern or '*').upper())]
        if not names:
            raise RuntimeError(f"FILE NOT FOUND: {spec}")
        width = max(len(n) for n in names) + 2
        per_row = max(1, 78 // width)
        for k in range(0, len(names), per_row):
            self.io.writeln(''.join(n.ljust(width) for n in names[k:k + per_row]).rstrip())

    def cmd_files(self, rest: str = '') -> None:
        """FILES [spec] — list the files matching spec (* and ? wildcards)."""
        try:
            self._files_listing(self._file_name_value(rest, self.variables) if rest.strip() else '*')
        except Exception as e:
            self.io.writeln(f"?{explain(e)}")
