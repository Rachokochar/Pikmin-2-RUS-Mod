"""Render HD glyphs and read/write the game texture packs."""

import io
import math
import struct
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from scripts.tools.build_mod import decode_i8
from scripts.tools.inspect_assets import ROMFS

TR = ROMFS / "data/texture_replace"
FACE = Path(r"C:\Windows\Fonts\seguisb.ttf")
FAMILY = "Segoe UI Semibold"
HD = 3  # HD sheets are exactly 3x the 256x256 originals
CELL = 28 * HD  # 84
SS = 4  # supersampling for the fill
EM = 74  # em size in HD pixels -> cap height ~52 (original 55)
BASE = 63  # baseline in HD cell pixels (original 66)
TOP_LIMIT = 6  # highest allowed fill pixel (accents)
BOTTOM_LIMIT = 77  # lowest allowed fill pixel (descenders)
X_MIN, X_MAX = 7, 77
TRACK = 7.0  # extra HD pixels between glyphs (room for the black glow)
GLOW_HALF, GLOW_SIGMA, GLOW_RADIUS = 6.3, 2.2, 15  # fitted to the original HD font


# ---------------------------------------------------------------- HIDX/HARC
def read_pack(name):
    h = (TR / f"{name}.hix").read_bytes()
    a = (TR / f"{name}.har").read_bytes()
    assert h[:4] == b"HIDX" and a[:4] == b"HARC"
    n = struct.unpack_from("<I", h, 4)[0]
    assert len(h) == 8 + 17 * n and struct.unpack_from("<I", a, 4)[0] == n
    assert struct.unpack_from("<I", a, 8)[0] + 12 == len(a)
    ents = []
    for i in range(n):
        hv, flag, off, size = struct.unpack_from("<QBII", h, 8 + 17 * i)
        ents.append([hv, flag, a[12 + off : 12 + off + size]])
    return ents


def write_pack(ents):
    hix = bytearray(b"HIDX" + struct.pack("<I", len(ents)))
    data = bytearray()
    for hv, flag, png in ents:
        hix += struct.pack("<QBII", hv, flag, len(data), len(png))
        data += png
    har = b"HARC" + struct.pack("<II", len(ents), len(data)) + bytes(data)
    return bytes(hix), har


# ---------------------------------------------------------------- glow
_offsets = [
    (dy, dx, math.hypot(dy, dx))
    for dy in range(-GLOW_RADIUS, GLOW_RADIUS + 1)
    for dx in range(-GLOW_RADIUS, GLOW_RADIUS + 1)
    if 0 < math.hypot(dy, dx) <= GLOW_RADIUS
]


def distance_outside(mask):
    h, w = mask.shape
    R = GLOW_RADIUS
    pad = np.zeros((h + 2 * R, w + 2 * R), bool)
    pad[R : R + h, R : R + w] = mask
    d = np.where(mask, 0.0, np.inf)
    for dy, dx, r in _offsets:
        hit = pad[R + dy : R + dy + h, R + dx : R + dx + w]
        np.minimum(d, np.where(hit, r, np.inf), out=d)
    return d


def glow(d):
    out = np.zeros_like(d)
    finite = np.isfinite(d)
    out[finite] = 0.5 * np.vectorize(math.erfc)(
        (d[finite] - GLOW_HALF) / (math.sqrt(2) * GLOW_SIGMA),
    )
    return out


# ---------------------------------------------------------------- glyphs
def render_fill(face, ch):
    """Return (coverage 84x84 float, left(int, low px), adv(int, low px))."""
    bbox = face.getbbox(ch, anchor="ls")  # in SS*HD pixels
    adv_hd = face.getlength(ch) / SS
    pad = 8 * SS
    w = bbox[2] - bbox[0] + 2 * pad
    h = bbox[3] - bbox[1] + 2 * pad
    hi = Image.new("L", (w, h))
    ImageDraw.Draw(hi).text(
        (pad - bbox[0], pad - bbox[1]),
        ch,
        font=face,
        fill=255,
        anchor="ls",
    )
    ink = hi.crop(hi.getbbox())
    ib = hi.getbbox()
    ink_left = ib[0] - (pad - bbox[0])  # relative to origin, SS px
    ink_top = ib[1] - (pad - bbox[1])  # relative to baseline (negative = up)
    cap_top = face.getbbox("H", anchor="ls")[1]
    # vertical: fit accents above and descenders below without touching the body
    top_room = (BASE - TOP_LIMIT) * SS
    if -ink_top > top_room:
        if ch.isalpha() and -cap_top < top_room:
            upper_h = cap_top - ink_top  # accent region height
            new_upper = top_room + cap_top  # space left above cap line
            upper = ink.crop((0, 0, ink.width, upper_h)).resize(
                (ink.width, max(1, new_upper)),
                Image.LANCZOS,
            )
            lower = ink.crop((0, upper_h, ink.width, ink.height))
            ink = Image.new("L", (ink.width, upper.height + lower.height))
            ink.paste(upper, (0, 0))
            ink.paste(lower, (0, upper.height))
            ink_top = -top_room
        else:
            f = top_room / -ink_top
            ink = ink.resize((ink.width, max(1, round(ink.height * f))), Image.LANCZOS)
            ink_top = round(ink_top * f)
    bottom_room = (BOTTOM_LIMIT - BASE) * SS
    if ink_top + ink.height > bottom_room:
        below = ink_top + ink.height  # rows below baseline
        if ink_top < 0 and below > 0:
            split = -ink_top
            upper = ink.crop((0, 0, ink.width, split))
            lower = ink.crop((0, split, ink.width, ink.height)).resize(
                (ink.width, max(1, bottom_room)),
                Image.LANCZOS,
            )
            ink2 = Image.new("L", (ink.width, upper.height + lower.height))
            ink2.paste(upper, (0, 0))
            ink2.paste(lower, (0, upper.height))
            ink = ink2
        else:
            f = bottom_room / below
            ink = ink.resize((ink.width, max(1, round(ink.height * f))), Image.LANCZOS)
    # horizontal
    max_w = (X_MAX - X_MIN) * SS
    xscale = 1.0
    if ink.width > max_w:
        xscale = max_w / ink.width
        ink = ink.resize((max_w, ink.height), Image.LANCZOS)
    inkw = ink.width / SS
    lsb = ink_left / SS * xscale
    adv_hd = adv_hd * xscale
    # choose integer left (low px) so that the ink sits inside [X_MIN, X_MAX]
    target_x0 = max(X_MIN, (CELL - inkw) / 2)
    left = max(0, round((target_x0 - lsb) / HD))
    # left is in whole low-res pixels (3 HD px); nudge the ink by <=1.5 HD px to stay
    # inside
    x0 = min(max(left * HD + lsb, X_MIN), X_MAX - inkw)
    assert abs(x0 - (left * HD + lsb)) <= HD / 2 + 0.01 or left == 0, (
        ch,
        x0,
        left,
        lsb,
    )
    assert X_MIN - 0.01 <= x0 and x0 + inkw <= X_MAX + 0.01, (ch, x0, inkw)
    cell = Image.new("L", (CELL * SS, CELL * SS))
    cell.paste(ink, (round(x0 * SS), BASE * SS + ink_top))
    cov = np.asarray(cell.reduce(SS), np.float64) / 255.0
    adv = max(1, round((adv_hd + TRACK) / HD))
    return cov, left, adv


def glyph_rgba(cov):
    d = distance_outside(cov >= 0.5)
    a = glow(d)
    a = (
        np.asarray(
            Image.fromarray(np.uint8(np.clip(a, 0, 1) * 255)).filter(
                ImageFilter.GaussianBlur(0.6),
            ),
            float,
        )
        / 255
    )
    a = np.maximum(a, cov)
    L = np.where(a > 0, np.clip(cov / np.maximum(a, 1e-6), 0, 1), 0)
    return np.uint8(np.round(L * 255)), np.uint8(np.round(a * 255))


def sheet_map(ents, gly):
    """HD entry index for each 256x256 sheet, by alpha similarity."""
    result = {}
    for k in range(3):
        raw = decode_i8(gly[32 + k * 65536 : 32 + (k + 1) * 65536], 256, 256).tobytes()
        low = (
            np.frombuffer(bytes((b >> 4) * 17 for b in raw), np.uint8)
            .reshape(256, 256)
            .astype(float)
        )
        diffs = []
        for i, (_hv, _flag, png) in enumerate(ents):
            im = (
                Image.open(io.BytesIO(png))
                .getchannel("A")
                .resize((256, 256), Image.BOX)
            )
            diffs.append(float(np.abs(np.asarray(im, float) - low).mean()))
        best = int(np.argmin(diffs))
        lowest, second = sorted(diffs)[:2]
        assert lowest < 25 < second, diffs
        result[k] = best
    assert len(set(result.values())) == 3
    return result
