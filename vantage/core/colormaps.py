"""The colours of the maps as data, and the colour maths behind them: the palette tables (the blue density ramp,
the neutral grey for "below minimum", the redundancy steps, the diverging arms) and sRGB / OKLab conversion,
interpolation in OKLab and the colour-vision simulation the validator uses. No Qt and no theme object here, so a
study in core can draw a picture with the app's own colours (core.rig_perception's region maps do).

Which scale is used where, the scales built per theme (DensityScale, density_scale, redundancy, diverging) and the
validator are vantage.ui.colormaps, which re-exports everything here under its old names."""
from __future__ import annotations

import numpy as np

# view surfaces the maps sit on (ui.theme TOKENS['viewport'])
SURFACE = {'dark': '#1a1a19', 'light': '#fcfcfb'}

# the palette's blue steps (100 … 700); every scale below is drawn from these
BLUE = ['#cde2fb', '#b7d3f6', '#9ec5f4', '#86b6ef', '#6da7ec', '#5598e7', '#3987e5', '#2a78d6', '#256abf',
        '#1c5cab', '#184f95', '#104281', '#0d366b']

# pixel density, from "just meets the minimum" to "far above it"
DENSITY = {'light': BLUE, 'dark': BLUE[1:11][::-1]}     # dark: stops short of white, so the body stays apart
# ground that does not meet the minimum density: neutral grey + hatch (the hatch is the secondary channel)
BELOW_MIN = {'light': '#c3c2b7', 'dark': '#383835'}
HATCH = {'light': '#52514e', 'dark': '#c3c2b7'}
# ground seen by 1, 2, 3+ cameras (0 = blind: STATUS critical, hatched)
REDUNDANCY = {'light': ['#86b6ef', '#2a78d6', '#104281'], 'dark': ['#184f95', '#3987e5', '#9ec5f4']}
# change of best-camera density, worse (red) … same (grey) … better (blue)
# (the orange arm is matched in OKLab lightness to the blue arm: blue/orange is the pair that survives protan/deutan)
DIVERGING = {'light': ['#9c390c', '#d45e2f', '#e89d83', '#e1e0d9', '#86b6ef', '#3987e5', '#1c5cab'],
             'dark': ['#e89d83', '#d45e2f', '#883008', '#383835', '#184f95', '#3987e5', '#86b6ef']}

DENSITY_HI = 16.0          # top of the density scale (px/cm) unless the thresholds need more room
TICKS = (1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10, 12, 16, 20, 25, 30, 40, 50, 60, 80, 100)


# ------------------------------------------------------------------ colour maths
def hex_rgb(h) -> np.ndarray:
    """'#rrggbb' (or a list of them) -> float sRGB 0..1, shape (3,) or (n, 3)."""
    if isinstance(h, str):
        h = h.lstrip('#')
        return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], float) / 255.0
    return np.array([hex_rgb(x) for x in h])


def rgb_hex(rgb) -> str:
    r, g, b = (int(round(min(max(float(v), 0.0), 1.0) * 255)) for v in rgb)
    return f'#{r:02x}{g:02x}{b:02x}'


def to_linear(c):
    c = np.asarray(c, float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def to_srgb(c):
    c = np.clip(np.asarray(c, float), 0.0, 1.0)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)


_M1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929],
                [0.2119034982, 0.6806995451, 0.1073969566],
                [0.0883024619, 0.2817188376, 0.6299787005]])
_M2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468],
                [1.9779984951, -2.4285922050, 0.4505937099],
                [0.0259040371, 0.7827717662, -0.8086757660]])


def oklab(rgb):
    """sRGB 0..1 (..., 3) -> OKLab (..., 3) (Ottosson 2020)."""
    lms = to_linear(rgb) @ _M1.T
    return np.cbrt(lms) @ _M2.T


def oklab_to_rgb(lab):
    lms = (np.asarray(lab, float) @ np.linalg.inv(_M2).T) ** 3
    return to_srgb(lms @ np.linalg.inv(_M1).T)


def luminance(rgb):
    lin = to_linear(rgb)
    return lin[..., 0] * 0.2126 + lin[..., 1] * 0.7152 + lin[..., 2] * 0.0722


def contrast(a, b) -> float:
    """WCAG contrast ratio of two colours (hex or sRGB)."""
    la = float(luminance(hex_rgb(a) if isinstance(a, str) else a))
    lb = float(luminance(hex_rgb(b) if isinstance(b, str) else b))
    hi, lo = max(la, lb), min(la, lb)
    return (hi + 0.05) / (lo + 0.05)


# Machado, Oliveira & Fernandes (2009), severity 1.0, applied in linear RGB
_CVD = {'protan': np.array([[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216],
                            [-0.003882, -0.048116, 1.051998]]),
        'deutan': np.array([[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413],
                            [-0.011820, 0.042940, 0.968881]])}


def simulate(rgb, kind):
    return to_srgb(np.clip(to_linear(rgb) @ _CVD[kind].T, 0, 1))


def delta_e(a, b, kind=None) -> float:
    """Euclidean OKLab distance x100, optionally under simulated colour-vision deficiency."""
    a = hex_rgb(a) if isinstance(a, str) else np.asarray(a, float)
    b = hex_rgb(b) if isinstance(b, str) else np.asarray(b, float)
    if kind:
        a, b = simulate(a, kind), simulate(b, kind)
    return float(np.linalg.norm(oklab(a) - oklab(b)) * 100)


def lightness(h) -> float:
    return float(oklab(hex_rgb(h))[0])


def ramp(hexes, n=256) -> np.ndarray:
    """(n, 3) uint8 colours interpolated in OKLab through the anchors (evenly spaced)."""
    lab = oklab(hex_rgb(hexes))
    x = np.linspace(0, len(hexes) - 1, n)
    i = np.minimum(x.astype(int), len(hexes) - 2)
    f = (x - i)[:, None]
    out = lab[i] * (1 - f) + lab[i + 1] * f
    return np.round(oklab_to_rgb(out) * 255).astype(np.uint8)
