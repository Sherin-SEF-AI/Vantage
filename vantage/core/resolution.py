"""Effective resolution: what a camera's pixels resolve on the ground, on a wall, and through its lens.

The coverage analysis reports one pixel density per ground cell: the pixels per centimetre on a small target that
FACES the camera at that range (lens.Intrinsics.density_px_per_cm). Two things make the pixels worth less than that
figure, and this study puts numbers on both without changing it:

1. Slant. The ground is not facing the camera. Far from the car a camera sees it at a few degrees, and a centimetre
   of road along the viewing direction covers far fewer pixels than a centimetre held up to the lens. Per ground cell
   and camera the study gives the density along the viewing direction (foreshortened), across it (not foreshortened),
   and on a vertical surface standing there and turned to the camera (a wall, a pedestrian's shin, a number plate).
   All of them come from the Jacobian of the camera's projection, ∂(u, v)/∂(X, Y, Z) (lens.Intrinsics.jacobian), taken
   along the surface's two tangent directions: the pixels a metre of that surface covers. No cosine is assumed, so the
   figures are exact for fisheye lenses and for lenses with distortion terms too. For a pinhole camera at height h
   the along-ground density straight ahead reduces to the closed form f·h/Z² and the across one to f/Z (f in pixels,
   Z the point's distance along the optical axis: pinhole_ground_density), which the validation checks compare with.

2. The lens and the pixel aperture. A pixel count is a sampling rate (Nyquist: half a cycle per pixel), not a
   resolution. The system's modulation transfer function is modelled as the product of

       diffraction of a circular aperture   MTF = (2/π)(acos s − s√(1 − s²)), s = ν·λ·N        (Goodman, eq. 6-31)
       the pixel aperture                   |sinc(ν·w)|, w = fill factor × pixel pitch          (Boreman, ch. 2)
       defocus (optional)                   |2·J1(π·b·ν)/(π·b·ν)|, b the geometric blur circle  (Boreman, ch. 1)
       motion blur (optional, default none) |sinc(ν·s)|, s the smear during the exposure
       a lens figure, where the library holds one: a Gaussian roll-off scaled so the lens's MTF at the sensor's
       Nyquist frequency equals the datasheet's (FLIR's Boson+ lenses state one; no other library lens does)

   with ν in cycles per millimetre on the sensor. The spatial frequencies where the product falls to 50 % (MTF50)
   and to 10 % (MTF10) are compared with Nyquist; the MTF-limited density is the pixel density times
   min(1, ν/ν_Nyquist) at the chosen level: the density of an ideal sampler that resolves as much.

What is a datasheet value and what is assumed is stated per camera (result rows' `inputs`): the pixel pitch is the
module's; the f-number is the lens's when the library has it, else ASSUMED_F_NUMBER (f/2.0), marked assumed; the
wavelength is assumed from the sensor's band (WAVELENGTH_UM); the fill factor is assumed 1; the focus distance is
derived from the lens's stated focus range, read as its depth of field (focus_distance_m), and without a stated range
there is no defocus term.

Limits (LIMITS_TEXT): no measured MTF of a real lens is in the library, so aberrations beyond diffraction are not
modelled (except where a datasheet MTF figure exists), and the result is an upper bound on sharpness; the MTF is the
on-axis one over the whole field (no off-axis lens data); geometric defocus overstates the loss when the blur is
close to the diffraction spot; demosaicing, the optical low-pass filter, sharpening and noise are left out; the
ground is the flat plane the analysis uses.

Frame: the vehicle's (ISO 8855, x forward, y left, z up, metres). Densities in px/cm; frequencies in cycles/mm on the
sensor and cycles/pixel.
"""
from __future__ import annotations

import csv
import io
import json
import math
import os
import time
from dataclasses import asdict, dataclass, field

import numpy as np

from .cache import ResultCache, design_key, safe_key

SCHEMA = 'vantage.effective_resolution/1'
FRAME = 'vehicle (ISO 8855, rear axle)'
CACHE_VERSION = 1
CACHE_KEPT = 8

ASSUMED_F_NUMBER = 2.0          # assumed when a lens states no aperture (typical of automotive lenses: f/1.6–f/2.8)
# The wavelength the diffraction term uses, by what the sensor records. Assumed band centres: green light for a
# visible sensor (photopic peak 0.555 µm), an 850 nm illuminator's band for NIR, the middle of 8–14 µm for LWIR.
WAVELENGTH_UM = {'rgb': 0.55, 'nir': 0.85, 'lwir': 10.0, 'event': 0.55}
CRITERIA = ('mtf50', 'mtf10')
LEVEL = {'mtf50': 0.5, 'mtf10': 0.1}
FREQ_SAMPLES = 2048             # the system MTF is sampled this finely up to the diffraction cut-off, then refined
RANGE_SAMPLES = 96              # distances the defocus term is tabulated at per camera (log-spaced), interpolated
ASSUMPTIONS = (
    'The wavelength is assumed from the sensor\'s band: 0.55 µm for a visible or event sensor, 0.85 µm for NIR, '
    '10 µm for LWIR (settings.wavelength_um overrides).',
    f'A lens whose aperture the library does not state is taken as f/{ASSUMED_F_NUMBER:g} (settings.assumed_f_number) '
    'and marked assumed.',
    'The pixel aperture is the pixel pitch times the fill factor (1 by default: microlenses on a modern sensor).',
    'The focus distance is not stated by any lens datasheet in the library: it is taken as the distance that gives '
    'the stated focus range as a depth of field (twice the near limit when the far limit is infinity).',
    'The on-axis MTF is used over the whole field: no library lens carries an off-axis MTF figure.',
)
LIMITS_TEXT = (
    'No measured MTF of a real lens is in the library: aberrations beyond diffraction are not modelled (except the '
    'Gaussian roll-off fitted to a datasheet MTF figure where the library holds one), so the MTF figures are an upper '
    'bound on what a real lens of that aperture resolves.',
    'The defocus term is geometric (a uniform blur disc): it overstates the loss when the blur circle is close to the '
    'diffraction spot, and it rests on the assumed focus distance.',
    'Demosaicing, an optical low-pass filter, sharpening, compression and noise are left out.',
    'The ground is the flat plane of the coverage analysis (at its height setting); a road profile is not followed.',
    'The vertical surface takes the ground cell\'s visibility: the body may hide the point at that height where it '
    'does not hide the ground, and the other way round.',
)
LIMITS = {'target_height_m': (0.0, 3.0), 'wavelength_um': (0.0, 20.0), 'assumed_f_number': (0.7, 22.0),
          'fill_factor': (0.2, 1.0), 'motion_blur_px': (0.0, 50.0), 'issue_density': (0.0, 100.0),
          'issue_min_pct': (0.0, 100.0)}


# =========================================================================== settings
@dataclass
class ResolutionSettings:
    target_height_m: float = 0.5        # height above the ground of the point on the vertical surface
    wavelength_um: float = 0.0          # 0: by the sensor's band (WAVELENGTH_UM)
    assumed_f_number: float = ASSUMED_F_NUMBER   # for a lens that states no aperture
    fill_factor: float = 1.0            # pixel aperture / pixel pitch (linear)
    defocus: bool = True                # the defocus term, for lenses that state a focus range
    motion_blur_px: float = 0.0         # smear during the exposure, pixels (the hook: 0 = none)
    criterion: str = 'mtf50'            # the level the MTF-limited density is quoted at: mtf50 | mtf10
    issue_density: float = 0.0          # px/cm the findings test against (0: the analysis's minimum density)
    issue_min_pct: float = 1.0          # a finding needs at least this share of the ROI, %

    def to_dict(self):
        return asdict(self)

    def result_dict(self) -> dict:
        """What the result's numbers depend on (the findings' thresholds are applied on top, but are cheap: kept)."""
        return self.to_dict()

    @staticmethod
    def from_dict(d) -> 'ResolutionSettings':
        s = ResolutionSettings()
        d = d if isinstance(d, dict) else {}
        for k, (lo, hi) in LIMITS.items():
            if k in d:
                try:
                    x = float(d[k])
                except (TypeError, ValueError):
                    continue
                if math.isfinite(x):
                    setattr(s, k, min(max(x, lo), hi))
        if isinstance(d.get('defocus'), bool):
            s.defocus = d['defocus']
        if d.get('criterion') in CRITERIA:
            s.criterion = d['criterion']
        return s


def settings_of(project) -> ResolutionSettings:
    return ResolutionSettings.from_dict(getattr(getattr(project, 'analysis', None), 'resolution', None) or {})


# =========================================================================== the MTF terms
def mtf_diffraction(nu, wavelength_mm, f_number):
    """The incoherent MTF of an aberration-free lens with a circular aperture at spatial frequency nu (cycles/mm in
    the image): (2/π)(acos s − s·√(1 − s²)) with s = ν·λ·N, zero from the cut-off 1/(λN) on."""
    s = np.clip(np.abs(np.asarray(nu, float)) * float(wavelength_mm) * float(f_number), 0.0, 1.0)
    return (2.0 / math.pi) * (np.arccos(s) - s * np.sqrt(1.0 - s * s))


def mtf_pixel(nu, width_mm):
    """The MTF of a square pixel aperture width_mm wide: |sin(πνw)/(πνw)|."""
    return np.abs(np.sinc(np.asarray(nu, float) * float(width_mm)))        # np.sinc(x) = sin(πx)/(πx)


def mtf_defocus(nu, blur_mm):
    """The MTF of a uniform blur disc of diameter blur_mm (geometric defocus): |2·J1(x)/x|, x = π·b·ν."""
    from scipy.special import j1
    x = math.pi * np.asarray(blur_mm, float) * np.asarray(nu, float)
    small = np.abs(x) < 1e-6
    xs = np.where(small, 1.0, x)
    return np.where(small, 1.0 - x * x / 8.0, np.abs(2.0 * j1(xs) / xs))


def mtf_motion(nu, smear_mm):
    """The MTF of a linear smear smear_mm long during the exposure, along the smear: |sinc(ν·s)|."""
    return np.abs(np.sinc(np.asarray(nu, float) * float(smear_mm)))


def mtf_gauss(nu, nu_e):
    """A Gaussian roll-off exp(−(ν/ν_e)²): the stand-in for a lens's aberrations where a datasheet gives its MTF at
    one frequency (nu_e None or inf: no roll-off)."""
    nu = np.asarray(nu, float)
    if nu_e is None or not math.isfinite(nu_e) or nu_e <= 0:
        return np.ones_like(nu)
    return np.exp(-(nu / nu_e) ** 2)


def focus_distance_m(focus_near_m, focus_far_m) -> float | None:
    """The distance a lens with the stated focus range is taken to be focused at, None when no range is stated.

    A fixed-focus lens's datasheet gives the range it is sharp over, not the distance it is set to. Reading the range
    as a depth of field (near limit s·H/(H + s), far limit s·H/(H − s)) the focus distance is the harmonic mean of
    the two limits, 2·near·far/(near + far): twice the near limit when the far limit is infinity (the lens then sits
    at its hyperfocal distance, the usual setting). For the library's H05R2 (2.62 mm, f/2, 0.35 m to infinity) the
    blur circle this gives at infinity is 4.9 µm: the 5 µm circle of confusion core.lens uses for its hyperfocal
    figure (COC_MM)."""
    try:
        near, far = float(focus_near_m), float(focus_far_m)
    except (TypeError, ValueError):
        return None
    if not near > 0:
        return None
    if not math.isfinite(far) or far <= near:
        return 2.0 * near
    return 2.0 * near * far / (near + far)


def blur_circle_mm(f_mm, f_number, focus_m, dist_m):
    """The geometric blur circle's diameter on the sensor (mm) for an object at dist_m when a thin lens of focal
    length f_mm and aperture f_number is focused at focus_m: (f²/N)·|d − s| / (d·(s − f))."""
    f = float(f_mm)
    s = float(focus_m) * 1000.0
    d = np.maximum(np.asarray(dist_m, float) * 1000.0, f * 1.001)
    return (f * f / float(f_number)) * np.abs(d - s) / (d * max(s - f, 1e-9))


@dataclass
class Optics:
    """One camera's inputs to the system MTF, each with where it comes from."""
    pixel_mm: float
    f_mm: float
    f_number: float
    f_number_status: str            # 'datasheet' | 'assumed'
    wavelength_mm: float
    wavelength_status: str
    fill_factor: float
    focus_m: float | None           # None: no defocus term
    focus_status: str
    smear_mm: float
    lens_nu_e: float | None         # the Gaussian roll-off's ν_e (cycles/mm), None without a datasheet MTF figure
    lens_mtf_nyquist: float | None  # the datasheet figure itself
    lens_mtf_status: str

    @property
    def nyquist(self) -> float:
        return 0.5 / self.pixel_mm

    @property
    def cutoff(self) -> float:
        return 1.0 / (self.wavelength_mm * self.f_number)

    def terms(self, nu, dist_m=None) -> dict:
        """Each term of the system MTF at frequencies nu (cycles/mm); dist_m: the object's distance for the defocus
        term (None: in focus). Arrays broadcast (nu against dist_m)."""
        nu = np.asarray(nu, float)
        out = {'diffraction': mtf_diffraction(nu, self.wavelength_mm, self.f_number),
               'pixel': mtf_pixel(nu, self.pixel_mm * self.fill_factor)}
        if self.lens_nu_e is not None:
            out['lens'] = mtf_gauss(nu, self.lens_nu_e)
        if dist_m is not None and self.focus_m is not None:
            out['defocus'] = mtf_defocus(nu, blur_circle_mm(self.f_mm, self.f_number, self.focus_m, dist_m))
        if self.smear_mm > 0:
            out['motion'] = mtf_motion(nu, self.smear_mm)
        return out

    def mtf(self, nu, dist_m=None):
        t = self.terms(nu, dist_m)
        out = None
        for v in t.values():
            out = v if out is None else out * v
        return out

    def frequency_at(self, level: float, dist_m=None):
        """The lowest spatial frequency (cycles/mm) at which the system MTF falls to `level` (0.5, 0.1), for one
        distance or an array of them; the cut-off where it never does before it."""
        return first_crossing(lambda nu, d: self.mtf(nu, d), level, self.cutoff, dist_m)


def first_crossing(mtf, level, nu_max, dist_m=None, samples=FREQ_SAMPLES):
    """The lowest ν in (0, nu_max] where mtf(ν, dist) ≤ level: sampled, then bisected inside the first bracket.
    mtf(nu, dist) broadcasts nu (..., F) against dist (D, 1); the result is a float (dist_m None or a scalar) or an
    array (D,)."""
    scalar = dist_m is None or np.ndim(dist_m) == 0
    nu = np.linspace(0.0, float(nu_max), int(samples) + 1)
    if dist_m is None:
        M = np.asarray(mtf(nu, None), float)[None, :]
        dcol = None
    else:
        dcol = np.atleast_1d(np.asarray(dist_m, float))[:, None]
        M = np.asarray(mtf(nu[None, :], dcol), float)
        M = np.broadcast_to(M, (dcol.shape[0], nu.size))
    below = M <= level
    below[:, 0] = False                                   # MTF(0) = 1
    hit = below.any(axis=1)
    i = np.where(hit, np.argmax(below, axis=1), nu.size - 1)
    lo, hi = nu[np.maximum(i - 1, 0)], nu[i]
    for _ in range(40):                                   # bisect: mtf(lo) > level ≥ mtf(hi)
        mid = 0.5 * (lo + hi)
        m = np.asarray(mtf(mid, None), float) if dcol is None else np.asarray(mtf(mid[:, None], dcol), float)[:, 0]
        m = np.broadcast_to(m, mid.shape)
        up = m > level
        lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
    out = np.where(hit, 0.5 * (lo + hi), float(nu_max))
    return float(out[0]) if scalar else out


def lens_mtf_figure(lens) -> float | None:
    """The lens's MTF at the sensor's Nyquist frequency, on axis, when the library holds a datasheet figure (the
    thermal library's Boson+ lenses do: core.thermal_ir.LENS_SPECS), else None."""
    try:
        from . import thermal_ir as TH
        v = (TH.LENS_SPECS.get(getattr(lens, 'id', '')) or {}).get('mtf_nyquist')
    except (ImportError, AttributeError):               # the thermal library is not there: no figure
        return None
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return v if 0.0 < v < 1.0 else None


def optics_of(module, lens, settings: ResolutionSettings | None = None) -> Optics:
    """A camera's MTF inputs from its module and lens, with the status of each (datasheet, assumed, not given)."""
    st = settings or ResolutionSettings()
    pm = float(module.pixel_um) * 1e-3
    try:
        fno = float(lens.f_number)
    except (TypeError, ValueError):
        fno = 0.0
    stated = math.isfinite(fno) and fno > 0
    modality = getattr(module, 'modality', 'rgb')
    if st.wavelength_um > 0:
        wl, wl_status = st.wavelength_um, 'set in the study\'s settings'
    else:
        wl = WAVELENGTH_UM.get(modality, WAVELENGTH_UM['rgb'])
        wl_status = f'assumed ({modality} band)'
    N = fno if stated else st.assumed_f_number
    focus = focus_distance_m(lens.focus_near_m, lens.focus_far_m) if st.defocus else None
    if not st.defocus:
        focus_status = 'defocus switched off in the settings'
    elif focus is None:
        focus_status = 'focus range not given: no defocus term'
    else:
        far = '∞' if not math.isfinite(float(lens.focus_far_m)) else f'{float(lens.focus_far_m):g} m'
        focus_status = (f'focus range {float(lens.focus_near_m):g} m to {far} from the library (datasheet where the '
                        'lens\'s note says so); the focus distance is derived from it, assumed')
    fig = lens_mtf_figure(lens)
    nu_e, fig_status = None, 'no datasheet MTF figure: diffraction only'
    if fig is not None:
        nyq = 0.5 / pm
        diff = float(mtf_diffraction(nyq, wl * 1e-3, N))
        if fig < diff:
            nu_e = nyq / math.sqrt(math.log(diff / fig))
            fig_status = 'datasheet (MTF at Nyquist, on axis): a Gaussian roll-off brings the lens down to it'
        else:
            fig_status = ('datasheet (MTF at Nyquist, on axis) is not below the diffraction figure at the wavelength '
                          'and aperture used: no roll-off added')
    return Optics(pixel_mm=pm, f_mm=float(lens.focal_mm), f_number=N,
                  f_number_status='datasheet' if stated else 'assumed', wavelength_mm=wl * 1e-3,
                  wavelength_status=wl_status, fill_factor=st.fill_factor, focus_m=focus, focus_status=focus_status,
                  smear_mm=st.motion_blur_px * pm, lens_nu_e=nu_e, lens_mtf_nyquist=fig, lens_mtf_status=fig_status)


# =========================================================================== surface densities from the Jacobian
def surface_density(intr, W2O, cam_pos, P, t1, t2):
    """Pixel density on a surface through world points P (N, 3) with unit tangent directions t1, t2 (N, 3 or 3):
    (along t1, along t2, area) in px/cm, from the projection's Jacobian. `area` is the square root of the pixels per
    cm² (√|det|), the figure comparable with the facing density; along t1 / t2 are the pixels a centimetre of the
    surface in that direction covers."""
    P = np.asarray(P, float).reshape(-1, 3)
    X = (P - np.asarray(cam_pos, float)) @ W2O.T
    Jw = intr.jacobian(X) @ W2O                                   # ∂(u, v)/∂(world x, y, z), px per metre
    a = np.einsum('nij,nj->ni', Jw, np.broadcast_to(np.asarray(t1, float), P.shape))
    b = np.einsum('nij,nj->ni', Jw, np.broadcast_to(np.asarray(t2, float), P.shape))
    det = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    return np.linalg.norm(a, axis=1) / 100.0, np.linalg.norm(b, axis=1) / 100.0, np.sqrt(np.abs(det)) / 100.0


def ground_tangents(cam_pos, P):
    """Unit vectors on the ground at points P (N, 3): along the viewing direction (from the point under the camera
    outwards) and across it (to the left of it)."""
    d = np.asarray(P, float)[:, :2] - np.asarray(cam_pos, float)[:2]
    n = np.linalg.norm(d, axis=1)
    ok = n > 1e-9
    ns = np.where(ok, n, 1.0)
    ax, ay = np.where(ok, d[:, 0] / ns, 1.0), np.where(ok, d[:, 1] / ns, 0.0)
    z = np.zeros_like(ax)
    return np.stack([ax, ay, z], 1), np.stack([-ay, ax, z], 1)


def pinhole_ground_density(f_px, h, pitch_deg, x):
    """The closed form the Jacobian is checked against: a pinhole camera of focal length f_px (pixels) at height h
    above the ground, pitched down by pitch_deg, looking along +x; a ground point x metres ahead of the point under
    it, in the optical axis's vertical plane. Returns (along, across) in px/cm.

    The point is at depth Z = x·cos p + h·sin p along the axis and Y = h·cos p − x·sin p below it; the image row is
    v = f·Y/Z, so dv/dx = −f·h/Z² (the pitch cancels in the numerator: −sin p·Z − cos p·Y = −h); the image column of
    a sideways step is du/dy = f/Z. With p = 0 these are f·h/x² and f/x: the along-ground density falls with the
    square of the distance, the across one with the distance."""
    p = math.radians(pitch_deg)
    Z = np.asarray(x, float) * math.cos(p) + h * math.sin(p)
    return f_px * h / (Z * Z) / 100.0, f_px / Z / 100.0


# =========================================================================== the study
@dataclass
class ResolutionResult:
    settings: ResolutionSettings
    variant: str
    variant_uid: str
    grid: dict                      # x0, y0, cell, nx, ny, z (the analysis grid)
    roi: np.ndarray                 # (ny, nx) bool
    cams: list                      # per camera: the row described in to_doc (figures at its ROI edge, MTF, inputs)
    maps: dict                      # uid -> {'facing', 'along', 'across', 'ground', 'vertical', 'factor'} (ny, nx)
    best: dict                      # the best camera's figure per cell: 'facing', 'along', 'across', 'ground',
    #                                 'vertical', 'effective' (MTF-limited facing), 'effective_along'; and 'cam' (index)
    metrics: dict
    threshold: float                # px/cm the findings and the pass shares use
    findings: list = field(default_factory=list)       # [{'severity', 'kind', 'message', 'camera', 'uids', 'where'}]
    notes: list = field(default_factory=list)
    curves: dict = field(default_factory=dict)         # uid -> {'nu_cy_mm', each term, 'system'} in focus
    seconds: float = 0.0
    finished_at: float = 0.0


_CACHE = ResultCache(CACHE_KEPT, 'resolution')


def _variant_of(project, variant=None):
    if variant is None:
        return project.variant
    if isinstance(variant, str):
        return next((x for x in project.variants if variant in (x.uid, x.name)), project.variant)
    return variant


def cache_key(project, settings: ResolutionSettings | None = None, variant=None, cell=None, z=None) -> str:
    """The key of a design and settings: the design (cache.design_key: cameras, modules, lenses, body, rig,
    housings), the ROI and the analysis grid's settings, the minimum density, this study's settings."""
    st = settings or settings_of(project)
    a = project.analysis
    if z is None:                       # the height the analysis puts the ground points at (Engine.analyse)
        z = {'ground': 0.0, 'pole05': 0.5, 'pole10': 1.0, 'child': 0.9}.get(a.obstacle_mode, 0.0)
    extra = {'schema': SCHEMA, 'v': CACHE_VERSION, 'settings': st.result_dict(), 'roi': project.roi.to_dict(),
             'cell': round(float(a.cell_m if cell is None else cell), 6), 'z': round(float(z), 6),
             'min_density': a.min_density, 'terrain': getattr(a, 'terrain', None),
             'visible': [bool(c.visible) for c in _variant_of(project, variant).cameras]}
    return design_key(project, variant, extra)


def cached(project, settings: ResolutionSettings | None = None, variant=None) -> ResolutionResult | None:
    """The result for exactly this design and these settings when it has been computed, else None (cheap)."""
    return _CACHE.get(safe_key(cache_key, project, settings, variant, what='resolution'))


def clear_cache():
    _CACHE.clear()


def _r(v, nd=4):
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return v
    return round(f, nd) if math.isfinite(f) else None


def _mtf_row(op: Optics, level_freqs: dict, px_per_deg: float) -> dict:
    """MTF50 / MTF10 figures of one camera at one place: frequencies in cycles/mm and cycles/px, against Nyquist."""
    out = {'px_per_deg': _r(px_per_deg, 2)}
    for name, nu in level_freqs.items():
        out[f'{name}_cy_mm'] = _r(nu, 2)
        out[f'{name}_cy_px'] = _r(nu * op.pixel_mm, 4)
        out[f'{name}_of_nyquist'] = _r(nu / op.nyquist, 4)
        out[f'{name}_cycles_per_deg'] = _r(nu * op.pixel_mm * px_per_deg, 2)
    return out


def factor_of(nu, nyquist):
    """The share of the pixel density an MTF frequency leaves: min(1, ν/ν_Nyquist)."""
    return np.minimum(1.0, np.asarray(nu, float) / nyquist)


def camera_optics_row(module, lens, intr, op: Optics, st: ResolutionSettings) -> dict:
    """The per-camera MTF block: inputs with their status, the in-focus figures at the centre and what can be said
    at the field edge."""
    from .lens import dr_dtheta, model_fov
    k = intr.radial
    deg = math.pi / 180.0
    ppd_c = float(dr_dtheta(1e-4, intr.f_mm, intr.projection, intr.kb, k)) / intr.pixel_mm * deg
    hfov = float(model_fov(module, lens, circle=True)[0])
    th_e = max(min(math.radians(hfov / 2.0), intr.max_theta) - 1e-3, 1e-3)
    ppd_e = float(dr_dtheta(th_e, intr.f_mm, intr.projection, intr.kb, k)) / intr.pixel_mm * deg
    freqs = {n: op.frequency_at(LEVEL[n]) for n in CRITERIA}
    nyq = op.nyquist
    terms = {k2: _r(float(v), 4) for k2, v in op.terms(nyq).items()}
    centre = dict(_mtf_row(op, freqs, ppd_c), mtf_at_nyquist=_r(float(op.mtf(nyq)), 4), terms_at_nyquist=terms,
                  factor=_r(float(factor_of(freqs[st.criterion], nyq)), 4))
    edge = dict(_mtf_row(op, freqs, ppd_e), theta_deg=_r(math.degrees(th_e), 2),
                note='the centre\'s MTF with the edge\'s local magnification: the library holds no off-axis MTF '
                     'figure for this lens, so only the angular sampling differs here')
    far = None if not math.isfinite(float(lens.focus_far_m)) else float(lens.focus_far_m)
    return {
        'inputs': {
            'pixel_um': {'value': _r(op.pixel_mm * 1000, 3), 'status': 'datasheet (the module)'},
            'f_number': {'value': _r(op.f_number, 2), 'status': op.f_number_status},
            'wavelength_um': {'value': _r(op.wavelength_mm * 1000, 3), 'status': op.wavelength_status},
            'fill_factor': {'value': _r(op.fill_factor, 3), 'status': 'assumed'},
            'focus': {'near_m': _r(lens.focus_near_m, 3) if float(lens.focus_near_m or 0) > 0 else None,
                      'far_m': far, 'distance_m': _r(op.focus_m, 3), 'status': op.focus_status},
            'motion_blur_px': {'value': _r(st.motion_blur_px, 3),
                               'status': 'set in the study\'s settings' if st.motion_blur_px > 0 else 'none'},
            'lens_mtf_at_nyquist': {'value': op.lens_mtf_nyquist, 'status': op.lens_mtf_status},
        },
        'nyquist_cy_mm': _r(nyq, 2), 'diffraction_cutoff_cy_mm': _r(op.cutoff, 1),
        'centre': centre, 'edge': edge,
    }


def run(project, engine=None, res=None, settings: ResolutionSettings | None = None, variant=None, progress=None,
        cancel=None, use_cache=True) -> ResolutionResult | None:
    """The study for a variant (default the active one). res: the coverage analysis's result for it (the engine's
    AnalysisResult); None: it is computed here with the project's settings. Returns None when cancelled or when the
    analysis has no ROI grid. Cached on cache_key (a second run of the same design returns at once)."""
    v = _variant_of(project, variant)
    st = settings or settings_of(project)
    stop = cancel or (lambda: False)
    key = safe_key(cache_key, project, st, v, getattr(res, 'cell', None),
                   getattr(res, 'z', None) if res is not None else None, what='resolution')
    if not use_cache:
        _CACHE.pop(key)

    def compute():
        return _run(project, engine, res, st, v, progress, stop)
    return _CACHE.get_or_compute(key, compute)


def _run(project, engine, res, st, v, progress, stop) -> ResolutionResult | None:
    from scipy import ndimage
    from .analysis import Engine, camera_frames
    from .lens import resolve
    t0 = time.perf_counter()

    def prog(f):
        if progress is not None:
            progress(min(max(float(f), 0.0), 1.0))
    if res is None:
        res = (engine or Engine()).analyse(project, v)
        if res is None:
            return None
    prog(0.1)
    g = res.grid
    roi = np.asarray(g.roi, bool)
    shape = roi.shape
    P_all = g.points(res.z)
    by_uid = {c.uid: c for c in v.cameras}
    thr = st.issue_density if st.issue_density > 0 else float(project.analysis.min_density)
    notes = []
    if getattr(res, 'terrain', None) is not None:
        notes.append('A road profile is switched on: the analysis\'s visibility follows it, while the slant here is '
                     'that of the flat plane under the car.')
    rim = roi & ~ndimage.binary_erosion(roi | np.asarray(g.body, bool), structure=np.ones((3, 3), bool),
                                        border_value=0)
    names = ('facing', 'along', 'across', 'ground', 'vertical', 'factor')
    maps, rows, curves = {}, [], {}
    n = len(res.cams)
    stack = {k: np.zeros((n,) + shape, np.float32) for k in ('facing', 'along', 'across', 'ground', 'vertical',
                                                             'effective', 'effective_along')}
    up = np.array([0.0, 0.0, 1.0])
    for i, ce in enumerate(res.cams):
        if stop():
            return None
        cam = by_uid.get(ce.uid)
        if cam is None:
            continue
        module, lens = project.module_for(cam), project.lens_for(cam)
        intr = resolve(module, lens)
        op = optics_of(module, lens, st)
        _, W2O = camera_frames(cam)
        C = cam.pos()
        vis = np.asarray(ce.vis, bool)
        m = {k: np.zeros(shape, np.float32) for k in names}
        m['facing'] = np.asarray(ce.dens, np.float32)              # the analysis's own figure, untouched
        jj, ii = np.nonzero(vis)
        dist = np.zeros(0)
        if len(ii):
            P = P_all[jj, ii]
            t_al, t_ac = ground_tangents(C, P)
            al, ac, ar = surface_density(intr, W2O, C, P, t_al, t_ac)
            m['along'][jj, ii], m['across'][jj, ii], m['ground'][jj, ii] = al, ac, ar
            # the vertical surface standing on the cell, turned to the camera: across the view and straight up
            Pv = P + up * st.target_height_m
            _, vv, va = surface_density(intr, W2O, C, Pv, t_ac, up)
            _, _, _, inside = intr.project_dirs((Pv - C) @ W2O.T)
            m['vertical'][jj, ii] = np.where(inside, va, 0.0)
            dist = np.linalg.norm(P - C, axis=1)
            # the MTF-limited share of the density at each cell's distance (the defocus term changes with it)
            if op.focus_m is not None:
                dd = np.geomspace(max(float(dist.min()), 0.05), max(float(dist.max()), 0.06), RANGE_SAMPLES)
                nu_d = op.frequency_at(LEVEL[st.criterion], dd)
                fac = np.interp(dist, dd, factor_of(nu_d, op.nyquist))
            else:
                fac = np.full(len(dist), float(factor_of(op.frequency_at(LEVEL[st.criterion]), op.nyquist)))
            m['factor'][jj, ii] = fac
        maps[ce.uid] = m
        for k in ('facing', 'along', 'across', 'ground', 'vertical'):
            stack[k][i] = m[k]
        stack['effective'][i] = m['facing'] * m['factor']
        stack['effective_along'][i] = m['along'] * m['factor']
        row = {'uid': ce.uid, 'tag': ce.tag, 'name': cam.name, 'module': module.name, 'lens': lens.name,
               'projection': intr.projection, 'height_m': _r(C[2] - res.z, 3)}
        row.update(camera_optics_row(module, lens, intr, op, st))
        row['roi'] = _roi_figures(m, vis & roi, (res.best == i) & roi, g.cell)
        row['roi_edge'] = _edge_cell(m, vis, rim, res.best == i, g, C, res.z, op, st)
        rows.append(row)
        nu = np.linspace(0.0, min(op.cutoff, 4.0 * op.nyquist), 81)
        t = op.terms(nu)
        curves[ce.uid] = dict({'nu_cy_mm': nu, 'system': op.mtf(nu)}, **t)
        prog(0.1 + 0.8 * (i + 1) / max(n, 1))
    best = {k: (a.max(axis=0) if n else np.zeros(shape, np.float32)) for k, a in stack.items()}
    best['cam'] = np.asarray(res.best, np.int8)
    metrics = _metrics(res, roi, best, thr, g.cell)
    out = ResolutionResult(settings=st, variant=v.name, variant_uid=v.uid,
                           grid={'x0': g.x0, 'y0': g.y0, 'cell': g.cell, 'nx': g.nx, 'ny': g.ny, 'z': res.z},
                           roi=roi, cams=rows, maps=maps, best=best, metrics=metrics, threshold=thr, notes=notes,
                           curves=curves)
    out.findings = _findings(project, out, res, stack)
    out.seconds = time.perf_counter() - t0
    out.finished_at = time.time()
    prog(1.0)
    return out


def _roi_figures(m, seen, mine, cell) -> dict:
    """A camera's figures over the ROI cells it sees, and over those where it is the analysis's best camera."""
    a = cell * cell
    out = {'seen_m2': _r(float(seen.sum()) * a, 3), 'best_m2': _r(float(mine.sum()) * a, 3)}
    sel = mine if mine.any() else seen
    if sel.any():
        for k in ('facing', 'along', 'across', 'vertical'):
            x = m[k][sel]
            out[k] = {'min': _r(float(x.min()), 3), 'median': _r(float(np.median(x)), 3)}
        ratio = m['along'][sel] / np.maximum(m['facing'][sel], 1e-9)
        out['along_over_facing'] = {'min': _r(float(ratio.min()), 3), 'median': _r(float(np.median(ratio)), 3)}
    return out


def _edge_cell(m, vis, rim, mine, g, C, z, op: Optics, st) -> dict | None:
    """The camera's worst cell on the ROI's outer edge (lowest density along the ground), among the edge cells where
    it is the analysis's best camera (else those it sees): every figure at that one cell."""
    sel = rim & mine & vis
    scope = 'the ROI edge cells where this is the best camera'
    if not sel.any():
        sel = rim & vis
        scope = 'the ROI edge cells this camera sees (it is the best camera on none of them)'
    if not sel.any():
        return None
    jj, ii = np.nonzero(sel)
    k = int(np.argmin(m['along'][jj, ii]))
    j, i = int(jj[k]), int(ii[k])
    x, y = float(g.xs[i]), float(g.ys[j])
    d = float(np.linalg.norm(np.array([x, y, z]) - C))
    fac = float(m['factor'][j, i])
    freqs = {n: float(op.frequency_at(LEVEL[n], d if op.focus_m is not None else None)) for n in CRITERIA}
    out = {'scope': scope, 'x': _r(x, 3), 'y': _r(y, 3), 'range_m': _r(d, 3),
           'ground_angle_deg': _r(math.degrees(math.asin(min(1.0, max(0.0, (C[2] - z) / max(d, 1e-9))))), 2),
           'facing': _r(float(m['facing'][j, i]), 3), 'along': _r(float(m['along'][j, i]), 3),
           'across': _r(float(m['across'][j, i]), 3), 'ground': _r(float(m['ground'][j, i]), 3),
           'vertical': _r(float(m['vertical'][j, i]), 3), 'mtf_factor': _r(fac, 4),
           'effective': _r(float(m['facing'][j, i]) * fac, 3),
           'effective_along': _r(float(m['along'][j, i]) * fac, 3),
           'blur_circle_um': (_r(float(blur_circle_mm(op.f_mm, op.f_number, op.focus_m, d)) * 1000, 2)
                              if op.focus_m is not None else None)}
    for n, nu in freqs.items():
        out[f'{n}_of_nyquist'] = _r(nu / op.nyquist, 4)
    return out


def _metrics(res, roi, best, thr, cell) -> dict:
    n = max(int(roi.sum()), 1)
    a = cell * cell
    covered = roi & (np.asarray(res.count) > 0)

    def pct(mask):
        return 100.0 * float((roi & mask).sum()) / n
    f_ok, al_ok = best['facing'] >= thr, best['along'] >= thr
    ef_ok, ea_ok = best['effective'] >= thr, best['effective_along'] >= thr
    out = {'threshold_px_cm': thr, 'roi_cells': int(roi.sum()), 'roi_area_m2': float(roi.sum()) * a,
           'covered_pct': pct(covered),
           'facing_ok_pct': pct(f_ok), 'along_ok_pct': pct(al_ok), 'across_ok_pct': pct(best['across'] >= thr),
           'vertical_ok_pct': pct(best['vertical'] >= thr),
           'effective_ok_pct': pct(ef_ok), 'effective_along_ok_pct': pct(ea_ok),
           'facing_ok_along_not_pct': pct(f_ok & ~al_ok), 'facing_ok_along_not_m2': float((roi & f_ok & ~al_ok).sum()) * a,
           'facing_ok_effective_not_pct': pct(f_ok & ~ef_ok),
           'facing_ok_effective_not_m2': float((roi & f_ok & ~ef_ok).sum()) * a}
    for k in ('facing', 'along', 'across', 'vertical', 'effective', 'effective_along'):
        out[f'min_{k}'] = float(best[k][covered].min()) if covered.any() else 0.0
        out[f'median_{k}'] = float(np.median(best[k][covered])) if covered.any() else 0.0
    return out


def _findings(project, out: ResolutionResult, res, stack) -> list:
    """The findings: ground the pixel count passes on a facing target but not along the ground, and ground it
    passes on pixel count but not once the MTF is counted."""
    from .analysis import describe_location
    st, thr, m, g = out.settings, out.threshold, out.metrics, res.grid
    roi, best = out.roi, out.best
    rows = {i: r for i, r in enumerate(out.cams)}
    found = []
    if not out.cams:
        return found

    def worst(mask, key, by):
        """(x, y, camera index, row, column) of the cell of mask with the lowest best figure `key`; the camera is
        the one with the highest `by` figure there."""
        jj, ii = np.nonzero(mask)
        k = int(np.argmin(best[key][jj, ii]))
        j, i = int(jj[k]), int(ii[k])
        return float(g.xs[i]), float(g.ys[j]), int(np.argmax(stack[by][:, j, i])), j, i
    bad = roi & (best['facing'] >= thr) & (best['along'] < thr)
    if bad.any() and m['facing_ok_along_not_pct'] >= st.issue_min_pct:
        x, y, ci, j, i = worst(bad, 'along', 'along')
        r = rows.get(ci, {})
        C = next((c.pos() for c in _variant_of(project, out.variant_uid).cameras if c.uid == r.get('uid')), None)
        ang = ''
        if C is not None:
            d = float(np.linalg.norm(np.array([x, y, res.z]) - C))
            deg = math.degrees(math.asin(min(1.0, max(0.0, (C[2] - res.z) / max(d, 1e-9)))))
            ang = f', which it sees at {deg:.0f}° to the ground'
        where = describe_location(x, y, project)
        found.append({
            'severity': 'warning', 'kind': 'ground_slant', 'camera': r.get('tag'), 'uids': [r['uid']] if r else [],
            'where': (x, y),
            'message': (f'{m["facing_ok_along_not_pct"]:.0f} % of the ROI ({m["facing_ok_along_not_m2"]:.1f} m²) passes '
                        f'the {thr:g} px/cm minimum on a target facing the camera but not along the ground. The worst '
                        f'point ({where}, x {x:.2f} m, y {y:.2f} m) is resolved at {float(best["along"][j, i]):.2f} px/cm '
                        f'along the ground by {r.get("tag", "the best camera")}{ang}, although the facing density there '
                        f'is {float(best["facing"][j, i]):.2f} px/cm. Markings and kerbs lying on the ground there are '
                        f'seen at the lower figure; a camera mounted higher or nearer raises it.')})
    bad2 = roi & (best['facing'] >= thr) & (best['effective'] < thr)
    if bad2.any() and m['facing_ok_effective_not_pct'] >= st.issue_min_pct:
        x, y, ci, j, i = worst(bad2, 'effective', 'facing')          # the analysis's camera for that cell
        r = rows.get(ci, {})
        c = r.get('centre') or {}
        inp = r.get('inputs') or {}
        fn, fo = inp.get('f_number') or {}, inp.get('focus') or {}
        label = st.criterion.upper()
        here = float(out.maps[r['uid']]['factor'][j, i]) if r else 0.0
        found.append({
            'severity': 'warning', 'kind': 'mtf', 'camera': r.get('tag'), 'uids': [r['uid']] if r else [],
            'where': (x, y),
            'message': (f'{m["facing_ok_effective_not_pct"]:.0f} % of the ROI ({m["facing_ok_effective_not_m2"]:.1f} m²) '
                        f'passes the {thr:g} px/cm minimum by pixel count but not once the lens and pixel MTF are '
                        f'counted ({label}). At x {x:.2f} m, y {y:.2f} m {r.get("tag", "the best camera")} samples '
                        f'{float(stack["facing"][ci, j, i]):.2f} px/cm and resolves '
                        f'{float(stack["effective"][ci, j, i]):.2f}: its {label} is at '
                        f'{100 * (c.get(st.criterion + "_of_nyquist") or 0):.0f} % of Nyquist in focus'
                        + (f' and {100 * here:.0f} % there (defocus, from a focus distance of {fo["distance_m"]:g} m '
                           f'derived from the lens\'s stated focus range)' if fo.get('distance_m') is not None
                           and here < 0.999 * (c.get('factor') or 1.0) else '')
                        + f' (f/{fn.get("value")}, {fn.get("status")}). Even this is an upper bound on sharpness: no '
                          f'measured lens MTF is in the library.')})
    return found


# =========================================================================== issues
def issues(project, vg=None) -> list:
    """For the Issues list, from the cached result only (nothing when the study has not run for this design)."""
    from .rules import Issue
    v = project.variant
    if not any(c.visible for c in v.cameras):
        return []
    res = cached(project, None, v)
    if res is None:
        return []
    return [Issue(f['severity'], f['message'], f.get('camera') or '—', list(f.get('uids') or []), 'resolution',
                  tuple(f['where']) if f.get('where') else None) for f in res.findings]


# =========================================================================== documents and files
def _text(res: ResolutionResult) -> str:
    m = res.metrics
    if not res.cams:
        return 'No visible camera: nothing to resolve.'
    return (f'{m["facing_ok_pct"]:.0f} % of the ROI reaches {m["threshold_px_cm"]:g} px/cm on a target facing the '
            f'camera, {m["along_ok_pct"]:.0f} % along the ground, {m["vertical_ok_pct"]:.0f} % on a vertical surface '
            f'at {res.settings.target_height_m:g} m and {m["effective_ok_pct"]:.0f} % once the lens and pixel MTF are '
            f'counted ({res.settings.criterion.upper()}).')


def _camera_summary(r: dict, criterion: str) -> dict:
    c, e, i = r['centre'], r.get('roi_edge'), r['inputs']
    return {'tag': r['tag'], 'name': r['name'], 'lens': r['lens'], 'height_m': r['height_m'],
            'f_number': i['f_number'], 'wavelength_um': i['wavelength_um'], 'focus': i['focus'],
            'lens_mtf_at_nyquist': i['lens_mtf_at_nyquist'],
            'in_focus': {'mtf_at_nyquist': c['mtf_at_nyquist'], 'mtf50_cy_px': c['mtf50_cy_px'],
                         'mtf50_of_nyquist': c['mtf50_of_nyquist'], 'mtf10_cy_px': c['mtf10_cy_px'],
                         'mtf10_of_nyquist': c['mtf10_of_nyquist'], 'mtf50_cy_mm': c['mtf50_cy_mm'],
                         'mtf10_cy_mm': c['mtf10_cy_mm'], 'factor': c['factor']},
            'cycles_per_deg': {'centre': c[f'{criterion}_cycles_per_deg'],
                               'field_edge': r['edge'][f'{criterion}_cycles_per_deg'],
                               'field_edge_note': r['edge']['note']},
            'roi_edge': e, 'roi': r['roi']}


def summary(res: ResolutionResult) -> dict:
    """The compact result for the assistant and the batch's printout."""
    st = res.settings
    return {'schema': SCHEMA, 'variant': res.variant, 'criterion': st.criterion,
            'threshold_px_cm': _r(res.threshold, 3), 'text': _text(res),
            'metrics': {k: _r(v, 3) for k, v in res.metrics.items()},
            'cameras': [_camera_summary(r, st.criterion) for r in res.cams],
            'findings': [{k: (list(v) if isinstance(v, tuple) else v) for k, v in f.items() if k != 'uids'}
                         for f in res.findings],
            'assumed': list(ASSUMPTIONS), 'limits': list(LIMITS_TEXT), 'notes': list(res.notes),
            'meaning': ('facing: the pixel density the coverage analysis reports (a target turned to the camera); '
                        'along / across: on the ground along and across the viewing direction; vertical: on an '
                        'upright surface turned to the camera; effective: facing times the share the system MTF '
                        'leaves (min(1, ν/Nyquist) at the criterion). px/cm.'),
            'seconds': _r(res.seconds, 2)}


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return _r(o, 6)
    return o


def to_doc(res: ResolutionResult, project=None) -> dict:
    st = res.settings
    return _clean({
        'schema': SCHEMA, 'project': getattr(project, 'name', ''), 'variant': res.variant, 'frame': FRAME,
        'units': {'position': 'm (vehicle frame)', 'density': 'px/cm', 'frequency': 'cycles/mm on the sensor, '
                  'cycles/px', 'angle': 'deg'},
        'settings': st.to_dict(), 'threshold_px_cm': res.threshold, 'text': _text(res),
        'method': __doc__.split('Frame: the vehicle')[0].strip(),
        'assumptions': list(ASSUMPTIONS), 'limits': list(LIMITS_TEXT),
        'grid': res.grid, 'metrics': res.metrics, 'cameras': res.cams, 'findings': res.findings,
        'notes': list(res.notes), 'seconds': _r(res.seconds, 2)})


CAMERA_COLUMNS = ('camera', 'name', 'lens', 'f_number', 'f_number_status', 'wavelength_um', 'pixel_um',
                  'focus_distance_m', 'nyquist_cy_mm', 'mtf_at_nyquist', 'mtf50_cy_mm', 'mtf50_of_nyquist',
                  'mtf10_cy_mm', 'mtf10_of_nyquist', 'edge_x_m', 'edge_y_m', 'edge_range_m', 'edge_ground_angle_deg',
                  'edge_facing_px_cm', 'edge_along_px_cm', 'edge_across_px_cm', 'edge_vertical_px_cm',
                  'edge_mtf_factor', 'edge_effective_px_cm', 'edge_effective_along_px_cm')


def cameras_csv(res: ResolutionResult) -> str:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(CAMERA_COLUMNS)
    for r in res.cams:
        i, c, e = r['inputs'], r['centre'], r.get('roi_edge') or {}
        w.writerow([r['tag'], r['name'], r['lens'], i['f_number']['value'], i['f_number']['status'],
                    i['wavelength_um']['value'], i['pixel_um']['value'], i['focus']['distance_m'],
                    r['nyquist_cy_mm'], c['mtf_at_nyquist'], c['mtf50_cy_mm'], c['mtf50_of_nyquist'],
                    c['mtf10_cy_mm'], c['mtf10_of_nyquist'], e.get('x'), e.get('y'), e.get('range_m'),
                    e.get('ground_angle_deg'), e.get('facing'), e.get('along'), e.get('across'), e.get('vertical'),
                    e.get('mtf_factor'), e.get('effective'), e.get('effective_along')])
    return buf.getvalue()


def cells_csv(res: ResolutionResult) -> str:
    """Every ROI cell: the best camera's figure of each kind (the cameras may differ between the columns)."""
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(('x_m', 'y_m', 'analysis_camera', 'facing_px_cm', 'along_px_cm', 'across_px_cm', 'vertical_px_cm',
                'effective_px_cm', 'effective_along_px_cm'))
    g, b = res.grid, res.best
    tags = [r['tag'] for r in res.cams]
    jj, ii = np.nonzero(res.roi)
    for j, i in zip(jj.tolist(), ii.tolist()):
        k = int(b['cam'][j, i])
        w.writerow([round(g['x0'] + (i + 0.5) * g['cell'], 4), round(g['y0'] + (j + 0.5) * g['cell'], 4),
                    tags[k] if 0 <= k < len(tags) else ''] +
                   [round(float(b[n][j, i]), 4) for n in ('facing', 'along', 'across', 'vertical', 'effective',
                                                          'effective_along')])
    return buf.getvalue()


def mtf_csv(res: ResolutionResult) -> str:
    """Each camera's in-focus MTF curve: every term and their product, to four times Nyquist or the cut-off."""
    buf = io.StringIO()
    w = csv.writer(buf)
    terms = ('diffraction', 'pixel', 'lens', 'motion')
    w.writerow(('camera', 'nu_cy_mm', 'nu_cy_px') + terms + ('system',))
    for r in res.cams:
        c = res.curves.get(r['uid'])
        if c is None:
            continue
        pm = r['inputs']['pixel_um']['value'] * 1e-3
        for k, nu in enumerate(c['nu_cy_mm']):
            w.writerow([r['tag'], round(float(nu), 3), round(float(nu) * pm, 5)]
                       + [round(float(c[t][k]), 5) if t in c else '' for t in terms] + [round(float(c['system'][k]), 5)])
    return buf.getvalue()


# plan-view colours (BGR): what limits each ROI cell
_COLOURS = (('not seen by a camera', (70, 70, 70)),
            ('below the minimum even facing the camera', (60, 60, 220)),
            ('passes facing the camera, not along the ground', (40, 150, 245)),
            ('passes along the ground, not with the MTF counted', (60, 215, 240)),
            ('passes all three', (110, 180, 70)))


def map_png(res: ResolutionResult, size=720) -> bytes:
    """The ROI in plan view (x forward = up, y left = left), each cell coloured by what limits it against the
    minimum density: the pixel count on a facing target, the slant of the ground, or the MTF."""
    import cv2
    from .pngtext import put_text
    g, b, thr = res.grid, res.best, res.threshold
    cls = np.full(res.roi.shape, -1, np.int8)
    seen = b['facing'] > 0
    cls[res.roi] = 0
    cls[res.roi & seen] = 1
    cls[res.roi & (b['facing'] >= thr)] = 2
    cls[res.roi & (b['facing'] >= thr) & (b['along'] >= thr)] = 3
    cls[res.roi & (b['facing'] >= thr) & (b['along'] >= thr) & (b['effective_along'] >= thr)] = 4
    img = np.full(cls.shape + (3,), 255, np.uint8)
    for k, (_, col) in enumerate(_COLOURS):
        img[cls == k] = col
    # rows are y (left positive), columns x (forward positive): turn so forward is up and left is left
    plan = np.ascontiguousarray(img.transpose(1, 0, 2)[::-1, ::-1])
    h, w = plan.shape[:2]
    s = max(1, int((size - 120) / max(h, w)))
    plan = cv2.resize(plan, (w * s, h * s), interpolation=cv2.INTER_NEAREST)
    out = np.full((plan.shape[0] + 120, max(plan.shape[1], 560), 3), 255, np.uint8)
    out[:plan.shape[0], :plan.shape[1]] = plan
    y0 = plan.shape[0] + 16
    put_text(out, f'{res.variant}: against {thr:g} px/cm ({res.settings.criterion.upper()} for the MTF)', (8, y0),
             cv2.FONT_HERSHEY_SIMPLEX, 0.45, (30, 30, 30), 1, cv2.LINE_AA)
    for k, (label, col) in enumerate(_COLOURS):
        y = y0 + 18 * (k + 1)
        cv2.rectangle(out, (8, y - 10), (20, y + 2), col, -1)
        put_text(out, label, (28, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (30, 30, 30), 1, cv2.LINE_AA)
    return cv2.imencode('.png', out)[1].tobytes()


FILE_NAMES = ('effective_resolution.json', 'effective_resolution_cameras.csv', 'effective_resolution_cells.csv',
              'effective_resolution_mtf.csv', 'effective_resolution.png')


def export_names(project, variant=None) -> list:
    """The files an export writes for this variant ([]: no visible camera, nothing to export)."""
    v = _variant_of(project, variant)
    return list(FILE_NAMES) if any(c.visible for c in v.cameras) else []


def files(res: ResolutionResult, project=None) -> list:
    return [(FILE_NAMES[0], json.dumps(to_doc(res, project), indent=1, ensure_ascii=False).encode('utf-8')),
            (FILE_NAMES[1], cameras_csv(res).encode('utf-8')), (FILE_NAMES[2], cells_csv(res).encode('utf-8')),
            (FILE_NAMES[3], mtf_csv(res).encode('utf-8')), (FILE_NAMES[4], map_png(res))]


def export(res: ResolutionResult, project, out_dir) -> list[str]:
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for name, data in files(res, project):
        p = os.path.join(out_dir, name)
        with open(p, 'wb') as fh:
            fh.write(data)
        paths.append(p)
    return paths


def export_preview(files_) -> str:
    """The Export dialog's preview: the summary sentence, a line per camera, the findings."""
    doc = json.loads(files_[0][1])
    lines = [doc.get('text', '')]
    for r in doc.get('cameras') or []:
        e, c, i = r.get('roi_edge') or {}, r.get('centre') or {}, r.get('inputs') or {}
        fn = i.get('f_number') or {}
        lines.append(f'{r.get("tag")}: ROI edge facing {e.get("facing")}, along the ground {e.get("along")}, vertical '
                     f'{e.get("vertical")}, MTF-limited {e.get("effective")} px/cm; MTF50 at '
                     f'{100 * (c.get("mtf50_of_nyquist") or 0):.0f} % of Nyquist (f/{fn.get("value")} {fn.get("status")})')
    lines += [f'{f["severity"]}: {f["message"]}' for f in doc.get('findings') or []]
    return '\n'.join(lines)


# =========================================================================== batch (vantage/batch18.py)
def batch(project, eng, args, helpers) -> int:
    """--effective-resolution [OUT.json|DIR]. 3: part of the ROI passes the minimum density facing the camera but
    not along the ground (the ground_slant finding); 2: no visible camera."""
    import sys
    from ..batch18 import write
    if not any(c.visible for c in project.variant.cameras):
        print('effective resolution: no visible camera in the variant', file=sys.stderr)
        return 2
    d = settings_of(project).to_dict()
    for k, a in (('motion_blur_px', getattr(args, 'resolution_motion_px', None)),
                 ('target_height_m', getattr(args, 'resolution_height', None))):
        if a is not None:
            d[k] = a
    res = run(project, eng, settings=ResolutionSettings.from_dict(d),
              progress=helpers['progress']('effective resolution'))
    print('', file=sys.stderr)
    if res is None:
        print('effective resolution: the analysis has no region of interest', file=sys.stderr)
        return 2
    write(lambda: to_doc(res, project), args.effective_resolution, helpers, '--effective-resolution',
          lambda dst: export(res, project, dst))
    print(f'effective resolution: {_text(res)}', file=sys.stderr)
    for r in res.cams:
        e, c, fn = r.get('roi_edge') or {}, r['centre'], r['inputs']['f_number']
        print(f'  {r["tag"]:<4} ROI edge: facing {e.get("facing")}, along the ground {e.get("along")}, vertical '
              f'{e.get("vertical")}, MTF-limited {e.get("effective")} px/cm · MTF50 '
              f'{100 * c["mtf50_of_nyquist"]:.0f} %, MTF10 {100 * c["mtf10_of_nyquist"]:.0f} % of Nyquist in focus '
              f'(f/{fn["value"]:g} {fn["status"]})', file=sys.stderr)
    for f in res.findings:
        print(f'  {f["severity"]:<8} {f["message"]}', file=sys.stderr)
    return 3 if any(f['kind'] == 'ground_slant' for f in res.findings) else 0
