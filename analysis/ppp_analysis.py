#!/usr/bin/env python3
"""Photovoltaic phase plate, Tecnai F20 session of 2021-12-09: analysis of the experiment.

Reproduces every experimental number, table and figure of the PRL letter and its End Matter from the raw
.dm3 files (the corrector design is in cs_corrector.py). Dark model: linear edge ramp (w_t) times a rectangular rim
(h, w_r), uniform patch potential V0 (no overhang or edge width).

    python ppp_analysis.py /path/to/2021_12_09 [--out OUTDIR] [--full] [--stages a,b,...]

The data folder holds HRTEMs/, Defocus_series_edge/ and full_active_area.dm3. Results go to OUTDIR
(default: ./results next to this script): tables/*.csv and figures/*.png.

By default the laser-off model fits (the slow step, ~10-25 min) are read from dark_model_parameters.csv next
to this script; --full redoes them from scratch (and overwrites OUTDIR/tables/dark_model_parameters.csv,
not the stored copy). All other stages are deterministic and take a few minutes in total.

Stages, in order (each reads the tables written by earlier ones):
    shifts    rigid fringe shifts of both power series and the focal series; acquisition times
    dark      laser-off model fits: near (-26 mm, quoted) and far (-38 mm) defocus solutions, reversed sign, thick rim
    laser     per-frame patch photovoltage dV and uniform deflection theta; drift correction; scatter
    laws      power laws for the total shift, local slopes, focal-series slope with an acquisition-order offset
    spatial   laser-induced shift across the field of view at 2 mW (End Matter Fig. 4)
    spv       bare-Si surface-photovoltage models of the uniform deflection; joint physical fit
    heating   laser heating of the window and its consequences
    check2d   2D Fresnel simulation of the square patch versus the 1D model
    illum     fraction of the laser power on the patch
    focalcal  defocus calibration from the focal-series laser-off frames, for both defocus solutions
    figures   Fig. 2, End Matter Fig. 4, raw panels of Fig. 1d,e

Requires numpy, scipy, pandas, matplotlib, ncempy (pip install ncempy).
"""
import argparse, glob, re, time
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.constants as C
from scipy import ndimage as ndi, stats
from scipy.interpolate import interp1d
from scipy.optimize import least_squares, minimize_scalar
from scipy.special import erf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ncempy.io import dm

HERE = Path(__file__).resolve().parent
STAGES = ["shifts", "dark", "laser", "laws", "spatial", "spv", "heating", "check2d", "illum", "focalcal", "figures"]
# stage_keys below still refers to the earlier model's alternative sets and is not run (kept for reference)

# =============================================================================== constants
E0 = 200e3
LAM = C.h / np.sqrt(2 * C.m_e * C.e * E0 * (1 + C.e * E0 / (2 * C.m_e * C.c ** 2)))            # m
SIGMA = 2 * np.pi / (LAM * E0) * (C.m_e * C.c ** 2 + C.e * E0) / (2 * C.m_e * C.c ** 2 + C.e * E0)  # rad V^-1 m^-1
L_PATCH = 16.5e-6        # patch side, optical microscopy by the supplier (Norcada)
DM_SIDE_UM = 23.8        # patch side from the DigitalMicrograph pixel calibration of full_active_area.dm3 (re-measured in 'shifts')
CAL = 16.5 / DM_SIDE_UM  # all image lengths are rescaled by this factor
NORM = 441.0             # laser-off intensity on the Si side (counts); residuals are quoted in % of it

LOW = [("0mW_initial", 0.0), ("0.05_lowestsetting", 0.05), ("0.1", 0.1), ("0.15_possible_inbetweenpowers", 0.15),
       ("0.2", 0.2), ("0.25", 0.25), ("0.3", 0.3), ("0.4", 0.4), ("0.5", 0.5), ("0.6", 0.6), ("0.7", 0.7),
       ("0.8", 0.8), ("0.9", 0.9), ("1mw", 1.0), ("1.5mW", 1.5), ("2mW", 2.0), ("0mW", 0.0)]
HIGH = [("0mW_start", 0.0), ("1mW", 1.0)] + [(str(i), float(i)) for i in range(2, 10)] + [("0mW_end", 0.0)]
SUB = {"low": "HRTEMs/power_series", "high": "HRTEMs/power_series_highpower"}
OFF_FRAMES = ["0mW_initial", "0mW", "0mW_start", "0mW_end"]

# ===================================================================================== I/O
def load_dm3(path):
    with dm.fileDM(str(path)) as f:
        d = f.getDataset(0)
    return d["data"].astype(float), float(d["pixelSize"][0])   # pixel size in um (uncalibrated)

def t_acq(path):
    with dm.fileDM(str(path)) as h:
        tg = h.allTags
    return tg[[k for k in tg if k.endswith("Acquisition Start Time (epoch)")][0]] / 1e3

# =========================================================================== edge profiles
def edge_angle(im):
    """Dominant gradient direction (rad) from the image structure tensor."""
    g = ndi.gaussian_filter(im, 3)
    gy, gx = np.gradient(g)
    return 0.5 * np.arctan2(2 * (gx * gy).sum(), (gx * gx).sum() - (gy * gy).sum())

_YY, _XX = np.mgrid[0:1024, 0:1024].astype(float)

def profile(im, th, rows=(350, 1000), binw=0.25):
    """Average pixels by their edge-normal coordinate u (px); the tilt of the edge supersamples the profile."""
    u = _XX * np.cos(th) + _YY * np.sin(th)
    m = (_YY >= rows[0]) & (_YY < rows[1])
    uu, vv = u[m], im[m]
    edges = np.arange(uu.min(), uu.max() + binw, binw)
    idx = np.digitize(uu, edges) - 1
    ok = (idx >= 0) & (idx < len(edges) - 1)
    s = np.bincount(idx[ok], vv[ok], minlength=len(edges) - 1)
    n = np.bincount(idx[ok], minlength=len(edges) - 1)
    c = 0.5 * (edges[1:] + edges[:-1])
    good = n >= 0.5 * np.median(n[n > 0])
    return c[good], s[good] / n[good]

def fit_shift(uref, pref, u, p, win, smax=30):
    """Shift s (px) such that p(u) ~ a*pref(u-s)+b inside window win."""
    f = interp1d(uref, pref, bounds_error=False, fill_value=np.nan)
    m = (u > win[0]) & (u < win[1]); uu, pp = u[m], p[m]
    def cost(s):
        r = f(uu - s); ok = ~np.isnan(r)
        A = np.vstack([r[ok], np.ones(ok.sum())]).T
        c, *_ = np.linalg.lstsq(A, pp[ok], rcond=None)
        return np.mean((A @ c - pp[ok]) ** 2)
    ss = np.arange(-smax, smax + 0.25, 0.25)
    s0 = ss[int(np.argmin([cost(s) for s in ss]))]
    return minimize_scalar(cost, bounds=(s0 - 0.5, s0 + 0.5), method="bounded").x

BLOCKS = [(350 + 130 * i, 350 + 130 * (i + 1)) for i in range(5)]

# ================================================================================= physics
def _F(x, y):
    r = np.sqrt(x * x + y * y) + 1e-30
    return x * np.log(y + r + 1e-30) + y * np.log(x + r + 1e-30)

def rect_integral(xp, yp, x1, x2, y1, y2):
    """Exact integral of 1/|r-r'| over the rectangle [x1,x2]x[y1,y2], evaluated at (xp,yp)."""
    X1, X2, Y1, Y2 = x1 - xp, x2 - xp, y1 - yp, y2 - yp
    return _F(X2, Y2) - _F(X1, Y2) - _F(X2, Y1) + _F(X1, Y1)

PHASE_PER_V_CENTER = SIGMA / (2 * np.pi) * rect_integral(0, 0, -L_PATCH / 2, L_PATCH / 2, -L_PATCH / 2, L_PATCH / 2)  # rad/V

class Model:
    """1D Fresnel image across the midpoint of one edge of a uniform-potential square patch (metal at 0 < x < L).

    Exit-wave phase: V0 * (sigma/2pi) * int 1/|r-r'| over the patch + phi0 * t(x) + 2 pi theta x / lambda (uniform
    deflection); amplitude sqrt(Tm)^t(x). Relative thickness t(x): a linear ramp from 0 at the edge to 1 over w_t, times
    (1 + h) within w_r of the edge (a rectangular rim). The letter's model has delta = wV = 0; the slots delta, wV and
    wd are kept in the parameter vector (fixed, wd unused) so that older parameter tables still load.
    """
    names = ["dF", "V0", "phm", "Tm", "wt", "wV", "blur", "delta", "hr", "wr", "wd", "ue", "s", "g"]

    def __init__(self, L, dx=2e-9):
        self.L, self.dx = L, dx
        self.x = np.arange(-25e-6, L + 25e-6, dx)
        self.q = np.fft.fftfreq(len(self.x), dx)
        self._phi = {}

    def phi_unit(self, delta, wV):
        k = (round(delta * 1e10), round(wV * 1e10))
        if k not in self._phi:
            L = self.L
            ph = SIGMA / (2 * np.pi) * rect_integral(self.x, 0, -delta, L + delta, -L / 2 - delta, L / 2 + delta)
            self._phi[k] = ndi.gaussian_filter1d(ph, wV / self.dx) if wV > 0 else ph
        return self._phi[k]


    def thickness(self, wt, hr, wr, wd):
        x, L = self.x, self.L
        def side(d):
            return np.clip(d / wt, 0, 1) * (1 + hr * (d < wr))
        return np.where((x >= 0) & (x <= L / 2), side(x), np.where((x > L / 2) & (x <= L), side(L - x), 0.0))

    def image(self, dF, V0, phm, Tm, wt, wV, blur, delta, hr, wr, wd, theta=0.0):
        t = self.thickness(wt, hr, wr, wd)
        psi = np.sqrt(Tm) ** t * np.exp(1j * (V0 * self.phi_unit(delta, wV) + phm * t + 2 * np.pi * theta * self.x / LAM))
        psi = np.fft.ifft(np.fft.fft(psi) * np.exp(-1j * np.pi * LAM * dF * self.q ** 2))
        I = np.abs(psi) ** 2
        return ndi.gaussian_filter1d(I, max(blur, 1e-12) / self.dx)

    def on_data(self, p, u_um, V=None, theta=0.0):
        """Model profile on the data axis u_um (um). p: the 14 parameters; V, theta override V0 and set the deflection."""
        p = np.asarray(p, float); *phys, ue, s, g = p
        if V is not None: phys[1] = V
        I = self.image(*phys, theta=theta)
        return s * np.interp(u_um * 1e-6 - ue, self.x, I) * (1 + g * (u_um - u_um.mean()))

LB = [-0.2, -10, 0, 0.2, 5e-9, 0, 1e-9, -0.4e-6, 0, 50e-9, 5e-9, 0.5e-6, 100, -0.2]
UB = [0.2, 10, 8, 1.2, 600e-9, 500e-9, 400e-9, 0.5e-6, 3, 2e-6, 500e-9, 2.5e-6, 1000, 0.2]
XS = [1e-2, 0.5, 0.5, 0.1, 5e-8, 5e-8, 2e-8, 1e-7, 0.3, 2e-7, 5e-8, 1e-7, 50, 0.01]
STARTS_A = [(dF, ph, 0.95, 1.0) for dF in (-0.015, -0.025, -0.035, 0.025) for ph in (1.5, 6.0)]
STARTS_B = [(dF, ph, 0.6, 0.3) for dF in (-0.025, -0.04, -0.055) for ph in (1.5, 5.0)]
FIT_RANGE = (-1.8 * CAL, 4.1 * CAL)   # um, data coordinates
FREE = [0, 2, 3, 4, 6, 8, 9, 11, 12, 13]   # dF, phi0, Tm, wt, blur, h, wr, position, scale, tilt (V0, wV, delta fixed)

def _fit_window(u_um, y):
    sel = (u_um > FIT_RANGE[0]) & (u_um < FIT_RANGE[1])
    return u_um[sel][::4], y[sel][::4]

def fit_V_ramp(model, x, u_um, y, ramp=True):
    """Fit the patch potential V (V), the uniform deflection theta (urad), an intensity scale and a linear tilt to one
    profile, all other parameters held at x. Returns V, theta_urad, rms (counts)."""
    uu, yy = _fit_window(u_um, y)
    if ramp:
        r = lambda q: model.on_data(np.r_[x[:12], q[2], q[3]], uu, V=q[0], theta=q[1] * 1e-6) - yy
        o = least_squares(r, [x[1], 0.0, x[12], x[13]], x_scale=[0.05, 0.3, 10, 0.01])
        return o.x[0], o.x[1], np.sqrt(np.mean(o.fun ** 2)), o.x
    r = lambda q: model.on_data(np.r_[x[:12], q[1], q[2]], uu, V=q[0]) - yy
    o = least_squares(r, [x[1], x[12], x[13]], x_scale=[0.05, 10, 0.01])
    return o.x[0], 0.0, np.sqrt(np.mean(o.fun ** 2)), np.r_[o.x[0], 0.0, o.x[1:]]

# =============================================================================== utilities
class Ctx:
    def __init__(self, data, out):
        self.data, self.out = Path(data), Path(out)
        self.tab = self.out / "tables"; self.fig = self.out / "figures"
        self.tab.mkdir(parents=True, exist_ok=True); self.fig.mkdir(parents=True, exist_ok=True)
        self.keys = []
        self._ref = None

    def path(self, ser, fn):
        return self.data / SUB[ser] / (fn + ".dm3")

    def ref(self):
        """First laser-off frame of each series: edge angle, profile, pixel size."""
        if self._ref is None:
            im0, px_raw = load_dm3(self.path("low", "0mW_initial")); th = edge_angle(im0); u0, p0 = profile(im0, th)
            im0h = load_dm3(self.path("high", "0mW_start"))[0]; thh = edge_angle(im0h); u0h, p0h = profile(im0h, thh)
            self._ref = dict(px=px_raw * CAL, px_raw=px_raw, th=th, thh=thh, u0=u0, p0=p0, u0h=u0h, p0h=p0h,
                             upk=u0[np.argmax(p0)])
        return self._ref

    def key(self, name, value, quoted="", where=""):
        self.keys.append(dict(quantity=name, value=value, manuscript=quoted, location=where))

    def save(self, df, name):
        df.to_csv(self.tab / name, index=False); return df

    def read(self, name):
        return pd.read_csv(self.tab / name)

def style():
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 7,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.dpi": 400, "savefig.bbox": "tight",
                         "axes.titlelocation": "left", "legend.frameon": False})

def letter(ax, l, dx=-0.18):
    ax.text(dx, 1.02, l, transform=ax.transAxes, fontweight="bold", fontsize=10, va="bottom")

# ======================================================================= stage: shifts
def stage_shifts(c):
    """Rigid shift of the main fringe group (and of the inner fringes) in each frame against the series' first
    laser-off frame; block standard errors; acquisition times; focal series; patch side in DM units."""
    rows = []
    for ser, items in (("low", LOW), ("high", HIGH)):
        ref = load_dm3(c.path(ser, items[0][0]))[0]; th = edge_angle(ref); ur, pr = profile(ref, th)
        upk = ur[np.argmax(pr)]
        w_main, w_in = (upk - 110, upk + 40), (upk + 170, upk + 330)
        refb = [profile(ref, th, rows=b, binw=0.5) for b in BLOCKS]
        px = c.ref()["px"]
        for name, P in items:
            im = load_dm3(c.path(ser, name))[0]; u, p = profile(im, th)
            sm = fit_shift(ur, pr, u, p, w_main); si = fit_shift(ur, pr, u, p, w_in)
            bm = [fit_shift(*refb[j], *profile(im, th, rows=b, binw=0.5), w_main) for j, b in enumerate(BLOCKS)]
            rows.append(dict(series=ser, file=name, P_mW=P, t_s=t_acq(c.path(ser, name)), shift_main_nm=sm * px * 1e3,
                             shift_inner_nm=si * px * 1e3, blk_sem_nm=np.std(bm, ddof=1) / np.sqrt(len(bm)) * px * 1e3,
                             edge_angle_deg=np.degrees(th)))
    S = pd.DataFrame(rows); S["t_s"] -= S.t_s.min(); c.save(S, "power_series_shifts.csv")

    # focal series: pairs a (laser off) and b (10 mW) at each nominal defocus; edge angle per laser-off frame
    files = sorted(glob.glob(str(c.data / "Defocus_series_edge" / "SortedImages" / "*.dm3"))); pairs = {}
    for f in files:
        m = re.match(r".*/(\d+)([ab])_(-?\d+)mm_.*", f)
        pairs.setdefault(int(m.group(3)), {})[m.group(2)] = f
    px = c.ref()["px"]; rows = []
    for d in sorted(pairs, reverse=True):
        a, b = load_dm3(pairs[d]["a"])[0], load_dm3(pairs[d]["b"])[0]
        th = edge_angle(a); ua, pa_ = profile(a, th); ub, pb = profile(b, th)
        g = np.abs(np.gradient(ndi.gaussian_filter1d(pa_, 8))); cc = ua[np.argmax(g)]
        win = (cc - 150, cc + 200)
        s = fit_shift(ua, pa_, ub, pb, win, smax=25)
        bs = [fit_shift(*profile(a, th, rows=bb, binw=0.5), *profile(b, th, rows=bb, binw=0.5), win, smax=25) for bb in BLOCKS]
        rows.append(dict(df_nom_mm=d, shift_nm=s * px * 1e3, sem_nm=np.std(bs, ddof=1) / np.sqrt(5) * px * 1e3,
                         edge_angle_deg=np.degrees(th), on_first=t_acq(pairs[d]["b"]) < t_acq(pairs[d]["a"])))
    c.save(pd.DataFrame(rows), "focal_series_shifts.csv")

    # patch side in DigitalMicrograph units (the basis of CAL)
    low, pxl = load_dm3(c.data / "full_active_area.dm3")
    r_ = ndi.rotate(ndi.gaussian_filter(low, 1.5), np.degrees(edge_angle(low)), reshape=False, order=1, mode="nearest")
    cy, cx = np.unravel_index(np.argmin(ndi.gaussian_filter(r_, 40)), r_.shape)
    h, v = r_[cy - 60:cy + 60, :].mean(0), r_[:, cx - 60:cx + 60].mean(1)
    side = lambda p_: np.argmax(p_[550:850]) + 550 - (np.argmax(p_[200:500]) + 200)
    c.save(pd.DataFrame([dict(side_DM_um=np.mean([side(h), side(v)]) * pxl, CAL=CAL, px_raw_nm=c.ref()["px_raw"] * 1e3,
                              px_cal_nm=c.ref()["px"] * 1e3)]), "length_calibration.csv")

# ========================================================================= stage: dark
V0_BASE = [-0.3, -0.4, -0.5, -0.6, -0.7, -0.8]
V0_FOLD = [-0.6, -0.3]             # alternative: nominal phi0 = 1.8 rad, rim up to 4x thick
FAMILIES = {"near": (-0.030, -0.012), "far": (-0.060, -0.030)}   # the two defocus solutions (m)
V0_REV = [0.3, 0.6]                # reversed sign (check only), same bounds as the baseline

def _multistart(model, uu, yy, starts, lb, ub, free, max_nfev=300):
    best = None
    lb, ub = np.asarray(lb, float), np.asarray(ub, float)
    for p0 in starts:
        p0 = np.asarray(p0, float)
        def r(q):
            p = p0.copy(); p[free] = q; return model.on_data(p, uu) - yy
        o = least_squares(r, p0[free], bounds=(lb[free], ub[free]), x_scale=np.asarray(XS)[free], max_nfev=max_nfev)
        p = p0.copy(); p[free] = o.x; rms = np.sqrt(np.mean(o.fun ** 2))
        if best is None or rms < best[0]: best = (rms, p)
    return best

def stage_dark(c, full):
    """Laser-off fits of the letter's model (ramp + rectangular rim, delta = wV = 0) for each fixed V0. The profile
    admits two solutions, near -22 mm and near -37 mm defocus, with similar residuals: each is fitted separately, with
    the defocus bounded to its family (sets baseline/far, reversed/reversed_far). Alternative: thick rim with the
    nominal phi0 (set fold)."""
    if not full:
        P = pd.read_csv(HERE / "dark_model_parameters.csv"); c.save(P, "dark_model_parameters.csv")
        print("  dark: using stored parameters (run with --full to refit)"); return
    R = c.ref(); model = Model(L_PATCH); uu, yy = _fit_window(R["u0"] * R["px"], R["p0"])
    rows = []
    lb0, ub0 = np.array(LB, float), np.array(UB, float); ub0[2] = 40.0; ub0[4] = 1e-6
    shapes = [(0.65, 0.25, 0.68e-6, 0.42e-6), (0.85, 0.3, 0.32e-6, 0.46e-6), (0.85, 1.0, 0.45e-6, 0.31e-6)]
    for fam, (dlo, dhi) in FAMILIES.items():
        lb, ub = lb0.copy(), ub0.copy(); lb[0], ub[0] = dlo, dhi
        dstarts = np.linspace(dlo, dhi, 5)[1:4]
        for setname, grid in (("baseline", V0_BASE), ("reversed", V0_REV)):
            for V0 in grid:
                st = [np.clip(np.array([dF0, V0, ph0, Tm0, wt0, 0.0, 30e-9, 0.0, hr0, wr0, 2e-9, 1.0e-6, 430, -0.01]), lb + 1e-15, ub - 1e-15)
                      for dF0 in dstarts for ph0 in (3.0, 7.5) for Tm0, hr0, wr0, wt0 in shapes]
                for p in st: p[[1, 5, 7, 10]] = [V0, 0.0, 0.0, 2e-9]
                rms, p = _multistart(model, uu, yy, st, lb, ub, FREE)
                name = setname if fam == "near" else setname + "_far" if setname == "reversed" else "far"
                rows.append(dict(set=name, rms_pct=rms / NORM * 100, **dict(zip(Model.names, p))))
                print(f"  {name} V0={V0:+.1f}: rms {rms / NORM * 100:.2f} %, dF {p[0] * 1e3:.1f} mm, phi0 {p[2]:.2f}, Tm {p[3]:.3f}, "
                      f"wt {p[4] * 1e9:.0f} nm, h {p[8]:.2f}, wr {p[9] * 1e9:.0f} nm, blur {p[6] * 1e9:.0f} nm", flush=True)
                c.save(pd.DataFrame(rows), "dark_model_parameters.csv")
    # alternative: folded/thick rim with the nominal phi0
    freeF = [0, 3, 4, 6, 8, 9, 11, 12, 13]
    lbF, ubF = lb0.copy(), ub0.copy(); lbF[0], ubF[0] = -0.06, -0.012; ubF[8] = 4.0; ubF[9] = 2.5e-6
    for V0 in V0_FOLD:
        st = []
        for dF0 in (-0.02, -0.024, -0.028, -0.036):
            for hr0, wr0, wt0 in ((1.0, 1.0e-6, 0.2e-6), (2.0, 1.2e-6, 0.3e-6), (3.0, 1.4e-6, 0.4e-6), (1.5, 0.7e-6, 0.15e-6), (0.3, 0.6e-6, 0.4e-6)):
                p0 = np.clip(np.array([dF0, V0, 1.8, 0.9, wt0, 0.0, 25e-9, 0.0, hr0, wr0, 2e-9, 1.0e-6, 430, -0.01]), lbF + 1e-15, ubF - 1e-15)
                p0[[1, 2, 5, 7, 10]] = [V0, 1.8, 0.0, 0.0, 2e-9]; st.append(p0)
        rms, p = _multistart(model, uu, yy, st, lbF, ubF, freeF, max_nfev=400)
        rows.append(dict(set="fold", rms_pct=rms / NORM * 100, **dict(zip(Model.names, p))))
        print(f"  fold V0={V0:+.1f}: rms {rms / NORM * 100:.2f} %, dF {p[0] * 1e3:.1f} mm", flush=True)
    c.save(pd.DataFrame(rows), "dark_model_parameters.csv")

# ======================================================================== stage: laser
def stage_laser(c):
    """Fit dV and theta to every power-series frame for every dark model, against the first laser-off frame.
    All frames are profiled along the edge direction of the first laser-off frame (low series)."""
    R = c.ref(); px, th = R["px"], R["th"]; model = Model(L_PATCH)
    Pm = c.read("dark_model_parameters.csv")
    frames = [("low", f, P_) for f, P_ in LOW] + [("high", f, P_) for f, P_ in HIGH]
    prof = {fn: profile(load_dm3(c.path(ser, fn))[0], th) for ser, fn, _ in frames}
    times = {fn: t_acq(c.path(ser, fn)) for ser, fn, _ in frames}; t0 = times["0mW_initial"]
    rows = []
    for _, r in Pm.iterrows():
        x = r[Model.names].to_numpy(float)
        ref = fit_V_ramp(model, x, R["u0"] * px, R["p0"])
        for ser, fn, Pw in frames:
            uu_, pp_ = prof[fn]
            V, t_, rms, _ = fit_V_ramp(model, x, uu_ * px, pp_)
            d = dict(set=r["set"], V0=x[1], series=ser, file=fn, P_mW=Pw, t_s=times[fn] - t0,
                     dV_mV=(V - ref[0]) * 1e3, theta_urad=t_ - ref[1], rms_pct=rms / NORM * 100)
            if r["set"] == "baseline":
                Vn, _, rmsn, _ = fit_V_ramp(model, x, uu_ * px, pp_, ramp=False)
                d.update(dV_noramp_mV=(Vn - ref[0]) * 1e3, rms_noramp_pct=rmsn / NORM * 100)
            rows.append(d)
        print(f"  {r['set']:13s} V0={x[1]:+.1f} done", flush=True)
    A = pd.DataFrame(rows)
    # drift: straight line in time through the four laser-off frames, per dark model; signs flipped so that the
    # quoted dV_corr = |dV| and theta_corr are positive (the laser lowers the patch potential)
    out = []
    for (s_, V0), g in A.groupby(["set", "V0"]):
        off = g[g.file.isin(OFF_FRAMES)]
        cV = np.polyfit(off.t_s, off.dV_mV, 1); cT = np.polyfit(off.t_s, off.theta_urad, 1)
        g = g.copy()
        g["dV_corr"] = -(g.dV_mV - np.polyval(cV, g.t_s)); g["theta_corr"] = -(g.theta_urad - np.polyval(cT, g.t_s))
        g["drift_mV_min"] = cV[0] * 60; g["drift_urad_min"] = cT[0] * 60
        # per-sweep referencing (each sweep against its own first laser-off frame), for comparison
        for ser, first in (("low", "0mW_initial"), ("high", "0mW_start")):
            m = g.series == ser; f0 = g[g.file == first].iloc[0]
            g.loc[m, "dV_ownref"] = -(g.loc[m, "dV_mV"] - f0.dV_mV); g.loc[m, "theta_ownref"] = -(g.loc[m, "theta_urad"] - f0.theta_urad)
        out.append(g)
    A = pd.concat(out, ignore_index=True); c.save(A, "laser_fits.csv")

    # summaries
    on = A[A.P_mW > 0]
    sc = []
    for (s_, V0), g in on.groupby(["set", "V0"]):
        d2V, d2T = [], []
        for ser, s in g.groupby("series"):
            s = s.sort_values("P_mW"); d2V += list(np.diff(s.dV_corr.values, 2)); d2T += list(np.diff(s.theta_corr.values, 2))
        off = A[(A.set == s_) & (A.V0 == V0) & A.file.isin(OFF_FRAMES)]
        sc.append(dict(set=s_, V0=V0, scatter_dV_mV=np.sqrt(np.mean(np.square(d2V)) / 6),
                       scatter_theta_urad=np.sqrt(np.mean(np.square(d2T)) / 6),
                       drift_mV_min=off.drift_mV_min.iloc[0], drift_urad_min=off.drift_urad_min.iloc[0],
                       off_resid_dV_mV=np.abs(off.dV_corr).max(), off_resid_theta_urad=np.abs(off.theta_corr).max(),
                       corr_dV_theta=np.corrcoef(d2V, d2T)[0, 1]))
    c.save(pd.DataFrame(sc), "laser_scatter_drift.csv")
    rows = []
    for (s_, V0), g in on.groupby(["set", "V0"]):
        pick = lambda ser, P: g[(g.series == ser) & np.isclose(g.P_mW, P)]
        two = pd.concat([pick("low", 2.0), pick("high", 2.0)])
        for lab, d in (("0.05", pick("low", 0.05)), ("0.1", pick("low", 0.1)), ("0.5", pick("low", 0.5)), ("2", two), ("9", pick("high", 9.0))):
            rows.append(dict(set=s_, V0=V0, P=lab, theta_urad=d.theta_corr.mean(), dV_mV=d.dV_corr.mean(),
                             phase_rad=d.dV_corr.mean() * 1e-3 * PHASE_PER_V_CENTER))
        for P in (1.0, 2.0):
            rows.append(dict(set=s_, V0=V0, P=f"sweep difference {P:g} (own ref)",
                             dV_mV=pick("low", P).dV_ownref.item() - pick("high", P).dV_ownref.item(),
                             theta_urad=pick("low", P).theta_ownref.item() - pick("high", P).theta_ownref.item()))
            rows.append(dict(set=s_, V0=V0, P=f"sweep difference {P:g} (drift-corrected)",
                             dV_mV=pick("low", P).dV_corr.item() - pick("high", P).dV_corr.item(),
                             theta_urad=pick("low", P).theta_corr.item() - pick("high", P).theta_corr.item()))
    c.save(pd.DataFrame(rows), "laser_summary.csv")

# ========================================================================= stage: laws
def stage_laws(c):
    S = c.read("power_series_shifts.csv"); S = S[S.P_mW > 0]
    P_, y_ = S.P_mW.values, S.shift_main_nm.values
    sig = 1.5   # nm per frame, from the laser-off frames recorded after each series
    L_ = lambda P, A, P0: A * np.log1p(P / P0)
    C_ = lambda P, Sm, B, P0: Sm * np.tanh(B * np.log1p(P / P0))
    models = {"L": (lambda q, P: L_(P, q[0], 10 ** q[1]), [7, -2]),
              "C": (lambda q, P: C_(P, q[0], q[1], 10 ** q[2]), [50, 0.3, -2]),
              "L+L": (lambda q, P: L_(P, q[0], 10 ** q[1]) + L_(P, q[2], 10 ** q[3]), [5, -2, 5, 0]),
              "C+L": (lambda q, P: C_(P, q[0], q[1], 10 ** q[2]) + L_(P, q[3], 10 ** q[4]), [35, 0.5, -1.5, 5, 0.3]),
              "C+C": (lambda q, P: C_(P, q[0], q[1], 10 ** q[2]) + C_(P, q[3], q[4], 10 ** q[5]), [35, 0.5, -1.5, 30, 0.2, 0.3])}
    rng = np.random.default_rng(0); rows, par = [], {}
    for name, (f, q0) in models.items():
        best = None
        for k in range(40):
            q = np.array(q0, float) * (1 + 0.5 * rng.standard_normal(len(q0))) if k else np.array(q0, float)
            try:
                o = least_squares(lambda qq: (f(qq, P_) - y_) / sig, q, max_nfev=5000)
            except Exception:
                continue
            if np.all(np.isfinite(o.fun)) and (best is None or o.cost < best.cost): best = o
        chi2 = 2 * best.cost; k_ = len(q0); N = len(y_)
        rows.append(dict(model=name, k=k_, chi2=chi2, chi2_dof=chi2 / (N - k_), AIC=chi2 + 2 * k_,
                         rms_nm=np.sqrt(np.mean((f(best.x, P_) - y_) ** 2)), params=" ".join(f"{v:.5g}" for v in best.x)))
        par[name] = best.x
    T = pd.DataFrame(rows); T["dAIC"] = T.AIC - T.AIC.min(); c.save(T, "power_laws.csv")
    q = par["C+L"]; Pq = np.array([0.05, 0.1, 0.2, 0.5, 1, 2, 5, 9])
    comp = pd.DataFrame(dict(P_mW=Pq, capped_nm=C_(Pq, q[0], q[1], 10 ** q[2]), loglike_nm=L_(Pq, q[3], 10 ** q[4])))
    # capped part as S tanh(P/P_t): small-P slope S*B/P0
    comp["S_nm"] = q[0]; comp["P_t_mW"] = 10 ** q[2] / q[1]; comp["P0_second_mW"] = 10 ** q[4]
    c.save(comp, "power_law_components.csv")
    # local slopes (nm per decade), P > 0.06 mW, both series
    S2 = S[S.P_mW > 0.06]; rows = []
    for lo, hi in [(0.1, 0.5), (0.5, 2), (1, 9)]:
        d = S2[(S2.P_mW >= lo) & (S2.P_mW <= hi)]; l_ = stats.linregress(np.log10(d.P_mW), d.shift_main_nm)
        rows.append(dict(range_mW=f"{lo}-{hi}", slope_nm_per_decade=l_.slope, err=l_.stderr))
    c.save(pd.DataFrame(rows), "local_slopes.csv")
    D = c.read("focal_series_shifts.csv"); lr = stats.linregress(D.df_nom_mm, D.shift_nm)
    c.save(pd.DataFrame([dict(slope_nm_per_mm=lr.slope, err=lr.stderr, r=lr.rvalue, zero_mm=-lr.intercept / lr.slope,
                              intercept_nm=lr.intercept, rms_about_line_nm=np.sqrt(np.mean((D.shift_nm - lr.intercept - lr.slope * D.df_nom_mm) ** 2)),
                              spearman=stats.spearmanr(D.df_nom_mm, D.shift_nm)[0],
                              edge_angle_range_deg=D.edge_angle_deg.max() - D.edge_angle_deg.min(),
                              n_on_first=int(D.on_first.sum()), max_sem_nm=D.sem_nm.max(),
                              resid_on_first_mean_nm=(D.shift_nm - lr.intercept - lr.slope * D.df_nom_mm)[D.on_first].mean(),
                              resid_on_first_min_nm=(D.shift_nm - lr.intercept - lr.slope * D.df_nom_mm)[D.on_first].min(),
                              resid_off_first_mean_nm=(D.shift_nm - lr.intercept - lr.slope * D.df_nom_mm)[~D.on_first].mean(),
                              n_off_first_below=int(((D.shift_nm - lr.intercept - lr.slope * D.df_nom_mm)[~D.on_first] < 0).sum()))]), "focal_series_fit.csv")
    # one slope for all pairs plus an offset between the two acquisition orders (laser-on frame first or second):
    # specimen motion between the paired frames adds a defocus-independent shift whose sign follows the order
    X = np.c_[np.ones(len(D)), D.df_nom_mm, np.where(D.on_first, 0.5, -0.5)]
    b, res, *_ = np.linalg.lstsq(X, D.shift_nm.values, rcond=None); r_ = D.shift_nm.values - X @ b
    cov = np.linalg.inv(X.T @ X) * (r_ @ r_) / (len(D) - 3)
    sub = {k: stats.linregress(d.df_nom_mm, d.shift_nm) for k, d in (("off_first", D[~D.on_first]), ("on_first", D[D.on_first]))}
    c.save(pd.DataFrame([dict(slope_nm_per_mm=b[1], err=np.sqrt(cov[1, 1]), order_offset_nm=b[2], offset_err=np.sqrt(cov[2, 2]),
                              zero_mid_mm=-b[0] / b[1], rms_nm=np.sqrt(np.mean(r_ ** 2)), n=len(D), n_on_first=int(D.on_first.sum()),
                              slope_off_first=sub["off_first"].slope, err_off_first=sub["off_first"].stderr, r_off_first=sub["off_first"].rvalue,
                              slope_on_first=sub["on_first"].slope, err_on_first=sub["on_first"].stderr, r_on_first=sub["on_first"].rvalue,
                              dt_pair_s_median=np.nan)]), "focal_series_fit_order.csv")

# ====================================================================== stage: spatial
def _baseline_x(c, V0B=-0.5):
    Pm = c.read("dark_model_parameters.csv"); Pm = Pm[Pm.set == "baseline"]
    return Pm[np.isclose(Pm.V0, V0B)].iloc[0][Model.names].to_numpy(float)

def stage_spatial(c):
    R = c.ref(); px, th, u0, p0, upk = R["px"], R["th"], R["u0"], R["p0"], R["upk"]; model = Model(L_PATCH)
    xb = _baseline_x(c)
    u2, p2 = profile(load_dm3(c.path("low", "2mW"))[0], th); U0, U2 = u0 * px, u2 * px
    qoff = fit_V_ramp(model, xb, U0, p0)[3]; qon = fit_V_ramp(model, xb, U2, p2)[3]; qnr = fit_V_ramp(model, xb, U2, p2, ramp=False)[3]
    mod = lambda q, u: model.on_data(np.r_[xb[:12], q[2], q[3]], u, V=q[0], theta=q[1] * 1e-6)
    centers = np.arange(-120, 590, 10.0)
    contrast = np.array([np.std(p0[(u0 > cc - 40) & (u0 < cc + 40)]) for cc in centers])
    inside = ((centers - 40) * px > FIT_RANGE[0]) & ((centers + 40) * px < FIT_RANGE[1])
    xpos = (centers - upk) * px
    keep = (contrast > 10) & inside & (xpos > -0.5) & (xpos < 1.45)
    loc = lambda ur, pr, u, p: np.array([fit_shift(ur, pr, u, p, (cc - 40, cc + 40), smax=30) for cc in centers]) * px * 1e3
    m_off = mod(qoff, U0)
    T = pd.DataFrame(dict(x_um=xpos, keep=keep, shift_data_nm=loc(u0, p0, u2, p2), shift_patch_only_nm=loc(u0, m_off, u0, mod(qnr, U0)),
                          shift_patch_uniform_nm=loc(u0, m_off, u0, mod(qon, U0))))
    c.save(T, "local_shift_2mW.csv")
    c.save(pd.DataFrame([dict(dV_with_ramp_mV=(qon[0] - qoff[0]) * 1e3, theta_urad=qon[1] - qoff[1],
                              dV_patch_only_mV=(qnr[0] - qoff[0]) * 1e3)]), "fit_2mW.csv")
    np.save(c.tab / "_fig2a_params.npy", np.vstack([xb, np.r_[qoff, np.zeros(10)], np.r_[qon, np.zeros(10)]]))

# ========================================================================== stage: spv
def stage_spv(c):
    """Bare-Si surface photovoltage on both faces, following a Gaussian spot; deflection at the patch by FFT.
    Data: drift-corrected uniform deflection of the baseline dark model at V0 = -0.5 V, all laser-on frames."""
    A = c.read("laser_fits.csv"); g = A[(A.set == "baseline") & np.isclose(A.V0, -0.5) & (A.P_mW > 0)]
    Pd, Td = g.P_mW.values, g.theta_corr.values
    SIG = SIGMA * 1e-6; n = 512; Lbox = 1600.0; dxg = Lbox / n
    xg = (np.arange(n) - n / 2) * dxg; X, Y = np.meshgrid(xg, xg)
    k = 2 * np.pi * np.fft.fftfreq(n, dxg); KX, KY = np.meshgrid(k, k); K = np.hypot(KX, KY); K[0, 0] = np.inf
    def theta_at(Vmap, r0, sides=2):
        ph = sides * SIG * np.real(np.fft.ifft2(np.fft.fft2(Vmap) / K))
        gx = np.gradient(ph, dxg, axis=1); j = n // 2; xi = r0 / dxg + n / 2; i0 = int(np.floor(xi)); w = xi - i0
        return ((1 - w) * gx[j, i0] + w * gx[j, i0 + 1]) * 1e6 * LAM / (2 * np.pi) * 1e6   # urad
    G_ = lambda s: np.exp(-(X ** 2 + Y ** 2) / (2 * s ** 2))
    # (1) log law, A_s ln(1 + I/I_s)
    rows = []
    for s in (30.0, 50.0, 80.0):
        G = G_(s)
        for r0 in (60.0, 73.0, 90.0):
            f = lambda q: np.abs(np.array([theta_at(q[0] * np.log1p((p / 10 ** q[1]) * G), r0) for p in Pd])) - Td
            best = None
            for a0, l0 in [(0.03, -2.5), (0.06, -1.5), (0.1, -3.5), (0.2, -1)]:
                o = least_squares(f, [a0, l0], bounds=([1e-4, -7], [3, 2]))
                if best is None or o.cost < best.cost: best = o
            As, Ps = best.x[0], 10 ** best.x[1]
            res = f(best.x)
            rows.append(dict(spot_rms_um=s, r_um=r0, A_s_mV=As * 1e3, P_s_uW=Ps * 1e3, SPV_ctr_2mW_V=As * np.log1p(2 / Ps),
                             SPV_ctr_9mW_V=As * np.log1p(9 / Ps), rms_urad=np.sqrt(np.mean(res ** 2)),
                             resid_0p05=-res[np.isclose(Pd, 0.05)].mean(), resid_0p6=-res[np.isclose(Pd, 0.6)].mean(),
                             resid_1p5_2_low=-res[(g.series.values == "low") & (Pd >= 1.5)].mean()))
    c.save(pd.DataFrame(rows), "spv_loglaw.csv")
    # (2) capped at the band bending, spot-patch distance free
    rows = []
    for s in (50.0, 85.0):
        G = G_(s)
        for Vcmax in (0.5, 0.8):
            f = lambda q: np.abs(np.array([theta_at(q[2] * np.tanh(q[0] * np.log1p((p / 10 ** q[1]) * G) / q[2]), q[3]) for p in Pd])) - Td
            best = None
            for a0, l0, v0, r00 in [(0.05, -2, 0.4, 80), (0.1, -1, 0.45, 120), (0.03, -3, 0.3, 60), (0.08, -2, 0.45, 150), (0.05, -2.5, 0.4, 40)]:
                try:
                    o = least_squares(f, [a0, l0, min(v0, Vcmax - 0.01), r00], bounds=([0.01, -6, 0.05, 10], [0.5, 2, Vcmax, 300]), diff_step=1e-3)
                except Exception:
                    continue
                if best is None or o.cost < best.cost: best = o
            rows.append(dict(spot_rms_um=s, Vc_max=Vcmax, A_mV=best.x[0] * 1e3, Vc=best.x[2], r0_um=best.x[3],
                             rms_urad=np.sqrt(np.mean(f(best.x) ** 2))))
    c.save(pd.DataFrame(rows), "spv_capped.csv")
    # (3) uniform 1 V on the window-shaped back surface (300 x 150 um), patch at (73, 7) um
    ph = lambda xx, yy: SIG / (2 * np.pi) * rect_integral(xx, yy, -150, 150, -75, 75)
    h = 0.5; gx = (ph(73 + h, 7) - ph(73 - h, 7)) / (2 * h); gy = (ph(73, 7 + h) - ph(73, 7 - h)) / (2 * h)
    c.save(pd.DataFrame([dict(theta_urad_per_V=np.hypot(gx, gy) * 1e6 * LAM / (2 * np.pi) * 1e6)]), "spv_window.csv")
    # (4) joint physical fit of theta and |dV| (shared saturation power), all baseline V0
    sth, sdv = 0.060, 4.0; rows = []
    B = A[(A.set == "baseline") & (A.P_mW > 0)]
    for s, r0 in ((50.0, 73.0), (30.0, 60.0), (85.0, 73.0), (50.0, 120.0)):
        G = G_(s); xs = np.logspace(-4, 6, 121)
        fv = np.array([abs(theta_at(np.log1p(x * G), r0)) for x in xs]); lx = np.log(xs); g0 = np.exp(-r0 ** 2 / (2 * s ** 2))
        f = lambda x: np.interp(np.log(x), lx, fv)
        for V0, gg in B.groupby("V0"):
            P = gg.P_mW.values; th_ = gg.theta_corr.values; dv = gg.dV_corr.values
            def model(q, P_):
                K_, lPs, Ap, lPp, Cc = q; Ps, Pp = 10 ** lPs, 10 ** lPp
                return K_ * f(P_ / Ps), Ap * np.log1p(P_ / Pp) - Cc * np.log1p(P_ / Ps * g0)
            def res(q):
                t, v = model(q, P); return np.r_[(t - th_) / sth, (v - dv) / sdv]
            best = None
            for lPs0 in (-4, -3, -2, -1, 0):
                for lPp0 in (-1.5, -0.5, 0.5):
                    try:
                        o = least_squares(res, [1.0, lPs0, 15.0, lPp0, 0.0], bounds=([0, -7, 0, -4, -200], [100, 3, 500, 3, 200]))
                    except Exception:
                        continue
                    if best is None or o.cost < best.cost: best = o
            q = best.x; t_, v_ = model(q, P)
            rows.append(dict(spot_rms_um=s, r0_um=r0, V0=V0, K=q[0], Ps_uW=10 ** q[1] * 1e3, A_p_mV=q[2], Pp_uW=10 ** q[3] * 1e3,
                             C_mV=q[4], chi2_dof=2 * best.cost / (2 * len(P) - 5), rms_theta_urad=np.sqrt(np.mean((t_ - th_) ** 2)),
                             rms_dV_mV=np.sqrt(np.mean((v_ - dv) ** 2))))
    c.save(pd.DataFrame(rows), "spv_physfit.csv")

# ====================================================================== stage: heating
def slab_absorption(n, d, lam):
    """R, T, A of a free-standing slab at normal incidence (characteristic matrix)."""
    n = np.conj(n); delta = 2 * np.pi / lam * n * d
    M = np.array([[np.cos(delta), 1j * np.sin(delta) / n], [1j * n * np.sin(delta), np.cos(delta)]])
    B, Cc = M @ np.array([1, 1.0]); r = (B - Cc) / (B + Cc); t = 2 / (B + Cc)
    return abs(r) ** 2, abs(t) ** 2, 1 - abs(r) ** 2 - abs(t) ** 2

def stage_heating(c):
    from scipy.sparse import diags, kron, identity
    from scipy.sparse.linalg import spsolve
    A_abs = slab_absorption(5.45 + 0.35j, 65e-9, 405e-9)[2]
    Lx, Ly, h = 300e-6, 150e-6, 1.5e-6
    nx, ny = int(Lx / h) - 1, int(Ly / h) - 1
    x = (np.arange(nx) + 1) * h - Lx / 2; y = (np.arange(ny) + 1) * h - Ly / 2
    X, Y = np.meshgrid(x, y, indexing="ij")
    lap1 = lambda n: diags([np.ones(n - 1), -2 * np.ones(n), np.ones(n - 1)], [-1, 0, 1]) / h ** 2
    L2 = kron(lap1(nx), identity(ny)) + kron(identity(nx), lap1(ny))
    t_film, sSB, eps, T0 = 65e-9, 5.670e-8, 0.3, 295.0
    ip, jp = np.argmin(abs(x - 73e-6)), np.argmin(abs(y - 7e-6))
    S_seebeck = 0.52e-3                   # V/K, p-Si at 3e17 cm^-3
    def deflection_from_map(V):           # V on the window grid (zero outside), both faces
        pad = 6; NX, NY = nx * pad, ny * pad * 2
        Vb = np.zeros((NX, NY)); ox, oy = (NX - nx) // 2, (NY - ny) // 2; Vb[ox:ox + nx, oy:oy + ny] = V
        kx = 2 * np.pi * np.fft.fftfreq(NX, h); ky = 2 * np.pi * np.fft.fftfreq(NY, h); KX, KY = np.meshgrid(kx, ky, indexing="ij")
        K = np.hypot(KX, KY); K[0, 0] = np.inf
        ph = 2 * SIGMA * np.real(np.fft.ifft2(np.fft.fft2(Vb) / K)); gx, gy = np.gradient(ph, h)
        return np.hypot(gx[ox + ip, oy + jp], gy[ox + ip, oy + jp]) * LAM / (2 * np.pi) * 1e6
    rows = []
    for k_film in (40.0, 60.0, 100.0):
        Aop = ((-k_film * t_film) * L2 + 2 * eps * 4 * sSB * T0 ** 3 * identity(nx * ny)).tocsc()
        for s in (50e-6, 85e-6):
            for P in (0.5e-3, 1e-3, 2e-3, 9e-3):
                I = 0.9 * P / (2 * np.pi * s ** 2) * np.exp(-(X ** 2 + Y ** 2) / (2 * s ** 2))
                T = spsolve(Aop, (A_abs * I).ravel()).reshape(nx, ny)
                Trow = T[:, jp]; u = 2.6e-6 * np.cumsum(Trow - Trow.mean()) * h
                rows.append(dict(k_W_mK=k_film, spot_rms_um=s * 1e6, P_mW=P * 1e3, T_peak_K=T.max(), T_patch_K=T[ip, jp],
                                 u_patch_nm=abs(u[ip]) * 1e9, theta_expansion_urad=abs(u[ip]) / 21.5e-3 * 1e6,
                                 dVoc_patch_mV=(1.12 - 0.3) / T0 * T[ip, jp] * 1e3,
                                 theta_seebeck_urad=deflection_from_map(S_seebeck * T) if s == 50e-6 else np.nan))
    H = pd.DataFrame(rows); H["absorbed_fraction"] = A_abs; c.save(H, "heating.csv")

# ====================================================================== stage: check2d
def stage_check2d(c):
    xb = _baseline_x(c); model = Model(L_PATCH)
    dF, V0, phm, Tm, wt, wV, blur, delta, hr, wr, wd = xb[:11]
    L = L_PATCH; dx = 4e-9
    xs = np.arange(-6e-6, 10e-6, dx); ys = np.arange(-6e-6, 6e-6, dx); XX, YY = np.meshgrid(xs, ys, indexing="ij")
    rectV = SIGMA / (2 * np.pi) * rect_integral(XX, YY, -delta, L + delta, -L / 2 - delta, L / 2 + delta)
    m1 = Model(L, dx=dx)
    t2 = np.clip(XX / wt, 0, 1) * (1 + hr * (XX < wr)) * (XX >= 0)
    tx = np.clip(1 - np.maximum(0, np.abs(XX - XX.mean()) - 6.5e-6) / 1.5e-6, 0, 1) * np.clip(1 - np.maximum(0, np.abs(YY) - 4.5e-6) / 1.5e-6, 0, 1)
    qx = np.fft.fftfreq(len(xs), dx); qy = np.fft.fftfreq(len(ys), dx); QX, QY = np.meshgrid(qx, qy, indexing="ij")
    H = np.exp(-1j * np.pi * LAM * dF * (QX ** 2 + QY ** 2)); rows_y = np.abs(ys) < 1.1e-6
    def img2d(V, theta=0.0):
        psi = np.sqrt(Tm) ** t2 * np.exp(1j * (V * rectV + phm * t2 + 2 * np.pi * theta * XX / LAM))
        psi = psi * tx + (1 - tx) * psi.mean()
        I = ndi.gaussian_filter(np.abs(np.fft.ifft2(np.fft.fft2(psi) * H)) ** 2, blur / dx)
        return I[:, rows_y].mean(1)
    img1d = lambda V, theta=0.0: np.interp(xs, m1.x, m1.image(dF, V, phm, Tm, wt, wV, blur, delta, hr, wr, wd, theta=theta))
    def shift_nm(Iref, I):
        k = np.argmax(np.where((xs > -0.5e-6) & (xs < 0.5e-6), Iref, -np.inf)); cc = xs[k]; u = xs / dx
        px = c.ref()["px"] * 1e-6     # same window as the experiment: 110 px on the Si side, 40 px on the metal side
        return fit_shift(u, Iref, u, I, ((cc - 110 * px) / dx, (cc + 40 * px) / dx), smax=40) * dx * 1e9
    I2, I1 = img2d(V0), img1d(V0); out = []
    for lab, a, b in (("patch dV = -0.06 V", dict(V=V0 - 0.06), dict(V=V0 - 0.06)), ("patch dV = -0.42 V", dict(V=V0 - 0.42), dict(V=V0 - 0.42)),
                      ("uniform deflection 1.7 urad", dict(V=V0, theta=1.7e-6), dict(V=V0, theta=1.7e-6))):
        s2 = shift_nm(I2, img2d(**a)); s1 = shift_nm(I1, img1d(**b))
        out.append(dict(case=lab, shift_2D_nm=s2, shift_1D_nm=s1, diff_pct=100 * (s1 - s2) / s2))
    ref = (xs > -4e-6) & (xs < -2e-6)          # Si-side level, inside the untapered part of the 2D region
    p2, p1 = I2 / I2[ref].mean(), I1 / I1[ref].mean(); win = (xs > -2e-6) & (xs < 2.5e-6)
    out.append(dict(case="laser-off profile, r.m.s. difference (norm.)", diff_pct=100 * np.sqrt(np.mean((p1[win] - p2[win]) ** 2))))
    c.save(pd.DataFrame(out), "check2d.csv")

# ======================================================================== stage: illum
def stage_illum(c):
    half = L_PATCH * 1e6 / 2
    frac = lambda s, ox, oy: 0.9 * np.prod([0.5 * (erf((o + half) / (np.sqrt(2) * s)) - erf((o - half) / (np.sqrt(2) * s))) for o in (ox, oy)])
    sF = 200 / (2 * np.sqrt(2 * np.log(2)))
    c.save(pd.DataFrame([dict(frac_pct=100 * frac(50, 73, 7.2), frac_centered_pct=100 * frac(50, 0, 0), frac_fwhm_pct=100 * frac(sF, 73, 7.2),
                              P_patch_2mW_uW=2e3 * frac(50, 73, 7.2))]), "illumination.csv")

# ===================================================================== stage: focalcal
def stage_focalcal(c, sets=("baseline", "far"), V0B=-0.5, out="focal_calibration.csv"):
    """Defocus calibration: fit every laser-off frame of the focal series, and the first power-series frame, with a
    dark model whose sample parameters are held fixed; free per frame: defocus, magnification (relative to the
    power-series scale), edge position, blur, intensity scale and tilt. Coarse grid (defocus x blur x magnification,
    edge position by correlation), then least squares from the best point in each of four defocus basins. Done for the
    near (baseline) and far defocus solutions at V0B, as a test of which is consistent across the series."""
    Pm = c.read("dark_model_parameters.csv"); R = c.ref(); px = R["px"]; model = Model(L_PATCH)
    files = sorted(glob.glob(str(c.data / "Defocus_series_edge" / "SortedImages" / "*.dm3"))); frames = [("power series", np.nan, R["u0"] * px, R["p0"])]
    for f in files:
        m_ = re.match(r".*/(\d+)([ab])_(-?\d+)mm_.*", f)
        if m_.group(2) == "a":
            im = load_dm3(f)[0]; u, p = profile(im, edge_angle(im)); frames.append((f"{int(m_.group(3)):+d} mm", int(m_.group(3)), u * px, p))
    frames = [frames[0]] + sorted(frames[1:], key=lambda t: t[1])
    rows = []
    for set_ in sets:
        x = Pm[(Pm.set == set_) & np.isclose(Pm.V0, V0B)].iloc[0][Model.names].to_numpy(float)
        dF0, V0, phm, Tm, wt, wV, blur0, delta, hr, wr, wd = x[:11]
        img = lambda dF, blur: model.image(dF, V0, phm, Tm, wt, wV, blur, delta, hr, wr, wd)
        def on(q, u):
            dF, m, ue, blur, s_, g = q
            return s_ * np.interp(m * u * 1e-6 - ue, model.x, img(dF, blur)) * (1 + g * (u - u.mean()))
        H = 0.005
        for name, nom, u, p in frames:
            k = np.argmax(np.abs(np.gradient(ndi.gaussian_filter1d(p, 8)))); u0 = u[k]
            ug = np.arange(u0 - 1.6, u0 + 1.9, H); y = np.interp(ug, u, p); y = y - y.mean(); ny = np.linalg.norm(y); n = len(y)
            G = []
            for dF in np.arange(-0.080, 0.0801, 0.002):
                for blur in (15e-9, 35e-9, 70e-9, 140e-9):
                    I = img(dF, blur)
                    for m in np.arange(0.7, 2.81, 0.03):
                        ux = np.arange(-6.0 / m, 8.0 / m, H); Im = np.interp(m * ux * 1e-6, model.x, I)
                        cs = np.cumsum(np.r_[0, Im]); cs2 = np.cumsum(np.r_[0, Im ** 2])
                        num = np.correlate(Im, y, mode="valid"); mu = (cs[n:] - cs[:-n]) / n; var = (cs2[n:] - cs2[:-n]) - n * mu ** 2
                        r = num / (np.sqrt(np.maximum(var, n * (0.01 * mu) ** 2)) * ny); j = int(np.argmax(r))
                        G.append((r[j], dF, blur, m, m * (ug[0] - ux[j]) * 1e-6))
            G = pd.DataFrame(G, columns=["r", "dF", "blur", "m", "ue"]).sort_values("r", ascending=False)
            sel = (u > u0 - 1.6) & (u < u0 + 1.9); uu, yy = u[sel][::3], p[sel][::3]
            si = np.median(p[(u > u0 - 1.6) & (u < u0 - 0.6)]); starts, used = [], []
            for _, g_ in G.iterrows():
                if all(abs(g_.dF - d_) > 0.006 for d_ in used): starts.append(g_); used.append(g_.dF)
                if len(starts) == 4: break
            best = None
            for g_ in starts:
                q0 = [g_.dF, g_.m, g_.ue, g_.blur, si, 0.0]
                o = least_squares(lambda q: on(q, uu) - yy, q0, bounds=([-0.2, 0.5, -1e-3, 1e-9, 0.1 * si, -0.5], [0.2, 3.0, 1e-3, 400e-9, 5 * si, 0.5]),
                                  x_scale=[2e-3, 0.03, 3e-8, 1e-8, 0.05 * si, 0.01], max_nfev=300)
                if best is None or o.cost < best.cost: best = o
            q = best.x
            rows.append(dict(set=set_, V0=V0B, frame=name, nominal_mm=nom, dF_mm=q[0] * 1e3, mag=q[1], blur_nm=q[3] * 1e9,
                             rms_pct=np.sqrt(np.mean(best.fun ** 2)) / si * 100))
            print(f"  {set_} {name}: dF {q[0] * 1e3:.2f} mm, m {q[1]:.3f}, blur {q[3] * 1e9:.0f} nm, rms {rows[-1]['rms_pct']:.2f} %", flush=True)
            c.save(pd.DataFrame(rows), out)

# ====================================================================== stage: figures
def stage_figures(c):
    style(); R = c.ref(); px, th, u0, p0 = R["px"], R["th"], R["u0"], R["p0"]; model = Model(L_PATCH)
    xb, qoff, qon = np.load(c.tab / "_fig2a_params.npy"); qoff, qon = qoff[:4], qon[:4]
    mod = lambda q, u: model.on_data(np.r_[xb[:12], q[2], q[3]], u, V=q[0], theta=q[1] * 1e-6)
    u2, p2 = profile(load_dm3(c.path("low", "2mW"))[0], th); U0, U2 = u0 * px, u2 * px
    norm = np.median(p0[(U0 > -1.8 * CAL) & (U0 < -1.0 * CAL)])
    T = c.read("local_shift_2mW.csv"); T = T[T.keep]
    A = c.read("laser_fits.csv"); g = A[(A.set == "baseline") & np.isclose(A.V0, -0.5) & (A.P_mW > 0)]

    fig = plt.figure(figsize=(3.5, 4.1))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1], hspace=0.62, wspace=0.85)
    a1 = fig.add_subplot(gs[0, :]); a2 = fig.add_subplot(gs[1, 0]); a4 = fig.add_subplot(gs[1, 1])
    # both panels: distance from the laser-off main-fringe peak (model independent); dotted line = fitted metal edge
    x0 = R["upk"] * px                                   # main-fringe peak on the data axis (um)
    xe = xb[11] * 1e6 - x0                               # fitted metal edge (model parameter u_e), from the main fringe
    xg = np.linspace(0.3 * CAL, FIT_RANGE[1], 3000); off = 1.5
    a1.axvspan(-110 * px, 40 * px, color="0.92", lw=0, zorder=0)   # window of the rigid-shift fit (Methods)
    a1.plot(U0 - x0, p0 / norm, color="0.62", lw=1.7, label="data")
    a1.plot(xg - x0, mod(qoff, xg) / norm, color="k", lw=0.8, ls=(0, (3, 1.5)), label="model")
    a1.plot(U2 - x0, p2 / norm + off, color="#8fb8ea", lw=1.7)
    a1.plot(xg - x0, mod(qon, xg) / norm + off, color="#0b3c7a", lw=0.8, ls=(0, (3, 1.5)))
    xr = FIT_RANGE[1] - x0 + 0.01
    a1.text(xr, 0.78, "laser off", ha="right", va="bottom", fontsize=8)
    a1.text(xr, 0.78 + off, "2 mW", ha="right", va="bottom", fontsize=8, color="#0b3c7a")
    a1.set(xlim=(0.3 * CAL - x0, xr + 0.02), ylim=(0.2, 4.25), xlabel="Distance from main fringe (µm)", ylabel="Intensity (norm., offset)",
           title="Fringe profiles and model")
    a1.legend(loc="upper right", bbox_to_anchor=(1.0, 1.02), handlelength=1.8)
    a1.axvline(xe, color="0.55", lw=0.6, ls=":", zorder=1)
    a1.text(xe - 0.16, 4.15, "Si", fontsize=7, color="0.4", ha="right", va="top")
    a1.text(xe + 0.10, 4.15, "Pt/Ti", fontsize=7, color="0.4", ha="left", va="top")
    D = c.read("focal_series_shifts.csv"); F = c.read("focal_series_fit_order.csv").iloc[0]
    X = np.c_[np.ones(len(D)), D.df_nom_mm, np.where(D.on_first, 0.5, -0.5)]
    b = np.linalg.lstsq(X, D.shift_nm.values, rcond=None)[0]; xf = np.array([-45, 65])
    a2.axhline(0, color="0.75", lw=0.5, zorder=0)
    for on, mfc, lab in ((False, "#1f6fd1", "laser off first"), (True, "white", "laser on first")):
        d = D[D.on_first == on]
        a2.plot(d.df_nom_mm, d.shift_nm, "o", ms=3, color="#1f6fd1", mfc=mfc, mew=0.8, label=lab)
        a2.plot(xf, b[0] + b[1] * xf + (0.5 if on else -0.5) * b[2], color="#1f6fd1", lw=0.7, ls="-" if not on else (0, (3, 1.5)))
    a2.set(xlabel="Nominal defocus (mm)", ylabel="Shift (nm)", xticks=[-40, 0, 40], ylim=(-75, 75), yticks=[-50, 0, 50],
           title="Focal series")
    a2.legend(loc="lower left", handlelength=0.8, fontsize=6.5, borderaxespad=0.2, labelspacing=0.25, handletextpad=0.3)
    a4b = a4.twinx(); a4b.spines["right"].set_visible(True)
    for ser, mk in (("low", "o"), ("high", "s")):
        d = g[g.series == ser]
        a4.plot(d.P_mW, d.theta_corr, mk, ms=3, color="0.35", mfc="0.35" if ser == "low" else "white")
        a4b.plot(d.P_mW, d.dV_corr, mk, ms=3, color="#d62728", mfc="#d62728" if ser == "low" else "white")
    a4.set_xscale("log")
    a4.set(xticks=[0.1, 1, 10], xticklabels=["0.1", "1", "10"], ylim=(0, 2.6), xlabel="Laser power (mW)", ylabel="Deflection (µrad)",
           title="")
    a4.set_title("Deflection and photovoltage", loc="left", x=-0.26)   # starts over the y label so the figure keeps its width
    a4b.set_ylim(0, 104); a4b.set_ylabel(r"Patch $|\Delta V|$ (mV)", color="#d62728"); a4b.tick_params(axis="y", colors="#d62728")
    a4.text(0.06, 2.35, "deflection", fontsize=7, color="0.35"); a4.text(2.5, 0.25, r"$|\Delta V|$", fontsize=7, color="#d62728")
    letter(a1, "a"); letter(a2, "b", -0.42); letter(a4, "c", -0.62)
    fig.savefig(c.fig / "fig2_profiles.png"); plt.close(fig)

    # End Matter figure: laser-induced shift across the field of view at 2 mW (the former Fig. 2b)
    fig, a = plt.subplots(figsize=(3.4, 1.7))
    a.plot(T.x_um, T.shift_data_nm, "o", ms=1.8, color="k", label="data, 2 mW")
    a.plot(T.x_um, T.shift_patch_only_nm, "-", color="#1f6fd1", lw=1.0, label=r"patch only ($\Delta V$)")
    a.plot(T.x_um, T.shift_patch_uniform_nm, "-", color="#d62728", lw=1.0, label=r"patch + uniform ($\Delta V$, $\Delta\theta$)")
    a.axvline(xe, color="0.55", lw=0.6, ls=":", zorder=0)
    a.text(xe - 0.05, 4, "Si", fontsize=7, color="0.4", ha="right"); a.text(xe + 0.05, 4, "metal", fontsize=7, color="0.4")
    a.set(xlabel="Distance from main fringe (µm)", ylabel="Local shift (nm)", ylim=(0, 75), yticks=[0, 20, 40, 60])
    a.legend(loc="upper right", handlelength=1.2, fontsize=6.5, borderaxespad=0.2, labelspacing=0.25)
    fig.savefig(c.fig / "figEM_local_shift.png"); plt.close(fig)

    D = c.read("focal_series_shifts.csv"); lr = stats.linregress(D.df_nom_mm, D.shift_nm)
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    ax.axhline(0, color="0.6", lw=0.6)
    ax.errorbar(D.df_nom_mm, D.shift_nm, yerr=D.sem_nm, fmt="o", ms=3.5, color="#1f6fd1", elinewidth=0.7, capsize=0)
    xf = np.linspace(-45, 65, 10); ax.plot(xf, lr.intercept + lr.slope * xf, color="#e8833a", lw=0.9)
    ax.text(0.97, 0.93, f"slope {lr.slope:.2f}({round(lr.stderr * 100):d}) nm/mm\nzero at {-lr.intercept / lr.slope:+.0f} mm", transform=ax.transAxes,
            ha="right", va="top", fontsize=7, color="#c4661f")
    ax.set(xlabel="Nominal defocus (mm)", ylabel="Laser-on/off shift (nm)", title="Focal series at 10 mW", xticks=[-40, -20, 0, 20, 40, 60])
    ax.margins(0.05)
    fig.savefig(c.fig / "figS1_focal_series.png"); plt.close(fig)

    # raw panels for Fig. 1d,e: laser-off image and 2 mW minus laser-off difference (low series)
    a, b = load_dm3(c.path("low", "0mW_initial"))[0], load_dm3(c.path("low", "2mW"))[0]
    for name, im, cmap, lim in (("fig1d_raw.png", a, "gray", np.percentile(a, [0.5, 99.5])),
                                ("fig1e_raw.png", ndi.gaussian_filter(b - a, 1.0), "RdBu_r", (-np.percentile(abs(b - a), 99), np.percentile(abs(b - a), 99)))):
        plt.imsave(c.fig / name, im, cmap=cmap, vmin=lim[0], vmax=lim[1])

# ========================================================================= stage: keys
def stage_keys(c):
    k = c.key
    S = c.read("power_series_shifts.csv"); sh = lambda ser, f: S[(S.series == ser) & (S.file == f)].shift_main_nm.item()
    LC = c.read("length_calibration.csv").iloc[0]
    k("patch side, DM calibration (um)", LC.side_DM_um, "23.8", "Methods: Length calibration")
    k("pixel size, nominal / calibrated (nm)", f"{LC.px_raw_nm:.3f} / {LC.px_cal_nm:.3f}", "6.95 / 4.82", "Device and Measurement")
    k("fit window, Si side / metal side of main fringe (um)", f"{110 * LC.px_cal_nm * 1e-3:.2f} / {40 * LC.px_cal_nm * 1e-3:.2f}", "0.53 / 0.19", "Methods")
    k("focal-series window, Si side / metal side of steepest gradient (um)", f"{150 * LC.px_cal_nm * 1e-3:.2f} / {200 * LC.px_cal_nm * 1e-3:.2f}", "0.72 / 0.96", "Methods")
    k("edge tilt, low / high series (deg)", f"{abs(S[S.series == 'low'].edge_angle_deg.iloc[0]):.2f} / {abs(S[S.series == 'high'].edge_angle_deg.iloc[0]):.2f}", "27", "Device and Measurement")
    k("max block SEM (nm)", S.blk_sem_nm.max(), "at most 0.63", "Device and Measurement")
    k("shift at 0.1 / 2 / 9 mW (nm)", f"{sh('low', '0.1'):.2f} / {sh('low', '2mW'):.2f} / {sh('high', '9'):.2f}", "16.5 / 43.7 / 58", "Results: Power dependence")
    k("sweep agreement at 1 / 2 mW (nm)", f"{abs(sh('low', '1mw') - sh('high', '1mW')):.2f} / {abs(sh('low', '2mW') - sh('high', '2')):.2f}", "within 0.4", "Results")
    k("return after low / high sweep (nm)", f"{sh('low', '0mW'):.2f} / {sh('high', '0mW_end'):.2f}", "0.6 / 5.6", "Results")
    t = S.set_index(["series", "file"]).t_s
    k("time from 9 mW to return frame (s)", t[("high", "0mW_end")] - t[("high", "9")], "23", "Results")
    dl = S[S.series == "low"].t_s; dh = S[S.series == "high"].t_s
    k("sweep durations low / high (min)", f"{(dl.max() - dl.min()) / 60:.2f} / {(dh.max() - dh.min()) / 60:.2f}", "3.4 / 2.2", "Methods: Data")
    gaps = np.r_[np.diff(np.sort(dl)), np.diff(np.sort(dh))]
    k("frame spacing (s)", f"{gaps.min():.1f}-{gaps.max():.1f}", "9-23", "Methods: Data")
    k("session span, first to last laser-off frame (min)", (S.t_s.max() - S.t_s.min()) / 60, "10", "Results: Model fits; S2.3")
    ins = S[(S.P_mW > 0)]; k("inner/main shift ratio (median, range)", f"{np.median(ins.shift_inner_nm / ins.shift_main_nm):.3f} ({(ins.shift_inner_nm / ins.shift_main_nm).min():.2f}-{(ins.shift_inner_nm / ins.shift_main_nm).max():.2f})", "", "(review C2)")
    for _, r in c.read("local_slopes.csv").iterrows():
        k(f"local slope {r.range_mW} mW (nm/decade)", f"{r.slope_nm_per_decade:.2f}({r.err:.2f})", {"0.1-0.5": "30(2)", "0.5-2": "7.7(11)", "1-9": "17.2(12)"}[r.range_mW], "Results: Power dependence")
    T = c.read("power_laws.csv").set_index("model")
    for m in T.index:
        k(f"law {m}: chi2/dof, dAIC, rms (nm)", f"{T.chi2_dof[m]:.2f}, {T.dAIC[m]:.1f}, {T.rms_nm[m]:.2f}", {"C+L": "0.55, 0, 1.0 nm rms", "C+C": "0.57, 1.8", "L+L": "2.8, 44", "C": "3.4, 56", "L": "5.4, 102"}[m], "Table S2; Results")
    Cm = c.read("power_law_components.csv")
    k("capped component: S (nm), P_t (mW)", f"{Cm.S_nm.iloc[0]:.1f}, {Cm.P_t_mW.iloc[0]:.3f}", "38, 0.23", "Results; S2.4")
    k("near-linear component at 1 / 9 mW (nm); its P0 (mW)", f"{Cm[Cm.P_mW == 1].loglike_nm.item():.1f} / {Cm[Cm.P_mW == 9].loglike_nm.item():.1f}; {Cm.P0_second_mW.iloc[0]:.1f}", "3 / 20; 5-7", "Results; S2.4")
    F = c.read("focal_series_fit.csv").iloc[0]
    k("focal slope (nm/mm), r, zero (mm)", f"{F.slope_nm_per_mm:.3f}({F.err:.3f}), {F.r:.3f}, {F.zero_mm:+.1f}", "-0.95(11), -0.92, +11", "Results: Focal series; S2.2")
    k("focal: scatter about line (nm), Spearman, edge-angle range (deg)", f"{F.rms_about_line_nm:.1f}, {F.spearman:.2f}, {F.edge_angle_range_deg:.1f}", "10, -, 10", "Results: Focal series; S2.2")
    k("focal: max SEM (nm); pairs with laser-on first; their mean / min residual (nm); others mean residual (nm), number below line",
      f"{F.max_sem_nm:.2f}; {F.n_on_first}; {F.resid_on_first_mean_nm:+.1f} / {F.resid_on_first_min_nm:+.1f}; {F.resid_off_first_mean_nm:+.1f}, {F.n_off_first_below} of {15 - F.n_on_first}",
      "0.4; 6 of 15; +10 (all above); -7", "S2.2")
    P = c.read("dark_model_parameters.csv"); B = P[P.set == "baseline"]
    k("baseline dark fits: rms (%)", f"{B.rms_pct.min():.2f}-{B.rms_pct.max():.2f}", "6.9-8.1", "Results: Model fits; Table S1")
    k("baseline dark fits: defocus (mm)", f"{B.dF.max() * 1e3:.1f} to {B.dF.min() * 1e3:.1f}", "-21.3 to -22.6", "Results: Model fits; Table S1")
    k("baseline dark fits: phi0 (rad)", f"{B.phm.min():.2f}-{B.phm.max():.2f}", "7.0-8.1", "Results; Table S1")
    for s_, q in (("unconstrained", "about 7 %, delta about 0.28 um"), ("fold", "11-12 %"), ("reversed", "6.5-6.7 %")):
        d = P[P.set == s_]
        k(f"{s_} dark fits: rms (%), delta (um)", f"{d.rms_pct.min():.2f}-{d.rms_pct.max():.2f}, {d.delta.min() * 1e6:.2f}-{d.delta.max() * 1e6:.2f}", q, "S2.1; Results")
    Lf = c.read("laser_fits.csv"); Lb = Lf[(Lf.set == "baseline") & (Lf.P_mW > 0)]
    k("laser-on rms with dV+theta (%)", f"{Lb.rms_pct.min():.2f}-{Lb.rms_pct.max():.2f}", "as good as laser-off", "Results: Model fits")
    k("laser-on rms with dV alone (%), max", Lb.rms_noramp_pct.max(), "up to 10", "Results: Model fits")
    SD = c.read("laser_scatter_drift.csv"); SB = SD[SD.set == "baseline"]; SA = SD[SD.set != "baseline"]
    k("drift in dV (mV/min), baseline", f"{SB.drift_mV_min.min():.2f} to {SB.drift_mV_min.max():.2f}", "-4.5 (-4.6 to -4.2)", "Results; S2.3")
    k("drift in theta (urad/min), baseline", f"{SB.drift_urad_min.min():.3f} to {SB.drift_urad_min.max():.3f}", "-0.07", "Results; S2.3")
    dFb = abs(B.dF).mean()
    k("theta drift as image motion (nm/min)", abs(SB.drift_urad_min.mean()) * 1e-6 * dFb * 1e9, "1.6", "Results; S2.3")
    k("drift, alternatives (mV/min; urad/min)", f"{SA.drift_mV_min.min():.2f} to {SA.drift_mV_min.max():.2f}; {SA.drift_urad_min.min():.3f} to {SA.drift_urad_min.max():.3f}", "-4.1 to -2.1; -0.08 to -0.06", "S2.3")
    k("laser-off residuals after drift (mV; urad), max", f"{SB.off_resid_dV_mV.max():.2f}; {SB.off_resid_theta_urad.max():.3f}", "at most 2; 0.2", "Results; S2.3")
    k("second-difference scatter dV (mV), theta (urad)", f"{SB.scatter_dV_mV.min():.2f}-{SB.scatter_dV_mV.max():.2f}, {SB.scatter_theta_urad.min():.3f}-{SB.scatter_theta_urad.max():.3f}", "4, 0.05", "Results; S2.3")
    k("correlation of dV and theta second differences", f"{SB.corr_dV_theta.min():.2f} to {SB.corr_dV_theta.max():.2f}", "anticorrelated", "Results")
    Sm = c.read("laser_summary.csv")
    for lab in ("0.05", "0.1", "0.5", "2", "9"):
        d = Sm[(Sm.set == "baseline") & (Sm.P == lab)]
        k(f"baseline theta at {lab} mW (urad)", f"{d.theta_urad.min():.2f}-{d.theta_urad.max():.2f}", {"0.1": "0.74-0.79", "2": "1.59-1.69", "9": "2.08-2.14"}.get(lab, ""), "Results: Model fits")
        k(f"baseline |dV| at {lab} mW (mV); phase (rad)", f"{d.dV_mV.min():.1f}-{d.dV_mV.max():.1f}; {d.phase_rad.min():.2f}-{d.phase_rad.max():.2f}",
          {"0.1": "16-17; 1.1", "2": "47; 3.2", "9": "60-74; 4.1-5.0"}.get(lab, ""), "Results: Model fits")
        if lab in ("2", "9"):
            a_ = Sm[(Sm.set != "baseline") & (Sm.set != "reversed") & (Sm.P == lab)]; al = pd.concat([d, a_])
            k(f"all dark models: theta at {lab} mW (urad), |dV| (mV)", f"{al.theta_urad.min():.2f}-{al.theta_urad.max():.2f}, {al.dV_mV.min():.1f}-{al.dV_mV.max():.1f}",
              {"2": "within 15 %, 16-47", "9": "within 15 %, 45-74"}[lab], "Results: Model fits")
    for lab in ("2", "9"):
        d = Sm[(Sm.set == "reversed") & (Sm.P == lab)]
        if len(d): k(f"reversed-sign dark models: theta at {lab} mW (urad), |dV| (mV)", f"{d.theta_urad.min():.2f}-{d.theta_urad.max():.2f}, {d.dV_mV.min():.1f}-{d.dV_mV.max():.1f}", "(not quoted)", "check")
    d2 = Sm[(Sm.set == "baseline") & (Sm.P == "2")]
    k("phase gradient at 2 mW (rad/um)", 2 * np.pi * d2.theta_urad.mean() * 1e-6 / LAM * 1e-6, "4.0-4.2 (range over V0)", "Results: Model fits")
    for lab in ("sweep difference 1 (own ref)", "sweep difference 2 (own ref)", "sweep difference 1 (drift-corrected)", "sweep difference 2 (drift-corrected)"):
        d = Sm[(Sm.set == "baseline") & (Sm.P == lab)]
        k(f"low minus high, {lab}: dV (mV)", f"{d.dV_mV.min():.1f} to {d.dV_mV.max():.1f}", "up to 20 (own ref)" if "own" in lab else "", "S2.3")
    k("center phase per volt (rad/V)", PHASE_PER_V_CENTER, "67.5", "Model")
    eps_s, Na, Nv, kT = 11.9 * C.epsilon_0, 3e23, 1.8e25, C.k * 295 / C.e      # p-Si, N_a = 3e17 cm^-3
    Wd = lambda PhiB: np.sqrt(2 * eps_s * (PhiB - kT * np.log(Nv / Na)) / (C.e * Na)) * 1e9
    k("zero-bias depletion width under the patch, barrier 0.58 / 0.76 eV (nm)", f"{Wd(0.58):.0f} / {Wd(0.76):.0f}", "46-54", "Model: Electrostatic phase")
    k("sigma (rad/V/um), lambda (pm)", f"{SIGMA * 1e-6:.4f}, {LAM * 1e12:.4f}", "7.29, 2.51", "Model")
    F2 = c.read("fit_2mW.csv").iloc[0]; LS_ = c.read("local_shift_2mW.csv"); LS_ = LS_[LS_.keep]
    k("2 mW: patch-only dV (mV)", F2.dV_patch_only_mV, "-0.42 V (caption), about -0.4 V", "Fig. 2 caption; Results")
    near = LS_.iloc[np.argmin(abs(LS_.x_um))]; far = LS_.iloc[np.argmin(abs(LS_.x_um - 1.4))]
    k("local shift near main fringe / 1.4 um inside (nm)", f"{near.shift_data_nm:.1f} / {far.shift_data_nm:.1f} (range {LS_.shift_data_nm.min():.1f}-{LS_.shift_data_nm.max():.1f})", "44 / 38", "Results: Spatial structure")
    si = LS_[LS_.x_um < -0.05]
    k("local shift on the Si side (nm)", f"{si.shift_data_nm.min():.1f}-{si.shift_data_nm.max():.1f}", "as far as the main fringe", "Results: Spatial structure")
    k("patch-only model shift at 1.4 um inside (nm); min inside metal", f"{far.shift_patch_only_nm:.1f}; {LS_[LS_.x_um > 0.3].shift_patch_only_nm.min():.1f}", "16", "Results: Spatial structure")
    k("patch+uniform model shift range (nm)", f"{LS_.shift_patch_uniform_nm.min():.1f}-{LS_.shift_patch_uniform_nm.max():.1f}", "reproduces", "Results")
    X2 = c.read("check2d.csv")
    k("2D check: profile rms (%), shift differences (%)", f"{X2.diff_pct.iloc[-1]:.3f}, " + ", ".join(f"{v:.3f}" for v in X2.diff_pct.iloc[:-1]), "0.01, 0.05", "Model; Methods")
    I = c.read("illumination.csv").iloc[0]
    k("fraction on patch (%), centered (%), FWHM spot (%), P at 2 mW (uW)", f"{I.frac_pct:.3f}, {I.frac_centered_pct:.2f}, {I.frac_fwhm_pct:.2f}, {I.P_patch_2mW_uW:.1f}", "0.53, 1.5, 0.37, 10.6", "Device; S1")
    H = c.read("heating.csv"); h50 = H[H.spot_rms_um == 50]
    k("absorbed fraction, 65 nm Si at 405 nm", H.absorbed_fraction.iloc[0], "29 %", "S2.6")
    for P_ in (0.5, 1, 2, 9):
        d = h50[h50.P_mW == P_]
        k(f"heating at {P_:g} mW (k=40/60/100): peak / patch dT (K), patch displacement (nm)",
          " / ".join(f"{a:.1f}" for a in d.T_peak_K) + "; " + " / ".join(f"{a:.1f}" for a in d.T_patch_K) + "; " + " / ".join(f"{a:.2f}" for a in d.u_patch_nm),
          {0.5: "<3 K at patch", 1: "10/7/4; 5.4/3.6/2.2; 0.5/0.4/0.2", 2: "20/13/8; 11/7.3/4.4; 1.1/0.7/0.4", 9: "90/60/36; 49/33/20; 4.9/3.3/2.0"}[P_], "Table S3; Results")
        if P_ in (2, 9):
            k(f"heating at {P_:g} mW: dVoc (mV), expansion as deflection (urad), Seebeck deflection (urad)",
              f"{d.dVoc_patch_mV.min():.0f}-{d.dVoc_patch_mV.max():.0f}, {d.theta_expansion_urad.min():.2f}-{d.theta_expansion_urad.max():.2f}, {d.theta_seebeck_urad.min():.3f}-{d.theta_seebeck_urad.max():.3f}",
              {2: "12-30, 0.02-0.05, 0.01-0.02", 9: "55-135, 0.1-0.2, 0.04-0.10"}[P_], "S2.6")
    SL = c.read("spv_loglaw.csv")
    k("SPV log law: rms (urad), A_s (mV/e-fold), center SPV at 2 mW (V)", f"{SL.rms_urad.min():.3f}-{SL.rms_urad.max():.3f}, {SL.A_s_mV.min():.0f}-{SL.A_s_mV.max():.0f}, {SL.SPV_ctr_2mW_V.min():.2f}-{SL.SPV_ctr_2mW_V.max():.2f}",
      "0.11-0.12, 70-290, 0.55-1.3", "Results: Origin; S2.5")
    k("SPV log law: residual (data minus model) at 0.05 / 0.6 / 1.5-2 mW (urad)", f"{SL.resid_0p05.mean():+.2f} / {SL.resid_0p6.mean():+.2f} / {SL.resid_1p5_2_low.mean():+.2f}", "sharp saturation and plateau not reproduced", "Results: Origin; S2.5")
    SC = c.read("spv_capped.csv")
    k("SPV capped: spot-patch distance (um), rms (urad)", f"{SC.r0_um.min():.0f}-{SC.r0_um.max():.0f}, {SC.rms_urad.min():.3f}-{SC.rms_urad.max():.3f}", "130-300", "Results: Origin; S2.5")
    k("uniform 1 V on window back surface: theta at patch (urad/V)", c.read("spv_window.csv").theta_urad_per_V.iloc[0], "0.5", "S2.5")
    PF = c.read("spv_physfit.csv")
    k("joint physical fit: rms theta (urad), rms |dV| (mV)", f"{PF.rms_theta_urad.min():.3f}-{PF.rms_theta_urad.max():.3f}, {PF.rms_dV_mV.min():.1f}-{PF.rms_dV_mV.max():.1f}", "0.11, 4-5", "S2.5")
    K = pd.DataFrame(c.keys); K.to_csv(c.tab / "key_numbers.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_colwidth", 70, "display.max_rows", 500):
        print(K[["quantity", "value", "manuscript"]].to_string(index=False))

# ==================================================================================== main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", type=Path)
    ap.add_argument("--out", type=Path, default=HERE / "results")
    ap.add_argument("--full", action="store_true", help="refit the laser-off models from scratch (slow)")
    ap.add_argument("--stages", default=",".join(STAGES))
    a = ap.parse_args()
    c = Ctx(a.data, a.out)
    for s in a.stages.split(","):
        t0 = time.time(); print(f"[{s}]", flush=True)
        if s == "dark": stage_dark(c, a.full)
        else: globals()[f"stage_{s}"](c)
        print(f"[{s}] {time.time() - t0:.0f} s", flush=True)
    print("wrote", c.out)

if __name__ == "__main__":
    main()
