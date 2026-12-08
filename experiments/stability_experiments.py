'''

    This file runs the experiments of Sections 6.4-6.6 on top of the existing noiseless
    two-stage example (the noiseless measurements of shared_contents/stage1 and stage2 and the
    zoom ball of reconstruction/Results/zoom_ball.npz are only read, never changed).

    The noise model: every input current is normalized to unit L^2 norm on the boundary of the
    model, and the measured voltage change of the normalized current gets the noise sigma z
    (z standard normal, independent at every electrode and for every measurement), with one
    absolute sigma for all balls,

        sigma = delta max_k || v_k ||_{L^2} / |boundary|^{1/2},

    where v_k is the (zero mean) voltage change of the normalized Stage 1 current k. By
    linearity, the normalized measurements are the existing ones divided by || p_{k+1} ||, and
    the data (2.8) are recovered by multiplying with || p_{k+1} ||, so the noise in the voltages
    of the data is sigma || p_{k+1} || z.

        A. noise propagation (Section 6.4): the noise alone is run through the data and the
           recursion (30 realizations, cf. the propagation identity) in the enclosing and the
           zoom ball, the linearity is checked, and the cut-off indicator (the smallest l at
           which the propagated noise at the level sqrt(2) delta exceeds the noiseless
           coefficients; the factor sqrt(2) accounts for the linearization and modeling errors,
           which are about of the size delta) is drawn in the figure
        D. a noisy two-stage reconstruction (Section 6.5): Stage 1 from noisy data, the cut-offs
           from the data alone (the largest l at which the RMS of the noisy coefficients is at least
           snr times the propagated noise at the level sqrt(2) delta), the zoom ball fitted to
           the noisy Stage 1 reconstruction, new currents and a new FE measurement in it, noise
           propagation in it, and Stage 2 from noisy data with the same rule for the cut-offs
        B. support violation (Section 6.6): the zoom ball is shrunk around its center until the
           fraction cut_fraction of || eta ||_{L^1} lies outside, its data come from the Stage 2
           measurements by Remark 2.2, and the reconstruction without a correction is compared
           with the reconstruction where the exact e_out (5.7) is subtracted from the data

    The outputs are written to this directory: Figures/noise_propagation, noisy_two_stage and
    support_violation (.png, .pdf), and numerics_summary.txt. This file runs
    measurement/measure.py once (for D) in ../shared_contents/noisy_stage2.
'''
import os
import sys
from timeit import default_timer as timer

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from scipy.optimize import minimize
from scipy.spatial import cKDTree

from skfem import *

# the util stuff and the perturbation (for the references) are one derectory abstraction
# away, so add ..
sys.path.append('../')
sys.path.append('../measurement/')

from util.Currents import Current
from util.Zernike import Zernike_series, To_unit_ball
from util.Slice_tools import Duck_outline, Inside
from util.Q_coefficients import Load_Q
from util.Stability import Boundary, Left, Data, Solve, E_out, Moments, Rel_error
from perturbation import eta



# Define constants here
# ---------------------------------------------------------------------------------------
K = 4                               # the levels k <= K (the recursion is triangular, so the
L = 20                              # coefficients agree with K = 10, L = 30 of reconstruct.py)

R     = 30                          # the noise realizations
seed  = 2026
delta = 1e-3                        # the noise level of A and D
snr   = 2.0                         # D: the signal-to-noise factor of the cut-off rule

cuts   = {1: [20, 18, 14, 8, 4], 2: [10, 10, 8, 6, 4]}    # the cut-offs l_k of Sections 6.2 and 6.3
l_zoom = [12, 8, 4]                 # the zoom fit of zoom_ball.py: the cut-offs, the
tau    = 0.5                        # superlevel and the safety margin
mu     = 0.5

cut_fraction = 0.125                # B: the fraction of || eta ||_{L^1} outside the ball
L_B   = 10                          # B: the angular range, and the range of the figure
l_low = 2
K_low = 2

N_slice = 300                       # the resolution of the slice figures
# ---------------------------------------------------------------------------------------



# Read coefficients as dictionaries {(k, l, m): c}
# ---------------------------------------------------------------------------------------
def Load_coeff(file_name) -> dict:

    C = np.load(file_name)

    return { (int(k), int(l), int(m)): re + 1j * im for k, l, m, re, im in C }
# ---------------------------------------------------------------------------------------



# The zoom ball fit of zoom_ball.py for a Stage 1 reconstruction with the cut-offs l_cut
# ---------------------------------------------------------------------------------------
def Zoom_fit(c, setup, m, l_cut):

    x = np.concatenate([ m.p, m.p[:, m.t].mean(axis=1) ], axis=1)
    omega = Zernike_series(c, l_cut, *To_unit_ball(x, setup["center"], float(setup["radius"]))).real

    S = x[:, np.abs(omega) >= tau * np.abs(omega).max()]
    r_max = lambda q: np.max( np.linalg.norm(S - q[:, None], axis=0) )
    x_s = minimize(r_max, S.mean(axis=1), method='Nelder-Mead', options={'xatol': 1e-10, 'fatol': 1e-10, 'maxiter': 10000}).x
    r_s = (1 + mu) * r_max(x_s)

    bnd = m.p[:, np.unique( m.facets[:, m.boundary_facets()] )]
    Radius = lambda q: r_s + np.linalg.norm(q[:3] - x_s) + q[3] ** 2
    Gap    = lambda q: np.max( np.abs( np.linalg.norm(bnd - q[:3, None], axis=0) - Radius(q) ) )

    res = min([ minimize(Gap, np.r_[c0, s0], method='Nelder-Mead', options={'xatol': 1e-10, 'fatol': 1e-10, 'maxiter': 20000})
                for c0 in [x_s, np.zeros(3)] for s0 in [0.1, 0.5] ], key=lambda r: r.fun)

    return res.x[:3], Radius(res.x)
# ---------------------------------------------------------------------------------------



# The largest relative distance kappa (5.4) of the boundary of the model
# ---------------------------------------------------------------------------------------
def Kappa(m, center, radius):

    bnd = m.p[:, np.unique( m.facets[:, m.boundary_facets()] )]

    return np.max( np.linalg.norm(bnd - np.reshape(center, (3, 1)), axis=0) ) / radius
# ---------------------------------------------------------------------------------------



# The RMS over m (and the realizations) of coefficients per (k, l), as an array (K + 1, L + 1)
# ---------------------------------------------------------------------------------------
def RMS(c):

    return np.array([[ np.sqrt( np.mean([ np.mean( np.abs(c[(k, l, mm)]) ** 2 ) for mm in range(-l, l + 1) ]) )
                       for l in range(L + 1) ] for k in range(K + 1) ])
# ---------------------------------------------------------------------------------------



# A ball: the boundary quadrature and the L^2 norms of its input currents on the boundary of
# the model
# ---------------------------------------------------------------------------------------
def Ball(center, radius):

    bnd = Boundary(m, center, radius)
    norms = np.array([ np.sqrt( np.sum( Current(k, bnd["x"], bnd["n"], center, radius) ** 2 * bnd["dS"] ) ) for k in range(K + 1) ])

    return bnd, norms
# ---------------------------------------------------------------------------------------



# New currents of the ball B_radius(center) (as design_currents.py) and a new FE measurement
# (measure.py in ../shared_contents/<name>); returns the measured voltage change
# ---------------------------------------------------------------------------------------
def Measure(name, center, radius):

    @LinearForm
    def current(v, w):
        return Current(w.k, w.x, w.n, center, radius) * v

    fbasis = FacetBasis(m, ElementTetP1(), intorder=K + 1)
    nodes = np.unique( m.facets[:, m.boundary_facets()] )

    folder = "../shared_contents/" + name
    os.makedirs(folder, exist_ok=True)
    np.savez(folder + "/experiment_setup.npz", electrodes=m.p[:, nodes], center=center, radius=radius,
             currents=np.array([ asm(current, fbasis, k=k)[nodes] for k in range(K + 1) ]))

    source = open("../measurement/measure.py").read().replace('folder = "../shared_contents/stage{}".format(stage)', 'folder = "{}"'.format(folder))

    here = os.getcwd()
    os.chdir("../measurement")
    exec(compile(source, "measure.py", "exec"), {"__name__": "__main__"})
    os.chdir(here)

    meas = np.load(folder + "/measurements.npz")

    return meas["V"] - meas["V0"]
# ---------------------------------------------------------------------------------------



# The cut-offs from the data alone: for every k, the largest l at which the RMS of the noisy
# coefficients is at least snr times the propagated noise (-1 if there is none); the largest l
# is used, since a single small coefficient (e.g. a vanishing c_0^{k,0}) must not stop the level
# ---------------------------------------------------------------------------------------
def Cutoffs(rms_coeff, rms_noise):

    return [ max([ l for l in range(L + 1) if rms_coeff[k, l] >= snr * rms_noise[k, l] ], default=-1) for k in range(K + 1) ]
# ---------------------------------------------------------------------------------------



# Slice y = 0 of a ball: the values of a truncated expansion in the disc, the circle and the
# outline of the duck (the color scale from levels, which are returned)
# ---------------------------------------------------------------------------------------
def Slice_values(c, l_cut, center, radius):

    X, Z = np.meshgrid(np.linspace(-1, 1, N_slice), np.linspace(-1, 1, N_slice))
    x = np.array([ center[0] + radius * X, np.zeros(X.shape), center[2] + radius * Z ])

    return x, np.where(X ** 2 + Z ** 2 <= 1, Zernike_series(c, l_cut, *To_unit_ball(x, center, radius)).real, np.nan)


def Levels(c, l_cut, center, radius):

    _, values = Slice_values(c, l_cut, center, radius)

    return np.linspace(np.nanmin(values), np.nanmax(values), 100)


def Slice(ax, c, l_cut, center, radius, title, levels=None):

    x, values = Slice_values(c, l_cut, center, radius)

    if levels is None:
        levels = np.linspace(np.nanmin(values), np.nanmax(values), 100)

    image = ax.contourf(x[0], x[2], np.clip(values, levels[0], levels[-1]), levels, cmap='seismic')
    ax.add_collection( LineCollection(segments, colors='gold', linewidths=1.0) )
    ax.add_patch( plt.Circle((center[0], center[2]), radius, fill=False, color='k', linewidth=0.8) )

    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[2] - radius, center[2] + radius)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title(title, fontsize=9)

    cbar = plt.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.locator_params(nbins=5)
    cbar.ax.tick_params(labelsize=7)

    return levels
# ---------------------------------------------------------------------------------------



start = timer()
out = []                                # the lines of numerics_summary.txt

def Print(*lines):
    for line in lines:
        print(line)
        out.append(line)


# The model, the constants Q, the true duck (eta and its outline), and the two stages of
# Section 6: the ball, the measured voltage change, the true and the noiseless coefficients
# ---------------------------------------------------------------------------------------
m = MeshTet.load("../mesh/duck_coarse.vtu")
Q = Load_Q("../util/Q_table.npz")

mf = MeshTet.load("../mesh/duck_fine.vtu")
xx = Basis(mf, ElementTetP1(), intorder=6).global_coordinates().value
bf = Basis(mf, ElementTetP1(), intorder=6, elements=np.nonzero( (eta(*xx) != 0).any(axis=1) )[0])

x_eta  = bf.global_coordinates().value.reshape(3, -1)
eta_dx = (eta(*bf.global_coordinates().value) * bf.dx).reshape(-1)

segments, _ = Duck_outline(mf)

stage = {}

for s in [1, 2]:

    setup = np.load("../shared_contents/stage{}/experiment_setup.npz".format(s))
    meas  = np.load("../shared_contents/stage{}/measurements.npz".format(s))

    center, radius = setup["center"], float(setup["radius"])
    bnd, norms = Ball(center, radius)
    W = meas["V"] - meas["V0"]

    stage[s] = {"setup": setup, "center": center, "radius": radius, "bnd": bnd, "W": W, "norms": norms,
                "ref": Load_coeff("../shared_contents/stage{}/C_eta.npy".format(s)), "kappa": Kappa(m, center, radius),
                "c0": { key: v[0] for key, v in Solve(Data(Left(W[None, : K + 1], bnd), bnd, K, L), Q, K, L).items() }}

area = np.sum(stage[1]["bnd"]["dS"])
E = stage[1]["W"].shape[1]

# the absolute noise level for delta = 1: the largest RMS of the voltage change of the
# normalized Stage 1 currents (all measured patterns)
norms_all = np.array([ np.sqrt( np.sum( Current(k, stage[1]["bnd"]["x"], stage[1]["bnd"]["n"], np.zeros(3), 1.0) ** 2 * stage[1]["bnd"]["dS"] ) )
                       for k in range(stage[1]["W"].shape[0]) ])

v = Left(stage[1]["W"] / norms_all[:, None], {**stage[1]["bnd"], "radius": 1.0})
rms = np.sqrt( np.sum(v ** 2 / stage[1]["bnd"]["dS"], axis=(1, 2)) / area )
sigma_1 = rms.max()

Print("Setup", "-----",
      "model: {} electrodes, |boundary| = {:.4f}".format(E, area),
      "kappa: enclosing ball {:.4f}, zoom ball {:.4f}".format(stage[1]["kappa"], stage[2]["kappa"]),
      "distance of the support of eta to the boundary of the true duck: {:.3f}".format(
          cKDTree( mf.p[:, np.unique( mf.facets[:, mf.boundary_facets()] )].T ).query( x_eta[:, eta(*x_eta) != 0].T )[0].min() ),
      "RMS of the voltage change of the normalized Stage 1 currents, k = 0..10: " + np.array2string(rms, precision=3),
      "sigma = delta * {:.4e} (max at k = {}), delta = {:g}".format(sigma_1, int(np.argmax(rms)), delta), "")
# ---------------------------------------------------------------------------------------



# A. The noise alone through the data and the recursion (delta = 1, the same realizations z in
# every ball), the linearity check, the growth per l and the indicator
# ---------------------------------------------------------------------------------------
z = np.random.default_rng(seed).standard_normal( (R, K + 1, E) )

Noise_rms = lambda bnd, norms: RMS( Solve(Data(Left(sigma_1 * norms[None, :, None] * z, bnd), bnd, K, L), Q, K, L) )

Print("A. Noise propagation (Section 6.4)", "----------------------------------",
      "{} realizations (seed {}), K = {}, L = {}".format(R, seed, K, L))

for s, name in [(1, "enclosing ball"), (2, "zoom ball")]:

    st, bnd = stage[s], stage[s]["bnd"]

    c_noise = Solve(Data(Left(sigma_1 * st["norms"][None, :, None] * z, bnd), bnd, K, L), Q, K, L)
    st["rms_noise"] = RMS(c_noise)
    st["size"] = RMS(st["c0"])

    # linearity: the noisy reconstruction minus the noiseless one is the noise alone
    noisy = { key: v[0] for key, v in Solve(Data(Left(st["W"][None, : K + 1] + delta * sigma_1 * st["norms"][None, :, None] * z[: 1], bnd), bnd, K, L), Q, K, L).items() }
    diff = max( abs(noisy[key] - st["c0"][key] - delta * c_noise[key][0]) for key in st["c0"] ) / max( abs(delta * c_noise[key][0]) for key in st["c0"] )

    rates = [ np.exp( np.polyfit(np.arange(5, L + 1), np.log(st["rms_noise"][k, 5:]), 1)[0] ) for k in range(K + 1) ]
    st["indicator"] = [ next(( l for l in range(L + 1) if np.sqrt(2) * delta * st["rms_noise"][k, l] > st["size"][k, l] ), L + 1) for k in range(K + 1) ]

    # the noise level equivalent to the linearization and modeling errors: the noiseless error
    # over the propagated noise of delta = 1, median over l <= l_k of Sections 6.2 and 6.3
    err0 = RMS({ key: st["c0"][key] - st["ref"][key] for key in st["c0"] })
    st["delta_eq"] = [ np.median( err0[k, : cuts[s][k] + 1] / st["rms_noise"][k, : cuts[s][k] + 1] ) for k in range(K + 1) ]

    Print("{}:".format(name),
          "  linearity: max |c(noisy) - c(noiseless) - A(e_noise)| / max |A(e_noise)| = {:.1e}".format(diff),
          "  equivalent noise level of the noiseless errors (median over l <= l_k): " + "  ".join("k={}: {:.1e}".format(k, e) for k, e in enumerate(st["delta_eq"])),
          "  growth of the noise per l (5 <= l <= {}): ".format(L) + "  ".join("k={}: {:.2f}".format(k, r) for k, r in enumerate(rates)) + "  (kappa = {:.2f})".format(st["kappa"]),
          "  indicator (sqrt(2) delta): {}   cut-offs of Section 6.{}: {}".format(st["indicator"], s + 1, cuts[s]),
          "  RMS noise at delta (rows k, columns l = 0..{}):".format(L))
    for k in range(K + 1):
        Print("    k = {}: ".format(k) + " ".join("{:.1e}".format(delta * e) for e in st["rms_noise"][k]))
    Print("  RMS of the noiseless coefficients:")
    for k in range(K + 1):
        Print("    k = {}: ".format(k) + " ".join("{:.1e}".format(e) for e in st["size"][k]))

    print("A: {} done ({:.0f} s)".format(name, timer() - start))

Print("  at l = 10, k = 0: zoom / enclosing = {:.0f}".format(stage[2]["rms_noise"][0, 10] / stage[1]["rms_noise"][0, 10]), "")
# ---------------------------------------------------------------------------------------



# A. The figure: log10 of the RMS coefficient error for delta on the grid k x l, for both balls
# with one color scale; the cut-offs of Sections 6.2 and 6.3 (solid) and the indicator (dashed) are drawn
# as staircases between the coefficients that are kept and those that are not
# ---------------------------------------------------------------------------------------
def Staircase(ax, l_cut, style):

    # the boundary to the right of l <= l_cut[k] for every row k
    x = np.repeat(np.asarray(l_cut) + 0.5, 2)
    y = np.ravel([ [k - 0.5, k + 0.5] for k in range(len(l_cut)) ])
    ax.plot(x, y, color='w', linestyle=style, linewidth=1.5)


logs = { s: np.log10(delta * stage[s]["rms_noise"]) for s in [1, 2] }
vmin, vmax = min(v.min() for v in logs.values()), max(v.max() for v in logs.values())

fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.3), sharey=True)

for ax, s, title in [(axes[0], 1, "enclosing ball, $\\kappa = {:.2f}$"), (axes[1], 2, "zoom ball, $\\kappa = {:.2f}$")]:

    image = ax.imshow(logs[s], origin='lower', aspect='auto', cmap='viridis', vmin=vmin, vmax=vmax, extent=(-0.5, L + 0.5, -0.5, K + 0.5))

    Staircase(ax, cuts[s], '-')
    Staircase(ax, [ l - 1 for l in stage[s]["indicator"] ], '--')

    ax.set_title(title.format(stage[s]["kappa"]), fontsize=10)
    ax.set_xlabel(r"$\ell$")
    ax.set_xlim(-0.5, L + 0.5)
    ax.set_yticks(range(K + 1))

axes[0].set_ylabel(r"$k$")

cbar = fig.colorbar(image, ax=axes, fraction=0.03, pad=0.02)
cbar.set_label(r"$\log_{10}$ RMS error", fontsize=9)

os.makedirs("Figures", exist_ok=True)
for ext in ["png", "pdf"]:
    plt.savefig("Figures/noise_propagation." + ext, dpi=200, bbox_inches='tight')
plt.close(fig)
# ---------------------------------------------------------------------------------------



# D. The noisy two-stage reconstruction: Stage 1 from noisy data, the cut-offs from the data,
# the zoom ball from the noisy Stage 1, a new measurement in it, and Stage 2 from noisy data
# ---------------------------------------------------------------------------------------
st1 = stage[1]

W1 = st1["W"][None, : K + 1] + delta * sigma_1 * st1["norms"][None, :, None] * np.random.default_rng(seed + 1).standard_normal( (1, K + 1, E) )
c1 = { key: v[0] for key, v in Solve(Data(Left(W1, st1["bnd"]), st1["bnd"], K, L), Q, K, L).items() }

cut1 = Cutoffs(RMS(c1), np.sqrt(2) * delta * st1["rms_noise"])

l_fit = [ min(a, b) for a, b in zip(cut1[: len(l_zoom)], l_zoom) ]
center_n, rho_n = Zoom_fit(c1, st1["setup"], m, l_fit)

print("D: Stage 1 and the zoom fit done ({:.0f} s)".format(timer() - start))

W2_clean = Measure("noisy_stage2", center_n, rho_n)
bnd_n, norms_n = Ball(center_n, rho_n)

W2 = W2_clean[None] + delta * sigma_1 * norms_n[None, :, None] * np.random.default_rng(seed + 2).standard_normal( (1, K + 1, E) )
c2 = { key: v[0] for key, v in Solve(Data(Left(W2, bnd_n), bnd_n, K, L), Q, K, L).items() }

rms_noise_n = Noise_rms(bnd_n, norms_n)
cut2 = Cutoffs(RMS(c2), np.sqrt(2) * delta * rms_noise_n)

ref_n = Moments(x_eta, eta_dx, center_n, rho_n, K, L)
c2_clean = { key: v[0] for key, v in Solve(Data(Left(W2_clean[None], bnd_n), bnd_n, K, L), Q, K, L).items() }

Print("D. Noisy two-stage reconstruction (Section 6.5)", "-----------------------------------------------",
      "delta = {:g}, cut-off rule: largest l with RMS(noisy coefficients) >= {:g} x RMS(propagated noise at sqrt(2) delta)".format(delta, snr),
      "Stage 1: data-driven cut-offs {} (Section 6.2: {}; indicator {})".format(cut1, cuts[1], st1["indicator"]),
      "         zoom fit with the cut-offs {}: center {}, rho = {:.4f}, kappa = {:.3f}  (noiseless: center {}, rho = {:.4f})".format(
          l_fit, np.round(center_n, 3), rho_n, Kappa(m, center_n, rho_n), np.round(stage[2]["center"], 3), stage[2]["radius"]),
      "Stage 2: data-driven cut-offs {} (Section 6.3: {})".format(cut2, cuts[2]))

for name, c, ref, cut in [("Stage 1 noisy", c1, st1["ref"], cut1), ("Stage 1 noiseless (Section 6.2 cut-offs)", st1["c0"], st1["ref"], cuts[1]),
                          ("Stage 2 noisy", c2, ref_n, cut2), ("Stage 2 noiseless, same ball and cut-offs", c2_clean, ref_n, cut2),
                          ("Stage 2 noiseless (Section 6.3)", stage[2]["c0"], stage[2]["ref"], cuts[2])]:
    Print("  {:>42}: ".format(name) + "  ".join("k={}: {:6.1f}".format(k, 100 * Rel_error(c, ref, k, max(cut[k], 0))) for k in range(K + 1))
          + "   corr.: " + "  ".join("{:6.1f}".format(100 * Rel_error(c, ref, k, max(cut[k], 0), amplitude=True)) for k in range(K + 1)))

# the maxima of the reconstructions omega_4 with the data-driven cut-offs (at the vertices of the model)
for name, c, center, radius, cut in [("Stage 1", c1, np.zeros(3), 1.0, cut1), ("Stage 2", c2, center_n, rho_n, cut2)]:
    y = To_unit_ball(m.p, center, radius)
    inside = np.sum(y ** 2, axis=0) <= 1
    w = Zernike_series(c, [ max(l, 0) for l in cut ], *y[:, inside]).real
    Print("  {} noisy omega_4: max {:.3f} at {}".format(name, w.max(), np.round(m.p[:, inside][:, np.argmax(w)], 2)))

Print("")

# the figure: omega~_K, K = 0, 2, 4, with the data-driven cut-offs, Stage 1 (top) and Stage 2
# (bottom), each with the color scale of the true omega_K with the same cut-offs
fig, axes = plt.subplots(2, 3, figsize=(9.0, 5.6))

for row, (c, ref, center, radius, cut, name) in enumerate([(c1, st1["ref"], np.zeros(3), 1.0, cut1, "Stage 1"), (c2, ref_n, center_n, rho_n, cut2, "Stage 2")]):
    for col, KK in enumerate([0, 2, 4]):
        l_cut = [ max(l, 0) for l in cut[: KK + 1] ]
        Slice(axes[row, col], c, l_cut, center, radius, r"{}, $\widetilde{{\omega}}_{}$".format(name, KK), Levels(ref, l_cut, center, radius))

plt.tight_layout()
for ext in ["png", "pdf"]:
    plt.savefig("Figures/noisy_two_stage." + ext, dpi=200, bbox_inches='tight')
plt.close(fig)
# ---------------------------------------------------------------------------------------



# B. Support violation: the cut ball (the center of the zoom ball), its data from the Stage 2
# measurements by Remark 2.2, and the reconstruction without and with the exact e_out
# ---------------------------------------------------------------------------------------
center_2, rho_2 = stage[2]["center"], stage[2]["radius"]
dist = np.linalg.norm(x_eta - center_2[:, None], axis=0)

Outside = lambda rho: np.sum( eta_dx[dist > rho] ) / np.sum(eta_dx)

lo, hi = 0.0, rho_2
for _ in range(60):
    mid = (lo + hi) / 2
    lo, hi = (mid, hi) if Outside(mid) > cut_fraction else (lo, mid)

rho_B = hi
bnd_B = Boundary(m, center_2, rho_B)
W_B = stage[2]["W"][None, : K + 1] * ( (rho_2 / rho_B) ** np.arange(K + 1) )[None, :, None]

d_B = Data(Left(W_B, bnd_B), bnd_B, K, L_B)
ref_B = Moments(x_eta, eta_dx, center_2, rho_B, K, L_B)
e_exact = E_out(x_eta[:, dist > rho_B], eta_dx[dist > rho_B], center_2, rho_B, K, L_B)

c_none  = { key: v[0] for key, v in Solve(d_B, Q, K, L_B).items() }
c_exact = { key: v[0] for key, v in Solve({ key: v - e_exact[key] for key, v in d_B.items() }, Q, K, L_B).items() }

Print("B. Support violation (Section 6.6)", "----------------------------------",
      "cut ball: center of the zoom ball, rho = {:.4f} (zoom ball {:.4f}), kappa = {:.3f}".format(rho_B, rho_2, Kappa(m, center_2, rho_B)),
      "|| eta ||_L1(Omega \\ B) / || eta ||_L1(Omega) = {:.4f}".format(Outside(rho_B)))


for l_max in [l_low, L_B]:
    for name, c in [("no correction", c_none), ("exact e_out", c_exact)]:
        Print("  l <= {:2d}, {:>13}: ".format(l_max, name) + "  ".join("k={}: {:8.1f}".format(k, 100 * Rel_error(c, ref_B, k, l_max)) for k in range(K + 1)))

Print("")

# the figure: the window is the disc of the zoom ball (as in the zoom ball plots); eta is drawn
# in the duck with the cut ball as a grey circle, the reconstructions in the cut ball; all
# panels with the color scale [0, v_max], where v_max is the maximum of the projection omega_2
# of the cut-off perturbation (larger values are clipped), no colorbars
U, V = np.meshgrid(np.linspace(-1, 1, N_slice), np.linspace(-1, 1, N_slice))
x = np.array([ center_2[0] + rho_2 * U, np.zeros(U.shape), center_2[2] + rho_2 * V ])
y = To_unit_ball(x, center_2, rho_B)
in_B = np.sum(y ** 2, axis=0) <= 1

fig, axes = plt.subplots(1, 3, figsize=(9.0, 3.1))

in_duck = Inside(segments, x[0], x[2]) & (U ** 2 + V ** 2 <= 1)
v_max = np.max( Zernike_series(ref_B, [l_low] * (K_low + 1), *y[:, in_B]).real )
Print("B figure: color scale [0, {:.4f}] (the maximum of the projection omega_2 in the cut ball)".format(v_max), "")

for ax, values, title, grey in [(axes[0], np.where(in_duck, eta(*x), np.nan), r"$\eta$", True),
                                (axes[1], np.where(in_B, Zernike_series(c_none, [l_low] * (K_low + 1), *y).real, np.nan), r"$\widetilde{\omega}_2$, no correction", False),
                                (axes[2], np.where(in_B, Zernike_series(c_exact, [l_low] * (K_low + 1), *y).real, np.nan), r"$\widetilde{\omega}_2$, exact $e_{\rm out}$", False)]:

    ax.contourf(x[0], x[2], np.clip(values, 0, v_max), np.linspace(0, v_max, 101), cmap='seismic')
    ax.add_collection( LineCollection(segments, colors='gold', linewidths=1.2) )

    ax.add_patch( plt.Circle((center_2[0], center_2[2]), rho_B, fill=False, color='0.75' if grey else 'k', linewidth=1.2 if grey else 0.8) )
    ax.add_patch( plt.Circle((center_2[0], center_2[2]), rho_2, fill=False, color='k', linewidth=0.8) )

    ax.set_xlim(center_2[0] - rho_2, center_2[0] + rho_2)
    ax.set_ylim(center_2[2] - rho_2, center_2[2] + rho_2)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title(title, fontsize=11, pad=12)

plt.tight_layout()
for ext in ["png", "pdf"]:
    plt.savefig("Figures/support_violation." + ext, dpi=200, bbox_inches='tight')
plt.close(fig)
# ---------------------------------------------------------------------------------------



# Save the summary
# ---------------------------------------------------------------------------------------
Print("Runtime: {:.0f} s".format(timer() - start))

with open("numerics_summary.txt", "w") as f:
    f.write("\n".join(out) + "\n")
# ---------------------------------------------------------------------------------------
