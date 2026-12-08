'''

    This file estimates the zoom ball of the stage 2 from the reconstruction of the stage 1
    (Results/stage1/coefficients.npy), using only the model of the duck:

        1. the reconstruction omega = sum_{k <= K_1} Re(eta_k) (truncation l <= l_trunc[k]) is
           evaluated at the vertices and the element centers of the model duck_coarse
        2. the region where it is large, S_tau = { |omega| >= tau max |omega| }, is enclosed in
           the smallest ball B_r(x_s), and the support estimate is B_{r_s}(x_s) with the safety
           margin r_s = (1 + mu) r
        3. the zoom ball B_rho(x_c) is fitted to the duck: it contains the support estimate,
           and it minimizes the largest gap between the boundary of the model and the sphere,

                max_{x in boundary} | |x - x_c| - rho |,

           over x_c and rho = r_s + |x_c - x_s| + s^2 (the containment holds for every s)

    The amplification factor kappa = max |x - x_c| / rho over the boundary of the model
    ((5.4) in the paper) and the gap are printed. The ball is saved to Results/zoom_ball.npz (center, radius), and
    it is read by design_currents.py (stage = 2) and plot_slice.py.
'''
import numpy as np
from scipy.optimize import minimize

from skfem import MeshTet

# the util stuff is one derectory abstraction upper, so add ..
import sys
sys.path.append('../')

from util.Zernike import Zernike_series, To_unit_ball



# Define constants here
# ---------------------------------------------------------------------------------------
l_trunc = [12, 8, 4]            # truncation l <= l_trunc[k], K_1 = len(l_trunc) - 1

tau = 0.5                       # the superlevel
mu  = 0.5                       # the safety margin
# ---------------------------------------------------------------------------------------



# Read coefficients as dictionaries {(k, l, m): c}
# ---------------------------------------------------------------------------------------
def Load_coeff(file_name) -> dict:

    C = np.load(file_name)

    return { (int(k), int(l), int(m)): re + 1j * im for k, l, m, re, im in C }
# ---------------------------------------------------------------------------------------



# 1. The reconstruction of the stage 1 at the points of the model duck
# ---------------------------------------------------------------------------------------
setup = np.load("../shared_contents/stage1/experiment_setup.npz")
c_rec = Load_coeff("Results/stage1/coefficients.npy")

m = MeshTet.load("../mesh/duck_coarse.vtu")
x = np.concatenate([ m.p, m.p[:, m.t].mean(axis=1) ], axis=1)

y = To_unit_ball(x, setup["center"], float(setup["radius"]))
omega = Zernike_series(c_rec, l_trunc, *y).real
# ---------------------------------------------------------------------------------------



# 2. The superlevel set and its smallest enclosing ball (the maximal distance is minimized
# over the center), and the support estimate B_{r_s}(x_s)
# ---------------------------------------------------------------------------------------
S = x[:, np.abs(omega) >= tau * np.abs(omega).max()]

r_max = lambda c: np.max( np.linalg.norm(S - c[:, None], axis=0) )

res = minimize(r_max, S.mean(axis=1), method='Nelder-Mead',
               options={'xatol': 1e-10, 'fatol': 1e-10, 'maxiter': 10000})

x_s = res.x
r_s = (1 + mu) * r_max(x_s)
# ---------------------------------------------------------------------------------------



# 3. The zoom ball fitted to the boundary of the model (the gap is not convex, so the
# minimization is started from both the support estimate and the enclosing ball)
# ---------------------------------------------------------------------------------------
bnd = m.p[:, np.unique( m.facets[:, m.boundary_facets()] )]

Radius = lambda q: r_s + np.linalg.norm(q[:3] - x_s) + q[3]**2
Gap    = lambda q: np.max( np.abs( np.linalg.norm(bnd - q[:3, None], axis=0) - Radius(q) ) )

res = min([ minimize(Gap, np.r_[c0, s0], method='Nelder-Mead',
                     options={'xatol': 1e-10, 'fatol': 1e-10, 'maxiter': 20000})
            for c0 in [x_s, np.zeros(3)] for s0 in [0.1, 0.5] ], key=lambda r: r.fun)

center = res.x[:3]
radius = Radius(res.x)

kappa = np.max( np.linalg.norm(bnd - center[:, None], axis=0) ) / radius

print("S_tau: {} points, max |omega| = {:.4f}".format(S.shape[1], np.abs(omega).max()))
print("Support estimate: center {}, r_s = {:.4f}".format(x_s, r_s))
print("Zoom ball: center {}, rho = {:.4f}, gap = {:.4f}, kappa = {:.3f}".format(center, radius, res.fun, kappa))
# ---------------------------------------------------------------------------------------



# Save
# ---------------------------------------------------------------------------------------
print("Saving the zoom ball as Results/zoom_ball.npz")
np.savez("Results/zoom_ball.npz", center=center, radius=radius)
# ---------------------------------------------------------------------------------------
