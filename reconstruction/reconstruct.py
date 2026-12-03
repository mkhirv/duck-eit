'''

    This file solves the Zernike coefficients of eta_T = eta_0 o T from the measurements
    ../shared_contents/stage<stage>/measurements.npz with Theorem 1.1, in the
    reconstruction ball B_rho(x_c) of the stage (T(y) = x_c + rho y, the ball is read from
    the experiment_setup.npz that design_currents.py wrote). Everything here is done in the
    model duck (the coarse linear mesh duck_coarse) with standard scikit-fem tools:

        1. the measured voltage change V - V0 = (Lambda(1 + eta) - Lambda(1)) p_{k+1} at the
           electrodes is interpolated linearly (P1) on the boundary, and normalized to zero mean
        2. the data d_l^{k,m} = rho^{-3} < V_k, Y_{l+k+1}^m >_{L^2(\\partial \\Omega)} is
           calculated with the embedded patterns Y_{l'}^m = n . grad(h_{l'}^m)(y) / l',
           y = T^{-1}(x), and the exterior normals n of the model, k <= K and l <= L + 2 (K - k)
        3. the coefficients are solved by the forward substitution of Theorem 1.1, and the
           symmetry of a real eta, c_l^{k,-m} = (-1)^m conj(c_l^{k,m}), is enforced

    The coefficients are saved as rows (k, l, m, Re c, Im c) to Results/stage<stage>/coefficients.npy
'''
import os
from timeit import default_timer as timer

from skfem import *

import numpy as np

# the util stuff is one derectory abstraction upper, so add ..
import sys
sys.path.append('../')

from util.Zernike import Solid_harmonic_grad
from util.Zernike import To_unit_ball
from util.Q_coefficients import Load_Q
from util.Inverse_solver import Solve_coeff
from util.Progress_bar import Progress_bar



# Define constants here (K and L at most those of the measurements and of the Q-table)
# ---------------------------------------------------------------------------------------
stage = int(sys.argv[1]) if len(sys.argv) > 1 else 1   # 1: the enclosing ball, 2: the zoom ball

K = 10
L = 30
# ---------------------------------------------------------------------------------------



# The model duck, P1 on the boundary (the P1 dofs are the vertices). The quadrature points
# x_bnd, exterior normals n and weights dS of the boundary, and the points y_bnd mapped to
# the unit ball.
# ---------------------------------------------------------------------------------------
folder = "../shared_contents/stage{}".format(stage)

setup = np.load(folder + "/experiment_setup.npz")
center, radius = setup["center"], float(setup["radius"])

m = MeshTet.load("../mesh/duck_coarse.vtu")
fbasis = FacetBasis(m, ElementTetP1(), intorder=8)

x_bnd = fbasis.global_coordinates().value
y_bnd = To_unit_ball(x_bnd, center, radius)
n     = fbasis.normals.value
dS    = fbasis.dx

# the electrodes are the boundary vertices, in the same order as in design_currents.py
nodes = np.unique( m.facets[:, m.boundary_facets()] )
# ---------------------------------------------------------------------------------------



# 1. The voltage change on the boundary
# ---------------------------------------------------------------------------------------
measurements = np.load(folder + "/measurements.npz")

left = np.zeros( (K + 1,) + dS.shape )

for k in range(K + 1):

    v = measurements["V"][k] - measurements["V0"][k]

    # P1 interpolation (only the boundary vertices matter, the interior values are zeros)
    vec = np.zeros(fbasis.N)
    vec[nodes] = v

    v_bnd = fbasis.interpolate(vec).value

    # The ND map gives zero mean voltages (this also removes the unknown constant), and the
    # factor rho^{-3} of the data
    v_bnd = v_bnd - np.sum(v_bnd * dS) / np.sum(dS)

    left[k] = v_bnd * dS / radius ** 3
# ---------------------------------------------------------------------------------------



start = timer()
# 2. The data: loop over the measurement patterns Y_{l'}^m = n . grad(h_{l'}^m)(y) / l',
#    l' = l + k + 1, and every pattern is used for all levels k at once
# ---------------------------------------------------------------------------------------
data = {}

for lp in range(1, L + 2 * K + 2):

    for mm in range(-(lp - 1), lp):

        # the levels k that use this pattern (with l = lp - k - 1 and |m| <= l)
        ks = [

             k for k in range(K + 1)

             if abs(mm) <= lp - k - 1 <= L + 2 * (K - k)

             ]

        if len(ks) == 0:
            continue

        Y_hat = np.sum( n * Solid_harmonic_grad(lp, mm, *y_bnd), axis=0 ) / lp
        values = np.einsum('kep,ep->k', left, np.conjugate(Y_hat))

        for k in ks:
            data[(k, lp - k - 1, mm)] = values[k]

    Progress_bar(lp, L + 2 * K + 1, "Data")
# ---------------------------------------------------------------------------------------
end = timer()
print("Data --done in {:.3f} s".format(end - start))



# 3. Solve coeff and save
# ---------------------------------------------------------------------------------------
c = Solve_coeff(data, Load_Q("../util/Q_table.npz"), K, L)

# eta is real, so c_l^{k,-m} = (-1)^m conj(c_l^{k,m}): the average of the two removes the
# part of the error that violates this symmetry
c = { (k, l, mm): ( v + (-1) ** mm * np.conjugate(c[(k, l, -mm)]) ) / 2 for (k, l, mm), v in c.items() }

C = np.array([ [k, l, mm, v.real, v.imag] for (k, l, mm), v in c.items() ])

results = "Results/stage{}".format(stage)
os.makedirs(results, exist_ok=True)

print("Saving the coefficients with dimensions: {} as {}/coefficients.npy".format(C.shape, results))
np.save(results + "/coefficients", C)
# ---------------------------------------------------------------------------------------
