'''

    This file calculates the Zernike coefficients of eta_T = eta_0 o T, i.e., of the zero
    extension of eta seen in the reconstruction ball B_rho(x_c) of the stage (read from
    ../shared_contents/stage<stage>/experiment_setup.npz) and mapped to the unit ball,

        c_l^{k,m} = int_B eta_T conj(psi_l^{k,m}) dy
                  = rho^{-3} int_{Omega and B_rho(x_c)} eta conj(psi_l^{k,m} o T^{-1}) dx,

    for k <= K and l <= L + 2 (K - k), i.e., the same coefficients as the inversion gives.
    The quadrature is done only in the elements where eta is nonzero. The coefficients are
    saved as rows (k, l, m, Re c, Im c) to ../shared_contents/stage<stage>/C_eta.npy. They
    are the reference for the reconstruction, which does not know eta.
'''
from timeit import default_timer as timer

from skfem import *
from scipy.special import eval_jacobi

import numpy as np

# the util stuff is one derectory abstraction upper, so add ..
import sys
sys.path.append('../')

from util.Zernike import Solid_harmonic, To_unit_ball
from util.Progress_bar import Progress_bar

from perturbation import eta



# Define constants here
# ---------------------------------------------------------------------------------------
stage = int(sys.argv[1]) if len(sys.argv) > 1 else 1   # the ball of the stage 1 (enclosing ball) or 2 (zoom ball)

K = 10
L = 30

folder = "../shared_contents/stage{}".format(stage)
# ---------------------------------------------------------------------------------------



# Mesh and quadrature in the elements where eta is nonzero, and the quadrature points y
# mapped to the unit ball (eta_T is zero outside the unit ball)
# ---------------------------------------------------------------------------------------
setup = np.load(folder + "/experiment_setup.npz")
center, radius = setup["center"], float(setup["radius"])

m = MeshTet.load("../mesh/duck_fine.vtu")

x = Basis(m, ElementTetP1(), intorder=6).global_coordinates().value
support = np.nonzero( (eta(*x) != 0).any(axis=1) )[0]

basis = Basis(m, ElementTetP1(), intorder=6, elements=support)

x  = basis.global_coordinates().value
y  = To_unit_ball(x, center, radius)
r2 = np.sum(y**2, axis=0)

eta_dx = np.where(r2 <= 1, eta(*x), 0) * basis.dx / radius ** 3

print("Stage {}: the ball with center {} and radius {:.4f}, {} elements in the support of eta".format(stage, center, radius, len(support)))
# ---------------------------------------------------------------------------------------



start = timer()
# psi_l^{k,m} = sqrt(2l + 4k + 3) P_k^{(0, l + 1/2)}(2r^2 - 1) h_l^m, loop over (l, m)
# ---------------------------------------------------------------------------------------
C_eta = []

for l in range(L + 2 * K + 1):

    ks = [ k for k in range(K + 1) if l <= L + 2 * (K - k) ]

    # eta times the radial part, for every k
    radial = np.array([

             np.sqrt(2 * l + 4 * k + 3) * eval_jacobi(k, 0, l + 0.5, 2 * r2 - 1) * eta_dx

             for k in ks

             ])

    for mm in range(-l, l + 1):

        values = np.einsum('kep,ep->k', radial, np.conjugate(Solid_harmonic(l, mm, *y)))

        for k, c in zip(ks, values):
            C_eta.append([k, l, mm, c.real, c.imag])

    Progress_bar(l + 1, L + 2 * K + 1, "Zernike moments")

C_eta = np.array(C_eta)
# ---------------------------------------------------------------------------------------
end = timer()
print("Zernike moments --done in {:.3f} s".format(end - start))



# Save
# ---------------------------------------------------------------------------------------
print("Saving the coefficients with dimensions: {} as {}/C_eta.npy".format(C_eta.shape, folder))
np.save(folder + "/C_eta", C_eta)
# ---------------------------------------------------------------------------------------
