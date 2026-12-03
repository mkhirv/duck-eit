'''

    This file simulates the measurements, i.e., the experiment, in the true duck (the fine
    curved mesh duck_fine). The experiment is set up in the model of the duck by the
    reconstruction side, and read from ../shared_contents/stage<stage>/experiment_setup.npz:

        - the current patterns k <= K are given as the total currents of the "electrodes".
          Every electrode spreads its current uniformly on its patch, i.e., on the part of the
          true boundary that is closer to it than to the other electrodes (and the current
          density is corrected to zero mean, as a real current source would do)
        - the voltage is measured at the "electrodes", which lie on the smooth surface of the
          duck, i.e., on the curved boundary of the true duck

    For every current two states are measured: the background u_0 (conductivity 1) and the
    perturbed state u_0 + w (conductivity 1 + eta). The difference w is solved directly from

        (1 + eta) grad(w) = - eta grad(u_0),

    which follows by subtracting the weak forms of the two states with the same current. Thus
    the FE error of w is relative to w (not to the full potential), and the difference of the
    two saved states is w exactly.

    The voltages (up to a constant) are saved as arrays (K + 1, electrodes) to
    ../shared_contents/stage<stage>/measurements.npz:

        V0 : Lambda(1) p_{k+1}
        V  : Lambda(1 + eta) p_{k+1}
'''
# External libraries
# ---------------------------------------------------------------------------------------
import os
from timeit import default_timer as timer

from skfem import *
from skfem.helpers import dot, grad

import numpy as np
import scipy
from scipy.spatial import cKDTree

# the util stuff is one derectory abstraction upper, so add ..
import sys
sys.path.append('../')

from util.Curved_boundary import Boundary_quadrature, Locate, Probes
from util.Progress_bar import Progress_bar

from perturbation import eta
# ---------------------------------------------------------------------------------------



# Define constants here
# ---------------------------------------------------------------------------------------
stage = int(sys.argv[1]) if len(sys.argv) > 1 else 1   # the experiment of the stage 1 (enclosing ball) or 2 (zoom ball)

folder = "../shared_contents/stage{}".format(stage)
# ---------------------------------------------------------------------------------------



# Bilinear forms: conductivity 1 (background) and 1 + eta
# ---------------------------------------------------------------------------------------
@BilinearForm
def laplace(u, v, w):
    return dot( grad(u), grad(v) )


@BilinearForm
def laplace_P(u, v, w):
    return (1 + eta(*w.x)) * dot( grad(u), grad(v) )
# ---------------------------------------------------------------------------------------



# Linear form: the right hand side of (1 + eta) grad(w) = - eta grad(u_0)
# ---------------------------------------------------------------------------------------
@LinearForm
def difference_source(v, w):
    return -eta(*w.x) * dot( grad(w.u0), grad(v) )
# ---------------------------------------------------------------------------------------



# Solver for the Neumann problem A u = b: the constants are the kernel of A, so b is made
# orthogonal to them (the compatibility condition), and the CG (with Jacobi preconditioner)
# gives a solution up to a constant. The constant does not matter, since the voltages are
# normalized to zero mean in the reconstruction.
# ---------------------------------------------------------------------------------------
def Solve(A, b, k):

    diag = A.diagonal()
    precond = scipy.sparse.linalg.LinearOperator(A.shape, matvec=lambda x: x / diag)

    sol, info = scipy.sparse.linalg.cg(A, b - np.mean(b), rtol=1e-13, maxiter=20000, M=precond)

    if info != 0:
        print("\nWARNING: CG did not converge for k = {}!".format(k))

    return sol
# ---------------------------------------------------------------------------------------



# The true duck: P2 on the curved mesh, and the quadrature on the curved boundary
# (x_bnd: points, dS: weights, probe_bnd: evaluates the FE functions at the points)
# ---------------------------------------------------------------------------------------
m = MeshTet.load("../mesh/duck_fine.vtu")
basis = Basis(m, ElementTetP2(), intorder=6)

x_bnd, _, dS, probe_bnd = Boundary_quadrature(basis)
# ---------------------------------------------------------------------------------------



# The experiment setup: the patch (the closest electrode) of every boundary point of the
# true duck, the areas of the patches, and the matrix that evaluates the FE solution at the
# electrodes
# ---------------------------------------------------------------------------------------
setup = np.load(folder + "/experiment_setup.npz")
K = setup["currents"].shape[0] - 1

_, patch = cKDTree(setup["electrodes"].T).query(x_bnd.reshape(3, -1).T)
patch = patch.reshape(x_bnd.shape[1 :])

area = np.bincount(patch.flatten(), weights=dS.flatten(), minlength=setup["electrodes"].shape[1])

cells, X, _ = Locate(basis, setup["electrodes"])
probe = Probes(basis, X, cells)
# ---------------------------------------------------------------------------------------



# Print stats
# ---------------------------------------------------------------------------------------
print('{} current patterns, with {} FE dimension and {} electrodes!'.format(K + 1, basis.N, probe.shape[0]))
# ---------------------------------------------------------------------------------------



start = timer()
# Solve and measure
# ---------------------------------------------------------------------------------------
A   = asm(laplace, basis).tocsr()
A_P = asm(laplace_P, basis).tocsr()

V0 = np.zeros( (K + 1, probe.shape[0]) )
V  = np.zeros( (K + 1, probe.shape[0]) )

for k in range(K + 1):

    # The current density (total current / area of the patch) with zero mean on the true
    # boundary
    current = (setup["currents"][k] / area)[patch]
    current = current - np.sum(current * dS) / np.sum(dS)

    # The load vector b_i = int current phi_i dS (the quadrature on the curved boundary)
    b_vec = probe_bnd.T @ (current * dS).flatten()

    # The background u_0, and then the difference w
    u0 = Solve(A, b_vec, k)
    w  = Solve(A_P, asm(difference_source, basis, u0=basis.interpolate(u0)), k)

    # Measure: the voltages at the electrodes
    V0[k] = probe @ u0
    V[k]  = probe @ (u0 + w)

    Progress_bar(k + 1, K + 1, "FEM solves")
# ---------------------------------------------------------------------------------------
end = timer()
print("Solve and measure --done in {:.3f} s".format(end - start))



# Save
# ---------------------------------------------------------------------------------------

print("Saving the measurements with dimensions: {} as {}/measurements.npz".format(V.shape, folder))
np.savez(folder + "/measurements.npz", V0=V0, V=V)
# ---------------------------------------------------------------------------------------
