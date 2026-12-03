'''

    This file designs the experiment in the model of the duck (the coarse linear mesh
    duck_coarse), i.e., what the experimenter knows:

        - the reconstruction ball B_rho(x_c) depends on the variable stage:

                1 : the enclosing ball, i.e., the unit ball (the duck is normalized to it)
                2 : the zoom ball Results/zoom_ball.npz, estimated by zoom_ball.py from the
                    reconstruction of the stage 1

        - the electrodes are the boundary vertices of the model
        - the current density is the embedded pattern p_{k+1} = n . grad(U_{k+1}^0) of the
          ball, k <= K, with the exterior normals n of the model, and the electrode e drives
          the total current

                I_e = int p_{k+1} phi_e dS,

          where phi_e is the P1 hat function of the electrode on the boundary of the model.
          Since the hat functions sum to one, the total current is split between the
          electrodes without loss, and the currents sum to zero.

    Only numbers are passed to the measurement, as arrays in
    ../shared_contents/stage<stage>/experiment_setup.npz:

        electrodes : the electrode positions (3, electrodes)
        currents   : the total currents of the electrodes (K + 1, electrodes)
        center     : the center x_c of the ball (3,) (only for the reference coefficients)
        radius     : the radius rho of the ball
'''
import os

from skfem import *

import numpy as np

# the util stuff is one derectory abstraction upper, so add ..
import sys
sys.path.append('../')

from util.Currents import Current



# Define constants here (K at most that of the Q-table)
# ---------------------------------------------------------------------------------------
stage = int(sys.argv[1]) if len(sys.argv) > 1 else 1   # 1: the enclosing ball, 2: the zoom ball
K = 10
# ---------------------------------------------------------------------------------------



# The reconstruction ball
# ---------------------------------------------------------------------------------------
if stage == 1:
    center, radius = np.zeros(3), 1.0

elif stage == 2:
    ball = np.load("Results/zoom_ball.npz")
    center, radius = ball["center"], float(ball["radius"])

print("Stage {}: the ball with center {} and radius {:.4f}".format(stage, center, radius))
# ---------------------------------------------------------------------------------------



# The total currents: the load vector of the current density with P1 on the boundary
# (the quadrature is exact, since the current density is a polynomial of degree k)
# ---------------------------------------------------------------------------------------
@LinearForm
def current(v, w):
    return Current(w.k, w.x, w.n, center, radius) * v
# ---------------------------------------------------------------------------------------



# The model duck: the electrodes are the boundary vertices (in the same order as in
# reconstruct.py)
# ---------------------------------------------------------------------------------------
m = MeshTet.load("../mesh/duck_coarse.vtu")
fbasis = FacetBasis(m, ElementTetP1(), intorder=K + 1)

nodes = np.unique( m.facets[:, m.boundary_facets()] )
electrodes = m.p[:, nodes]

currents = np.array([ asm(current, fbasis, k=k)[nodes] for k in range(K + 1) ])
# ---------------------------------------------------------------------------------------



# Save
# ---------------------------------------------------------------------------------------
folder = "../shared_contents/stage{}".format(stage)
os.makedirs(folder, exist_ok=True)

print("Saving the currents with dimensions: {} as {}/experiment_setup.npz".format(currents.shape, folder))
np.savez(folder + "/experiment_setup.npz", electrodes=electrodes, currents=currents, center=center, radius=radius)
# ---------------------------------------------------------------------------------------
