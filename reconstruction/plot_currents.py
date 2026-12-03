'''

    This file plots the input current densities on the slice y = 0 (the mirror plane of the
    duck), going around the surface counterclockwise in the (x, z)-plane, starting from the
    largest x. The horizontal axis is the normalized arclength t in [0, 1).

        top     : the ball current p_{k+1} = Y_{k+1}^0 on the unit circle (t = alpha / 2 pi)
        bottom  : the designed duck current, i.e., the embedded pattern p_{k+1} of the ball
                  of the stage, as it is applied: every point gets the mean current density
                  I_e / int phi_e dS of the closest electrode e (I_e from
                  ../shared_contents/stage<stage>/experiment_setup.npz)

    The duck is the outline of the model of the duck (duck_coarse), and t is the arclength
    along this outline. The figures are saved to Figures/stage<stage>/currents/
'''
import os

import numpy as np
import matplotlib.pyplot as plt

from skfem import MeshTet, FacetBasis, ElementTetP1, LinearForm, asm
from scipy.spatial import cKDTree

# the util stuff is one derectory abstraction upper, so add ..
import sys
sys.path.append('../')

from util.Zernike import Solid_harmonic
from util.Slice_tools import Duck_outline, Outline_path



# Define constants here
# ---------------------------------------------------------------------------------------
stage  = int(sys.argv[1]) if len(sys.argv) > 1 else 1   # 1: the enclosing ball, 2: the zoom ball
k_plot = [0, 1, 2, 3, 4]                # the currents p_{k+1}, one figure for each
save_fig = True
# ---------------------------------------------------------------------------------------



# The ball: the unit circle, alpha counterclockwise from the positive x-axis
# ---------------------------------------------------------------------------------------
t_ball = np.linspace(0, 1, 1000)
alpha  = 2 * np.pi * t_ball

x_ball = np.array([ np.cos(alpha), np.zeros(alpha.shape), np.sin(alpha) ])
# ---------------------------------------------------------------------------------------



# The duck: the outline at y = 0 as a path, n_sub points on every segment from its start
# (the point shared with the previous segment) to its end, and their normalized arclength
# ---------------------------------------------------------------------------------------
n_sub = 20

mesh = MeshTet.load("../mesh/duck_coarse.vtu")
segments, _ = Duck_outline(mesh)
order, _ = Outline_path(segments)

path = segments[order]
following = np.roll(path, -1, axis=0)

shared = np.isclose(path[:, 1], following[:, 0]).all(axis=1) | np.isclose(path[:, 1], following[:, 1]).all(axis=1)
start  = np.where(shared[:, None], path[:, 0], path[:, 1])
end    = np.where(shared[:, None], path[:, 1], path[:, 0])

s_sub  = np.linspace(0, 1, n_sub, endpoint=False)
points = (start[:, None, :] + s_sub[None, :, None] * (end - start)[:, None, :]).reshape(-1, 2)

length = np.linalg.norm(end - start, axis=1)
t_duck = ( (np.cumsum(length) - length)[:, None] + s_sub[None, :] * length[:, None] ).flatten() / np.sum(length)

# the mean current densities of the electrodes, and the closest electrode of every point
setup = np.load("../shared_contents/stage{}/experiment_setup.npz".format(stage))

hat = asm( LinearForm(lambda v, w: v), FacetBasis(mesh, ElementTetP1()) )
density = setup["currents"] / hat[ np.unique( mesh.facets[:, mesh.boundary_facets()] ) ]

x_duck = np.array([ points[:, 0], np.zeros(len(points)), points[:, 1] ])
_, closest = cKDTree(setup["electrodes"].T).query(x_duck.T)
# ---------------------------------------------------------------------------------------



# The figures
# ---------------------------------------------------------------------------------------
figures = "Figures/stage{}/currents".format(stage)
os.makedirs(figures, exist_ok=True)

for k in k_plot:

    p_ball = Solid_harmonic(k + 1, 0, *x_ball).real
    p_duck = density[k][closest]

    fig, ax = plt.subplots(2, 1, sharex=True, figsize=(6, 4.5))

    ax[0].plot(t_ball, p_ball, 'k')
    ax[1].plot(t_duck, p_duck, 'k')

    ax[0].set_ylabel(r"$p_{}$".format(k + 1), fontsize=14)
    ax[1].set_ylabel(r"$\hat{{p}}_{}$".format(k + 1), fontsize=14)
    ax[1].set_xlabel(r"$t$", fontsize=14)
    ax[1].set_xlim(0, 1)

    for a in ax:
        a.axhline(0, color='gray', linewidth=0.5)
        a.locator_params(axis='y', nbins=5)

    plt.tight_layout()

    if save_fig:
        plt.savefig("{}/current_{}.png".format(figures, k + 1), bbox_inches='tight', dpi=200)

    plt.show()
# ---------------------------------------------------------------------------------------
