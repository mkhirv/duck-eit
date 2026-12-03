'''

    This file plots the figure of a stage of the numerical example: the slice of the
    reconstruction ball B_rho(x_c) of the stage at the mirror plane y = 0 of the duck (x to the
    right, z up), with the outline of the duck.

        top row     : eta and the projections omega_K = sum_{k <= K} Re(eta_k o T^{-1})
        bottom row  : the duck in the reconstruction ball (transparent sphere) with the slice
                      plane marked in black, and the reconstructions from the data
                      (Results/stage<stage>/coefficients.npy)

    The projections and the reconstructions use the truncation l <= l_trunc[k], and the
    reconstructions use the colorbars of the projections. The figure is saved to
    Figures/stage<stage>/slice.png
'''
import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from scipy.spatial import cKDTree
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from skfem import MeshTet

# the util stuff and the perturbation (for the true eta) are one derectory abstraction away,
# so add ..
import sys
sys.path.append('../')
sys.path.append('../measurement/')

from util.Zernike import Zernike_series, To_unit_ball
from util.Slice_tools import Boundary_triangles, Duck_outline, Inside
from perturbation import eta



# Define constants here
# ---------------------------------------------------------------------------------------
stage   = int(sys.argv[1]) if len(sys.argv) > 1 else 1   # 1: the enclosing ball, 2: the zoom ball
K_plot  = [0, 2, 4]             # the levels K shown in the figure

# the truncation l <= l_trunc[k] for both stages, and the elevation and azimuth of the duck
l_trunc = {1: [20, 18, 14, 8, 4], 2: [10, 10, 8, 6, 4]}[stage]
view    = (20, -60)

N = 300                         # resolution of the slice
save_fig = True
# ---------------------------------------------------------------------------------------



# Read coefficients as dictionaries {(k, l, m): c}
# ---------------------------------------------------------------------------------------
def Load_coeff(file_name) -> dict:

    C = np.load(file_name)

    return { (int(k), int(l), int(m)): re + 1j * im for k, l, m, re, im in C }
# ---------------------------------------------------------------------------------------



# The ball of the stage
# ---------------------------------------------------------------------------------------
setup = np.load("../shared_contents/stage{}/experiment_setup.npz".format(stage))
center, radius = setup["center"], float(setup["radius"])
# ---------------------------------------------------------------------------------------



# The slice y = 0 of the ball, the outline, and the true eta (zero outside the duck)
# ---------------------------------------------------------------------------------------
mesh     = MeshTet.load("../mesh/duck_fine.vtu")
segments, _ = Duck_outline(mesh)

X, Z = np.meshgrid(np.linspace(center[0] - radius, center[0] + radius, N),
                   np.linspace(center[2] - radius, center[2] + radius, N))
Y    = np.zeros(X.shape)

y    = To_unit_ball(np.array([X, Y, Z]), center, radius)
disc = np.sum(y**2, axis=0) <= 1
eta0 = np.where( Inside(segments, X, Z), eta(X, Y, Z), 0 )

c_eta = Load_coeff("../shared_contents/stage{}/C_eta.npy".format(stage))
c_rec = Load_coeff("Results/stage{}/coefficients.npy".format(stage))
# ---------------------------------------------------------------------------------------



# The circle where a ball (center, radius) meets the plane y = 0
# ---------------------------------------------------------------------------------------
def Ball_circle(center, radius, **kwargs):

    return plt.Circle((center[0], center[2]), np.sqrt(radius**2 - center[1]**2), fill=False, **kwargs)
# ---------------------------------------------------------------------------------------



# Plot a slice: the values in the disc, the circle of the ball and the duck outline
# ---------------------------------------------------------------------------------------
def Slice_plot(ax, values, title, levels=100):

    # levels: the number of levels, or the levels of the reference (values outside are clipped)
    extend = 'neither' if np.isscalar(levels) else 'both'
    image = ax.contourf(X, Z, np.where(disc, values, np.nan), levels, cmap='seismic', extend=extend)

    ax.add_collection( LineCollection(segments, colors='gold', linewidths=1.5) )
    ax.add_patch( Ball_circle(center, radius, color='k', linewidth=0.8) )

    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[2] - radius, center[2] + radius)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title(title, fontsize=14, y=-0.15)

    cbar = plt.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.locator_params(nbins=5)

    return image.levels
# ---------------------------------------------------------------------------------------



# The figure
# ---------------------------------------------------------------------------------------
n_col = len(K_plot) + 1
fig = plt.figure(figsize=(4 * n_col, 7.5))

# eta
Slice_plot(fig.add_subplot(2, n_col, 1), eta0, r"$\eta$")

# the light: from the upper left, as seen from the view direction v
v = np.array([ np.cos(np.radians(view[0])) * np.cos(np.radians(view[1])),
               np.cos(np.radians(view[0])) * np.sin(np.radians(view[1])),
               np.sin(np.radians(view[0])) ])
light = v + np.array([0, 0, 1.6]) - 1.4 * np.cross([0, 0, 1], v)
light = light / np.linalg.norm(light)
half  = (light + v) / np.linalg.norm(light + v)

# the duck (boundary triangles oriented outwards) in the ball (a transparent sphere), zoomed
# to the ball. The duck is cut at the sphere: the triangles with a vertex inside the ball
# are drawn, and their vertices outside are projected onto the sphere. Only the triangles
# facing the viewer are drawn (the duck is opaque, the transparency is mimicked by fading
# the colors towards the background, since transparent fine meshes show their edges).
tri, n_tri = Boundary_triangles(mesh)
lims = [ (c - radius, c + radius) for c in center ]

ax = fig.add_subplot(2, n_col, n_col + 1, projection='3d')

r = np.linalg.norm(mesh.p - center[:, None], axis=0)
points = center[:, None] + (mesh.p - center[:, None]) * np.minimum(1, radius / r)

keep = (r <= radius)[tri].any(axis=1) & (v @ n_tri > 0)
tri_cut, n_cut = tri[keep], n_tri[:, keep]

ochre = np.array([0.93, 0.76, 0.36])
fade  = 0.2                     # the transparency of the duck, mimicked by fading to the background

# artificial shading: soft diffuse light (wrapped around the terminator) and a small highlight
diffuse  = np.clip( (light @ n_cut + 0.4) / 1.4, 0, 1 )
specular = np.clip( half @ n_cut, 0, 1 ) ** 30

colors = np.zeros((len(tri_cut), 4))
colors[:, :3] = np.clip( ochre * (0.55 + 0.45 * diffuse)[:, None] + 0.35 * specular[:, None], 0, 1 )
colors[:, :3] = (1 - fade) * colors[:, :3] + fade
colors[:, 3]  = 1

duck = ax.plot_trisurf(*points, triangles=tri_cut, linewidth=0, shade=False, antialiased=False)
duck.set_facecolor(colors)

# the sphere: shaded as the duck, and the opacity grows towards the silhouette (n . v = 0),
# which gives the ball its depth
theta, phi = np.meshgrid(np.linspace(0, np.pi, 120), np.linspace(0, 2 * np.pi, 240))
sphere = [ center[0] + radius * np.sin(theta) * np.cos(phi),
           center[1] + radius * np.sin(theta) * np.sin(phi),
           center[2] + radius * np.cos(theta) ]

normal   = np.array(sphere) - np.reshape(center, (3, 1, 1))
diffuse  = np.clip( np.einsum('i,ijk->jk', light, normal) / radius, 0, 1 )
specular = np.clip( np.einsum('i,ijk->jk', half, normal) / radius, 0, 1 ) ** 20
rim      = 1 - np.abs( np.einsum('i,ijk->jk', v, normal) / radius )

colors = np.zeros(theta.shape + (4,))
colors[..., :3] = np.clip( np.array([0.27, 0.51, 0.71]) * (0.35 + 0.65 * diffuse)[..., None] + 0.6 * specular[..., None], 0, 1 )
colors[..., 3]  = np.clip( 0.06 + 0.1 * (1 - diffuse) + 0.45 * rim**3 + 0.35 * specular, 0, 1 )

# the cap of the cut: the part of the front of the sphere inside the duck gets the color of
# the duck (a point is inside, if it is behind the nearest boundary triangle)
centroids = mesh.p[:, tri].mean(axis=2)
x_sphere   = np.reshape(sphere, (3, -1))
_, nearest = cKDTree(centroids.T).query(x_sphere.T)
inside = np.einsum('ij,ij->j', x_sphere - centroids[:, nearest], n_tri[:, nearest]) < 0
inside = inside.reshape(theta.shape) & (np.einsum('i,ijk->jk', v, normal) > 0)

quads  = inside[:-1, :-1] | inside[1:, :-1] | inside[:-1, 1:] | inside[1:, 1:]
colors[:-1, :-1][quads, 3] = 0

ax.plot_surface(*sphere, facecolors=colors, linewidth=0, shade=False, rstride=1, cstride=1)

if quads.any():
    i, j = np.nonzero(quads)
    corners = np.stack([ np.array(sphere)[:, i + di, j + dj].T for di, dj in [(0, 0), (1, 0), (1, 1), (0, 1)] ], axis=1)
    cap = (1 - fade) * ochre * (0.55 + 0.45 * diffuse[i, j])[:, None] + fade
    ax.add_collection3d( Poly3DCollection(corners, facecolors=cap, linewidths=0, antialiased=False) )

ax.view_init(*view)

# the slice plane y = 0 is marked by its lines on the floor and on the back wall (the wall
# x = const that is drawn is the one farther from the viewer)
x_wall = lims[0][0] if np.cos(np.radians(view[1])) > 0 else lims[0][1]
ax.plot(lims[0], [0, 0], [lims[2][0]] * 2, color='k', linewidth=1.2)
ax.plot([x_wall] * 2, [0, 0], lims[2], color='k', linewidth=1.2)
ax.set_box_aspect((1, 1, 1))

ax.set_xlim(*lims[0])
ax.set_ylim(*lims[1])
ax.set_zlim(*lims[2])
ax.locator_params(nbins=3)
ax.set_xlabel(r"$x$", fontsize=14)
ax.set_ylabel(r"$y$", fontsize=14)
ax.set_zlabel(r"$z$", fontsize=14)

# projections and reconstructions (the reconstruction uses the colorbar of the projection)
for i, K in enumerate(K_plot):

    omega = Zernike_series(c_eta, l_trunc[0 : K + 1], *y).real
    levels = Slice_plot(fig.add_subplot(2, n_col, i + 2), omega, r"$\omega_{}$".format(K))

    omega = Zernike_series(c_rec, l_trunc[0 : K + 1], *y).real
    Slice_plot(fig.add_subplot(2, n_col, n_col + i + 2), omega, r"$\widetilde{{\omega}}_{}$".format(K), levels)

plt.tight_layout()

if save_fig:
    figures = "Figures/stage{}".format(stage)
    os.makedirs(figures, exist_ok=True)
    plt.savefig(figures + "/slice.png", bbox_inches='tight', dpi=200)

plt.show()
# ---------------------------------------------------------------------------------------
