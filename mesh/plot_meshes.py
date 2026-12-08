'''

    This file plots the two ducks side by side, from the same view:

        left    : the true duck (the boundary of the fine curved mesh duck_fine)
        right   : the model of the duck (the boundary triangles of the coarse linear mesh
                  duck_coarse, whose vertices are the electrodes)

    The mean lengths of the boundary edges of both meshes are printed.
'''
import numpy as np
import matplotlib.pyplot as plt

from skfem import MeshTet

# the util stuff is one derectory abstraction upper, so add ..
import sys
sys.path.append('../')

from util.Slice_tools import Boundary_triangles



# Define constants here
# ---------------------------------------------------------------------------------------
view = (20, -60)                # elevation and azimuth of the camera
save_fig = True
# ---------------------------------------------------------------------------------------



# The figure
# ---------------------------------------------------------------------------------------
fig = plt.figure(figsize=(10, 3.5))

for i, (name, edges) in enumerate([("duck_fine", 'none'), ("duck_coarse", 'k')]):

    mesh = MeshTet.load("{}.vtu".format(name))
    tri, _ = Boundary_triangles(mesh)

    # the mean length of the boundary edges (Figure 6.1)
    p = mesh.p[:, tri]
    print("{}: mean boundary edge length {:.4f}".format(name, np.mean([ np.linalg.norm(p[:, :, i] - p[:, :, (i + 1) % 3], axis=0) for i in range(3) ])))

    ax = fig.add_subplot(1, 2, i + 1, projection='3d')
    ax.plot_trisurf(*mesh.p, triangles=tri, color='gold', edgecolor=edges, linewidth=0.1)

    ax.view_init(*view)
    ax.set_box_aspect( np.ptp(mesh.p, axis=1), zoom=1.6 )
    ax.axis('off')

fig.subplots_adjust(left=0, right=1, bottom=0, top=1, wspace=0)

if save_fig:
    plt.savefig("duck_meshes.png", bbox_inches='tight', dpi=200)

plt.show()
# ---------------------------------------------------------------------------------------
