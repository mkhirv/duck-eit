'''

    This file builds the rubber duck domain and its tetrahedral meshes. The duck is a union
    of ellipsoids (body, head, beak, tail), it faces the positive x-direction, z points up,
    and it is mirror symmetric with respect to the xz-plane.

    Two meshes of the same duck are made (to avoid the inverse crime):

        duck_fine   : the true duck, where the data is simulated. The mesh is quadratic
                      (10-node tetrahedra), i.e., its boundary is curved and follows the
                      smooth surface of the duck as accurately as possible
        duck_coarse : the model of the duck, where the data is measured and inverted. The
                      mesh is linear (4-node tetrahedra), i.e., a standard FEM mesh

    The boundary nodes of both meshes lie on the same smooth surface. Both meshes are
    normalized with the same mapping as in Section 6 of the paper: the smallest enclosing ball of (the
    nodes of) the duck is the unit ball.

    This is a one-off preprocessing script, and it requires the following external
    libraries: gmsh, meshio (and numpy, scipy). The final code only reads the .vtu files.
'''
import gmsh
import meshio
import numpy as np
from scipy.optimize import minimize



# Define constants here (mesh size relative to the duck body of length 2, element order)
# ---------------------------------------------------------------------------------------
meshes = {"duck_fine": (0.03, 2), "duck_coarse": (0.06, 1)}
# ---------------------------------------------------------------------------------------



# Ellipsoids as (center, semi-axes)
# ---------------------------------------------------------------------------------------
parts = [

        ((0.00, 0.0, 0.00), (1.00, 0.75, 0.60)),        # body

        ((0.55, 0.0, 0.75), (0.45, 0.42, 0.42)),        # head

        ((1.00, 0.0, 0.70), (0.28, 0.18, 0.08)),        # beak

        ((-0.85, 0.0, 0.30), (0.30, 0.25, 0.20)),       # tail

        ]
# ---------------------------------------------------------------------------------------



def Mesh_duck(mesh_size: float, order: int) -> tuple:

    # Build the geometry with gmsh (OpenCASCADE kernel)
    # ---------------------------------------------------------------------------------------
    gmsh.initialize()
    gmsh.option.setNumber("General.Verbosity", 2)
    gmsh.model.add("duck")

    tags = []

    for c, a in parts:

        tag = gmsh.model.occ.addSphere(c[0], c[1], c[2], 1.0)
        gmsh.model.occ.dilate([(3, tag)], c[0], c[1], c[2], a[0], a[1], a[2])
        tags.append((3, tag))

    gmsh.model.occ.fuse(tags[0 : 1], tags[1 :])
    gmsh.model.occ.synchronize()
    # ---------------------------------------------------------------------------------------


    # Tetrahedral mesh
    # ---------------------------------------------------------------------------------------
    gmsh.option.setNumber("Mesh.MeshSizeMax", mesh_size)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 20)
    gmsh.model.mesh.generate(3)
    gmsh.model.mesh.optimize("Netgen")

    # quadratic elements, optimized to avoid inverted curved elements
    if order == 2:
        gmsh.model.mesh.setOrder(2)
        gmsh.option.setNumber("Mesh.HighOrderOptimize", 2)
        gmsh.model.mesh.optimize("HighOrder")

    node_tags, nodes, _ = gmsh.model.mesh.getNodes()
    nodes = nodes.reshape(-1, 3)

    _, _, tet_nodes = gmsh.model.mesh.getElements(3)
    tet_nodes = tet_nodes[0].astype(int)

    gmsh.finalize()
    # ---------------------------------------------------------------------------------------


    # Keep only the nodes of the tetrahedra (0-based numbering), and for quadratic elements
    # change the node order of the edges from gmsh to vtk (the last two are swapped)
    # ---------------------------------------------------------------------------------------
    used, tets = np.unique(tet_nodes, return_inverse=True)

    sort = np.argsort(node_tags)
    nodes = nodes[ sort[ np.searchsorted(node_tags, used, sorter=sort) ] ]

    if order == 2:
        return nodes, tets.reshape(-1, 10)[:, [0, 1, 2, 3, 4, 5, 6, 7, 9, 8]]

    return nodes, tets.reshape(-1, 4)
    # ---------------------------------------------------------------------------------------



# Mesh the duck with every mesh size
# ---------------------------------------------------------------------------------------
duck = { name: Mesh_duck(size, order) for name, (size, order) in meshes.items() }
# ---------------------------------------------------------------------------------------



# Normalize to the unit ball: the smallest enclosing ball of the nodes of the true duck
# (duck_fine) defines the mapping, and the model is mapped with the same mapping. Thus a
# change in the model does not move the true duck. The nodes of the model lie on the same
# smooth surface, so the model is in the closed unit ball up to ~1e-6.
# ---------------------------------------------------------------------------------------
true_nodes = duck["duck_fine"][0]

radius = lambda c: np.max( np.linalg.norm(true_nodes - c, axis=1) )

res = minimize(radius, true_nodes.mean(axis=0), method='Nelder-Mead',
               options={'xatol': 1e-12, 'fatol': 1e-12, 'maxiter': 10000})

center = res.x
center[1] = 0.0                                         # keep the symmetry plane exact

rho = radius(center)

print("Head center in the unit ball:", (np.array(parts[1][0]) - center) / rho)
print("Head radius in the unit ball:", np.array(parts[1][1]) / rho)
# ---------------------------------------------------------------------------------------



# Save (.vtu for the code, and .msh for gmsh viewing)
# ---------------------------------------------------------------------------------------
for name, (nodes, tets) in duck.items():

    nodes = (nodes - center) / rho
    nodes[np.abs(nodes[:, 1]) < 1e-12, 1] = 0.0         # the seam nodes exactly on y = 0

    r = np.linalg.norm(nodes, axis=1)
    print("{}: nodes: {}, tetrahedra: {}, max |x|: {:.16f}".format(name, len(nodes), len(tets), r.max()))

    cells = [("tetra10" if tets.shape[1] == 10 else "tetra", tets)]

    meshio.write(name + ".vtu", meshio.Mesh(nodes, cells))
    meshio.write(name + ".msh", meshio.Mesh(nodes, cells), file_format="gmsh22", binary=False)
# ---------------------------------------------------------------------------------------
