'''

    This file contains finite element tools for the curved (quadratic) boundary of a
    tetrahedral mesh (MeshTet2), which scikit-fem's FacetBasis does not support yet. They
    are used on the experiment side (the true duck). The functions work also for linear
    meshes (MeshTet1), where they give the usual flat facets and normals.

        Probes              : matrix that evaluates a FE function at reference points
        Boundary_quadrature : quadrature points, exterior normals and weights on the boundary
        Locate              : the elements and reference points of points on the boundary
        Normals             : the exterior normals of the boundary at points on the boundary

    Everything is computed in the reference tetrahedron and mapped with the (isoparametric)
    mapping F of the mesh: the boundary points are x = F(X) for reference points X on a face
    of the reference tetrahedron, and the normals and surface elements follow from Nanson's
    formula n dS = det(J) J^{-T} N dS_ref, where J = DF(X) is the Jacobian of the mapping and
    N the normal of the reference face.

    This set of functions requires the followin external libraries: numpy, scipy, skfem
'''
import numpy as np
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree
from skfem.refdom import RefTri
from skfem.quadrature import get_quadrature



# The reference tetrahedron: vertices, and the vertices of the face opposite to vertex j
# ---------------------------------------------------------------------------------------
V_ref = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
faces = np.array([[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]])

# the outward normals of the faces (cross product of the face edges)
N_faces = np.array([[1.0, 1.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
# ---------------------------------------------------------------------------------------



def Probes(basis, X: list, cells: list):

    # Matrix (rows: cells x points) that evaluates a FE function at the reference points
    # X (3, cells, points) of the elements cells, i.e., (P @ u)[row] = sum_i u[dof_i] phi_i(X)
    # over the local basis functions phi_i of the element (as basis.probes in scikit-fem, but
    # with known elements and reference points)
    # ---------------------------------------------------------------------------------------
    phis = [ basis.elem.gbasis(basis.mapping, X, i, tind=cells)[0] for i in range(basis.Nbfun) ]

    rows = np.arange(X.shape[1] * X.shape[2]).reshape(X.shape[1 :])
    cols = basis.element_dofs[:, cells]

    return coo_matrix(

           ( np.array(phis).flatten(),

             ( np.tile(rows.flatten(), basis.Nbfun),

               np.repeat(cols, X.shape[2], axis=1).flatten() ) ),

           shape=(rows.size, basis.N)

           ).tocsr()
    # ---------------------------------------------------------------------------------------



def Physical_normals(basis, X: list, cells: list, N_ref: list) -> tuple:

    # Nanson's formula: det(J) J^{-T} N_ref at the reference points X (3, cells, points). The
    # direction is the exterior unit normal and the length is the area scaling of the face
    # (N_ref has the length of the cross product of the face edges, so that the weights of
    # the quadrature of the reference triangle can be used directly)
    # ---------------------------------------------------------------------------------------
    J   = np.moveaxis( basis.mapping.DF(X, tind=cells), [0, 1], [-2, -1] )
    cof = np.linalg.det(J)[..., None, None] * np.swapaxes( np.linalg.inv(J), -1, -2 )

    N = np.moveaxis( np.einsum('cpij,cj->cpi', cof, N_ref), -1, 0 )
    scale = np.linalg.norm(N, axis=0)

    return N / scale, scale
    # ---------------------------------------------------------------------------------------



def Boundary_faces(mesh) -> tuple:

    # The boundary facets, their elements, and the outward normals of the reference faces
    # (cross product of the face edges, with the area of the face parameter domain)
    # ---------------------------------------------------------------------------------------
    bf    = mesh.boundary_facets()
    cells = mesh.f2t[0, bf]

    # the local vertex j (of the element) that is not on the facet, i.e., the facet is the
    # face opposite to the vertex j in the reference tetrahedron
    on_facet = ( mesh.t[:, cells][:, None, :] == mesh.facets[:, bf][None, :, :] ).any(axis=1)
    j = np.argmin(on_facet, axis=0)

    A, B, C = ( V_ref[faces[j, i]] for i in range(3) )
    N_ref = np.cross(B - A, C - A)

    # orient outwards (away from the vertex j)
    flip = np.sum( N_ref * (A - V_ref[j]), axis=1 ) < 0
    B[flip], C[flip] = C[flip].copy(), B[flip].copy()
    N_ref[flip] = -N_ref[flip]

    return bf, cells, j, A, B, C, N_ref
    # ---------------------------------------------------------------------------------------



def Boundary_quadrature(basis, intorder=8) -> tuple:

    # Quadrature on the curved boundary: points x (3, facets, points), exterior normals n,
    # weights dS, and the matrix that evaluates the FE functions of basis at the points
    # ---------------------------------------------------------------------------------------
    _, cells, _, A, B, C, N_ref = Boundary_faces(basis.mesh)

    pts, w = get_quadrature(RefTri, intorder)

    # the quadrature points of the reference triangle mapped onto the faces A, B, C of the
    # reference tetrahedron, and then to the true (curved) boundary
    X = A.T[:, :, None] + (B - A).T[:, :, None] * pts[0] + (C - A).T[:, :, None] * pts[1]

    x = basis.mapping.F(X, tind=cells)
    n, scale = Physical_normals(basis, X, cells, N_ref)

    return x, n, scale * w, Probes(basis, X, cells)
    # ---------------------------------------------------------------------------------------



def Locate(basis, x: list, n_near=20, iters=20, chunk=20000) -> tuple:

    # Large sets of points in chunks (to save memory)
    # ---------------------------------------------------------------------------------------
    if x.shape[1] > chunk:

        parts = [ Locate(basis, x[:, i : i + chunk], n_near, iters, chunk) for i in range(0, x.shape[1], chunk) ]

        return tuple( np.concatenate(p, axis=(1 if p[0].ndim == 3 else 0)) for p in zip(*parts) )
    # ---------------------------------------------------------------------------------------


    # The elements and reference points of the points x (3, points) on (or very close to) the
    # boundary: Newton iteration for x = F(X) in the elements of the n_near closest boundary
    # facets, and the element where X is the most inside is chosen. (scikit-fem's
    # element_finder is not used, since it fails for points slightly outside the mesh and it
    # then searches all elements at once, which needs too much memory.)
    # ---------------------------------------------------------------------------------------
    mesh = basis.mesh
    bf, cells, j_face, _, _, _, _ = Boundary_faces(mesh)

    centers = mesh.p[:, mesh.facets[:, bf]].mean(axis=1)
    _, near = cKDTree(centers.T).query(x.T, n_near)

    # the candidates: the elements of the closest boundary facets, and their boundary faces
    tind = cells[near].flatten()
    face = j_face[near].flatten()
    xx   = np.repeat(x, n_near, axis=1)[:, :, None]

    X = np.full(xx.shape, 0.25)

    for _ in range(iters):
        X = X + np.einsum('ijkl,jkl->ikl', basis.mapping.invDF(X, tind), xx - basis.mapping.F(X, tind))

    # barycentric coordinates, and the most inside candidates (the smallest barycentric
    # coordinate is ~0 for the right element, and clearly negative for the others)
    lam    = np.concatenate([ 1 - X.sum(axis=0, keepdims=True), X ])[:, :, 0]
    inside = lam.min(axis=0).reshape(-1, n_near)
    best   = inside >= inside.max(axis=1, keepdims=True) - 1e-12

    # The face is the boundary face of the candidate facet (not just the smallest barycentric
    # coordinate, which can be an interior face for points slightly inside the mesh). If the
    # element has two boundary faces, the one closest to the point is chosen.
    to_face = lam[face, np.arange(len(face))].reshape(-1, n_near)
    to_face[~best] = np.inf

    idx  = np.arange(x.shape[1])
    pick = idx * n_near + np.argmin(to_face, axis=1)

    return tind[pick], X[:, pick], N_faces[face[pick]]
    # ---------------------------------------------------------------------------------------



def Normals(basis, x: list) -> list:

    # The exterior normals of the curved boundary at the points x (3, points)
    # ---------------------------------------------------------------------------------------
    cells, X, N_ref = Locate(basis, x)
    n, _ = Physical_normals(basis, X, cells, N_ref)

    return n[:, :, 0]
    # ---------------------------------------------------------------------------------------



#--------------------------------------------------------------------------------------------
if __name__ == "__main__":
    print("WARNING: No main() in Curved_boundary.py!")
#--------------------------------------------------------------------------------------------
