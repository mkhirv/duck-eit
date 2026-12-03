'''

    This file contains the helper functions for the boundary of the (linear) duck mesh: the
    oriented boundary triangles (also used in the design of the currents), and the outline of
    the duck on the slice y = 0 (the mirror plane of the duck) for the visualization.

    This set of functions requires the followin external libraries: numpy
'''
import numpy as np



def Boundary_triangles(mesh) -> tuple:

    # Boundary triangles oriented outwards, and their exterior unit normals
    # ---------------------------------------------------------------------------------------
    bf  = mesh.boundary_facets()
    tri = mesh.facets[:, bf].T

    p0, p1, p2 = (mesh.p[:, tri[:, i]] for i in range(3))
    normal = np.cross(p1 - p0, p2 - p0, axis=0)

    # flip the triangles whose normal points towards the center of their tetrahedron
    inward = np.sum( normal * (p0 - mesh.p[:, mesh.t[:, mesh.f2t[0, bf]]].mean(axis=1)), axis=0 ) < 0

    tri[inward] = tri[inward][:, ::-1]
    normal[:, inward] = -normal[:, inward]

    return tri, normal / np.linalg.norm(normal, axis=0)
    # ---------------------------------------------------------------------------------------



def Duck_outline(mesh) -> tuple:

    # Intersection of the boundary triangles with the plane y = 0: the segments in the
    # (x, z)-coordinates and the exterior normals (3D) of the corresponding triangles
    # ---------------------------------------------------------------------------------------
    tri, normal = Boundary_triangles(mesh)

    segments = []
    normals  = []

    for t, n in zip(tri, normal.T):

        # the nodes on the seam of the geometry have |y| ~ 1e-16, snap these to the plane
        p = mesh.p[:, t].copy()
        p[1, np.abs(p[1]) < 1e-12] = 0

        on = p[1] == 0

        # an edge in the plane is taken only from the triangle on the side y > 0
        if on.sum() == 2 and p[1, ~on][0] < 0:
            continue

        # the vertices in the plane and the crossings of the edges
        points = [ p[[0, 2], i] for i in range(3) if on[i] ]

        for i, j in [(0, 1), (1, 2), (2, 0)]:

            if p[1, i] * p[1, j] < 0:

                a = p[1, i] / (p[1, i] - p[1, j])
                points.append( (1 - a) * p[[0, 2], i] + a * p[[0, 2], j] )

        if len(points) == 2:
            segments.append(points)
            normals.append(n)

    return np.array(segments), np.array(normals)
    # ---------------------------------------------------------------------------------------



def Outline_path(segments) -> tuple:

    # Order the segments into a closed path, counterclockwise in the (x, z)-plane and
    # starting from the largest x. Returns the order and the normalized arclength t in [0, 1)
    # at the midpoints of the segments
    # ---------------------------------------------------------------------------------------
    key  = lambda p: tuple( np.round(p, 10) )
    ends = {}

    for i, s in enumerate(segments):
        for p in s:
            ends.setdefault(key(p), []).append(i)

    order = [0]
    point = segments[0][1]

    while len(order) < len(segments):

        i = [ j for j in ends[key(point)] if j != order[-1] ][0]
        s = segments[i]

        point = s[1] if key(s[0]) == key(point) else s[0]
        order.append(i)

    order = np.array(order)
    # ---------------------------------------------------------------------------------------


    # Counterclockwise (positive signed area), and start from the largest x
    # ---------------------------------------------------------------------------------------
    mid = segments[order].mean(axis=1)

    if np.sum( mid[:, 0] * np.roll(mid[:, 1], -1) - np.roll(mid[:, 0], -1) * mid[:, 1] ) < 0:
        order = order[::-1]

    order = np.roll(order, -np.argmax( segments[order].mean(axis=1)[:, 0] ))
    # ---------------------------------------------------------------------------------------


    # Normalized arclength at the midpoints
    # ---------------------------------------------------------------------------------------
    length = np.linalg.norm( segments[order, 1] - segments[order, 0], axis=1 )
    t = (np.cumsum(length) - length / 2) / np.sum(length)

    return order, t
    # ---------------------------------------------------------------------------------------



def Inside(segments, X, Z) -> list:

    # Ray casting: is (X, Z) inside the outline
    # ---------------------------------------------------------------------------------------
    inside = np.zeros(X.shape, dtype=bool)

    for (x1, z1), (x2, z2) in segments:

        if z1 == z2:
            continue

        cross = ((z1 > Z) != (z2 > Z)) & (X < x1 + (Z - z1) * (x2 - x1) / (z2 - z1))
        inside ^= cross

    return inside
    # ---------------------------------------------------------------------------------------



#--------------------------------------------------------------------------------------------
if __name__ == "__main__":
    print("WARNING: No main() in Slice_tools.py!")
#--------------------------------------------------------------------------------------------
