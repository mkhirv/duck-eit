'''

    This file contains the tools for the stability experiments of Sections 6.4-6.6: the data and the
    recursion of reconstruct.py for many voltage sets at once, the error measures of the
    paper, and the integrals of the error term e_out (5.7).

        Boundary   : the boundary quadrature of the model and the points mapped to the ball
        Left       : the voltages at the electrodes -> P1 on the boundary, zero mean, the
                     factor rho^{-3} (as in reconstruct.py)
        Data       : the data rho^{-3} < V_k, Y_{l+k+1}^m > for every voltage set at once
        Solve      : the recursion (Theorem 2.1) and the conjugate symmetry, for arrays of data
        E_out      : e_out = - rho^{-3} int eta grad(U_{k+1}^0) . conj(grad(U_{l+k+1}^m)) dx over
                     the given quadrature points (outside the ball)
        Moments    : the Zernike coefficients of eta_T from quadrature points (as in
                     reference_coefficients.py)
        Rel_error  : the relative error of the coefficients of a level k with l <= l_max,
                     optionally after fitting a common amplitude factor (as in Section 6.2)

    Every dictionary of coefficients or data is {(k, l, m): value}, where the value may be an
    array over the voltage sets (realizations). The data, the recursion and the symmetry are
    (real) linear, so the coefficients of a sum of voltages are the sums of the coefficients.

    This set of functions requires the followin external libraries: numpy, scipy, skfem
'''
import numpy as np
from scipy.special import eval_jacobi

from skfem import FacetBasis, ElementTetP1

from util.Zernike import Solid_harmonic, Solid_harmonic_grad, To_unit_ball
from util.Inverse_solver import Solve_coeff



def Boundary(m, center, radius, intorder=8) -> dict:

    # The boundary of the model with P1 (the dofs are the vertices), as in reconstruct.py
    # ---------------------------------------------------------------------------------------
    fbasis = FacetBasis(m, ElementTetP1(), intorder=intorder)
    x = fbasis.global_coordinates().value

    return {"fbasis": fbasis, "x": x, "y": To_unit_ball(x, center, radius), "n": fbasis.normals.value,
            "dS": fbasis.dx, "radius": radius, "nodes": np.unique( m.facets[:, m.boundary_facets()] )}
    # ---------------------------------------------------------------------------------------



def Left(V: list, bnd: dict) -> list:

    # V (..., electrodes) -> (..., facets, points): P1 interpolation on the boundary, the zero
    # mean, and the quadrature weights times rho^{-3}
    # ---------------------------------------------------------------------------------------
    fbasis, dS = bnd["fbasis"], bnd["dS"]

    out = np.zeros( V.shape[:-1] + dS.shape )

    for idx in np.ndindex(V.shape[:-1]):

        vec = np.zeros(fbasis.N)
        vec[bnd["nodes"]] = V[idx]

        v = fbasis.interpolate(vec).value
        out[idx] = (v - np.sum(v * dS) / np.sum(dS)) * dS / bnd["radius"] ** 3

    return out
    # ---------------------------------------------------------------------------------------



def Data(left: list, bnd: dict, K: int, L: int) -> dict:

    # left (sets, K + 1, facets, points) -> {(k, l, m): array over the sets}, by the patterns
    # Y_{l'}^m = n . grad(h_{l'}^m)(y) / l', l' = l + k + 1 (as in reconstruct.py)
    # ---------------------------------------------------------------------------------------
    data = {}

    for lp in range(1, L + 2 * K + 2):

        for mm in range(-(lp - 1), lp):

            ks = [ k for k in range(K + 1) if abs(mm) <= lp - k - 1 <= L + 2 * (K - k) ]

            if len(ks) == 0:
                continue

            Y_hat = np.sum( bnd["n"] * Solid_harmonic_grad(lp, mm, *bnd["y"]), axis=0 ) / lp
            values = np.einsum('rkep,ep->rk', left[:, : K + 1], np.conjugate(Y_hat))

            for k in ks:
                data[(k, lp - k - 1, mm)] = values[:, k]

    return data
    # ---------------------------------------------------------------------------------------



def Solve(data: dict, Q: dict, K: int, L: int) -> dict:

    # The recursion, and the symmetry c_l^{k,-m} = (-1)^m conj(c_l^{k,m}) of a real eta
    # ---------------------------------------------------------------------------------------
    c = Solve_coeff(data, Q, K, L)

    return { (k, l, mm): ( v + (-1) ** mm * np.conjugate(c[(k, l, -mm)]) ) / 2 for (k, l, mm), v in c.items() }
    # ---------------------------------------------------------------------------------------



def E_out(x: list, eta_dx: list, center, radius, K: int, L: int) -> dict:

    # e_out at the quadrature points x (3, points) with the weights eta dx (points), which
    # should vanish inside the ball; grad(U_n^m)(x) = grad(h_n^m)(y) / n with y = T^{-1} x
    # ---------------------------------------------------------------------------------------
    y = To_unit_ball(x, center, radius)

    G = np.array([ Solid_harmonic_grad(k + 1, 0, *y).real / (k + 1) * eta_dx for k in range(K + 1) ])

    e = {}

    for lp in range(1, L + 2 * K + 2):

        for mm in range(-(lp - 1), lp):

            ks = [ k for k in range(K + 1) if abs(mm) <= lp - k - 1 <= L + 2 * (K - k) ]

            if len(ks) == 0:
                continue

            grad = np.conjugate( Solid_harmonic_grad(lp, mm, *y) ) / lp
            values = -np.einsum('kip,ip->k', G, grad) / radius ** 3

            for k in ks:
                e[(k, lp - k - 1, mm)] = values[k]

    return e
    # ---------------------------------------------------------------------------------------



def Moments(x: list, eta_dx: list, center, radius, K: int, L: int) -> dict:

    # The Zernike coefficients of eta_T (as in reference_coefficients.py) from the quadrature
    # points x (3, points) with the weights eta dx (points): eta_T vanishes outside the unit
    # ball, and psi_l^{k,m} = sqrt(2l + 4k + 3) P_k^{(0, l + 1/2)}(2r^2 - 1) h_l^m
    # ---------------------------------------------------------------------------------------
    y  = To_unit_ball(x, center, radius)
    r2 = np.sum(y ** 2, axis=0)
    w  = np.where(r2 <= 1, eta_dx, 0) / radius ** 3

    c = {}

    for l in range(L + 2 * K + 1):

        ks = [ k for k in range(K + 1) if l <= L + 2 * (K - k) ]

        radial = np.array([ np.sqrt(2 * l + 4 * k + 3) * eval_jacobi(k, 0, l + 0.5, 2 * r2 - 1) * w for k in ks ])

        for mm in range(-l, l + 1):

            values = radial @ np.conjugate( Solid_harmonic(l, mm, *y) )

            for k, v in zip(ks, values):
                c[(k, l, mm)] = v

    return c
    # ---------------------------------------------------------------------------------------



def Rel_error(c: dict, ref: dict, k: int, l_max: int, amplitude=False) -> float:

    # || c - ref || / || ref || over m and l <= l_max of the level k; with amplitude = True the
    # common real factor alpha minimizing || alpha c - ref || is removed first
    # ---------------------------------------------------------------------------------------
    keys = [ key for key in ref if key[0] == k and key[1] <= l_max ]

    a = np.array([ c[key] for key in keys ])
    b = np.array([ ref[key] for key in keys ])

    if amplitude:
        a = np.real( np.vdot(a, b) / np.vdot(a, a) ) * a

    return np.linalg.norm(a - b) / np.linalg.norm(b)
    # ---------------------------------------------------------------------------------------



#--------------------------------------------------------------------------------------------
if __name__ == "__main__":
    print("WARNING: No main() in Stability.py!")
#--------------------------------------------------------------------------------------------
