'''

    A file for testing the content on this directory. Here we trust on numbers rather than
    the eye-ball-metric: every test prints an error that should be close to machine precision.

'''
import numpy as np

# Currents.py imports from util, which is one derectory abstraction upper, so add ..
import sys
sys.path.append('../')

from Zernike import Solid_harmonic
from Zernike import Solid_harmonic_grad
from Zernike import Zernike
from Q_coefficients import Load_Q
from Inverse_solver import Solve_coeff
from Curved_boundary import Boundary_quadrature, Normals
from Currents import Current



# Quadrature in the unit ball (exact for polynomials of moderate degree)
# ---------------------------------------------------------------------------------------
def Ball_quadrature(n: int) -> tuple:

    # Gauss-Legendre in r and cos(theta), trapezoid in phi
    r, wr   = np.polynomial.legendre.leggauss(n)
    r, wr   = (r + 1) / 2, wr / 2 * ((r + 1) / 2) ** 2

    ct, wt  = np.polynomial.legendre.leggauss(n)
    phi     = np.linspace(0, 2 * np.pi, 2 * n, endpoint=False)
    wp      = np.full(2 * n, np.pi / n)

    R, CT, PHI = np.meshgrid(r, ct, phi, indexing='ij')
    W = np.einsum('i,j,k->ijk', wr, wt, wp).flatten()

    ST = np.sqrt(1 - CT ** 2)
    X = np.array([R * ST * np.cos(PHI), R * ST * np.sin(PHI), R * CT]).reshape(3, -1)

    return X, W
# ---------------------------------------------------------------------------------------



#--------------------------------------------------------------------------------------------
def test1():

    # Orthonormality of the Zernike basis in the unit ball
    X, W = Ball_quadrature(30)

    idx = [ (k, l, m) for k in range(3) for l in range(4) for m in range(-l, l + 1) ]
    Psi = np.array([ Zernike(k, l, m, *X) for (k, l, m) in idx ])

    Gram = np.einsum('ix,jx,x->ij', Psi, np.conjugate(Psi), W)

    print("max |Gram - I| =", np.abs(Gram - np.eye(len(idx))).max())
#--------------------------------------------------------------------------------------------



#--------------------------------------------------------------------------------------------
def test2():

    # Exact linearized data in the unit ball for a random eta in the span of the Zernike
    # basis, then the inversion should recover the coefficients of eta exactly
    K = 3
    L = 4

    X, W = Ball_quadrature(30)
    rng = np.random.default_rng(0)

    c_true = {

             (k, l, m): rng.standard_normal() + 1j * rng.standard_normal()

             for k in range(K + 1) for l in range(L + 1) for m in range(-l, l + 1)

             }

    eta = sum( c * Zernike(k, l, m, *X) for (k, l, m), c in c_true.items() )

    # d_l^{k,m} = - int eta grad(u_{k+1}^0) . conj(grad(u_{l+k+1}^m)), u_l^m = h_l^m / l
    data = {}

    for k in range(K + 1):

        grad_f = Solid_harmonic_grad(k + 1, 0, *X) / (k + 1)

        for l in range(L + 2 * (K - k) + 1):

            for m in range(-l, l + 1):

                grad_g = Solid_harmonic_grad(l + k + 1, m, *X) / (l + k + 1)
                data[(k, l, m)] = -np.sum( eta * np.sum(grad_f * np.conjugate(grad_g), axis=0) * W )

    c = Solve_coeff(data, Load_Q(), K, L)

    err = max( abs(c[key] - c_true.get(key, 0)) for key in c )
    print("max |c - c_true| =", err, "(over {} coefficients)".format(len(c)))
#--------------------------------------------------------------------------------------------



#--------------------------------------------------------------------------------------------
def test3():

    # The curved boundary of the true duck: the divergence theorem int x . n dS = 3 |Omega|
    # holds exactly, and the normals at arbitrary boundary points agree with the quadrature
    from skfem import MeshTet, Basis, ElementTetP2

    basis = Basis(MeshTet.load("../mesh/duck_fine.vtu"), ElementTetP2(), intorder=4)
    x, n, dS, _ = Boundary_quadrature(basis)

    print("int x . n dS / (3 |Omega|) - 1 =", np.sum( np.sum(x * n, axis=0) * dS ) / (3 * basis.dx.sum()) - 1)
    print("max |Normals - n| =", np.abs( Normals(basis, x[:, ::50, 0]) - n[:, ::50, 0] ).max())
#--------------------------------------------------------------------------------------------



#--------------------------------------------------------------------------------------------
def test4():

    # The total currents of the electrodes (the P1 load vector of the current density on the
    # boundary of the model duck) sum to zero, since int n . grad(u^1) dS = 0 for the harmonic
    # u^1 on the polyhedron (exactly, as the normals are exact)
    from skfem import MeshTet, FacetBasis, ElementTetP1, LinearForm, asm

    fbasis = FacetBasis(MeshTet.load("../mesh/duck_coarse.vtu"), ElementTetP1(), intorder=6)

    for k in [0, 2, 4]:
        I = asm(LinearForm(lambda v, w: Current(k, w.x, w.n) * v), fbasis)
        print("k = {}: |sum I| / sum |I| = {}".format(k, abs(I.sum()) / np.abs(I).sum()))
#--------------------------------------------------------------------------------------------



#--------------------------------------------------------------------------------------------
def test5():

    # The embedded current of a ball B_rho(x_c) is the normal derivative of the potential
    # U = rho h_{k+1}^0((x - x_c) / rho) / (k + 1) (central differences, error ~ 1e-10)
    rng = np.random.default_rng(0)

    center, radius = np.array([0.3, -0.1, 0.2]), 0.4
    x = rng.standard_normal((3, 50))
    n = rng.standard_normal((3, 50))
    n = n / np.linalg.norm(n, axis=0)

    for k in [0, 2, 4]:

        U = lambda x: radius * Solid_harmonic(k + 1, 0, *((x - center[:, None]) / radius)).real / (k + 1)

        dU = (U(x + 1e-5 * n) - U(x - 1e-5 * n)) / 2e-5
        p  = Current(k, x, n, center, radius)

        print("k = {}: max |p - dU/dn| / max |p| = {}".format(k, np.abs(p - dU).max() / np.abs(p).max()))
#--------------------------------------------------------------------------------------------



#--------------------------------------------------------------------------------------------
#-------------------------------- TESTING THE FUNCTIONS -------------------------------------
#--------------------------------------------------------------------------------------------
if __name__ == "__main__":
    print("Running test1 on the orthonormality of the Zernike basis!")
    test1()
    print("Running test2 on the inversion with exact linearized data in the unit ball!")
    test2()
    print("Running test3 on the curved boundary of the duck!")
    test3()
    print("Running test4 on the total currents of the model duck!")
    test4()
    print("Running test5 on the embedded currents of a ball B_rho(x_c)!")
    test5()
#--------------------------------------------------------------------------------------------
#-------------------------------- TESTING THE FUNCTIONS -------------------------------------
#--------------------------------------------------------------------------------------------
