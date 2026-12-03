'''

    This file contains functions for the evaluation of the spherical harmonics, the solid
    harmonics, their gradients, and the three-dimensional Zernike basis.

    All functions take Cartesian coordinates as input. The spherical harmonics are
    orthonormal in L^2(\\partial B) and include the Condon-Shortley phase. The reconstruction
    ball B_rho(x_c) is mapped to the unit ball B with To_unit_ball, i.e., y = T^{-1}(x).

    This set of functions requires the followin external libraries: numpy, scipy
'''
import numpy as np
from scipy.special import lpmv, gammaln, eval_jacobi



def Spherical_coordinates(x: list, y: list, z: list) -> tuple:

    # (x, y, z) --> (r, theta, phi), well defined also at the origin and on the z-axis
    # ---------------------------------------------------------------------------------------
    r       = np.sqrt( x**2 + y**2 + z**2 )
    theta   = np.arctan2( np.sqrt( x**2 + y**2 ), z )
    phi     = np.mod( np.arctan2( y, x ), 2 * np.pi )

    return r, theta, phi
    # ---------------------------------------------------------------------------------------



def To_unit_ball(x: list, center: list, radius: float) -> list:

    # y = T^{-1}(x) = (x - x_c) / rho for the points x (3, ...), T(y) = x_c + rho y maps the
    # unit ball onto the ball B_rho(x_c)
    # ---------------------------------------------------------------------------------------
    center = np.reshape(center, (3,) + (1,) * (np.ndim(x) - 1))

    return (np.asarray(x) - center) / radius
    # ---------------------------------------------------------------------------------------



def Spherical_harmonic(l: int, m: int, theta: list, phi: list) -> list:

    # For negative m use Y_l^{-m} = (-1)^m conj(Y_l^m)
    # ---------------------------------------------------------------------------------------
    if m < 0:
        return (-1) ** m * np.conjugate( Spherical_harmonic(l, -m, theta, phi) )

    if m > l:
        return np.zeros(np.shape(theta), dtype='complex128')
    # ---------------------------------------------------------------------------------------


    # Normalization (in log-scale to avoid overflow of the factorials)
    # ---------------------------------------------------------------------------------------
    norm = np.sqrt( (2 * l + 1) / (4 * np.pi) ) * np.exp( 0.5 * (gammaln(l - m + 1) - gammaln(l + m + 1)) )
    # ---------------------------------------------------------------------------------------


    # NOTE: scipy's lpmv includes the Condon-Shortley phase
    # ---------------------------------------------------------------------------------------
    return norm * lpmv(m, l, np.cos(theta)) * np.exp(1j * m * phi)
    # ---------------------------------------------------------------------------------------



def Solid_harmonic(l: int, m: int, x: list, y: list, z: list) -> list:

    # h_l^m(x) = |x|^l Y_l^m(x / |x|)
    # ---------------------------------------------------------------------------------------
    r, theta, phi = Spherical_coordinates(x, y, z)

    return np.power(r, l) * Spherical_harmonic(l, m, theta, phi)
    # ---------------------------------------------------------------------------------------



def Solid_harmonic_grad(l: int, m: int, x: list, y: list, z: list) -> list:

    # Ladder relations: the derivatives of h_l^m are multiples of h_{l-1}^{m-1, m, m+1},
    #
    #   (d_x + i d_y) h_l^m =  a sqrt((l - m)(l - m - 1)) h_{l-1}^{m+1}
    #   (d_x - i d_y) h_l^m = -a sqrt((l + m)(l + m - 1)) h_{l-1}^{m-1}
    #    d_z          h_l^m =  a sqrt((l + m)(l - m))     h_{l-1}^m,
    #
    # with a = sqrt((2l + 1) / (2l - 1)) (Condon-Shortley phase, checked against finite
    # differences). This avoids the derivatives of the Legendre functions and the
    # singularity of the spherical coordinates at the poles.
    # ---------------------------------------------------------------------------------------
    if l == 0:
        return np.zeros( (3,) + np.shape(x), dtype='complex128' )

    a = np.sqrt( (2 * l + 1) / (2 * l - 1) )

    d_plus  = a * np.sqrt( (l - m) * (l - m - 1) ) * Solid_harmonic(l - 1, m + 1, x, y, z)
    d_minus = -a * np.sqrt( (l + m) * (l + m - 1) ) * Solid_harmonic(l - 1, m - 1, x, y, z)
    d_z     = a * np.sqrt( (l + m) * (l - m) ) * Solid_harmonic(l - 1, m, x, y, z)
    # ---------------------------------------------------------------------------------------


    # (d_x + i d_y) and (d_x - i d_y) --> d_x and d_y, and return
    # ---------------------------------------------------------------------------------------
    d_x = (d_plus + d_minus) / 2
    d_y = (d_plus - d_minus) / 2j

    return np.array([d_x, d_y, d_z])
    # ---------------------------------------------------------------------------------------



def Zernike(k: int, l: int, m: int, x: list, y: list, z: list) -> list:

    # psi_l^{k,m} = R_l^k(r) Y_l^m = sqrt(2l + 4k + 3) P_k^{(0, l + 1/2)}(2r^2 - 1) h_l^m
    # ---------------------------------------------------------------------------------------
    r2 = x**2 + y**2 + z**2

    return (

           np.sqrt(2 * l + 4 * k + 3) * eval_jacobi(k, 0, l + 0.5, 2 * r2 - 1)

           * Solid_harmonic(l, m, x, y, z)

           )
    # ---------------------------------------------------------------------------------------



def Zernike_series(c: dict, l_max: list, x: list, y: list, z: list) -> list:

    # sum_{k < len(l_max)} sum_{l <= l_max[k]} sum_m c_l^{k,m} psi_l^{k,m}, c = {(k, l, m): c}
    # ---------------------------------------------------------------------------------------
    r2 = x**2 + y**2 + z**2
    values = np.zeros(np.shape(x), dtype='complex128')

    for l in range(max(l_max) + 1):

        ks = [ k for k in range(len(l_max)) if l <= l_max[k] ]

        radial = [ np.sqrt(2 * l + 4 * k + 3) * eval_jacobi(k, 0, l + 0.5, 2 * r2 - 1) for k in ks ]

        for m in range(-l, l + 1):

            values += sum( c[(k, l, m)] * R for k, R in zip(ks, radial) ) * Solid_harmonic(l, m, x, y, z)

    return values
    # ---------------------------------------------------------------------------------------



#--------------------------------------------------------------------------------------------
if __name__ == "__main__":
    print("WARNING: No main() in Zernike.py!")
#--------------------------------------------------------------------------------------------
