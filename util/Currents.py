'''

    This file contains the input current densities of the experiment, designed in the model
    of the duck (reconstruction side):

        Current : the embedded pattern p_{k+1} = n . grad(U_{k+1}^0) of the ball
                  B_rho(x_c) at the points x with the exterior normals n

    The potential is U_{k+1}^0 = rho u_{k+1}^0 o T^{-1}, u_{k+1}^0 = h_{k+1}^0 / (k + 1), so
    grad(U_{k+1}^0)(x) = grad(u_{k+1}^0)(y) with y = T^{-1}(x) = (x - x_c) / rho.

    This set of functions requires the followin external libraries: numpy
'''
import numpy as np

from util.Zernike import Solid_harmonic_grad, To_unit_ball



def Current(k: int, x: list, n: list, center=(0, 0, 0), radius=1) -> list:

    # p_{k+1} = n . grad(u^1)(y), u^1 = h_{k+1}^0 / (k + 1) (real valued, since m = 0)
    # ---------------------------------------------------------------------------------------
    y = To_unit_ball(x, center, radius)

    return np.sum( n * Solid_harmonic_grad(k + 1, 0, *y).real, axis=0 ) / (k + 1)
    # ---------------------------------------------------------------------------------------



#--------------------------------------------------------------------------------------------
if __name__ == "__main__":
    print("WARNING: No main() in Currents.py!")
#--------------------------------------------------------------------------------------------
