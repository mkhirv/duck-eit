'''

    The perturbation eta of the numerical example: a dome in the head of the duck, i.e., the
    upper half (z >= z_b) of the spherical shell a_i < |x - x_b| <= a around x_b, with the value
    1/10 in the shell and zero elsewhere,

        x_b = (0.37, 0, 0.17),  a = 0.252,  a_i = a - t = 0.191,  t = 0.061 (the thickness).

    (The radii are those of the half ball of radius 0.28 scaled by 0.9, and of its shell with half
    of the volume of the half ball, thickened by 5 %.)

    This set of functions requires the followin external libraries: numpy
'''
import numpy as np



# Define constants here
# ---------------------------------------------------------------------------------------
x_b = (0.37, 0.0, 0.17)                         # the center of the dome
a   = 0.9 * 0.28                                # the outer radius
t   = 1.05 * 0.28 * (1 - 0.5 ** (1 / 3))        # the thickness of the shell
# ---------------------------------------------------------------------------------------



def eta(X, Y, Z):

    # 1/10 in the dome a - t < |x - x_b| <= a, Z >= z_b, and zero elsewhere
    # ---------------------------------------------------------------------------------------
    r2 = (X - x_b[0]) ** 2 + (Y - x_b[1]) ** 2 + (Z - x_b[2]) ** 2

    return np.where( (r2 <= a ** 2) & (r2 > (a - t) ** 2) & (Z >= x_b[2]), 0.1, 0.0 )
    # ---------------------------------------------------------------------------------------
