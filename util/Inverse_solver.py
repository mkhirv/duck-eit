'''

    This file contains the algorithm (Theorem 1.1) for the inversion of the perturbation
    expansion coefficients in the Zernike basis:

        c_l^{k,m} = ( d_l^{k,m} - sum_{q=0}^{k-1} sum_{s=0}^{k-q} Q_{l,s}^{k,m,q} c_{l+2s}^{q,m} )
                    / Q_{l,0}^{k,m,k}.

    The coefficients are solved for k <= K and l <= L + 2 (K - k), since the level k needs
    the levels q < k up to l + 2 (k - q).

    This set of functions requires the followin external libraries: none
'''



def Solve_coeff(data: dict, Q: dict, K: int, L: int) -> dict:

    # data = {(k, l, m): d_l^{k,m}}, Q = {(k, q, s, l, m): Q_{l,s}^{k,m,q}}
    # ---------------------------------------------------------------------------------------
    c = {}

    for k in range(K + 1):

        for l in range(L + 2 * (K - k) + 1):

            for m in range(-l, l + 1):

                # Previous levels
                temp = sum(

                       Q[(k, q, s, l, m)] * c[(q, l + 2 * s, m)]

                       for q in range(k)

                       for s in range(k - q + 1)

                       )

                # Forward substitution
                c[(k, l, m)] = (data[(k, l, m)] - temp) / Q[(k, k, 0, l, m)]
    # ---------------------------------------------------------------------------------------


    # return the expansion coefficients c = {(k, l, m): c_l^{k,m}}
    # ---------------------------------------------------------------------------------------
    return c
    # ---------------------------------------------------------------------------------------



#--------------------------------------------------------------------------------------------
if __name__ == "__main__":
    print("WARNING: No main() in Inverse_solver.py!")
#--------------------------------------------------------------------------------------------
