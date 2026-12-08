'''

    This file contains the universal constants Q_{l,s}^{k,m,q} of Theorem 2.1, i.e.,

        Q = (-1)^{m+1} sqrt(2l + 4q + 4s + 3) (k - s + 1) (k - q - s + 1)_q
            / ( (k + 1) (l + k + 1) (l + k + s + 5/2)_q ) * G(k+1, l+k+1, l+2s; 0, -m, m),

    where G is the Gaunt coefficient. The Gaunt coefficient is a product of two Wigner
    3j-symbols, whose squares are rational. Hence Q = +- sqrt(X / pi) for a rational X, which
    we compute exactly with fractions, and round only once to float (with decimal).

    Q_exact() is slow, so the constants are precomputed into Q_table.npz by running this file,
    and Load_Q() reads the look-up table.

    This set of functions requires the followin external libraries: numpy (for the table)
'''
import numpy as np
from math import factorial
from fractions import Fraction
from decimal import Decimal, localcontext



# Define constants here (the table range: k <= K_max, l <= L_max + 2 (K_max - k))
# ---------------------------------------------------------------------------------------
K_max = 10
L_max = 30

table_file = "Q_table.npz"
# ---------------------------------------------------------------------------------------



# Pi to the current decimal precision (recipe from the decimal documentation)
# ---------------------------------------------------------------------------------------
def Decimal_pi():

    lasts, t, s, n, na, d, da = 0, Decimal(3), 3, 1, 0, 0, 24

    while s != lasts:
        lasts = s
        n, na = n + na, na + 8
        d, da = d + da, da + 32
        t = (t * n) / d
        s += t

    return +s
# ---------------------------------------------------------------------------------------



# Wigner 3j-symbol (Racah formula) as (sign, square), where the square is a Fraction
# ---------------------------------------------------------------------------------------
def Wigner_3j_exact(a: int, b: int, c: int, alpha: int, beta: int, gamma: int) -> tuple:

    # Selection rules
    if alpha + beta + gamma != 0 or c < abs(a - b) or c > a + b:
        return 0, Fraction(0)

    if abs(alpha) > a or abs(beta) > b or abs(gamma) > c:
        return 0, Fraction(0)

    f = factorial

    # The square root part
    root = (

           Fraction( f(a + b - c) * f(a - b + c) * f(-a + b + c), f(a + b + c + 1) )

           * f(a + alpha) * f(a - alpha) * f(b + beta) * f(b - beta) * f(c + gamma) * f(c - gamma)

           )

    # The sum part
    t_min = max(0, b - c - alpha, a - c + beta)
    t_max = min(a + b - c, a - alpha, b + beta)

    S = sum(

        Fraction( (-1) ** t, f(t) * f(c - b + t + alpha) * f(c - a + t - beta)

                  * f(a + b - c - t) * f(a - t - alpha) * f(b - t + beta) )

        for t in range(t_min, t_max + 1)

        )

    if S == 0:
        return 0, Fraction(0)

    sign = (-1) ** (a - b - gamma) * (1 if S > 0 else -1)

    return sign, root * S ** 2
# ---------------------------------------------------------------------------------------



# Pochhammer symbol (x)_q for a Fraction x
# ---------------------------------------------------------------------------------------
def Pochhammer(x: Fraction, q: int) -> Fraction:

    value = Fraction(1)

    for i in range(q):
        value *= x + i

    return value
# ---------------------------------------------------------------------------------------



def Q_exact(l: int, s: int, k: int, m: int, q: int, digits=50) -> float:

    # The Gaunt coefficient G(k+1, l+k+1, l+2s; 0, -m, m) (up to sqrt(1 / 4 pi))
    # ---------------------------------------------------------------------------------------
    l1, l2, l3 = k + 1, l + k + 1, l + 2 * s

    sign1, W1 = Wigner_3j_exact(l1, l2, l3, 0, 0, 0)
    sign2, W2 = Wigner_3j_exact(l1, l2, l3, 0, -m, m)

    if sign1 * sign2 == 0:
        return 0.0
    # ---------------------------------------------------------------------------------------


    # The rational prefactor (positive for 0 <= q, 0 <= s <= k - q)
    # ---------------------------------------------------------------------------------------
    P = (

        Fraction( (k - s + 1) * Pochhammer(Fraction(k - q - s + 1), q), (k + 1) * (l + k + 1) )

        / Pochhammer(Fraction(2 * l + 2 * k + 2 * s + 5, 2), q)

        )
    # ---------------------------------------------------------------------------------------


    # Q = sign * sqrt(X / pi) with X rational
    # ---------------------------------------------------------------------------------------
    sign = (-1) ** (m + 1) * sign1 * sign2

    X = P ** 2 * (2 * l + 4 * q + 4 * s + 3) * Fraction( (2 * l1 + 1) * (2 * l2 + 1) * (2 * l3 + 1), 4 ) * W1 * W2

    with localcontext() as ctx:

        ctx.prec = digits
        value = ( Decimal(X.numerator) / Decimal(X.denominator) / Decimal_pi() ).sqrt()

    return sign * float(value)
    # ---------------------------------------------------------------------------------------



def Q_indices(K: int, L: int) -> list:

    # All (k, q, s, l, m) needed for the reconstruction with k <= K, l <= L + 2 (K - k)
    # ---------------------------------------------------------------------------------------
    return [

           (k, q, s, l, m)

           for k in range(K + 1)

           for q in range(k + 1)

           for s in range(k - q + 1)

           for l in range(L + 2 * (K - k) + 1)

           for m in range(-l, l + 1)

           ]
    # ---------------------------------------------------------------------------------------



def Load_Q(file_name=table_file) -> dict:

    # Read the look-up table as a dictionary {(k, q, s, l, m): Q_{l,s}^{k,m,q}}
    # ---------------------------------------------------------------------------------------
    table = np.load(file_name)

    return dict( zip( map(tuple, table['idx'].tolist()), table['Q'].tolist() ) )
    # ---------------------------------------------------------------------------------------



#--------------------------------------------------------------------------------------------
if __name__ == "__main__":

    from timeit import default_timer as timer

    idx = Q_indices(K_max, L_max)
    print("Calculating {} Q-coefficients with K_max = {} and L_max = {}".format(len(idx), K_max, L_max))

    start = timer()
    Q = np.array([ Q_exact(l, s, k, m, q) for (k, q, s, l, m) in idx ])
    end = timer()
    print("Q-coefficients --done in {:.3f} s".format(end - start))

    np.savez(table_file, idx=np.array(idx, dtype='int16'), Q=Q)
    print("Saved as {}".format(table_file))
#--------------------------------------------------------------------------------------------
