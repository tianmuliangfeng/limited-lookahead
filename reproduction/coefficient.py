"""Check the scalar example for the long-window corollary.

Run python coefficient.py with Python 3.11+ and the standard library.
The match uses an analytic inequality. This program checks its margin
and the decimal comparison between the two limiting coefficients.

For b0=1/4, g_b0 is constant on [1,infinity) and g_b is nondecreasing.
On each grid interval, g_b0(right)-g_b(left) bounds the difference above.
One evaluation inside [0,1] bounds the maximum below. Python Decimal's
ln and exp are correctly rounded. A padding of 1e-43 at each of three
stages covers rounding at 55 digits. On this grid, positive gamma is at
least 1/20001, 1-t**gamma exceeds 4e-7, and the largest absolute log in
the power calculation is below 16 before scaling by at most 20001.
The scaled log has absolute rounding error below 1e-48. Its exponential
is at most one, so this error does not grow. The outer logarithm has
argument above 0.24. Padding the intermediate base before applying
monotone operations keeps the bounds valid even near gamma=0.
"""

from decimal import Decimal as D, localcontext


N = 20_000
PAD = D("1e-43")


def bound(t, j, sign):
    """Bound g_t(j/N) above for sign=1 and below for sign=-1."""
    if j == 0:
        return D(0)
    # For t >= 1/4 and j <= N we have t**gamma >= 1/2.
    d = (t.ln() * j / (j + N)).exp() + sign * PAD
    if 1 - d <= D("4e-7"):
        raise ArithmeticError("The small-base rounding estimate needs revision.")
    # The second power is decreasing in d. The outer negative log
    # reverses the order again.
    z = ((1 - d).ln() * (j + N) / j).exp() - sign * PAD
    return -(t + z).ln() * j / N + sign * PAD


def entropy(t):
    return -t * t.ln() - (1 - t) * (1 - t).ln()


def main():
    with localcontext() as ctx:
        ctx.prec = 55
        b0, b = D("0.25"), D("0.99")
        a = D(2).ln()
        x = -b.ln()
        left = a - entropy(b - (x / 2).sqrt())
        right = 2 * x + a / 2
        if not (left > D("0.412") and right < D("0.367")):
            raise ArithmeticError("Insufficient margin for the sufficient condition.")
        higher, j = max(
            (bound(b0, i + 1, 1) - bound(b, i, -1), i)
            for i in range(N)
        )
        lower = bound(b0, j + 1, -1) - bound(b, j + 1, 1)
        if not D("0.6833116") < lower <= higher < D("0.6833122"):
            raise ArithmeticError("Coefficient bracket failed.")
        print("Analytic test bounds", left, right)
        print("Short-window coefficient", a - entropy(b))
        print("Long-window lower bound", lower)
        print("Long-window upper bound", higher)
        print("Maximizing upper-bound interval", j, "of", N, "(zero indexed)")


if __name__ == "__main__":
    main()
