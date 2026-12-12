"""The inversion constructions in Section 9, using NumPy and realwild.py."""
import numpy as np
from realwild import A, D, I2, L, type_three, model, fixed_dim


def field_inversion(r, modulus):
    n = 2**r

    def times(a, b):
        value = 0
        while b:
            if b & 1:
                value ^= a
            b >>= 1
            a <<= 1
            if a >= n:
                a ^= modulus
        return value

    inv = np.array([0] + [next(j for j in range(1, n) if times(i, j) == 1)
                          for i in range(1, n)])
    x = np.arange(n)
    assert np.array_equal(inv[inv], x)
    for a in range(1, n):
        perm = a ^ inv[inv[a] ^ inv[x ^ a]]
        target = np.array([times(times(a, a), int(b)) for b in inv])
        target[[0, a]] = target[[a, 0]]
        assert np.array_equal(perm, target)
    return inv


def two_fibers(inv):
    one = L(0, 1.)
    two = one[inv, :][:, inv].swapaxes(0, 1)
    assert type_three(one) and type_three(two)
    for name in ("rows", "columns"):
        models = [model(one), model(two)]
        dims = [fixed_dim(models, k) for k in (2, 3)]
        assert dims == [2, 5]
        print("N = 8, two fibers,", name, "c_2, c_3 =", *dims)
        one, two = one.swapaxes(0, 1), two.swapaxes(0, 1)


def walsh(n):
    return np.array([[(-1)**bin(i & j).count("1") for j in range(n)]
                     for i in range(n)])


def symmetric(t):
    M = np.empty((8, 8, 2, 2))
    for x in range(8):
        f, h, a = x//4, x//2 % 2, x % 2
        for y in range(8):
            j, s, c = y//4, y//2 % 2, y % 2
            value = I2
            if f == j and a == c:
                value = (A, D(t))[f]
            M[x, y] = (-1)**(f*s+h*j+a*c)*value
    return M


def verify_summands(P, t):
    # Check every projection, including the zero blocks, in the four
    # prescribed summands. Coordinate order in P is j, s, c, matrix index.
    B = [A, D(t)]
    U = {}
    for u in (0, 1):
        for v in (0, 1):
            space = np.zeros((2, 2, 2, 2, 4))
            for j in (0, 1):
                for s in (0, 1):
                    for c in (0, 1):
                        part = B[j] if u == 1 and c == 0 else I2
                        space[j, s, c, :, 2*j:2*j+2] = (-1)**(u*s+v*c)*part/2
            U[u, v] = space.reshape(16, 4)
    joined = np.hstack(list(U.values()))
    assert np.allclose(joined.T @ joined, np.eye(16))
    for x in range(8):
        f, h, a = x//4, x//2 % 2, x % 2
        X = {(0, 0): I2, (0, 1): B[f], (1, 0): A @ D(t) if a else I2,
             (1, 1): B[1 ^ f ^ a]}
        for y in range(8):
            uv = (f ^ (y//4), a ^ (y % 2))
            sign = (-1)**(h + y//2 % 2)
            block = np.block([[I2, sign*X[uv]], [sign*X[uv].T, I2]])/2
            assert np.allclose(P[x, y], U[uv] @ block @ U[uv].T)


def size_three(inv):
    first = symmetric(1.)
    assert np.array_equal(first, first.swapaxes(0, 1)) and type_three(first)
    P = model(first)
    verify_summands(P, 1.)
    signs = walsh(8)[inv, :][:, inv]
    assert np.array_equal(signs, signs.T)
    assert np.array_equal(signs @ signs.T, 8*np.eye(8))
    # Repeating the scalar summand twice leaves the fixed spaces unchanged.
    models = [P, model(signs[:, :, None, None]*I2)]
    dims = [fixed_dim(models, k) for k in (2, 3)]
    assert dims == [2, 5]
    print("N = 8, size 3, all four summands OK, c_2, c_3 =", *dims)


if __name__ == "__main__":
    for r, poly in [(3, 0b1011), (4, 0b10011), (5, 0b100101),
                    (6, 0b1000011), (7, 0b10000011), (8, 0b100011101)]:
        sigma = field_inversion(r, poly)
        if r == 3:
            two_fibers(sigma)
            size_three(sigma)
    print("Inversion identity checked for r = 3 through 8.")
