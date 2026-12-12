"""Direct check of Proposition 9.8 and Theorem 9.9 at orders 8 and 16.

Build M at angle t = 1, the matrix M_r = M tensor W_{r-3}, the relabeled Walsh matrix
W_r^sigma with sigma the inversion of the field with 2^r elements, and the size 3
matrix H = M_r ⊕ W_r^sigma. Check that H is a symmetric real Hadamard matrix of
type III, then compute the fixed space dimensions c_p of its quotient model as
kernels of 1 - T_p (Proposition 1.3). Since H is symmetric, rows and columns agree.
Expected: 1, 5, 28, 167 for M alone, Catalan numbers for H. Requires NumPy.
"""
import numpy as np

A = np.diag([1.0, -1.0])
I2 = np.eye(2)


def D(t):
    return np.array([[np.cos(t), np.sin(t)], [np.sin(t), -np.cos(t)]])


def symmetric(t):
    # x = (f, h, a) and y = (j, s, c), read as 4f + 2h + a
    M = np.zeros((8, 8, 2, 2))
    for x in range(8):
        f, h, a = x >> 2, (x >> 1) & 1, x & 1
        for y in range(8):
            j, s, c = y >> 2, (y >> 1) & 1, y & 1
            entry = I2
            if f == j and a == c:
                entry = (A, D(t))[f]
            M[x, y] = (-1) ** (f * s + h * j + a * c) * entry
    return M


def walsh(n):
    return np.array([[(-1) ** bin(i & j).count("1") for j in range(n)]
                     for i in range(n)], dtype=float)


def inversion(r, modulus):
    n = 2 ** r

    def times(a, b):
        value = 0
        while b:
            if b & 1:
                value ^= a
            b >>= 1
            a <<= 1
            if a & n:
                a ^= modulus
        return value

    return np.array([0] + [next(j for j in range(1, n) if times(i, j) == 1)
                           for i in range(1, n)])


def size_three(r, t):
    n = 2 ** r
    M = symmetric(t)
    if r > 3:
        M = np.einsum('xyab,uv->xuyvab', M, walsh(2 ** (r - 3))).reshape(n, n, 2, 2)
    sigma = inversion(r, {3: 0b1011, 4: 0b10011}[r])
    H = np.zeros((n, n, 3, 3))
    H[:, :, :2, :2] = M
    H[:, :, 2, 2] = walsh(n)[sigma][:, sigma]
    return H


def is_type_three(H):
    n, d = H.shape[0], H.shape[2]
    gram = n * np.einsum('ik,xz->ikxz', np.eye(n), np.eye(d))
    ok = np.allclose(np.einsum('iaxy,kazy->ikxz', H, H), gram)
    ok &= np.allclose(np.einsum('aixy,akzy->ikxz', H, H), gram)
    ok &= np.allclose(H @ H, np.eye(d))
    ok &= np.allclose(H, H.transpose(0, 1, 3, 2)) and np.allclose(H, H.transpose(1, 0, 2, 3))
    # commutation along rows, hence along columns by symmetry
    ok &= np.allclose(np.einsum('ijxy,ikyz->ijkxz', H, H), np.einsum('ikxy,ijyz->ijkxz', H, H))
    return bool(ok)


def model(H):
    n, d = H.shape[0], H.shape[2]
    P = np.zeros((n, n, n * d, n * d))
    for i in range(n):
        for j in range(n):
            Z = np.vstack([H[i, a] @ H[j, a].T for a in range(n)])
            P[i, j] = Z @ Z.T / n
    return P


def fixed_dim(P, p):
    n, D_ = P.shape[0], P.shape[2]
    if p == 1:
        T = np.einsum('ijaa->ij', P) / D_
    elif p == 2:
        T = np.einsum('ijab,klba->ikjl', P, P, optimize=True).reshape(n * n, n * n) / D_
    else:
        X = np.einsum('ijab,klbc->ijklac', P, P, optimize=True).reshape(n ** 4, D_ * D_)
        if p == 3:
            Y = P.transpose(0, 1, 3, 2).reshape(n * n, D_ * D_)
        else:
            Y = np.einsum('ijab,klbc->ijklca', P, P, optimize=True).reshape(n ** 4, D_ * D_)
        T = (X @ Y.T).reshape([n] * (2 * p))
        T = T.transpose(list(range(0, 2 * p, 2)) + list(range(1, 2 * p, 2)))
        T = T.reshape(n ** p, n ** p) / D_
    ev = np.linalg.eigvalsh(np.eye(T.shape[0]) - (T + T.T) / 2)
    return int((ev < 1e-8).sum())


if __name__ == "__main__":
    t = 1.0
    assert is_type_three(symmetric(t))
    PM = model(symmetric(t))
    dims = [fixed_dim(PM, p) for p in (1, 2, 3, 4)]
    print("order 8, M alone: c_1, ..., c_4 =", *dims)
    assert dims == [1, 5, 28, 167]
    for r, pmax in ((3, 4), (4, 3)):
        H = size_three(r, t)
        assert is_type_three(H)
        P = model(H)
        dims = [fixed_dim(P, p) for p in range(1, pmax + 1)]
        print("order %d, M_r ⊕ W_r^sigma: c_1, ..., c_%d =" % (2 ** r, pmax), *dims)
        assert dims == [1, 2, 5, 14][:pmax]
