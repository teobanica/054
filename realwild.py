# realwild.py
# Theorem 9.3 at order 8 (r = 3): the real type III matrices L^i, i in Z_3, and
# their transposes, over M_2(C), at the parameter t = 1.
#
# For each matrix we check the type III Hadamard conditions, form the quotient
# projections P_ij (equal to Q_ij, the entries being commuting symmetries on lines),
# and compute the common fixed space in degree k as the kernel of the sum of the
# operators 1 - Re T_k, with T_k the normalized traces of the products.
#
# Output: c_2 = 2 and c_3 = 5 for the union, as for S_8^+, while a single L^0
# has c_2 = 5 on rows (invariant partition) and c_2 = 8 on columns (translations).

import itertools
import numpy as np

r = 3
N = 2 ** r
V = list(itertools.product((0, 1), repeat=r))
I2 = np.eye(2)
A = np.diag([1.0, -1.0])


def D(t):
    return np.array([[np.cos(t), np.sin(t)], [np.sin(t), -np.cos(t)]])


def T(t):
    # rows 00,01,10,11 of the outer group, columns 0,1 of the inner group
    return {(0, 0): A, (0, 1): I2, (1, 0): I2, (1, 1): I2,
            (2, 0): I2, (2, 1): D(t), (3, 0): I2, (3, 1): I2}


def L(i, t):
    TT = T(t)
    H = np.zeros((N, N, 2, 2))
    for a, x in enumerate(V):
        for b, y in enumerate(V):
            s = (-1) ** (sum(p * q for p, q in zip(x, y)) % 2)
            H[a, b] = s * TT[(2 * x[(i + 1) % r] + x[(i + 2) % r], y[i])]
    return H


def type_three(H):
    n = H.shape[0]
    ok = True
    ok &= np.allclose(H @ H, I2)
    for i in range(n):
        for k in range(n):
            ok &= np.allclose(sum(H[i, j] @ H[k, j] for j in range(n)), n * I2 * (i == k))
            ok &= np.allclose(sum(H[j, i] @ H[j, k] for j in range(n)), n * I2 * (i == k))
            for j in range(n):
                ok &= np.allclose(H[i, j] @ H[i, k], H[i, k] @ H[i, j])
                ok &= np.allclose(H[j, i] @ H[k, i], H[k, i] @ H[j, i])
                ok &= np.allclose(H[i, j], H[i, j].T)
    return ok


def model(H):
    n = H.shape[0]
    P = np.zeros((n, n, 2 * n, 2 * n))
    for i in range(n):
        for j in range(n):
            z = np.vstack([H[i, a] @ H[j, a].T for a in range(n)])
            P[i, j] = z @ z.T / n
    return P


def transfer(P, k):
    n, d = P.shape[0], P.shape[2]
    if k == 2:
        T = np.einsum('ijab,klba->ikjl', P, P, optimize=True)
    else:
        T = np.einsum('ijab,klbc,mnca->ikmjln', P, P, P, optimize=True)
    return (T / d).reshape(n ** k, n ** k)


def fixed_dim(models, k):
    S = 0
    for P in models:
        Tk = transfer(P, k)
        S = S + np.eye(Tk.shape[0]) - (Tk + Tk.T) / 2
    return int((np.linalg.eigvalsh(S) < 1e-8).sum())


if __name__ == "__main__":
    models = []
    for i in range(r):
        H = L(i, 1.0)
        assert type_three(H) and type_three(H.transpose(1, 0, 2, 3))
        models += [model(H), model(H.transpose(1, 0, 2, 3))]
    print("all L^i are real Hadamard matrices of type III")
    c2, c3 = fixed_dim(models, 2), fixed_dim(models, 3)
    row, col = fixed_dim(models[:1], 2), fixed_dim(models[1:2], 2)
    print("union of the L^i and transposes: c_2 =", c2, " c_3 =", c3)
    print("single L^0: rows c_2 =", row, " columns c_2 =", col)
    assert (c2, c3, row, col) == (2, 5, 5, 8)
