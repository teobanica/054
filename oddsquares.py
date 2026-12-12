"""Direct check of Theorems 5.7 and 5.9 at order 9, from the matrices themselves.

Build the real circulant of order k^2 over M_k of Theorem 5.4, form the 4 quotient
models P, Q, P(H^t), Q(H^t) directly from the entries, and compute the common fixed
space dimensions c_p as kernels of 1 - Re T_p (Proposition 1.3). Compare with the
moments of Corollary 5.8 and Theorem 5.9, and compute the intersection of the fixed
spaces of P and Q: if it is smaller than c_p, neither row group contains the other.

Cases at k = 3: one irrational phase (Theorem 5.7), q = 1 and q = 2 (Theorem 5.9).
Also c_2 = 2k - 1 at k = 5. Run "python3 oddsquares.py 4" to add degree 4 at order 9
using cyclic translation symmetry to reduce memory use. Requires NumPy.
"""
import itertools
import sys
from collections import Counter
import numpy as np


def circulant(k, z):
    w = np.exp(2j * np.pi / k)
    N = k * k
    a = np.zeros((N, k, k), dtype=complex)
    for t in range(N):
        u, v = t % k, t // k
        for j in range(k):
            a[t, (u - j) % k, j] = z[j, (u - j) % k] * w ** (v * (u - 2 * j))
    return np.array([[a[(c - i) % N] for c in range(N)] for i in range(N)])


def models(H):
    N, k = H.shape[0], H.shape[2]
    out = {}
    for name, G in (("", H), ("t", H.transpose(1, 0, 2, 3))):
        for order in ("P", "Q"):
            E = np.zeros((N, N, N * k, N * k), dtype=complex)
            for i in range(N):
                for j in range(N):
                    if order == "P":
                        Z = np.vstack([G[i, a] @ G[j, a].conj().T for a in range(N)])
                    else:
                        Z = np.vstack([G[j, a].conj().T @ G[i, a] for a in range(N)])
                    E[i, j] = Z @ Z.conj().T / N
            for i in range(N):
                assert np.allclose(E[i].sum(0), np.eye(N * k))
                assert np.allclose(E[:, i].sum(0), np.eye(N * k))
            out[order + name] = E
    return out


def transfer(E, p):
    N, D = E.shape[0], E.shape[2]
    if p == 1:
        return np.einsum('ijaa->ij', E) / D
    if p == 2:
        return np.einsum('ijab,klba->ikjl', E, E, optimize=True).reshape(N * N, N * N) / D
    X = np.einsum('ijab,klbc->ijklac', E, E, optimize=True).reshape(N ** 4, D * D)
    if p == 3:
        Y = E.transpose(0, 1, 3, 2).reshape(N * N, D * D)
    else:
        Y = np.einsum('ijab,klbc->ijklca', E, E, optimize=True).reshape(N ** 4, D * D)
    T = (X @ Y.T).reshape([N] * (2 * p))
    order = list(range(0, 2 * p, 2)) + list(range(1, 2 * p, 2))
    return T.transpose(order).reshape(N ** p, N ** p) / D


def fourth_blocks(E):
    """Fourier blocks of the degree 4 transfer matrix, from the projections.

    A common cyclic shift of both model indices conjugates every E[i,j]
    by the same permutation on the column coordinate. This also holds for
    the two models of H^t. Taking the trace of a product removes that
    conjugation, so only rows with first tensor index zero are needed.
    """
    N, D = E.shape[0], E.shape[2]
    # Indices of the product before transposing are j1,i2,j2,i3,j3,i4,j4.
    X = np.einsum('jab,klbc->jklac', E[0], E, optimize=True).reshape(N**3, D*D)
    Y = np.einsum('ijab,klbc->ijklca', E, E, optimize=True).reshape(N**4, D*D)
    T = (X @ Y.T).reshape([N]*7)
    del X, Y
    T = T.transpose(1, 3, 5, 0, 2, 4, 6).reshape(N**3, N, N, N, N)
    # Write both lists as (t, t+a, t+b, t+c). With row t = 0, the
    # column t labels the blocks of the block circulant transfer matrix.
    first = np.empty((N, N**3, N**3), dtype=complex)
    for t in range(N):
        first[t] = np.roll(T[:, t], -t, axis=(1, 2, 3)).reshape(N**3, N**3) / D
    return np.fft.fft(first, axis=0)


def fourth_dimension(Ms, name):
    total = None
    for M in Ms:
        blocks = fourth_blocks(M[name])
        if total is None:
            total = blocks
        else:
            total += blocks
    return sum(fixed_dim([block / len(Ms)]) for block in total)


def fixed_dim(Ts):
    S = sum(np.eye(T.shape[0]) - (T + T.conj().T) / 2 for T in Ts)
    ev = np.linalg.eigvalsh(S)
    return int((ev < 1e-8).sum())


def predicted(k, l, p):
    # (1/k) #{pairs of lists in Z_k^p whose multiplicities agree modulo l}, l = 0 exact
    count = Counter()
    for a in itertools.product(range(k), repeat=p):
        m = np.bincount(a, minlength=k)
        count[tuple(m % l) if l else tuple(m)] += 1
    return sum(v * v for v in count.values()) // k


def phases(k, values):
    z = np.ones((k, k), dtype=complex)
    for (i, j), x in zip(itertools.combinations(range(1, k), 2), values):
        z[i, j], z[j, i] = x, np.conj(x)
    return z


if __name__ == "__main__":
    pmax = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    if pmax not in (3, 4):
        raise SystemExit("Usage: python3 oddsquares.py [3|4]")
    k = 3
    cases = [("one irrational phase", [np.exp(2j * np.pi * np.sqrt(2))], 0),
             ("phases in Z_1", [1.0], 3),
             ("phases in Z_2", [1.0, -1.0], 6)]
    for label, values, l in cases:
        Ms = [models(circulant(k, phases(k, [x]))) for x in values]
        print("order 9,", label)
        for p in range(1, 4):
            Ts = {n: [transfer(M[n], p) for M in Ms] for n in ("P", "Q", "Pt", "Qt")}
            dims = [fixed_dim(Ts[n]) for n in ("P", "Q", "Pt", "Qt")]
            assert dims == [predicted(k, l, p)] * 4
            line = "  degree %d: c_p = %d for all 4 models" % (p, dims[0])
            if p == 3:
                rows, cols = fixed_dim(Ts["P"] + Ts["Q"]), fixed_dim(Ts["Pt"] + Ts["Qt"])
                assert rows == cols == 29 < dims[0]
                line += ", P and Q share %d, columns share %d" % (rows, cols)
            print(line)
            del Ts
        if pmax == 4:
            dims = [fourth_dimension(Ms, n) for n in ("P", "Q", "Pt", "Qt")]
            assert dims == [predicted(k, l, 4)] * 4
            print("  degree 4: c_p = %d for all 4 models" % dims[0])
    k = 5
    rng = np.random.default_rng(20261212)
    M = models(circulant(k, phases(k, np.exp(2j * np.pi * rng.random(6)))))
    dims = [fixed_dim([transfer(M[n], 2)]) for n in ("P", "Q", "Pt", "Qt")]
    assert dims == [2 * k - 1] * 4
    print("order 25: c_2 = %d for all 4 models" % dims[0])
