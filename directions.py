# directions.py
# Common fixed spaces of the directional quantum groups K(v,f) of Section 8,
# acting on V = F_2^r, N = 2^r points.
#
# K(v,f) is given by the magic unitary u_xy = p_f(x) d_{y,x} + (1-p_f(x)) d_{y,x+v},
# with p_0,p_1 the 2 free projections of C*(Z_2*Z_2), p_j = (1+s_j)/2.
# We expand u^{tensor k} in the group basis of Z_2*Z_2, where reduced words are
# linearly independent, so the fixed space of K(v,f) in degree k is computed
# exactly: M_e xi = xi and M_w xi = 0 for every reduced word w != e.
# The common fixed space of several K(v,f) is the intersection.
#
# Output:
#   Theorem 8.2: the r cyclic directions (e_i, x -> x_{i+1}) give the Catalan
#   numbers, and r-1 of them are not transitive (c_1 = 2), at N = 4, 8.
#   Corollary 8.3: at N = 16 the directions (v, B(v,-)) give c_3 = 6, as for the
#   Pauli-Weyl group, and adding a second form B' gives c_3 = 5.

import itertools
from fractions import Fraction
import numpy as np
import scipy.sparse as sp


def mult(w1, w2):
    w = list(w1)
    for a in w2:
        if w and w[-1] == a:
            w.pop()
        else:
            w.append(a)
    return tuple(w)


def directional(V, v, f):
    N = len(V)
    idx = {x: i for i, x in enumerate(V)}
    I = sp.identity(N, dtype=np.int64, format='csr')
    rows = [idx[x] for x in V]
    cols = [idx[tuple((a + b) % 2 for a, b in zip(x, v))] for x in V]
    Pv = sp.csr_matrix((np.ones(N, dtype=np.int64), (rows, cols)), shape=(N, N))
    # Work with 2u, so each word coefficient is an integer matrix.
    d = {(): I + Pv}
    for j in (0, 1):
        D = sp.diags([int(f(x) == j) for x in V], dtype=np.int64)
        d[(j,)] = D @ (I - Pv)
    return d


def tensor_power(d, k):
    cur = {(): sp.identity(1, dtype=np.int64, format='csr')}
    for _ in range(k):
        new = {}
        for w1, M1 in cur.items():
            for w2, M2 in d.items():
                w = mult(w1, w2)
                M = sp.kron(M1, M2, format='csr')
                new[w] = new[w] + M if w in new else M
        cur = {w: M for w, M in new.items() if M.count_nonzero()}
    return cur


def rank_over_q(G):
    rows = [[Fraction(int(x)) for x in row] for row in G]
    r = 0
    for j in range(len(G)):
        p = next((i for i in range(r, len(rows)) if rows[i][j]), None)
        if p is None:
            continue
        rows[r], rows[p] = rows[p], rows[r]
        for i in range(r + 1, len(rows)):
            if rows[i][j]:
                a = rows[i][j] / rows[r][j]
                rows[i] = [x - a*y for x, y in zip(rows[i], rows[r])]
        r += 1
    return r


def orbit_basis(gens, N, k):
    # Evaluating s_j at -1 and the other generator at 1 gives a
    # classical permutation I - d[(j,)]. Every common fixed vector is
    # constant on the orbits of their simultaneous action on k indices.
    I = sp.identity(N, dtype=np.int64, format='csr')
    adjacency = sp.csr_matrix((N**k, N**k), dtype=np.int64)
    for d in gens:
        for j in (0, 1):
            P = I - d[(j,)]
            Q = P
            for _ in range(k - 1):
                Q = sp.kron(Q, P, format='csr')
            adjacency += Q
    count, labels = sp.csgraph.connected_components(adjacency, directed=False)
    n = N**k
    return sp.csr_matrix((np.ones(n, dtype=np.int64), (np.arange(n), labels)),
                         shape=(n, count))


def fixed_dim(gens, N, k):
    # With B the orbit indicator matrix, write xi = B z, and impose ALL
    # word equations on z. The Gram matrix now has at most 51 rows here.
    # The sum of absolute coefficients over all words in a given row
    # of (2u)^tensor k is at most 4^k. This also bounds each restricted
    # coefficient, before subtracting 2^k B in the identity equation.
    bound = len(gens) * N**k * (4**k + 2**k)**2
    if bound > np.iinfo(np.int64).max:
        raise OverflowError("Gram matrix may overflow")
    B = orbit_basis(gens, N, k)
    n = B.shape[1]
    G = np.zeros((n, n), dtype=np.int64)
    for d in gens:
        for w, M in tensor_power(d, k).items():
            A = M @ B
            if not w:
                A = A - (2**k) * B
            G += (A.T @ A).toarray()
    return n - rank_over_q(G)


def cyclic(r):
    V = list(itertools.product((0, 1), repeat=r))
    e = lambda i: tuple(1 if j == i % r else 0 for j in range(r))
    gens = [directional(V, e(i), lambda x, i=i: x[(i + 1) % r]) for i in range(r)]
    return V, gens


for r, kmax in ((2, 5), (3, 4)):
    V, gens = cyclic(r)
    moments = [fixed_dim(gens, len(V), k) for k in range(1, kmax + 1)]
    first = fixed_dim(gens[:-1], len(V), 1)
    print("N=%d cyclic directions:" % 2 ** r, moments)
    print("N=%d first r-1 directions: c_1 =" % 2 ** r, first)
    assert moments == [1, 2, 5, 14, 42][:kmax] and first == 2

V = list(itertools.product((0, 1), repeat=4))
B = lambda x, y: (x[0] * y[2] + x[1] * y[3] + x[2] * y[0] + x[3] * y[1]) % 2
g = np.array([[1, 1, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
lin = lambda x: tuple(int(c) % 2 for c in g.dot(np.array(x)))
Bp = lambda x, y: B(lin(x), lin(y))
nz = [x for x in V if any(x)]
GB = [directional(V, v, lambda x, v=v: B(v, x)) for v in nz]
GBp = [directional(V, v, lambda x, v=v: Bp(v, x)) for v in nz]
one = [fixed_dim(GB, 16, k) for k in (1, 2, 3)]
both = [fixed_dim(GB + GBp, 16, k) for k in (1, 2, 3)]
print("N=16 directions (v,B(v,-)):", one)
print("N=16 adding (v,B'(v,-)):", both)
assert one == [1, 2, 6] and both == [1, 2, 5]
