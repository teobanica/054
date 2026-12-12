# glowmoments.py
# Glow moments M_k = E(tr_d((Y^*Y)^k)), Y = sum_ij conj(a_i) b_j H_ij, of Section 12,
# for independent uniform phase vectors a,b.
#
# Y^*Y is invariant under a common phase of all a_i, and of all b_j, so we fix
# a_0 = b_0 = 1. In (Y^*Y)^3 each phase occurs with exponent between -3 and 3,
# so averaging over 8th roots of unity gives the exact expectation.
# Compute the coefficients with integers, then check the full grid numerically.
#
# Output: M_1 = N^2, M_2 = 2N^4 - 2N^3 + N^2, and
#   M_3(t) - M_3(0) = 72(cos 2t - 1)   for the order 3 type II family of Prop 12.3,
#   M_3(t) - M_3(0) = 192(cos 2t - 1)  for the real type III family H(A,D) of Theorem 12.4.

import itertools
import numpy as np

A = np.diag([1.0, -1.0])
I2 = np.eye(2)


def D(t):
    return np.array([[np.cos(t), np.sin(t)], [np.sin(t), -np.cos(t)]])


def moments(H, kmax=3, q=8):
    N = H.shape[0]
    roots = np.exp(2j * np.pi * np.arange(q) / q)
    M = np.zeros(kmax)
    count = 0
    for av in itertools.product(range(q), repeat=N - 1):
        a = np.concatenate([[1], roots[list(av)]])
        for bv in itertools.product(range(q), repeat=N - 1):
            b = np.concatenate([[1], roots[list(bv)]])
            Y = np.einsum('i,j,ijab->ab', a.conj(), b, H)
            W = Y.conj().T @ Y
            P = np.eye(2)
            for k in range(kmax):
                P = P @ W
                M[k] += np.real(np.trace(P)) / 2
            count += 1
    return M / count


def phase_pairs(N, k):
    # The average over 8th roots selects matching multiplicities on
    # starred and unstarred positions, since k <= 3. Interleave them.
    for a in itertools.product(range(N), repeat=k):
        for b in sorted(set(itertools.permutations(a))):
            yield [entry for pair in zip(a, b) for entry in pair]


def exact_moment(N, k):
    # Each entry is sign * w^p * R where w^3 = 1. On the real plane R
    # sends z to exp(i*m*t) times either z or conjugate(z). Write these
    # 2 cases as parity 0,1. The underlying I, A and D are symmetric,
    # so on starred positions only the exponent p changes sign.
    if N == 3:
        matrix = [[(1, (i*j) % 3, int(i == 2), int(i != 0))
                   for j in range(3)] for i in range(3)]
    elif N == 4:
        signs = [[1,1,1,1], [1,-1,1,-1], [1,1,-1,-1], [1,-1,-1,1]]
        matrix = [[(signs[i][j], 0, int(i >= 2 and j % 2 == 1),
                    int(i // 2 == j % 2)) for j in range(4)] for i in range(4)]
    else:
        raise ValueError(N)
    pairs = list(phase_pairs(N, k))
    counts = {}
    for rows in pairs:
        for cols in pairs:
            sign, phase, angle, parity = 1, 0, 0, 0
            for pos, (i, j) in enumerate(zip(rows, cols)):
                a, p, m, flip = matrix[i][j]
                sign *= a
                phase += p if pos % 2 else -p
                angle += -m if parity else m
                parity ^= flip
            # Reflections have trace zero. The normalized trace of a
            # rotation by m*t is cos(m*t).
            if not parity:
                counts.setdefault(abs(angle), [0, 0, 0])[phase % 3] += sign
    out = {}
    for m, (a, b, c) in sorted(counts.items()):
        assert b == c
        if a != b:
            out[m] = a - b  # w + w^2 = -1
    return out


def order_three(t):
    w = np.exp(2j * np.pi / 3)
    U = [I2, A, D(t)]
    return np.array([[w ** (i * j) * U[i] for j in range(3)] for i in range(3)])


def order_four(t):
    U, V = A, D(t)
    return np.array([[U, I2, U, I2], [U, -I2, U, -I2],
                     [I2, V, -I2, -V], [I2, -V, -I2, V]])


for name, family, N, c in (("order 3 type II", order_three, 3, 72),
                           ("order 4 H(A,D)", order_four, 4, 192)):
    print(name)
    exact = [exact_moment(N, k) for k in (1, 2, 3)]
    print("  Exact M_1, M_2, M_3 by cosine frequency:", exact)
    assert exact[:2] == [{0: N**2}, {0: 2*N**4 - 2*N**3 + N**2}]
    assert exact[2] == {0: exact[2][0], 2: c}
    m0 = moments(family(0.0))
    np.testing.assert_allclose(m0, [sum(d.values()) for d in exact], rtol=0, atol=1e-8)
    print("  M_1, M_2 =", np.round(m0[:2], 8), " formulas:", N ** 2, 2 * N ** 4 - 2 * N ** 3 + N ** 2)
    for t in (0.3, 0.7, 1.1):
        mt = moments(family(t))
        expected = [sum(a*np.cos(m*t) for m, a in d.items()) for d in exact]
        np.testing.assert_allclose(mt, expected, rtol=0, atol=1e-8)
        print("  t=%.1f  M_3(t)-M_3(0) = %.8f   %d(cos 2t - 1) = %.8f"
              % (t, mt[2] - m0[2], c, c * (np.cos(2 * t) - 1)))
