"""Numerical and exact checks for the odd square circulants of Section 5.

Use the actual matrix products to extract the Fourier lines and the shift
matrices. Check the word with all steps 1, including its nontrivial scalar.
Requires NumPy.
"""
import numpy as np


def example(k, rng):
    z = np.ones((k, k), dtype=complex)
    for i in range(1, k):
        for j in range(i + 1, k):
            z[i, j] = np.exp(2j * np.pi * rng.random())
            z[j, i] = z[i, j].conjugate()
    w = np.exp(2j * np.pi / k)
    entries = np.zeros((k * k, k, k), dtype=complex)
    j = np.arange(k)
    for t, a in enumerate(entries):
        u, v = t % k, t // k
        a[(u-j) % k, j] = z[j, (u-j) % k] * w**(v*(u-2*j))
    return z, w, entries


def verify_magic(a):
    # The two sums in the proof of Theorem 5.4. The middle product
    # runs through all positions x for each nonzero cyclic shift.
    k = a.shape[1]
    assert np.allclose(a, a.conj().transpose(0, 2, 1))
    assert np.allclose(a @ a, np.eye(k))
    err = 0.0
    for s in range(1, k*k):
        shifted = np.roll(a, -s, axis=0)
        pairs = a @ shifted
        err = max(err, np.max(np.abs(pairs.sum(axis=0))))
        for middle in pairs:
            err = max(err, np.max(np.abs((a @ middle @ shifted).sum(axis=0))))
    assert err < 1e-9
    return err


def verify_lines(z, w, a):
    k = len(z)
    n = k*k
    col = np.arange(n)
    v, c = np.divmod(col, k)
    u = np.arange(k)
    shift = np.roll(np.eye(k), 1, axis=0)
    # P uses the product row_i row_j and Q uses the reversed product.
    separated = [False, False]
    for r in range(k):
        for d in range(k):
            gp = np.eye(k)
            gq = np.eye(k)
            revp = np.eye(k)
            revq = np.eye(k)
            for i in range(k):
                j = (i-r) % k
                left, right = a[(col-i) % n], a[(col-j) % n]
                line_p = (left @ right)[:, d, (d+r) % k]
                line_q = (right @ left)[:, d, (d-r) % k]
                x = (c-i) % k
                ei, ej = (c < i).astype(int), (c < j).astype(int)
                phase = (z[(d+r) % k, (x-d) % k] * z[d, (x-d) % k].conj()
                         * w**((ei-ej)*(x-2*d) + r*ej))
                assert np.allclose(line_p, w**(-r*v)*phase)
                # Reversal of c on Q restores the same inner label I-J.
                fp = line_p[:k]
                fq = line_q[(-u) % k]
                assert np.allclose(line_q, w**(r*v)*line_q[c])
                for step in range(1, k):
                    high = a[(col-i-k*step) % n]
                    p = (high @ right)[:, d, (d+r) % k] / line_p
                    q = (right @ high)[:, d, (d-r) % k] / line_q
                    assert np.allclose(p, p[0]*w**(step*c))
                    assert np.allclose(q, q[0]*w**(-step*c))
                # The two separating words have opposite copy orders.
                # A cyclic change of their starting index preserves scalarity.
                p_step = (fp[:, None]*shift)*fp.conj()
                q_step = (fq[:, None]*shift)*fq.conj()
                gp, revp = gp @ p_step, p_step @ revp
                gq, revq = q_step @ gq, revq @ q_step
            assert np.allclose(gp, w**(-r)*np.eye(k))
            assert np.allclose(gq, w**(-r)*np.eye(k))
            separated[0] |= not np.allclose(revp, revp[0, 0]*np.eye(k))
            separated[1] |= not np.allclose(revq, revq[0, 0]*np.eye(k))
    assert all(separated)
    # See directly that the normalized first row generates all matrix units.
    assert np.allclose(a[0] @ a[k], np.diag(w**(-2*u)))
    for i in u:
        assert np.isclose(a[i, i, 0], 1)
        assert np.isclose(a[i, 0, i], 1)


def finite_test(q, s):
    """Enumerate simultaneous projective images at k=3 by integer arithmetic.

    Use exponents modulo lcm(3,q). A state records the common displacement
    and every column weight, modulo just one scalar per outer summand.
    """
    import math
    from collections import Counter
    k = 3
    level = math.lcm(k, q)
    phases = np.zeros((q, k, k), dtype=int)
    phases[:, 1, 2] = np.arange(q)*(level//q)
    phases[:, 2, 1] = -phases[:, 1, 2]

    def entry(t, b):
        v, u = divmod(t % (k*k), k)
        target = (u-b) % k
        return target, phases[:, b, target] + v*(u-2*b)*(level//k)

    # Read each quotient directly from the first row at I=J=0.
    weights = np.zeros((k, k, k, q, k), dtype=int)
    for i, r, d, c in np.ndindex(k, k, k, k):
        a, b = i, (i-r) % k
        if s == -1:
            a, b = b, a
        middle, one = entry(c-b, (d+s*r) % k)
        end, two = entry(c-a, middle)
        assert end == d
        weights[i, r, d, :, c] = one + two
    zero = np.zeros_like(weights[0])

    def step(state, i, y):
        pos, vector = state
        new = (pos+s*y) % k
        return new, (vector + np.roll(weights[i], -new, axis=-1)
                     - np.roll(weights[i], -pos, axis=-1)) % level

    def key(state):
        pos, v = state
        return pos, ((v - v[:, :1, :1, :1]) % level).tobytes()

    unit = key((0, zero))
    states = [(0, zero)]
    indices = {unit: 0}
    transitions = []
    for state in states:
        row = []
        for i, y in np.ndindex(k, k):
            child = step(state, i, y)
            code = key(child)
            if code not in indices:
                indices[code] = len(states)
                states.append(child)
            row.append(indices[code])
        transitions.append(row)
    assert len(states) == level**(k-1)

    counts = Counter({0: 1})
    moments = []
    for p in range(1, level+1):
        more = Counter()
        for index, count in counts.items():
            for child in transitions[index]:
                more[child] += count
        counts = more
        assert counts[0] % k == 0
        total = 0
        for a in range(p+1):
            for b in range(p+1-a):
                total += (math.comb(p, a)*math.comb(p-a, b))**2
        expected = total//k + (k-1 if p == level else 0)
        assert counts[0]//k == expected
        moments.append(expected)

    for sign in (1, -1):
        state = (0, zero)
        for c in range(k):
            state = step(state, (sign*c) % k, 1)
        if sign == -s:
            assert key(state) == unit
            assert np.all((state[1] + np.arange(k)[:, None, None, None]
                           * (level//k)) % level == 0)
        elif level == k:
            assert key(state) == unit and np.all(state[1] == 0)
        else:
            assert key(state) != unit
    print(f"q = {q}, s = {s:+}, dimension {k*len(states)}, moments {moments}")


def common_third(k, level=0):
    """Count length-three words for the direct sum in Corollary 5.10.

    Enumerate all three copy indices and all closed paths. The term
    -sum_{i_j<r} y_j is common to the two signs, so the scalar comparison
    only needs the signed carry term at r = 1.
    """
    from itertools import product
    count = 0
    for i, j, h, c1, c2 in product(range(k), repeat=5):
        scalars = []
        for s in (1, -1):
            nu = [0]*k
            for index, left, right in ((i, 0, c1), (j, c1, c2), (h, c2, 0)):
                nu[(s*left-index) % k] += 1
                nu[(s*right-index) % k] -= 1
            if any((v % level if level else v) for v in nu):
                break
            carry = sum(x*v for x, v in enumerate(nu))
            assert carry % k == 0
            scalars.append((s*(carry//k)) % k)
        if len(scalars) == 2 and scalars[0] == scalars[1]:
            count += 1
    assert count == k*(5*k*k-6*k+2)
    print(f"k = {k}, l = {level or 'infinity'}, common c_3 = {count//k}")


if __name__ == "__main__":
    rng = np.random.default_rng(20261212)
    for size in (3, 5, 7, 9):
        phases, root, entries = example(size, rng)
        error = verify_magic(entries)
        verify_lines(phases, root, entries)
        print(f"k = {size}, N = {size*size}, max residual {error:.2e}, "
              "quotient lines and word phases OK")
    for q in (1, 2, 3):
        for s in (1, -1):
            finite_test(q, s)
    for k in (3, 5, 7, 9):
        common_third(k)
        common_third(k, k)
