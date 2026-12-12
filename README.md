# Hadamard matrices over random matrix algebras

These seven programs accompany Sections 5, 8, 9 and 12. Claude supplied the original versions of `directions.py`, `realwild.py`, `glowmoments.py`, `oddsquares.py` and `sizethree.py`. The checks include exact elimination in Section 8 and an independent calculation with integer coefficients in Section 12.

Run the following commands in this directory with Python 3, NumPy and SciPy installed. No input files or network access are needed.

```sh
python3 circulant.py
python3 oddsquares.py 4
python3 directions.py
python3 realwild.py
python3 inversion.py
python3 sizethree.py
python3 glowmoments.py
```

## Section 5

`circulant.py` tests the odd square constructions at sizes 3, 5, 7 and 9 with reproducible random phases. It tests all shifts in the Gram and magic equations and compares the quotient vectors with the Fourier formula. For each of the two words separating the row groups, the predicted scalar appears in one model and a nonscalar block appears in the other.

At order 9 the same program uses exact modular arithmetic for the finite parameter sets of orders 1, 2 and 3. It enumerates the joint projective images of the word generators directly from the first row, checks the two separating words including their scalar factors and counts returns up to degree lcm(3,q). The dimensions are 27, 108 and 27 respectively. For q = 2 the first six moments are 1, 5, 31, 213, 1551 and 11725.

For Corollary 5.10, `circulant.py` also enumerates the words satisfying both tests with the same scalars. At k = 3, 5, 7 and 9 the common dimensions in degree 3 are 29, 97, 205 and 353 for the torus and for l = k.

`oddsquares.py` independently constructs all four models from the matrix entries. It computes dimensions numerically using the Hermitian parts of the transfer matrices with eigenvalue tolerance 10⁻⁸. A common shift of all tensor indices preserves each transfer matrix by cyclicity of the underlying circulant. For degree 4 the program uses this symmetry to split a 6561 by 6561 matrix into 9 blocks of size 729 by a discrete Fourier transform. Omit the argument `4` to stop at degree 3 for order 9. Both modes also check the second moment 9 at order 25.

| Order 9 parameters | Moments through degree 4 for each model | Common dimension of P and Q in degree 3 |
| --- | --- | --- |
| One irrational phase | 1, 5, 31, 213 | 29 |
| q = 1 | 1, 5, 33, 261 | 29 |
| q = 2 | 1, 5, 31, 213 | 29 |

## Section 8

`directions.py` expands the tensor powers of twice the magic unitary in reduced words in the free product of two groups of order 2. First it identifies the classical orbits by setting one involution to −1 and the other to 1. It then imposes every word equation on the orbit indicators. The Gram matrix has integer entries, and elimination uses rational arithmetic.

| Directions | Degrees | Fixed space dimensions |
| --- | --- | --- |
| Cyclic at order 4 | 1–5 | 1, 2, 5, 14, 42 |
| Cyclic at order 8 | 1–4 | 1, 2, 5, 14 |
| First r−1 at orders 4 and 8 | 1 | 2 |
| One form at order 16 | 1–3 | 1, 2, 6 |
| Both forms at order 16 | 1–3 | 1, 2, 5 |

## Section 9

`realwild.py` checks the type III conditions at order 8 and angle 1, then computes the fixed space dimensions from the quotient projection models. The eigenvalue test is numerical, with a threshold of 10⁻⁸. The whole family gives 2 and 5 in degrees 2 and 3. A single matrix gives 5 for rows and 8 for columns in degree 2.

Keep `inversion.py` next to `realwild.py`. It checks the finite field permutation identity for 3 through 8 bits by binary arithmetic. At order 8 it checks both real constructions numerically, including all 64 quotient projections of the symmetric matrix in the four indicated summands. Both constructions give 2 and 5 in degrees 2 and 3. The matrix checks use angle 1 in radians.

`sizethree.py` works directly with the size 3 matrix of Theorem 9.9. It checks the entry, symmetry, Gram and line commutation conditions and computes the fixed space dimensions numerically. It gives 1, 2, 5, 14 at order 8 and 1, 2, 5 at order 16. The size 2 summand at order 8 alone gives 1, 5, 28, 167. This program needs a few GB of free memory.

## Section 12

`glowmoments.py` computes the first three moments by matching phase multiplicities. It reports the integer coefficients of cos(mt) indexed by m. It also checks the calculation numerically on the full grid of 8th roots of unity after fixing the two common phases.

| Order | First moment | Second moment | Third moment |
| --- | --- | --- | --- |
| 3 | 9 | 117 | 1773 + 72 cos(2t) |
| 4 | 16 | 400 | 12352 + 192 cos(2t) |
