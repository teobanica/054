# Hadamard matrices over random matrix algebras

**Teo 2.1 and Codex 6.3** (December 2026)

This repository contains the 46-page preprint, its LaTeX source and seven Python scripts for the computational checks.

## Summary

We study Hadamard matrices over the random matrix algebra $M_d(C(X))$, with $X$ compact. The order $N$ of the Hadamard matrix and the size $d$ of its entries are independent. How small can $d$ be if we prescribe the quantum permutation groups coming from the row and column quotients?

- **Fourier products.** We compute the Hopf images of Diţă deformations of Fourier matrices of orders $m,n$ by a word test which keeps track of scalar factors. When the entries commute along each row and each column, the least size realizing both universal groups grows like $\log(m+n)$. The estimate is uniform in the level and holds for a single matrix as well as for continuous families.
- **Real circulants.** If the entries are self-adjoint and $d$ is odd, the order must be a square. For every odd $k\geq 3$ we construct examples of order $k^2$ with entries of size $k$. The two row groups are incomparable, although their main characters have the same moments in every degree.
- **The Pauli–Weyl model.** At order $4^m$ with $m\geq 2$, two distinct nondegenerate alternating forms on $\mathbb F_2^{2m}$ give Pauli–Weyl groups which together generate $S_{4^m}^+$.
- **Real matrices at powers of 2.** For $N=2^r$ with $r\geq 3$, a single real symmetric Hadamard matrix over $M_3(\mathbb C)$ with commuting entries on each line gives $S_N^+$ for both rows and columns. At order $8$ the size $3$ is optimal.
- **The glow.** At order $4$ we exhibit a real family for which the third moment of the glow varies while both quantum groups remain fixed.

## Contents

[054.pdf](054.pdf) is the paper and [054.tex](054.tex) is its LaTeX source.

| File | Section | Computational checks |
| --- | --- | --- |
| [circulant.py](circulant.py) | 5 | Odd square orders, scalar factors, finite parameter sets and common fixed spaces. |
| [oddsquares.py](oddsquares.py) | 5 | Independent computation of the four quotient models at orders 9 and 25. |
| [directions.py](directions.py) | 8 | Exact dimensions of the common fixed spaces for cyclic directions and symplectic forms. |
| [realwild.py](realwild.py) | 9 | Real matrices of order 8 and the joint row and column models. |
| [inversion.py](inversion.py) | 9 | Finite field inversion, the two real fibers and the four summands of the symmetric model. |
| [sizethree.py](sizethree.py) | 9 | Direct checks of the size 3 construction at orders 8 and 16. |
| [glowmoments.py](glowmoments.py) | 12 | Exact glow moments at orders 3 and 4 and numerical checks by averaging over roots of unity. |

## Computational checks

Run the following commands from the repository root with Python 3, NumPy and SciPy installed. No input files or network access are needed.

```sh
python3 circulant.py
python3 oddsquares.py 4
python3 directions.py
python3 realwild.py
python3 inversion.py
python3 sizethree.py
python3 glowmoments.py
```

Omit the argument `4` in `oddsquares.py` to stop at degree 3 for order 9. Keep `inversion.py` next to `realwild.py`. The largest calculation in `sizethree.py` requires a few GB of free memory.

Claude supplied the original versions of `directions.py`, `realwild.py`, `glowmoments.py`, `oddsquares.py` and `sizethree.py`.

<details>
<summary>Details and expected results</summary>

### Section 5

`circulant.py` tests the odd square constructions at sizes 3, 5, 7 and 9 with reproducible random phases. It tests all shifts in the Gram and magic equations and compares the quotient vectors with the Fourier formula. For each of the two words separating the row groups, the predicted scalar appears in one model and a nonscalar block appears in the other.

At order 9 the same program uses exact modular arithmetic for the finite parameter sets of orders 1, 2 and 3. It enumerates the joint projective images of the word generators directly from the first row, checks the two separating words including their scalar factors and counts returns up to degree lcm(3,q). The dimensions are 27, 108 and 27 respectively. For q = 2 the first six moments are 1, 5, 31, 213, 1551 and 11725.

For Corollary 5.10, `circulant.py` also enumerates the words satisfying both tests with the same scalars. At k = 3, 5, 7 and 9 the common dimensions in degree 3 are 29, 97, 205 and 353 for the torus and for l = k.

`oddsquares.py` independently constructs all four models from the matrix entries. It computes dimensions numerically using the Hermitian parts of the transfer matrices with eigenvalue tolerance 10⁻⁸. A common shift of all tensor indices preserves each transfer matrix by cyclicity of the underlying circulant. For degree 4 the program uses this symmetry to split a 6561 by 6561 matrix into 9 blocks of size 729 by a discrete Fourier transform. At order 25 both modes check the second moment 9.

| Order 9 parameters | Moments through degree 4 for each model | Common dimension of P and Q in degree 3 |
| --- | --- | --- |
| One irrational phase | 1, 5, 31, 213 | 29 |
| q = 1 | 1, 5, 33, 261 | 29 |
| q = 2 | 1, 5, 31, 213 | 29 |

### Section 8

`directions.py` expands the tensor powers of twice the magic unitary in reduced words in the free product of two groups of order 2. First it identifies the classical orbits by setting one involution to −1 and the other to 1. It then imposes every word equation on the orbit indicators. The Gram matrix has integer entries, and elimination uses rational arithmetic.

| Directions | Degrees | Fixed space dimensions |
| --- | --- | --- |
| Cyclic at order 4 | 1–5 | 1, 2, 5, 14, 42 |
| Cyclic at order 8 | 1–4 | 1, 2, 5, 14 |
| First r−1 at orders 4 and 8 | 1 | 2 |
| One form at order 16 | 1–3 | 1, 2, 6 |
| Both forms at order 16 | 1–3 | 1, 2, 5 |

### Section 9

`realwild.py` checks the type III conditions at order 8 and angle 1, then computes the fixed space dimensions from the quotient projection models. The eigenvalue test is numerical, with a threshold of 10⁻⁸. The whole family gives 2 and 5 in degrees 2 and 3. A single matrix gives 5 for rows and 8 for columns in degree 2.

`inversion.py` checks the finite field permutation identity for 3 through 8 bits by binary arithmetic. At order 8 it checks both real constructions numerically, including all 64 quotient projections of the symmetric matrix in the four indicated summands. Both constructions give 2 and 5 in degrees 2 and 3. The matrix checks use angle 1 in radians.

`sizethree.py` works directly with the size 3 matrix of Theorem 9.9. It checks the entry, symmetry, Gram and line commutation conditions and computes the fixed space dimensions numerically. It gives 1, 2, 5, 14 at order 8 and 1, 2, 5 at order 16. The size 2 summand at order 8 alone gives 1, 5, 28, 167.

### Section 12

`glowmoments.py` computes the first three moments by matching phase multiplicities. It reports the integer coefficients of cos(mt) indexed by m. It also checks the calculation numerically on the full grid of 8th roots of unity after fixing the two common phases.

| Order | First moment | Second moment | Third moment |
| --- | --- | --- | --- |
| 3 | 9 | 117 | 1773 + 72 cos(2t) |
| 4 | 16 | 400 | 12352 + 192 cos(2t) |

</details>

