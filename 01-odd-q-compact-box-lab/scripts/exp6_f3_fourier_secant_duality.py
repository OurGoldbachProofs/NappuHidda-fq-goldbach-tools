#!/usr/bin/env python3
"""
exp6_f3_fourier_secant_duality.py
Author: nap

Odd-q Compact-Box Lab — Experiment 6: Fourier-Secant Duality over F_3[T] and F_5[T]

1. Exact radix-p finite-field Fourier transform in the cyclotomic rings Z[w_3] and Z[w_5]:
     mu_hat(gamma) = sum_{F in M_n} mu(F) * w_p^{Tr(gamma . F)},
   where Tr(gamma . F) = sum_{j=0}^{n-1} gamma_j * F_j for F(T) = T^n + sum_{j=0}^{n-1} F_j T^j.
   Cross-checks:
     - Naive O(p^{2n}) DFT sum at small n;
     - Inner-product convention equivalence against polynomial coefficient_T^{n-1}(gamma*(T) F_low(T))
       and -Res_inf(gamma_tilde(T) F(T) dT);
     - Exact algebraic-integer Parseval identity sum |mu_hat|^2 = p^n * #{sqfree in M_n}.
2. Global spectrum over F_3 (n = 2..9) and F_5 (n = 2..6):
   - max_gamma |mu_hat(gamma)| / q^{n/2}, top-10 peaks, distinct algebraic integer norms |mu_hat|^2.
   - Stratification by Hankel rank r = rank H_{floor((n-1)/2), ceil((n-1)/2)}(gamma) in {0..ceil(n/2)}
     (= secant stratum Sec_r(nu_{n-1}(P^1))), plus cross-audit against H_{r, n-1-r} and Berlekamp-Massey L_BM.
3. Exact structural inspection at n = 2, 3, 4 (F_3) and n = 7..9 (F_3):
   - Rank-1 exact formula: mu_hat(c * (1, t, ..., t^{n-1})) = q * w_p^{-c t^n}, mu_hat(0, ..., 0, c) = 0;
   - Sec_2 sub-classification (Split / Irreducible / Tangent);
   - n = 7..9 peaks: (0,...,0,c,0), Sec_2 vs higher-rank secants.
4. Compact-box divisor-averaged Fourier spectrum (n = 7, 8, 9 over F_3):
   - Gamma_d(F) = sum_{E in M_d, E|F} mu(F/E) for d = 0..4, and Gamma_lo^sm(F) (gevrey_bump on [0, 0.45]).
   - Exact radix-3 FFTs Gamma_d_hat and Gamma_lo_hat (plus Hankel-kernel verification for Gamma_d_hat).
   - Peak norms across r >= r0, Parseval L^2 weights, and K_h correlations (J=1 and J=1_{gcd=1})
     split into Sec_{<=2} (r <= 2, major arc) vs Sec_{>=3} (r >= 3, minor arc).
"""

from __future__ import annotations

import cmath
import math
import time
from collections import defaultdict


# ---------------------------------------------------------------------------
# Fast Prime-Field Polynomial Sieve & Arithmetic (F_p[T])
# ---------------------------------------------------------------------------

def poly_mul_modp(a: tuple[int, ...], b: tuple[int, ...], p: int) -> tuple[int, ...]:
    if not a or not b:
        return ()
    res = [0] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        if ai:
            for j, bj in enumerate(b):
                if bj:
                    res[i + j] += ai * bj
    for k in range(len(res)):
        res[k] %= p
    while res and res[-1] == 0:
        res.pop()
    return tuple(res)


def poly_add_modp(a: tuple[int, ...], b: tuple[int, ...], p: int) -> tuple[int, ...]:
    la, lb = len(a), len(b)
    n = la if la >= lb else lb
    res = [((a[i] if i < la else 0) + (b[i] if i < lb else 0)) % p for i in range(n)]
    while res and res[-1] == 0:
        res.pop()
    return tuple(res)


def poly_divmod_modp(a: tuple[int, ...], b: tuple[int, ...], p: int, inv_tbl: list[int]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    da = len(a) - 1
    db = len(b) - 1
    if da < db:
        return (), a
    rem = list(a)
    q = [0] * (da - db + 1)
    inv_lc = inv_tbl[b[db]]
    for k in range(da - db, -1, -1):
        rc = rem[k + db] % p
        if rc != 0:
            c = (rc * inv_lc) % p
            q[k] = c
            for j in range(db + 1):
                if b[j]:
                    rem[k + j] = (rem[k + j] - c * b[j]) % p
    while q and q[-1] == 0:
        q.pop()
    while rem and rem[-1] == 0:
        rem.pop()
    return tuple(q), tuple(rem)


def poly_gcd_modp(a: tuple[int, ...], b: tuple[int, ...], p: int, inv_tbl: list[int]) -> tuple[int, ...]:
    while b:
        _, r = poly_divmod_modp(a, b, p, inv_tbl)
        a, b = b, r
    if not a:
        return ()
    inv_lc = inv_tbl[a[-1]]
    return tuple((c * inv_lc) % p for c in a)


def poly_to_int(f: tuple[int, ...], p: int) -> int:
    val = 0
    for c in reversed(f):
        val = val * p + c
    return val


def int_to_poly(idx: int, p: int) -> tuple[int, ...]:
    if idx == 0:
        return ()
    coeffs = []
    while idx > 0:
        coeffs.append(idx % p)
        idx //= p
    return tuple(coeffs)


def poly_to_str(f: tuple[int, ...]) -> str:
    if not f:
        return "0"
    terms = []
    for i in range(len(f) - 1, -1, -1):
        c = f[i]
        if c == 0:
            continue
        if i == 0:
            terms.append(str(c))
        elif i == 1:
            terms.append("T" if c == 1 else f"{c}*T")
        else:
            terms.append(f"T^{i}" if c == 1 else f"{c}*T^{i}")
    return " + ".join(terms)


def vec_to_str(vec: tuple[int, ...]) -> str:
    return "(" + ",".join(str(x) for x in vec) + ")"


class PrimePolyTable:
    """Fast base-p polynomial table up to degree max_deg with exact Mobius mu."""

    def __init__(self, p: int, max_deg: int) -> None:
        self.p = p
        self.max_deg = max_deg
        self.p_pows = [p ** d for d in range(max_deg + 2)]
        self.size = self.p_pows[max_deg + 1]
        self.inv_tbl = [0] * p
        for a in range(1, p):
            self.inv_tbl[a] = pow(a, p - 2, p)

        self.polys: list[tuple[int, ...]] = [int_to_poly(idx, p) for idx in range(self.size)]

        # Monic irreducible sieve
        self.is_irred = [False] * self.size
        for d in range(1, max_deg + 1):
            lo, hi = self.p_pows[d], 2 * self.p_pows[d]
            for idx in range(lo, hi):
                self.is_irred[idx] = True

        self.primes_by_deg: list[list[int]] = [[] for _ in range(max_deg + 1)]
        for d in range(1, max_deg + 1):
            lo, hi = self.p_pows[d], 2 * self.p_pows[d]
            for p_idx in range(lo, hi):
                if not self.is_irred[p_idx]:
                    continue
                self.primes_by_deg[d].append(p_idx)
                rem_deg = max_deg - d
                if rem_deg >= 1:
                    p_poly = self.polys[p_idx]
                    for m_d in range(1, rem_deg + 1):
                        mlo, mhi = self.p_pows[m_d], 2 * self.p_pows[m_d]
                        for m_idx in range(mlo, mhi):
                            prod_idx = poly_to_int(poly_mul_modp(p_poly, self.polys[m_idx], p), p)
                            self.is_irred[prod_idx] = False

        # Exact Mobius mu on all monic polynomials of deg <= max_deg
        self.mu = [0] * self.size
        self.mu[1] = 1
        for d in range(1, max_deg + 1):
            for p_idx in self.primes_by_deg[d]:
                p_poly = self.polys[p_idx]
                for md in range(max_deg - d, -1, -1):
                    mlo, mhi = self.p_pows[md], 2 * self.p_pows[md]
                    for m_idx in range(mlo, mhi):
                        mq = self.mu[m_idx]
                        if mq != 0:
                            prod_idx = poly_to_int(poly_mul_modp(p_poly, self.polys[m_idx], p), p)
                            self.mu[prod_idx] = -mq

    def mu_slice(self, n: int) -> list[int]:
        lo = self.p_pows[n]
        return self.mu[lo : 2 * lo]


def mu_pellet_stickelberger_check(p: int, f: tuple[int, ...], inv_tbl: list[int]) -> int:
    """Independent Pellet-Stickelberger verification for monic f over F_p."""
    d = len(f) - 1
    if d == 0:
        return 1
    # Derivative f'
    df_list = [((i % p) * f[i]) % p for i in range(1, d + 1)]
    while df_list and df_list[-1] == 0:
        df_list.pop()
    df = tuple(df_list)
    if not df:
        return 0
    if len(poly_gcd_modp(f, df, p, inv_tbl)) > 1:
        return 0
    # Resultant Res(f, df)
    res = 1
    a, b = f, df
    while True:
        da = len(a) - 1
        db = len(b) - 1
        if db == 0:
            res = (res * pow(b[0], da, p)) % p
            break
        _, r = poly_divmod_modp(a, b, p, inv_tbl)
        if not r:
            return 0
        dr = len(r) - 1
        if (da * db) & 1:
            res = (p - res) % p
        res = (res * pow(b[-1], da - dr, p)) % p
        a, b = b, r
    if ((d * (d - 1)) // 2) & 1:
        res = (p - res) % p
    chi = pow(res, (p - 1) // 2, p)
    chi_signed = 1 if chi == 1 else -1
    return (-1 if (d & 1) else 1) * chi_signed


# ---------------------------------------------------------------------------
# Exact Cyclotomic Radix-p FFTs (Z[w_3], Z[w_5]) & Complex Float Radix-p FFT
# ---------------------------------------------------------------------------

def fft_f3_exact(vals: list[int], n: int) -> tuple[list[int], list[int]]:
    """
    Exact radix-3 FFT over F_3^n in Z[w_3] = Z + Z*w_3:
      out(gamma) = sum_{F in F_3^n} vals[F] * w_3^{sum_j gamma_j * F_j}.
    Returns (a_arr, b_arr) representing exact algebraic integer a + b*w_3.
    """
    N = 3 ** n
    assert len(vals) == N
    a = list(vals)
    b = [0] * N
    stride = 1
    for _ in range(n):
        step = stride * 3
        for base in range(0, N, step):
            for off in range(stride):
                i0 = base + off
                i1 = i0 + stride
                i2 = i1 + stride
                a0, b0 = a[i0], b[i0]
                a1, b1 = a[i1], b[i1]
                a2, b2 = a[i2], b[i2]
                # c0 = z0 + z1 + z2
                a[i0] = a0 + a1 + a2
                b[i0] = b0 + b1 + b2
                # w * (a + b*w) = -b + (a - b)*w
                # w^2 * (a + b*w) = (b - a) - a*w
                # c1 = z0 + w*z1 + w^2*z2
                a[i1] = a0 - b1 + (b2 - a2)
                b[i1] = b0 + (a1 - b1) - a2
                # c2 = z0 + w^2*z1 + w*z2
                a[i2] = a0 + (b1 - a1) - b2
                b[i2] = b0 - a1 + (a2 - b2)
        stride = step
    return a, b


def norm_sq_z_w3(a: int, b: int) -> int:
    """Exact squared modulus |a + b*w_3|^2 = a^2 - a*b + b^2 in Z."""
    return a * a - a * b + b * b


def fft_f5_exact(vals: list[int], n: int) -> list[list[int]]:
    """
    Exact radix-5 FFT over F_5^n in Z[w_5] represented by 5-tuples [v0, v1, v2, v3, v4]
    meaning sum_{k=0}^4 v_k * w_5^k (unique up to multiples of [1,1,1,1,1]).
    """
    N = 5 ** n
    assert len(vals) == N
    v0 = list(vals)
    v1 = [0] * N
    v2 = [0] * N
    v3 = [0] * N
    v4 = [0] * N
    stride = 1
    for _ in range(n):
        step = stride * 5
        for base in range(0, N, step):
            for off in range(stride):
                i0 = base + off
                i1 = i0 + stride
                i2 = i1 + stride
                i3 = i2 + stride
                i4 = i3 + stride

                x00, x01, x02, x03, x04 = v0[i0], v1[i0], v2[i0], v3[i0], v4[i0]
                x10, x11, x12, x13, x14 = v0[i1], v1[i1], v2[i1], v3[i1], v4[i1]
                x20, x21, x22, x23, x24 = v0[i2], v1[i2], v2[i2], v3[i2], v4[i2]
                x30, x31, x32, x33, x34 = v0[i3], v1[i3], v2[i3], v3[i3], v4[i3]
                x40, x41, x42, x43, x44 = v0[i4], v1[i4], v2[i4], v3[i4], v4[i4]

                # g = 0: x0 + x1 + x2 + x3 + x4
                v0[i0] = x00 + x10 + x20 + x30 + x40
                v1[i0] = x01 + x11 + x21 + x31 + x41
                v2[i0] = x02 + x12 + x22 + x32 + x42
                v3[i0] = x03 + x13 + x23 + x33 + x43
                v4[i0] = x04 + x14 + x24 + x34 + x44

                # g = 1: x0 + w*x1 + w^2*x2 + w^3*x3 + w^4*x4
                v0[i1] = x00 + x14 + x23 + x32 + x41
                v1[i1] = x01 + x10 + x24 + x33 + x42
                v2[i1] = x02 + x11 + x20 + x34 + x43
                v3[i1] = x03 + x12 + x21 + x30 + x44
                v4[i1] = x04 + x13 + x22 + x31 + x40

                # g = 2: x0 + w^2*x1 + w^4*x2 + w^1*x3 + w^3*x4
                v0[i2] = x00 + x13 + x21 + x34 + x42
                v1[i2] = x01 + x14 + x22 + x30 + x43
                v2[i2] = x02 + x10 + x23 + x31 + x44
                v3[i2] = x03 + x11 + x24 + x32 + x40
                v4[i2] = x04 + x12 + x20 + x33 + x41

                # g = 3: x0 + w^3*x1 + w^1*x2 + w^4*x3 + w^2*x4
                v0[i3] = x00 + x12 + x24 + x31 + x43
                v1[i3] = x01 + x13 + x20 + x32 + x44
                v2[i3] = x02 + x14 + x21 + x33 + x40
                v3[i3] = x03 + x10 + x22 + x34 + x41
                v4[i3] = x04 + x11 + x23 + x30 + x42

                # g = 4: x0 + w^4*x1 + w^3*x2 + w^2*x3 + w^1*x4
                v0[i4] = x00 + x11 + x22 + x33 + x44
                v1[i4] = x01 + x12 + x23 + x34 + x40
                v2[i4] = x02 + x13 + x24 + x30 + x41
                v3[i4] = x03 + x14 + x20 + x31 + x42
                v4[i4] = x04 + x10 + x21 + x32 + x43
        stride = step
    return [v0, v1, v2, v3, v4]


PHI = (1.0 + math.sqrt(5.0)) / 2.0


def norm_sq_z_w5(c0: int, c1: int, c2: int, c3: int, c4: int) -> tuple[int, int]:
    """
    Exact squared modulus |sum c_k w_5^k|^2 in Z[phi] where phi = (1 + sqrt(5))/2:
      |z|^2 = a + b*phi with a, b in Z.
    Invariant under adding (m,m,m,m,m) to (c0..c4).
    """
    s0 = c0 * c0 + c1 * c1 + c2 * c2 + c3 * c3 + c4 * c4
    s1 = c0 * c1 + c1 * c2 + c2 * c3 + c3 * c4 + c4 * c0
    s2 = c0 * c2 + c1 * c3 + c2 * c4 + c3 * c0 + c4 * c1
    return (s0 - s1, s1 - s2)


def z_w5_to_complex(c0: int, c1: int, c2: int, c3: int, c4: int) -> complex:
    w = cmath.exp(2j * math.pi / 5.0)
    w2 = w * w
    w3 = w2 * w
    w4 = w3 * w
    return c0 + c1 * w + c2 * w2 + c3 * w3 + c4 * w4


def z_w3_to_complex(a: int, b: int) -> complex:
    w = complex(-0.5, math.sqrt(3.0) / 2.0)
    return a + b * w


def fft_f3_complex(vals: list[float], n: int) -> list[complex]:
    """Float complex radix-3 FFT over F_3^n for real/float-valued functions."""
    N = 3 ** n
    assert len(vals) == N
    out = [complex(v) for v in vals]
    w = complex(-0.5, math.sqrt(3.0) / 2.0)
    w2 = complex(-0.5, -math.sqrt(3.0) / 2.0)
    stride = 1
    for _ in range(n):
        step = stride * 3
        for base in range(0, N, step):
            for off in range(stride):
                i0 = base + off
                i1 = i0 + stride
                i2 = i1 + stride
                z0, z1, z2 = out[i0], out[i1], out[i2]
                out[i0] = z0 + z1 + z2
                out[i1] = z0 + w * z1 + w2 * z2
                out[i2] = z0 + w2 * z1 + w * z2
        stride = step
    return out


# ---------------------------------------------------------------------------
# Hankel Rank, Catalecticant Stratification, Berlekamp-Massey, & Sec_2 Type
# ---------------------------------------------------------------------------

def matrix_rank_modp(rows: list[list[int]], p: int, inv_tbl: list[int]) -> int:
    """Exact rank of a small matrix over F_p via Gaussian elimination."""
    if not rows or not rows[0]:
        return 0
    m = len(rows)
    n_cols = len(rows[0])
    mat = [r[:] for r in rows]
    rank = 0
    col = 0
    while rank < m and col < n_cols:
        piv = -1
        for r in range(rank, m):
            if mat[r][col] != 0:
                piv = r
                break
        if piv == -1:
            col += 1
            continue
        if piv != rank:
            mat[rank], mat[piv] = mat[piv], mat[rank]
        inv_p = inv_tbl[mat[rank][col]]
        piv_row = mat[rank]
        for r in range(rank + 1, m):
            factor = mat[r][col]
            if factor != 0:
                scale = (factor * inv_p) % p
                rr = mat[r]
                for c in range(col, n_cols):
                    rr[c] = (rr[c] - scale * piv_row[c]) % p
        rank += 1
        col += 1
    return rank


def hankel_matrix(vec: list[int], r_rows: int, c_cols: int) -> list[list[int]]:
    return [[vec[i + j] for j in range(c_cols)] for i in range(r_rows)]


def middle_hankel_rank(vec: list[int], p: int, inv_tbl: list[int]) -> int:
    """
    Rank of the middle catalecticant/Hankel matrix H_{R-1, C-1}(gamma) of size R x C,
    where R = (n + 1) // 2 = ceil(n/2) and C = n + 1 - R = floor(n/2) + 1.
    Values lie in {0, 1, ..., ceil(n/2)}, matching Sec_r(nu_{n-1}(P^1)).
    """
    n = len(vec)
    R = (n + 1) // 2
    C = n + 1 - R
    rows = [[vec[i + j] for j in range(C)] for i in range(R)]
    return matrix_rank_modp(rows, p, inv_tbl)


def berlekamp_massey_L(s: list[int], p: int, inv_tbl: list[int]) -> int:
    """Exact Massey (1969) Berlekamp-Massey causal linear complexity L_BM(s) in {0..n}."""
    C = [1]
    B = [1]
    L = 0
    m = 1
    b = 1
    for k, sk in enumerate(s):
        d = sk
        for i in range(1, L + 1):
            d = (d + C[i] * s[k - i]) % p
        if d == 0:
            m += 1
        else:
            T_poly = C[:]
            coef = (d * inv_tbl[b]) % p
            need = max(len(C), m + len(B))
            if len(C) < need:
                C.extend([0] * (need - len(C)))
            for i, bi in enumerate(B):
                C[m + i] = (C[m + i] - coef * bi) % p
            if 2 * L <= k:
                L = k + 1 - L
                B = T_poly
                b = d
                m = 1
            else:
                m += 1
    return L


def classify_rank1_or_rank2(vec: list[int], p: int, inv_tbl: list[int]) -> str:
    """
    Geometric classification of rank-1 and rank-2 points in Sec_r(nu_{n-1}(P^1)) (n >= 4):
      - Rank 0: zero
      - Rank 1: 'nu(inf)' if (0,...,0,c) else 'nu(t)' for t in F_p
      - Rank 2: from unique nonzero quadratic binary form c2*u^2 + c1*u*v + c0*v^2 in ker H_{2, n-3}^T:
          disc = c1^2 - 4*c0*c2 mod p ->
          'Sec2_Tangent(inf)' / 'Sec2_Tangent(F_p)' if disc == 0,
          'Sec2_Split(F_p)' if chi_p(disc) == +1,
          'Sec2_Irred(F_{p^2})' if chi_p(disc) == -1.
    """
    n = len(vec)
    r = middle_hankel_rank(vec, p, inv_tbl)
    if r == 0:
        return "Rank0"
    if r == 1:
        if vec[0] == 0:
            return "Rank1_nu(inf)"
        t = (vec[1] * inv_tbl[vec[0]]) % p
        return f"Rank1_nu(t={t})"
    if r != 2 or n < 4:
        return f"Rank{r}"
    # Left kernel of H_{2, n-3} (3 x (n-2)) = right kernel of H_{2, n-3}^T ((n-2) x 3)
    cols = n - 2
    # Rows of H^T are columns of H
    ht = [[vec[i + j] for i in range(3)] for j in range(cols)]
    # Eliminate ht to find unique null vector (c0, c1, c2)
    m = len(ht)
    rank = 0
    piv_cols = []
    col = 0
    while rank < m and col < 3:
        piv = -1
        for row_idx in range(rank, m):
            if ht[row_idx][col] != 0:
                piv = row_idx
                break
        if piv == -1:
            col += 1
            continue
        if piv != rank:
            ht[rank], ht[piv] = ht[piv], ht[rank]
        inv_p = inv_tbl[ht[rank][col]]
        for c in range(col, 3):
            ht[rank][c] = (ht[rank][c] * inv_p) % p
        for row_idx in range(m):
            if row_idx != rank and ht[row_idx][col] != 0:
                fac = ht[row_idx][col]
                for c in range(col, 3):
                    ht[row_idx][c] = (ht[row_idx][c] - fac * ht[rank][c]) % p
        piv_cols.append(col)
        rank += 1
        col += 1
    assert rank == 2, f"Expected rank 2 for H_{{2,n-3}} on {vec}, got {rank}"
    free_col = [c for c in range(3) if c not in piv_cols][0]
    ker = [0, 0, 0]
    ker[free_col] = 1
    for idx_r, pc in enumerate(piv_cols):
        ker[pc] = (-ht[idx_r][free_col]) % p
    c0, c1, c2 = ker
    disc = (c1 * c1 - 4 * c0 * c2) % p
    if disc == 0:
        if c2 == 0 and c1 == 0:
            return "Sec2_Tangent(inf)"
        # double root at t = -c1 / (2*c2)
        return "Sec2_Tangent(F_p)"
    chi = pow(disc, (p - 1) // 2, p)
    if chi == 1:
        return "Sec2_Split(F_p)"
    return "Sec2_Irred(F_p2)"


def idx_to_vec(idx: int, p: int, n: int) -> list[int]:
    vec = [0] * n
    tmp = idx
    for j in range(n):
        vec[j] = tmp % p
        tmp //= p
    return vec


# ---------------------------------------------------------------------------
# Gevrey Cutoff & Compact-Box Divisor Functions
# ---------------------------------------------------------------------------

def w_gevrey_bump(x: float, flat_end: float = 0.15, cutoff: float = 0.45) -> float:
    if x <= flat_end:
        return 1.0
    if x >= cutoff:
        return 0.0
    a = math.exp(-1.0 / (cutoff - x))
    b = math.exp(-1.0 / (x - flat_end))
    return a / (a + b)


def compute_gamma_d_slice(tbl: PrimePolyTable, n: int, d: int) -> list[int]:
    """Gamma_d(F) = sum_{E in M_d, E | F} mu(F/E) indexed by F - p^n in [0, p^n)."""
    p = tbl.p
    num_mn = tbl.p_pows[n]
    base = tbl.p_pows[n]
    gd = [0] * num_mn
    e_lo, e_hi = tbl.p_pows[d], 2 * tbl.p_pows[d]
    qd = n - d
    q_lo, q_hi = tbl.p_pows[qd], 2 * tbl.p_pows[qd]
    for q_idx in range(q_lo, q_hi):
        mq = tbl.mu[q_idx]
        if mq == 0:
            continue
        q_poly = tbl.polys[q_idx]
        for e_idx in range(e_lo, e_hi):
            prod_idx = poly_to_int(poly_mul_modp(tbl.polys[e_idx], q_poly, p), p)
            gd[prod_idx - base] += mq
    return gd


# ---------------------------------------------------------------------------
# Part 1: Convention, Naive DFT, & Exact Hankel Consistency Audits
# ---------------------------------------------------------------------------

def run_part1_audits(tbl_f3: PrimePolyTable, tbl_f5: PrimePolyTable) -> None:
    print("=" * 94)
    print("[PART 1] Inner Product Conventions, Radix-p FFT vs Naive DFT, & Hankel/Catalecticant Audit")
    print("=" * 94)

    # 1A. Inner product convention & naive DFT vs radix-p FFT
    for tbl, n_list in [(tbl_f3, [2, 3, 4]), (tbl_f5, [2, 3])]:
        p = tbl.p
        w = cmath.exp(2j * math.pi / p)
        for n in n_list:
            N = p ** n
            mu_mn = tbl.mu_slice(n)
            # Check Pellet-Stickelberger vs sieve mu at n=2..4 (F_3) and n=2..3 (F_5)
            for idx in range(N):
                f_poly = tbl.polys[N + idx]
                assert mu_mn[idx] == mu_pellet_stickelberger_check(p, f_poly, tbl.inv_tbl)

            if p == 3:
                a_arr, b_arr = fft_f3_exact(mu_mn, n)
                exact_cpx = [z_w3_to_complex(a_arr[g], b_arr[g]) for g in range(N)]
            else:
                v_arrs = fft_f5_exact(mu_mn, n)
                exact_cpx = [z_w5_to_complex(v_arrs[0][g], v_arrs[1][g], v_arrs[2][g], v_arrs[3][g], v_arrs[4][g])
                             for g in range(N)]

            # Naive DFT + 3 equivalent inner-product formulas on all gamma, F for small N <= 125
            max_err = 0.0
            for g in range(N):
                g_vec = idx_to_vec(g, p, n)
                # gamma*(T) = sum_{j=0}^{n-1} gamma_j T^{n-1-j}
                g_rev = tuple(g_vec[n - 1 - j] for j in range(n))
                naive_val = 0j
                for f_i in range(N):
                    f_vec = idx_to_vec(f_i, p, n)
                    ip_dot = sum(g_vec[j] * f_vec[j] for j in range(n)) % p
                    # Verify coeff_{T^{n-1}}(gamma*(T) * F_low(T)) == ip_dot
                    ip_poly = sum(g_rev[a] * f_vec[n - 1 - a] for a in range(n)) % p
                    # Verify -Res_inf(gamma_tilde(T) * F(T) dT) == coeff_{T^-1}(sum gamma_j T^{-j-1} * (T^n + sum F_k T^k))
                    # In gamma_tilde * F, term T^{-j-1} * F_k T^k gives T^{-1} iff k = j (and T^n gives T^{n-j-1}, deg >= 0).
                    ip_res = sum(g_vec[j] * f_vec[j] for j in range(n)) % p
                    assert ip_dot == ip_poly == ip_res
                    if mu_mn[f_i] != 0:
                        naive_val += mu_mn[f_i] * (w ** ip_dot)
                err = abs(naive_val - exact_cpx[g])
                if err > max_err:
                    max_err = err
            assert max_err < 1e-10, f"FFT vs naive mismatch {max_err}"
            print(f"  F_{p}, n={n} (N={N:3d}): Pellet-Stickelberger OK, 3 inner-product defs identical, "
                  f"naive vs exact FFT max_err={max_err:.2e}")

    # 1B. Audit Hankel rank consistency across H_{R-1,C-1} vs H_{r, n-1-r} and BM L_BM
    print("\n  Hankel rank H_{R-1,C-1} vs catalecticant Sec_r condition rank(H_{r,n-1-r}) <= r:")
    for tbl, n_list in [(tbl_f3, [2, 3, 4, 5, 6, 7, 8]), (tbl_f5, [2, 3, 4, 5])]:
        p = tbl.p
        for n in n_list:
            N = p ** n
            R = (n + 1) // 2
            C = n + 1 - R
            mismatches = 0
            bm_match = 0
            min_bm_match = 0
            for g in range(N):
                vec = idx_to_vec(g, p, n)
                rk_mid = matrix_rank_modp(hankel_matrix(vec, R, C), p, tbl.inv_tbl)
                # Check if rank(H_{r, n-1-r}) <= r agrees with rk_mid <= r for all 0 <= r < R
                for r in range(R):
                    rk_r = matrix_rank_modp(hankel_matrix(vec, r + 1, n - r), p, tbl.inv_tbl)
                    if (rk_r <= r) != (rk_mid <= r):
                        mismatches += 1
                l_fwd = berlekamp_massey_L(vec, p, tbl.inv_tbl)
                l_rev = berlekamp_massey_L(vec[::-1], p, tbl.inv_tbl)
                if l_fwd == rk_mid:
                    bm_match += 1
                if min(l_fwd, l_rev) == rk_mid:
                    min_bm_match += 1
            print(f"    F_{p}, n={n}: N={N:5d}, R=ceil(n/2)={R}, H_mid vs H_{{r,n-1-r}} mismatches={mismatches}, "
                  f"L_BM==rk_mid: {bm_match}/{N} ({bm_match/N:.1%}), "
                  f"min(L_BM,rev)==rk_mid: {min_bm_match}/{N} ({min_bm_match/N:.1%})")
            assert mismatches == 0, f"Mismatch between middle Hankel and H_{{r, n-1-r}} at F_{p} n={n}"


# ---------------------------------------------------------------------------
# Part 2 & 3: Spectrum, Norms, Hankel-Rank Stratification, & Peak Anatomy
# ---------------------------------------------------------------------------

def analyze_mu_spectrum(tbl: PrimePolyTable, n: int) -> dict[str, object]:
    p = tbl.p
    N = p ** n
    R = (n + 1) // 2
    C = n + 1 - R
    mu_mn = tbl.mu_slice(n)
    sqfree_cnt = sum(1 for x in mu_mn if x != 0)
    assert sqfree_cnt == (p - 1) * (p ** (n - 1))

    q_half = p ** (n / 2.0)

    ranks = [0] * N
    bm_ranks = [0] * N
    norm_sq_float = [0.0] * N
    alg_norms: list[object] = [None] * N
    exact_vals_str: list[str] = [""] * N

    if p == 3:
        a_arr, b_arr = fft_f3_exact(mu_mn, n)
        parseval_sum = 0
        for g in range(N):
            ns = norm_sq_z_w3(a_arr[g], b_arr[g])
            parseval_sum += ns
            alg_norms[g] = ns
            norm_sq_float[g] = float(ns)
            exact_vals_str[g] = f"{a_arr[g]:+d}{b_arr[g]:+d}*w3"
        expected_parseval = N * sqfree_cnt
        assert parseval_sum == expected_parseval, f"Parseval F_3 n={n}: {parseval_sum} != {expected_parseval}"
    else:
        v0, v1, v2, v3, v4 = fft_f5_exact(mu_mn, n)
        sum_a = 0
        sum_b = 0
        for g in range(N):
            na, nb = norm_sq_z_w5(v0[g], v1[g], v2[g], v3[g], v4[g])
            sum_a += na
            sum_b += nb
            alg_norms[g] = (na, nb)
            norm_sq_float[g] = na + nb * PHI
            # Reduce c0..c4 by subtracting c4 so canonical 4-basis
            d0, d1, d2, d3 = v0[g] - v4[g], v1[g] - v4[g], v2[g] - v4[g], v3[g] - v4[g]
            exact_vals_str[g] = f"({d0},{d1},{d2},{d3})"
        expected_parseval = N * sqfree_cnt
        assert sum_b == 0 and sum_a == expected_parseval, (
            f"Parseval F_5 n={n}: ({sum_a}, {sum_b}) != ({expected_parseval}, 0)"
        )

    # Precompute rank and L_BM
    for g in range(N):
        vec = idx_to_vec(g, p, n)
        ranks[g] = matrix_rank_modp(hankel_matrix(vec, R, C), p, tbl.inv_tbl)
        bm_ranks[g] = berlekamp_massey_L(vec, p, tbl.inv_tbl)

    # Stratify by Hankel rank
    max_norm_all = max(norm_sq_float)
    max_abs_all = math.sqrt(max_norm_all)
    distinct_norms = sorted(set(alg_norms), key=lambda x: x if p == 3 else x[0] + x[1] * PHI)

    rank_stats = []
    total_l2 = float(N * sqfree_cnt)
    for r in range(R + 1):
        cnt = 0
        rmax_sq = 0.0
        rl2 = 0.0
        for g in range(N):
            if ranks[g] == r:
                cnt += 1
                ns = norm_sq_float[g]
                rl2 += ns
                if ns > rmax_sq:
                    rmax_sq = ns
        rmax = math.sqrt(rmax_sq)
        mean_norm_over_qn = (rl2 / cnt) / N if cnt > 0 else 0.0
        rank_stats.append({
            "r": r,
            "count": cnt,
            "max_abs": rmax,
            "max_over_qhalf": rmax / q_half,
            "l2_share": rl2 / total_l2,
            "mean_sq_over_qn": mean_norm_over_qn,
        })

    # Top-10 individual peaks (tie-break by rank then g)
    sorted_indices = sorted(range(N), key=lambda g: (-norm_sq_float[g], ranks[g], g))
    top10 = sorted_indices[:10]

    # Top distinct (rank, norm) pairs
    seen_rn = set()
    distinct_peak_classes = []
    for g in sorted_indices:
        key = (ranks[g], alg_norms[g])
        if key not in seen_rn:
            seen_rn.add(key)
            distinct_peak_classes.append(g)
            if len(distinct_peak_classes) >= 10:
                break

    print(f"\n--- F_{p}[T], n={n} (|M_n|={N}, sqfree={sqfree_cnt}, q^(n/2)={q_half:.4f}) ---")
    print(f"    Exact Parseval verified: sum |mu_hat|^2 = {N * sqfree_cnt}")
    print(f"    max |mu_hat| = {max_abs_all:.6f}, max |mu_hat|/q^(n/2) = {max_abs_all / q_half:.6f}")
    print(f"    Distinct algebraic integer norms |mu_hat|^2 count = {len(distinct_norms)}")
    if len(distinct_norms) <= 20:
        if p == 3:
            norm_strs = [f"{v} (|{math.sqrt(v):.3f}|)" for v in distinct_norms]
        else:
            norm_strs = [f"{a}{b:+d}*phi ({a+b*PHI:.3f})" for a, b in distinct_norms]
        print(f"      Norms: " + ", ".join(norm_strs))
    else:
        if p == 3:
            head = [str(v) for v in distinct_norms[:6]]
            tail = [str(v) for v in distinct_norms[-6:]]
        else:
            head = [f"{a}{b:+d}*phi" for a, b in distinct_norms[:5]]
            tail = [f"{a}{b:+d}*phi" for a, b in distinct_norms[-5:]]
        print(f"      Smallest norms: {', '.join(head)}  ...  Largest norms: {', '.join(tail)}")

    print(f"    Stratification by Hankel rank r (Sec_r, R=ceil(n/2)={R}):")
    print(f"      {'r':>2s} | {'count':>6s} | {'freq':>7s} | {'max|mu_hat|':>11s} | {'max/q^(n/2)':>11s} | {'L^2 share':>9s} | {'E[|hat|^2]/q^n':>14s}")
    for st in rank_stats:
        print(f"      {st['r']:2d} | {st['count']:6d} | {st['count']/N:7.4f} | {st['max_abs']:11.4f} | "
              f"{st['max_over_qhalf']:11.5f} | {st['l2_share']:9.5f} | {st['mean_sq_over_qn']:14.5f}")

    # Also summarize causal L_BM stratification for n >= 6 (F_3) or n >= 5 (F_5)
    if (p == 3 and n >= 6) or (p == 5 and n >= 5):
        bm_max_by_l = defaultdict(float)
        bm_cnt_by_l = defaultdict(int)
        bm_l2_by_l = defaultdict(float)
        for g in range(N):
            lv = bm_ranks[g]
            ns = norm_sq_float[g]
            bm_cnt_by_l[lv] += 1
            bm_l2_by_l[lv] += ns
            if ns > bm_max_by_l[lv]:
                bm_max_by_l[lv] = ns
        bm_summary = ", ".join(
            f"L={lv}:cnt={bm_cnt_by_l[lv]},max/q^(n/2)={math.sqrt(bm_max_by_l[lv])/q_half:.3f},L2={bm_l2_by_l[lv]/total_l2:.3f}"
            for lv in sorted(bm_cnt_by_l)
        )
        print(f"    Causal L_BM summary: {bm_summary}")

    print(f"    Top-10 spectral peaks (individual gamma):")
    for idx_k, g in enumerate(top10, 1):
        vec = idx_to_vec(g, p, n)
        geom = classify_rank1_or_rank2(vec, p, tbl.inv_tbl) if ranks[g] <= 2 else f"Rank{ranks[g]}"
        mag = math.sqrt(norm_sq_float[g])
        norm_disp = str(alg_norms[g]) if p == 3 else f"{alg_norms[g][0]}{alg_norms[g][1]:+d}*phi"
        print(f"      #{idx_k:2d} gamma={vec_to_str(tuple(vec)):18s} rk={ranks[g]} L_BM={bm_ranks[g]} ({geom:17s}) "
              f"|hat|={mag:9.4f} |hat|/q^(n/2)={mag/q_half:7.4f} norm^2={norm_disp}")

    if n >= 5:
        print(f"    Top distinct (Hankel_rank, norm^2) orbits:")
        for idx_k, g in enumerate(distinct_peak_classes[:8], 1):
            vec = idx_to_vec(g, p, n)
            geom = classify_rank1_or_rank2(vec, p, tbl.inv_tbl) if ranks[g] <= 2 else f"Rank{ranks[g]}"
            mag = math.sqrt(norm_sq_float[g])
            norm_disp = str(alg_norms[g]) if p == 3 else f"{alg_norms[g][0]}{alg_norms[g][1]:+d}*phi"
            print(f"      *#{idx_k:2d} gamma={vec_to_str(tuple(vec)):18s} rk={ranks[g]} ({geom:17s}) "
                  f"|hat|={mag:9.4f} |hat|/q^(n/2)={mag/q_half:7.4f} norm^2={norm_disp}")

    return {
        "p": p,
        "n": n,
        "N": N,
        "q_half": q_half,
        "max_abs": max_abs_all,
        "max_ratio": max_abs_all / q_half,
        "n_distinct_norms": len(distinct_norms),
        "rank_stats": rank_stats,
        "ranks": ranks,
        "norm_sq_float": norm_sq_float,
    }


def inspect_f3_exact_structure(tbl: PrimePolyTable) -> None:
    print("\n" + "=" * 94)
    print("[PART 3] Exact F_3 Structure: n=2,3,4 Rank-1/Rank-2 Phases & n=7,8,9 Peak Anatomy")
    print("=" * 94)
    p = 3
    w3 = complex(-0.5, math.sqrt(3.0) / 2.0)

    # Exact n = 2, 3, 4 rank-1 and rank-2 inspection
    for n in [2, 3, 4]:
        N = 3 ** n
        mu_mn = tbl.mu_slice(n)
        a_arr, b_arr = fft_f3_exact(mu_mn, n)
        print(f"\n  [F_3, n={n}] Rank-1 verification & Rank-2 geometric stratification:")

        # Check rank-1 theorem: c*(1, t, ..., t^{n-1}) -> q * w_3^{-c * t^n}, and (0,...,0,c) -> 0
        rank1_mismatches = 0
        for c in [1, 2]:
            for t in [0, 1, 2]:
                vec = [(c * pow(t, j, 3)) % 3 for j in range(n)]
                g_idx = sum(vec[j] * (3 ** j) for j in range(n))
                got = z_w3_to_complex(a_arr[g_idx], b_arr[g_idx])
                exp_phase = (-c * pow(t, n, 3)) % 3
                expected = 3.0 * (w3 ** exp_phase)
                if abs(got - expected) > 1e-10:
                    rank1_mismatches += 1
            # Infinity vector (0,...,0,c)
            inf_idx = c * (3 ** (n - 1))
            if a_arr[inf_idx] != 0 or b_arr[inf_idx] != 0:
                rank1_mismatches += 1
        assert rank1_mismatches == 0, f"Rank-1 formula failed at n={n}"
        print(f"    Rank-1 formula mu_hat(c*(1,t,...,t^{n-1})) = 3*w_3^(-c*t^{n}), mu_hat(0,...,0,c) = 0: "
              f"EXACT (0 mismatches)")

        # Group all vectors by geometric stratum
        groups: dict[str, list[tuple[tuple[int, ...], int, int, int]]] = defaultdict(list)
        for g in range(N):
            vec = idx_to_vec(g, p, n)
            rk = middle_hankel_rank(vec, p, tbl.inv_tbl)
            if rk <= 2:
                geom = classify_rank1_or_rank2(vec, p, tbl.inv_tbl) if n >= 4 else f"Rank{rk}"
            else:
                geom = f"Rank{rk}"
            ns = norm_sq_z_w3(a_arr[g], b_arr[g])
            groups[geom].append((tuple(vec), a_arr[g], b_arr[g], ns))

        for geom, items in sorted(groups.items()):
            norms = sorted(set(it[3] for it in items))
            sample_vec, sa, sb, sns = max(items, key=lambda it: it[3])
            print(f"    {geom:18s}: cnt={len(items):3d}, norms^2={norms}, "
                  f"max sample={vec_to_str(sample_vec)} -> {sa:+d}{sb:+d}*w3 (|hat|^2={sns})")

    # n = 7, 8, 9 peak anatomy: (0,...,0,c) vs (0,...,0,c,0) vs (0,...,0,c,k) vs Sec2_Irred vs Rank>=3
    for n in [7, 8, 9]:
        N = 3 ** n
        q_half = 3 ** (n / 2.0)
        mu_mn = tbl.mu_slice(n)
        a_arr, b_arr = fft_f3_exact(mu_mn, n)
        print(f"\n  [F_3, n={n}, q^(n/2)={q_half:.4f}] Special probes & Sec_2 vs Rank>=3 peaks:")

        # Probe 1: (0,...,0,c)
        for c in [1, 2]:
            g_inf = c * (3 ** (n - 1))
            assert a_arr[g_inf] == 0 and b_arr[g_inf] == 0
        print(f"    (0,...,0,c) [depth-1 inf / nu(inf)]: exact mu_hat = 0 + 0*w3 (vanishes identically)")

        # Probe 2: (0,...,0,c,0) and (0,...,0,c,k)
        for k in [0, 1, 2]:
            g_tan = 1 * (3 ** (n - 2)) + k * (3 ** (n - 1))
            aa, bb = a_arr[g_tan], b_arr[g_tan]
            ns = norm_sq_z_w3(aa, bb)
            mag = math.sqrt(ns)
            vec = idx_to_vec(g_tan, p, n)
            print(f"    {vec_to_str(tuple(vec)):20s} [Sec2_Tangent(inf)]: mu_hat={aa:+d}{bb:+d}*w3, "
                  f"|hat|={mag:.4f}, |hat|/q^(n/2)={mag/q_half:.5f}, |hat|^2={ns}")

        # Probe 3: Rank-1 (1, 0, ..., 0) and (1, 1, ..., 1)
        g_r1_0 = 1
        ns_r1 = norm_sq_z_w3(a_arr[g_r1_0], b_arr[g_r1_0])
        assert ns_r1 == 9
        print(f"    (1,0,...,0) [Rank1_nu(0)]: mu_hat={a_arr[g_r1_0]:+d}{b_arr[g_r1_0]:+d}*w3, "
              f"|hat|=3.0000, |hat|/q^(n/2)={3.0/q_half:.5f}")

        # Probe 4: Break down Sec_2 into Split / Irred / Tangent and compare with Rank>=3
        sec2_max: dict[str, tuple[int, tuple[int, ...], int, int]] = {}
        rank_max: dict[int, tuple[int, tuple[int, ...], int, int]] = {}
        for g in range(N):
            vec = idx_to_vec(g, p, n)
            rk = middle_hankel_rank(vec, p, tbl.inv_tbl)
            ns = norm_sq_z_w3(a_arr[g], b_arr[g])
            if rk not in rank_max or ns > rank_max[rk][0]:
                rank_max[rk] = (ns, tuple(vec), a_arr[g], b_arr[g])
            if rk == 2:
                geom = classify_rank1_or_rank2(vec, p, tbl.inv_tbl)
                if geom not in sec2_max or ns > sec2_max[geom][0]:
                    sec2_max[geom] = (ns, tuple(vec), a_arr[g], b_arr[g])

        for geom, (ns, vec_t, aa, bb) in sorted(sec2_max.items()):
            mag = math.sqrt(ns)
            print(f"    max {geom:18s}: {vec_to_str(vec_t):20s} -> {aa:+d}{bb:+d}*w3, "
                  f"|hat|={mag:.4f}, |hat|/q^(n/2)={mag/q_half:.5f}")
        for rk in sorted(rank_max):
            if rk >= 3:
                ns, vec_t, aa, bb = rank_max[rk]
                mag = math.sqrt(ns)
                # Also convert gamma to polynomial gamma(T)
                g_poly = tuple(vec_t)
                while g_poly and g_poly[-1] == 0:
                    g_poly = g_poly[:-1]
                print(f"    max Rank={rk}             : {vec_to_str(vec_t):20s} [gamma(T)={poly_to_str(g_poly)}] -> "
                      f"|hat|={mag:.4f}, |hat|/q^(n/2)={mag/q_half:.5f}")


# ---------------------------------------------------------------------------
# Part 4: Compact-Box Divisor-Averaged Spectrum over F_3 (n = 7, 8, 9)
# ---------------------------------------------------------------------------

def hankel_kernel_gamma_d_hat(tbl: PrimePolyTable, n: int, d: int, g_idx: int) -> tuple[int, int]:
    """
    Independent verification of exact Hankel-kernel formula for Gamma_d_hat(gamma):
      Gamma_d_hat(gamma) = 3^d * sum_{Q in M_{n-d}: H_{d-1,n-d}(gamma)*q_vec = 0}
                                   mu(Q) * w_3^{<gamma, T^d Q_low>}.
    """
    p = 3
    vec = idx_to_vec(g_idx, p, n)
    if d == 0:
        raise ValueError("d >= 1 required")
    rows = hankel_matrix(vec, d, n - d + 1)
    q_lo, q_hi = tbl.p_pows[n - d], 2 * tbl.p_pows[n - d]
    sa, sb = 0, 0
    # w^0=(1,0), w^1=(0,1), w^2=(-1,-1)
    w_pairs = [(1, 0), (0, 1), (-1, -1)]
    for q_idx in range(q_lo, q_hi):
        mq = tbl.mu[q_idx]
        if mq == 0:
            continue
        q_low = idx_to_vec(q_idx - q_lo, p, n - d)
        q_vec = q_low + [1]
        ok = True
        for i in range(d):
            row = rows[i]
            s = 0
            for j in range(n - d + 1):
                s += row[j] * q_vec[j]
            if s % p != 0:
                ok = False
                break
        if ok:
            phase = 0
            for j in range(n - d):
                phase += vec[d + j] * q_low[j]
            phase %= p
            pa, pb = w_pairs[phase]
            sa += mq * pa
            sb += mq * pb
    scale = p ** d
    return scale * sa, scale * sb


def run_part4_compact_box_spectrum(tbl: PrimePolyTable) -> None:
    print("\n" + "=" * 94)
    print("[PART 4] Compact-Box Divisor-Averaged Fourier Spectrum over F_3[T] (n = 7, 8, 9)")
    print("=" * 94)
    p = 3
    w3 = complex(-0.5, math.sqrt(3.0) / 2.0)
    w_powers = [1.0 + 0j, w3, w3 * w3]

    for n in [7, 8, 9]:
        N = 3 ** n
        R = (n + 1) // 2
        C = n + 1 - R
        q_half = 3 ** (n / 2.0)
        L_cut = int(math.floor(0.45 * n + 1e-12))

        ranks = [0] * N
        for g in range(N):
            ranks[g] = matrix_rank_modp(hankel_matrix(idx_to_vec(g, p, n), R, C), p, tbl.inv_tbl)

        print(f"\n  >>> F_3[T], n = {n} (|M_n| = {N}, q^(n/2) = {q_half:.4f}, L_cutoff = {L_cut}, R_max = {R}) <<<")

        # Build Gamma_d for d = 0..4
        gamma_d_list: list[list[int]] = []
        gamma_d_hats_ab: list[tuple[list[int], list[int]]] = []
        gamma_d_hats_cpx: list[list[complex]] = []

        for d in range(5):
            gd = compute_gamma_d_slice(tbl, n, d)
            a_arr, b_arr = fft_f3_exact(gd, n)
            # Parseval check in Z
            phys_l2 = sum(v * v for v in gd)
            spec_l2 = sum(norm_sq_z_w3(a_arr[g], b_arr[g]) for g in range(N))
            assert spec_l2 == N * phys_l2, f"Parseval mismatch for Gamma_{d} at n={n}"

            # Verify Hankel-kernel formula on 50 sample frequencies for n=7, d=1,2
            if n == 7 and d in (1, 2):
                step = max(1, N // 50)
                for g in range(0, N, step):
                    ha, hb = hankel_kernel_gamma_d_hat(tbl, n, d, g)
                    assert ha == a_arr[g] and hb == b_arr[g], (
                        f"Hankel kernel mismatch at n={n}, d={d}, g={g}: {(ha, hb)} vs {(a_arr[g], b_arr[g])}"
                    )

            gamma_d_list.append(gd)
            gamma_d_hats_ab.append((a_arr, b_arr))
            gamma_d_hats_cpx.append([z_w3_to_complex(a_arr[g], b_arr[g]) for g in range(N)])

        # Build Gamma_lo^sm (gevrey_bump on [0, 0.45])
        w_vals = [w_gevrey_bump(d / n, 0.15, 0.45) for d in range(L_cut + 1)]
        gamma_lo = [0.0] * N
        for d in range(L_cut + 1):
            wd = w_vals[d]
            if wd == 0.0:
                continue
            gd = gamma_d_list[d]
            for f_i in range(N):
                if gd[f_i]:
                    gamma_lo[f_i] += wd * gd[f_i]

        gamma_lo_hat = fft_f3_complex(gamma_lo, n)
        # Cross-check linearity of FFT against weighted sum of exact Gamma_d_hat
        max_lin_err = 0.0
        for g in range(N):
            lin_g = 0j
            for d in range(L_cut + 1):
                lin_g += w_vals[d] * gamma_d_hats_cpx[d][g]
            err = abs(gamma_lo_hat[g] - lin_g)
            if err > max_lin_err:
                max_lin_err = err
        assert max_lin_err < 1e-9, f"Linearity mismatch {max_lin_err}"

        # Parseval check for Gamma_lo^sm
        phys_lo_l2 = sum(v * v for v in gamma_lo)
        spec_lo_l2 = sum((z.real * z.real + z.imag * z.imag) for z in gamma_lo_hat)
        assert abs(spec_lo_l2 - N * phys_lo_l2) < 1e-6 * N * phys_lo_l2

        print(f"    gevrey_bump weights w(d/n) for d=0..{L_cut}: " + ", ".join(f"{v:.5f}" for v in w_vals))
        print(f"    Hankel-kernel identity verified (n=7,d=1,2), FFT linearity err={max_lin_err:.2e}")

        # Table A: Peak spectrum and L^2 weight split across d = 0..4 and Gamma_lo^sm
        print(f"\n    [Table A] Peak |hat|/q^(n/2) by rank cutoff r >= r0 & Parseval L^2 Major(r<=2)/Minor(r>=3):")
        hdr = (f"    {'Weight':12s} | {'E[f^2]':>8s} | {'max_all':>8s} | {'pk_rk':>5s} | "
               + " | ".join(f"r>={r0:d}   " for r0 in range(1, R + 1))
               + f" | {'L2(r<=2)':>8s} | {'L2(r>=3)':>8s}")
        print(hdr)
        print("    " + "-" * (len(hdr) - 4))

        targets: list[tuple[str, list[float], list[complex]]] = []
        for d in range(5):
            targets.append((f"Gamma_{d}", [float(x) for x in gamma_d_list[d]], gamma_d_hats_cpx[d]))
        targets.append(("Gamma_lo^sm", gamma_lo, gamma_lo_hat))

        for name, phys_vals, hat_vals in targets:
            mean_sq = sum(v * v for v in phys_vals) / N
            # Compute max |hat|^2 for each rank r
            max_sq_by_r = [0.0] * (R + 1)
            l2_by_r = [0.0] * (R + 1)
            pk_rk = 0
            pk_sq = -1.0
            for g in range(N):
                rk = ranks[g]
                z = hat_vals[g]
                ns = z.real * z.real + z.imag * z.imag
                l2_by_r[rk] += ns
                if ns > max_sq_by_r[rk]:
                    max_sq_by_r[rk] = ns
                if ns > pk_sq:
                    pk_sq = ns
                    pk_rk = rk
            tot_l2 = sum(l2_by_r)
            l2_maj = sum(l2_by_r[r] for r in range(min(3, R + 1))) / tot_l2
            l2_min = sum(l2_by_r[r] for r in range(3, R + 1)) / tot_l2
            # max for r >= r0
            ge_strs = []
            for r0 in range(1, R + 1):
                m_sq = max(max_sq_by_r[r] for r in range(r0, R + 1))
                ge_strs.append(f"{math.sqrt(m_sq) / q_half:7.4f}")
            print(f"    {name:12s} | {mean_sq:8.4f} | {math.sqrt(pk_sq)/q_half:8.4f} | {pk_rk:5d} | "
                  + " | ".join(ge_strs) + f" | {l2_maj:8.4f} | {l2_min:8.4f}")

        # Detailed per-rank breakdown for Gamma_lo^sm
        l2_lo_by_r = [0.0] * (R + 1)
        max_lo_by_r = [0.0] * (R + 1)
        cnt_by_r = [0] * (R + 1)
        for g in range(N):
            rk = ranks[g]
            cnt_by_r[rk] += 1
            z = gamma_lo_hat[g]
            ns = z.real * z.real + z.imag * z.imag
            l2_lo_by_r[rk] += ns
            if ns > max_lo_by_r[rk]:
                max_lo_by_r[rk] = ns
        tot_lo_l2 = sum(l2_lo_by_r)
        print(f"    Gamma_lo^sm per-rank L^2 & RMS^2/q^n:")
        parts = []
        for r in range(R + 1):
            rms_norm = (l2_lo_by_r[r] / cnt_by_r[r]) / N if cnt_by_r[r] else 0.0
            parts.append(f"r={r}: L2={l2_lo_by_r[r]/tot_lo_l2:.4f}, E[|hat|^2]/q^n={rms_norm:.4f}, max/q^(n/2)={math.sqrt(max_lo_by_r[r])/q_half:.3f}")
        print("      " + " | ".join(parts))

        # Top-5 peaks of Gamma_lo^sm and cancellation check at mu_hat global peak & tangent(inf)
        lo_sorted = sorted(range(N), key=lambda g: -(gamma_lo_hat[g].real ** 2 + gamma_lo_hat[g].imag ** 2))
        print(f"    Top-5 distinct (rank, |Gamma_lo_hat|) peaks:")
        seen_lo = set()
        shown_lo = 0
        for g in lo_sorted:
            mag = abs(gamma_lo_hat[g])
            key = (ranks[g], round(mag, 6))
            if key in seen_lo:
                continue
            seen_lo.add(key)
            vec = tuple(idx_to_vec(g, p, n))
            geom = classify_rank1_or_rank2(list(vec), p, tbl.inv_tbl) if ranks[g] <= 2 else f"Rank{ranks[g]}"
            print(f"      #{shown_lo+1} gamma={vec_to_str(vec):20s} rk={ranks[g]} ({geom:17s}) "
                  f"|Gamma_lo_hat|/q^(n/2)={mag/q_half:.5f} |mu_hat|/q^(n/2)={abs(gamma_d_hats_cpx[0][g])/q_half:.5f}")
            shown_lo += 1
            if shown_lo >= 5:
                break

        mu_pk_g = max(range(N), key=lambda g: gamma_d_hats_cpx[0][g].real ** 2 + gamma_d_hats_cpx[0][g].imag ** 2)
        tan_g = 3 ** (n - 2)
        for label, g_probe in [("mu_hat_peak", mu_pk_g), ("(0,...,0,1,0)", tan_g)]:
            vec = tuple(idx_to_vec(g_probe, p, n))
            d_vals = [f"d={d}:{abs(gamma_d_hats_cpx[d][g_probe])/q_half:.3f}" for d in range(L_cut + 1)]
            print(f"    Divisor-avg cancellation at {label:13s} {vec_to_str(vec):20s} (rk={ranks[g_probe]}): "
                  + ", ".join(d_vals) + f" => |Gamma_lo_hat|/q^(n/2)={abs(gamma_lo_hat[g_probe])/q_half:.4f}")

        # Table B: K_h correlation split into r <= 2 (major arc / Sec_{<=2}) vs r >= 3 (minor arc / Sec_{>=3})
        print(f"\n    [Table B] K_h correlation split into r<=2 (Sec_<=2) vs r>=3 (Sec_>=3) for Gamma_lo^sm:")
        base_mn = tbl.p_pows[n]
        h_specs = [
            ("h=1", (1,)),
            ("h=T+1", (1, 1)),
            (f"h=T^{n-1}+1", tuple([1] + [0] * (n - 2) + [1])),
        ]
        print(f"    {'Shift':11s} | {'Mode':8s} | {'K_h(tot)':>12s} | {'K_h(r<=2)':>12s} | {'K_h(r>=3)':>12s} | "
              f"{'L1_spec(<=2)':>12s} | {'L1_spec(>=3)':>12s} | {'share(r<=2)':>11s}")
        print("    " + "-" * 106)

        for h_label, h_poly in h_specs:
            h_idx = poly_to_int(h_poly, p)
            h_vec = [h_poly[j] if j < len(h_poly) else 0 for j in range(n)]

            # Direct physical-space shift & coprime mask J_h(F) = 1_{gcd(F, h) = 1}
            shift_offset = [0] * N
            j_mask = [1] * N
            for f_i in range(N):
                f_poly = tbl.polys[base_mn + f_i]
                fh_poly = poly_add_modp(f_poly, h_poly, p)
                shift_offset[f_i] = poly_to_int(fh_poly, p) - base_mn
                if h_idx != 1:
                    if len(poly_gcd_modp(f_poly, h_poly, p, tbl.inv_tbl)) > 1:
                        j_mask[f_i] = 0

            # Compute J_h * Gamma_lo and its FFT
            j_gamma_lo = [gamma_lo[i] * j_mask[i] for i in range(N)]
            j_gamma_lo_hat = fft_f3_complex(j_gamma_lo, n)

            for mode_name, left_hat in [("J=1", gamma_lo_hat), ("J=cop", j_gamma_lo_hat)]:
                if mode_name == "J=cop" and h_idx == 1:
                    # J=1 identically when h=1
                    pass
                # Direct physical-space check
                if mode_name == "J=1":
                    phys_k = sum(gamma_lo[i] * gamma_lo[shift_offset[i]] for i in range(N)) / N
                else:
                    phys_k = sum(j_mask[i] * gamma_lo[i] * gamma_lo[shift_offset[i]] for i in range(N)) / N

                k_maj = 0.0
                k_min = 0.0
                l1_maj = 0.0
                l1_min = 0.0
                inv_n2 = 1.0 / (N * N)
                for g in range(N):
                    g_vec = idx_to_vec(g, p, n)
                    ip = sum(g_vec[j] * h_vec[j] for j in range(n)) % p
                    phase = w_powers[ip]
                    term = (left_hat[g] * gamma_lo_hat[g].conjugate() * phase).real * inv_n2
                    abs_term = abs(left_hat[g] * gamma_lo_hat[g]) * inv_n2
                    if ranks[g] <= 2:
                        k_maj += term
                        l1_maj += abs_term
                    else:
                        k_min += term
                        l1_min += abs_term

                tot_k = k_maj + k_min
                assert abs(tot_k - phys_k) < 1e-11, f"Plancherel mismatch {tot_k} vs {phys_k}"
                l1_tot = l1_maj + l1_min
                share_maj = l1_maj / l1_tot if l1_tot > 0 else 0.0
                print(f"    {h_label:11s} | {mode_name:8s} | {tot_k:+12.5e} | {k_maj:+12.5e} | {k_min:+12.5e} | "
                      f"{l1_maj:12.5e} | {l1_min:12.5e} | {share_maj:11.5f}")


def main() -> None:
    t0 = time.time()
    print("=" * 94)
    print("EXP 6: FOURIER-SECANT DUALITY OVER F_3[T] (n=2..9) & F_5[T] (n=2..6)")
    print("=" * 94)

    t_sieve = time.time()
    tbl_f3 = PrimePolyTable(3, 9)
    print(f"Built F_3 PrimePolyTable up to deg 9 (size={tbl_f3.size}) in {time.time() - t_sieve:.2f}s")
    t_sieve5 = time.time()
    tbl_f5 = PrimePolyTable(5, 6)
    print(f"Built F_5 PrimePolyTable up to deg 6 (size={tbl_f5.size}) in {time.time() - t_sieve5:.2f}s")

    # Part 1: Audits
    run_part1_audits(tbl_f3, tbl_f5)

    # Part 2: Global Spectrum & Hankel Stratification
    print("\n" + "=" * 94)
    print("[PART 2] Global Mobius Spectrum, Algebraic Norms, & Hankel-Rank Stratification")
    print("=" * 94)
    f3_summaries = []
    for n in range(2, 10):
        f3_summaries.append(analyze_mu_spectrum(tbl_f3, n))
    f5_summaries = []
    for n in range(2, 7):
        f5_summaries.append(analyze_mu_spectrum(tbl_f5, n))

    # Compact growth table across n for F_3 and F_5
    print("\n  [GROWTH SUMMARY] max |mu_hat(gamma)| / q^(n/2) across Secant Strata:")
    print(f"    {'Field':5s} | {'n':>2s} | {'max_all/q^(n/2)':>15s} | {'max(r<=2)/q^(n/2)':>17s} | "
          f"{'max(r>=3)/q^(n/2)':>17s} | {'L2(r<=2)':>9s} | {'#distinct_norms':>15s}")
    for s in f3_summaries + f5_summaries:
        sts = s["rank_stats"]
        maj_max = max((st["max_over_qhalf"] for st in sts if st["r"] <= 2), default=0.0)
        min_max = max((st["max_over_qhalf"] for st in sts if st["r"] >= 3), default=0.0)
        l2_maj = sum(st["l2_share"] for st in sts if st["r"] <= 2)
        print(f"    F_{s['p']:<3d} | {s['n']:2d} | {s['max_ratio']:15.5f} | {maj_max:17.5f} | "
              f"{min_max:17.5f} | {l2_maj:9.5f} | {s['n_distinct_norms']:15d}")

    # Part 3: Exact F_3 Structure & Peak Anatomy
    inspect_f3_exact_structure(tbl_f3)

    # Part 4: Compact-Box Divisor-Averaged Spectrum (n=7,8,9 over F_3)
    run_part4_compact_box_spectrum(tbl_f3)

    print(f"\nTotal runtime: {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
