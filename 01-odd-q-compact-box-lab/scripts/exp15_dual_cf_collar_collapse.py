#!/usr/bin/env python3
"""
exp15_dual_cf_collar_collapse.py
Author: nap

Odd-q Compact-Box Lab — Experiment 15:
Exact Dual CF-Collar Collapse Theorem, Major/Minor Arc Scaling,
and (Q_1, Q_2) Thin-Collar Oscillatory Cancellation & Parity Audit
over F_3[T] (n = 3..9) and F_5[T] (n = 3..6).

Theorem (Exact Dual CF-Collar Collapse):
  1. For every monic F in M_n(F_q) with n >= 1, Mobius inversion gives
       sum_{d=0}^n Gamma_d(F) = sum_{E | F} mu(F/E) = 1_{F = 1} = 0.
     Taking the additive Fourier transform gives identically in Z[w_p]:
       sum_{d=0}^n Gamma_d_hat(gamma) = 0   for ALL gamma in F_q^n.
  2. From exp9, for every gamma in F_q^n and 0 <= d <= n,
       Gamma_d_hat(gamma) = q^d * sum_{Q in V_d(gamma)} mu(Q) * psi(<gamma, T^d Q_low>),
     where V_d(gamma) = {Q in M_{n-d} : ||alpha_gamma * Q||_inf < q^{-d}}.
     For gamma != 0, V_d(gamma) is nonempty iff 0 <= d <= d_max(gamma) := n - deg Q_{k+1}(gamma),
     and satisfies the tight bound
       d_max(gamma) <= floor((n + m_eff(gamma) - 1) / 2) < (n + m_eff(gamma)) / 2,
     while for gamma = 0, V_d(0) = M_{n-d} and d_max(0) = n = (n + m_eff(0)) / 2.
     Moreover, for ALL gamma in F_q^n and 0 <= d <= d_max(gamma),
       q^d |V_d(gamma)| = q^{max(d_max(gamma), n - d)}.
  3. Combining (1) and (2): for ANY weight w(d) with w(d) = 1 on 0 <= d <= D1
     and w(d) = 0 on D2 <= d <= n,
       Gamma_w_hat(gamma) = - sum_{d = D1 + 1}^{d_max(gamma)} (1 - w(d)) * Gamma_d_hat(gamma).
     Thus on every CF minor arc m_eff(gamma) <= K, both [0, D1] (including all of
     prop:low-diagonal) and ((n + K)/2, n] evaporate identically, collapsing
     Gamma_w_hat(gamma) inside the thin dual collar d in [D1 + 1, (n + K)/2].

This script exhaustively verifies the theorem (`0` mismatches), measures Major/Minor
arc L^2 & K_h splits across K in {1, 2, 3, 4}, compares trivial collar bounds against
true |Gamma_w_hat|, expands K_h^{minor} into (Q_1, Q_2) pairs to separate gamma-phase
oscillation from mu(Q_1)*mu(Q_2) parity cancellation, and delivers a red-team verdict.
"""

from __future__ import annotations

import cmath
import math
import time
from collections import defaultdict


# ---------------------------------------------------------------------------
# Section 0: Exact Prime-Field Polynomial Arithmetic, Sieve & Cyclotomic FFT
# ---------------------------------------------------------------------------

Poly = tuple[int, ...]


def poly_trim(coeffs: list[int] | tuple[int, ...]) -> Poly:
    i = len(coeffs) - 1
    while i >= 0 and coeffs[i] == 0:
        i -= 1
    return () if i < 0 else tuple(coeffs[: i + 1])


def poly_add_modp(a: Poly, b: Poly, p: int) -> Poly:
    la, lb = len(a), len(b)
    m = la if la >= lb else lb
    res = [((a[i] if i < la else 0) + (b[i] if i < lb else 0)) % p for i in range(m)]
    return poly_trim(res)


def poly_mul_modp(a: Poly, b: Poly, p: int) -> Poly:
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
    return poly_trim(res)


def poly_divmod_modp(a: Poly, b: Poly, p: int, inv_tbl: list[int]) -> tuple[Poly, Poly]:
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
    return poly_trim(q), poly_trim(rem)


def poly_gcd_modp(a: Poly, b: Poly, p: int, inv_tbl: list[int]) -> Poly:
    while b:
        _, r = poly_divmod_modp(a, b, p, inv_tbl)
        a, b = b, r
    if not a:
        return ()
    inv_lc = inv_tbl[a[-1]]
    return tuple((c * inv_lc) % p for c in a)


def poly_to_int(f: Poly, p: int) -> int:
    val = 0
    for c in reversed(f):
        val = val * p + c
    return val


def int_to_poly(idx: int, p: int) -> Poly:
    if idx == 0:
        return ()
    coeffs = []
    while idx > 0:
        coeffs.append(idx % p)
        idx //= p
    return tuple(coeffs)


def idx_to_vec(idx: int, p: int, n: int) -> list[int]:
    vec = [0] * n
    tmp = idx
    for j in range(n):
        vec[j] = tmp % p
        tmp //= p
    return vec


def poly_to_str(f: Poly) -> str:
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


class PrimePolyTable:
    """Base-p monic polynomial sieve and exact Mobius function up to degree max_deg."""

    def __init__(self, p: int, max_deg: int) -> None:
        self.p = p
        self.max_deg = max_deg
        self.p_pows = [p ** d for d in range(max_deg + 2)]
        self.size = self.p_pows[max_deg + 1]
        self.inv_tbl = [0] * p
        for a in range(1, p):
            self.inv_tbl[a] = pow(a, p - 2, p)

        self.polys: list[Poly] = [int_to_poly(idx, p) for idx in range(self.size)]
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

        # Map each monic polynomial of degree deg_q to its compressed squarefree index (-1 if non-sqf)
        self.sqf_list_by_deg: list[list[int]] = []
        self.sqf_id_map = [-1] * self.size
        for d in range(max_deg + 1):
            lo, hi = self.p_pows[d], 2 * self.p_pows[d]
            sqfs: list[int] = []
            for idx in range(lo, hi):
                if self.mu[idx] != 0:
                    self.sqf_id_map[idx] = len(sqfs)
                    sqfs.append(idx)
            self.sqf_list_by_deg.append(sqfs)

    def mu_slice(self, n: int) -> list[int]:
        lo = self.p_pows[n]
        return self.mu[lo : 2 * lo]


def mu_pellet_stickelberger_check(p: int, f: Poly, inv_tbl: list[int]) -> int:
    """Independent Pellet-Stickelberger verification for monic f over F_p."""
    d = len(f) - 1
    if d == 0:
        return 1
    df = poly_trim([((i % p) * f[i]) % p for i in range(1, d + 1)])
    if not df or len(poly_gcd_modp(f, df, p, inv_tbl)) > 1:
        return 0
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


def fft_f3_exact(vals: list[int], n: int) -> tuple[list[int], list[int]]:
    """Exact radix-3 FFT in Z[w_3] = Z + Z*w_3."""
    N = 3 ** n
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
                a[i0] = a0 + a1 + a2
                b[i0] = b0 + b1 + b2
                a[i1] = a0 - b1 + (b2 - a2)
                b[i1] = b0 + (a1 - b1) - a2
                a[i2] = a0 + (b1 - a1) - b2
                b[i2] = b0 - a1 + (a2 - b2)
        stride = step
    return a, b


def fft_f5_exact(vals: list[int], n: int) -> list[list[int]]:
    """Exact radix-5 FFT in Z[w_5] represented by 5-tuples [v0..v4]."""
    N = 5 ** n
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

                v0[i0] = x00 + x10 + x20 + x30 + x40
                v1[i0] = x01 + x11 + x21 + x31 + x41
                v2[i0] = x02 + x12 + x22 + x32 + x42
                v3[i0] = x03 + x13 + x23 + x33 + x43
                v4[i0] = x04 + x14 + x24 + x34 + x44

                v0[i1] = x00 + x14 + x23 + x32 + x41
                v1[i1] = x01 + x10 + x24 + x33 + x42
                v2[i1] = x02 + x11 + x20 + x34 + x43
                v3[i1] = x03 + x12 + x21 + x30 + x44
                v4[i1] = x04 + x13 + x22 + x31 + x40

                v0[i2] = x00 + x13 + x21 + x34 + x42
                v1[i2] = x01 + x14 + x22 + x30 + x43
                v2[i2] = x02 + x10 + x23 + x31 + x44
                v3[i2] = x03 + x11 + x24 + x32 + x40
                v4[i2] = x04 + x12 + x20 + x33 + x41

                v0[i3] = x00 + x12 + x24 + x31 + x43
                v1[i3] = x01 + x13 + x20 + x32 + x44
                v2[i3] = x02 + x14 + x21 + x33 + x40
                v3[i3] = x03 + x10 + x22 + x34 + x41
                v4[i3] = x04 + x11 + x23 + x30 + x42

                v0[i4] = x00 + x11 + x22 + x33 + x44
                v1[i4] = x01 + x12 + x23 + x34 + x40
                v2[i4] = x02 + x13 + x24 + x30 + x41
                v3[i4] = x03 + x14 + x20 + x31 + x42
                v4[i4] = x04 + x10 + x21 + x32 + x43
        stride = step
    return [v0, v1, v2, v3, v4]


def fft_fp_complex(vals: list[float], p: int, n: int) -> list[complex]:
    """
    Float complex radix-p FFT over F_p^n evaluated in the exact cyclotomic basis
    (avoiding repeated trig phase multiplications across butterfly stages).
    """
    if p == 3:
        N = 3 ** n
        a = [float(v) for v in vals]
        b = [0.0] * N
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
                    a[i0] = a0 + a1 + a2
                    b[i0] = b0 + b1 + b2
                    a[i1] = a0 - b1 + (b2 - a2)
                    b[i1] = b0 + (a1 - b1) - a2
                    a[i2] = a0 + (b1 - a1) - b2
                    b[i2] = b0 - a1 + (a2 - b2)
            stride = step
        return [a[g] + b[g] * W3 for g in range(N)]
    if p == 5:
        N = 5 ** n
        v0 = [float(v) for v in vals]
        v1 = [0.0] * N
        v2 = [0.0] * N
        v3 = [0.0] * N
        v4 = [0.0] * N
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

                    v0[i0] = x00 + x10 + x20 + x30 + x40
                    v1[i0] = x01 + x11 + x21 + x31 + x41
                    v2[i0] = x02 + x12 + x22 + x32 + x42
                    v3[i0] = x03 + x13 + x23 + x33 + x43
                    v4[i0] = x04 + x14 + x24 + x34 + x44

                    v0[i1] = x00 + x14 + x23 + x32 + x41
                    v1[i1] = x01 + x10 + x24 + x33 + x42
                    v2[i1] = x02 + x11 + x20 + x34 + x43
                    v3[i1] = x03 + x12 + x21 + x30 + x44
                    v4[i1] = x04 + x13 + x22 + x31 + x40

                    v0[i2] = x00 + x13 + x21 + x34 + x42
                    v1[i2] = x01 + x14 + x22 + x30 + x43
                    v2[i2] = x02 + x10 + x23 + x31 + x44
                    v3[i2] = x03 + x11 + x24 + x32 + x40
                    v4[i2] = x04 + x12 + x20 + x33 + x41

                    v0[i3] = x00 + x12 + x24 + x31 + x43
                    v1[i3] = x01 + x13 + x20 + x32 + x44
                    v2[i3] = x02 + x14 + x21 + x33 + x40
                    v3[i3] = x03 + x10 + x22 + x34 + x41
                    v4[i3] = x04 + x11 + x23 + x30 + x42

                    v0[i4] = x00 + x11 + x22 + x33 + x44
                    v1[i4] = x01 + x12 + x23 + x34 + x40
                    v2[i4] = x02 + x13 + x24 + x30 + x41
                    v3[i4] = x03 + x14 + x20 + x31 + x42
                    v4[i4] = x04 + x10 + x21 + x32 + x43
            stride = step
        w1, w2, w3 = W5_POWS[1], W5_POWS[2], W5_POWS[3]
        return [
            (v0[g] - v4[g]) + (v1[g] - v4[g]) * w1 + (v2[g] - v4[g]) * w2 + (v3[g] - v4[g]) * w3
            for g in range(N)
        ]

    N = p ** n
    out = [complex(v) for v in vals]
    w = cmath.exp(2j * math.pi / p)
    w_mat = [[w ** ((r * s) % p) for s in range(p)] for r in range(p)]
    stride = 1
    for _ in range(n):
        step = stride * p
        for base in range(0, N, step):
            for off in range(stride):
                idxs = [base + off + s * stride for s in range(p)]
                zs = [out[idx] for idx in idxs]
                for r in range(p):
                    row = w_mat[r]
                    acc = 0j
                    for s in range(p):
                        acc += row[s] * zs[s]
                    out[idxs[r]] = acc
        stride = step
    return out


PHI = (1.0 + math.sqrt(5.0)) / 2.0
W3 = complex(-0.5, math.sqrt(3.0) / 2.0)
W5 = cmath.exp(2j * math.pi / 5.0)
W5_POWS = [W5 ** r for r in range(5)]
W3_POWS = [1.0 + 0j, W3, W3 * W3]


def norm_sq_z_w3(a: int, b: int) -> int:
    return a * a - a * b + b * b


def norm_sq_z_w5(c0: int, c1: int, c2: int, c3: int, c4: int) -> tuple[int, int]:
    s0 = c0 * c0 + c1 * c1 + c2 * c2 + c3 * c3 + c4 * c4
    s1 = c0 * c1 + c1 * c2 + c2 * c3 + c3 * c4 + c4 * c0
    s2 = c0 * c2 + c1 * c3 + c2 * c4 + c3 * c0 + c4 * c1
    return (s0 - s1, s1 - s2)


def z_w3_to_complex(a: int, b: int) -> complex:
    return a + b * W3


def z_w5_to_complex(c0: int, c1: int, c2: int, c3: int, c4: int) -> complex:
    return (c0 - c4) + (c1 - c4) * W5_POWS[1] + (c2 - c4) * W5_POWS[2] + (c3 - c4) * W5_POWS[3]


def matrix_rank_modp(rows: list[list[int]], p: int, inv_tbl: list[int]) -> int:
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


def cf_expansion(vec: list[int], p: int, inv_tbl: list[int]) -> tuple[list[Poly], list[tuple[Poly, Poly]], bool]:
    """
    Continued fraction [0; a_1, ..., a_s] of alpha_gamma(T) = gamma*(T) / T^n.
    Returns (a_list, convs, is_zero) with Q_j monic.
    """
    n = len(vec)
    u = poly_trim([vec[n - 1 - j] for j in range(n)])
    if not u:
        return [], [((), (1,)), ((), (0, 1))], True
    v = tuple([0] * n + [1])
    r_prev, r_curr = v, u
    P_prev, P_curr = (1,), ()
    Q_prev, Q_curr = (), (1,)
    a_list: list[Poly] = []
    convs: list[tuple[Poly, Poly]] = [(P_curr, Q_curr)]
    while r_curr:
        q, r_next = poly_divmod_modp(r_prev, r_curr, p, inv_tbl)
        a_list.append(q)
        P_next = poly_add_modp(poly_mul_modp(q, P_curr, p), P_prev, p)
        Q_next = poly_add_modp(poly_mul_modp(q, Q_curr, p), Q_prev, p)
        inv_lc = inv_tbl[Q_next[-1]]
        P_norm = tuple((c * inv_lc) % p for c in P_next)
        Q_norm = tuple((c * inv_lc) % p for c in Q_next)
        convs.append((P_norm, Q_norm))
        r_prev, r_curr = r_curr, r_next
        P_prev, P_curr = P_curr, P_next
        Q_prev, Q_curr = Q_curr, Q_next
    return a_list, convs, False


def select_reduced_basis_index(convs: list[tuple[Poly, Poly]], n: int, is_zero: bool) -> int:
    if is_zero:
        return 0
    s = len(convs) - 1
    k = 0
    for j in range(s):
        if (len(convs[j][1]) - 1) + (len(convs[j + 1][1]) - 1) <= n:
            k = j
        else:
            break
    return k


def norm_inf_alpha_q_lt_qd(gamma_star: Poly, q_poly: Poly, n: int, d: int, p: int) -> bool:
    """Exact check ||alpha_gamma * Q||_inf < q^{-d} for Q in F_q[T]_{<= n-d}."""
    if d == 0:
        return True
    if not gamma_star or not q_poly:
        return True
    prod = poly_mul_modp(gamma_star, q_poly, p)
    for i in range(d):
        idx = n - 1 - i
        if idx < len(prod) and prod[idx] != 0:
            return False
    return True


def compute_gamma_d_slice(tbl: PrimePolyTable, n: int, d: int) -> list[int]:
    if d == 0:
        return tbl.mu_slice(n)
    p = tbl.p
    num_mn = tbl.p_pows[n]
    if d == n:
        return [1] * num_mn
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
# Section 1: Weights & Per-(p, n) Precomputation
# ---------------------------------------------------------------------------

def w_gevrey_bump(x: float, flat_end: float = 0.15, cutoff: float = 0.45) -> float:
    if x <= flat_end:
        return 1.0
    if x >= cutoff:
        return 0.0
    a = math.exp(-1.0 / (cutoff - x))
    b = math.exp(-1.0 / (x - flat_end))
    return a / (a + b)


def build_collar_weights(n: int) -> list[tuple[str, list[float], int, int, str]]:
    """
    Build all tested weight profiles w(0..n) with w(d)=1 on [0..D1] and w(d)=0 on [D2..n].
    Returns list of (name, w_list, D1, D2, kind).
    """
    weights: list[tuple[str, list[float], int, int, str]] = []

    # 1. Standard Gevrey bump [0.15, 0.45] from exp6 / exp9
    wg = [w_gevrey_bump(d / n, 0.15, 0.45) for d in range(n + 1)]
    d1_g = max(d for d in range(n + 1) if wg[d] == 1.0)
    d2_g = min(d for d in range(n + 1) if wg[d] == 0.0)
    weights.append(("gevrey(0.15,0.45)", wg, d1_g, d2_g, "gevrey"))

    # 2. Strict half-degree collar D2 = ceil(n/2) (so supp(w) subset [0, n/2))
    d2_strict = (n + 1) // 2
    for delta in (1, 2, 3):
        if d2_strict - delta < 0:
            continue
        d1 = d2_strict - delta
        w_pl = [
            1.0 if d <= d1 else (0.0 if d >= d2_strict else (d2_strict - d) / float(delta))
            for d in range(n + 1)
        ]
        kind = "sharp" if delta == 1 else "pl"
        weights.append((f"strict_D2={d2_strict}_W={delta}", w_pl, d1, d2_strict, kind))

    # 3. Narrow Gevrey bump on [d1/n, d2_strict/n] when width >= 2
    if d2_strict >= 2:
        d1_ng = max(0, d2_strict - 3)
        if d2_strict - d1_ng >= 2:
            w_ng = [w_gevrey_bump(d / n, d1_ng / n, d2_strict / n) for d in range(n + 1)]
            d1_real = max(d for d in range(n + 1) if w_ng[d] == 1.0)
            d2_real = min(d for d in range(n + 1) if w_ng[d] == 0.0)
            weights.append((f"gevrey_narrow({d1_real},{d2_real})", w_ng, d1_real, d2_real, "gevrey"))

    # 4. Floor half-degree collar D2 = floor(n/2) (when distinct from ceil(n/2), or for all n)
    d2_floor = n // 2
    for delta in (1, 2, 3):
        if d2_floor - delta < 0:
            continue
        d1 = d2_floor - delta
        w_pl = [
            1.0 if d <= d1 else (0.0 if d >= d2_floor else (d2_floor - d) / float(delta))
            for d in range(n + 1)
        ]
        kind = "sharp" if delta == 1 else "pl"
        weights.append((f"floor_D2={d2_floor}_W={delta}", w_pl, d1, d2_floor, kind))

    return weights


def enumerate_vd_elements(
    tbl: PrimePolyTable,
    vec: list[int],
    Qk: Poly,
    Qkp1: Poly,
    is_zero: bool,
    n: int,
    d: int,
    sqf_only: bool = True,
) -> list[tuple[int, int, int]]:
    """
    Exact CF-lattice enumeration of V_d(gamma) (or V_d^{sqf}(gamma)):
      returns list of (q_rel_idx_or_sqf_id, phase_mod_p, mu_Q).
    Valid for 1 <= d <= d_max(gamma). (For d=0 or d>d_max handled separately.)
    """
    p = tbl.p
    deg_nd = n - d
    base_nd = tbl.p_pows[deg_nd]
    if is_zero:
        # V_d(0) = M_{n-d}, all phases are 0
        out: list[tuple[int, int, int]] = []
        if sqf_only:
            for sq_id, q_idx in enumerate(tbl.sqf_list_by_deg[deg_nd]):
                out.append((sq_id, 0, tbl.mu[q_idx]))
        else:
            for q_idx in range(base_nd, 2 * base_nd):
                out.append((q_idx - base_nd, 0, tbl.mu[q_idx]))
        return out

    dk1 = len(Qkp1) - 1
    if dk1 > deg_nd:
        return []
    m_B = deg_nd - dk1
    L_A = max(0, dk1 - d)

    # Precompute residue coefficients c_A and c_B
    c_A = [sum(qkr * vec[d + i + r] for r, qkr in enumerate(Qk)) % p for i in range(L_A)]
    c_B = [
        sum(qkr * vec[d + j + r] for r, qkr in enumerate(Qkp1) if d + j + r < n) % p
        for j in range(m_B + 1)
    ]

    a_tups: list[tuple[list[int], int]] = []
    num_A = tbl.p_pows[L_A]
    for a_idx in range(num_A):
        avec = idx_to_vec(a_idx, p, L_A)
        aq = [0] * deg_nd
        pha = 0
        for i, ai in enumerate(avec):
            if ai:
                pha = (pha + ai * c_A[i]) % p
                for r, qkr in enumerate(Qk):
                    if qkr:
                        aq[i + r] = (aq[i + r] + ai * qkr) % p
        a_tups.append((aq, pha))

    out = []
    b_lo, b_hi = tbl.p_pows[m_B], 2 * tbl.p_pows[m_B]
    mu_tbl = tbl.mu
    sqf_map = tbl.sqf_id_map
    p_pows = tbl.p_pows
    for b_idx in range(b_lo, b_hi):
        bp = tbl.polys[b_idx]
        phb = sum(bp[j] * c_B[j] for j in range(m_B + 1)) % p
        bq = poly_mul_modp(bp, Qkp1, p)
        for aq, pha in a_tups:
            idx_q = base_nd
            for j in range(deg_nd):
                c = bq[j] + aq[j]
                if c >= p:
                    c -= p
                if c:
                    idx_q += c * p_pows[j]
            mq = mu_tbl[idx_q]
            if sqf_only:
                if mq != 0:
                    out.append((sqf_map[idx_q], (pha + phb) % p, mq))
            else:
                out.append((idx_q - base_nd, (pha + phb) % p, mq))
    return out


def count_vd_sqf_fast(
    tbl: PrimePolyTable,
    Qk: Poly,
    Qkp1: Poly,
    is_zero: bool,
    n: int,
    d: int,
) -> int:
    """Fast exact count |V_d^{sqf}(gamma)| without phase computation."""
    p = tbl.p
    deg_nd = n - d
    if is_zero:
        return len(tbl.sqf_list_by_deg[deg_nd])
    dk1 = len(Qkp1) - 1
    if dk1 > deg_nd:
        return 0
    m_B = deg_nd - dk1
    L_A = max(0, dk1 - d)
    base_nd = tbl.p_pows[deg_nd]
    p_pows = tbl.p_pows
    mu_tbl = tbl.mu

    a_tups: list[list[int]] = []
    for a_idx in range(tbl.p_pows[L_A]):
        avec = idx_to_vec(a_idx, p, L_A)
        aq = [0] * deg_nd
        for i, ai in enumerate(avec):
            if ai:
                for r, qkr in enumerate(Qk):
                    if qkr:
                        aq[i + r] = (aq[i + r] + ai * qkr) % p
        a_tups.append(aq)

    cnt = 0
    b_lo, b_hi = tbl.p_pows[m_B], 2 * tbl.p_pows[m_B]
    for b_idx in range(b_lo, b_hi):
        bq = poly_mul_modp(tbl.polys[b_idx], Qkp1, p)
        for aq in a_tups:
            idx_q = base_nd
            for j in range(deg_nd):
                c = bq[j] + aq[j]
                if c >= p:
                    c -= p
                if c:
                    idx_q += c * p_pows[j]
            if mu_tbl[idx_q] != 0:
                cnt += 1
    return cnt


def build_pn_context(tbl: PrimePolyTable, n: int) -> dict[str, object]:
    p = tbl.p
    N = p ** n
    vecs = [idx_to_vec(g, p, n) for g in range(N)]

    gamma_d_list: list[list[int]] = []
    gamma_d_exact: list[object] = []
    gamma_d_cpx: list[list[complex]] = []

    for d in range(n + 1):
        gd = compute_gamma_d_slice(tbl, n, d)
        gamma_d_list.append(gd)
        phys_l2 = sum(v * v for v in gd)
        if p == 3:
            aa, bb = fft_f3_exact(gd, n)
            spec_l2 = sum(norm_sq_z_w3(aa[g], bb[g]) for g in range(N))
            assert spec_l2 == N * phys_l2, f"Parseval F_3 n={n}, d={d}"
            gamma_d_exact.append((aa, bb))
            gamma_d_cpx.append([z_w3_to_complex(aa[g], bb[g]) for g in range(N)])
        else:
            vs = fft_f5_exact(gd, n)
            sa, sb = 0, 0
            for g in range(N):
                na, nb = norm_sq_z_w5(vs[0][g], vs[1][g], vs[2][g], vs[3][g], vs[4][g])
                sa += na
                sb += nb
            assert sb == 0 and sa == N * phys_l2, f"Parseval F_5 n={n}, d={d}"
            gamma_d_exact.append(vs)
            gamma_d_cpx.append(
                [z_w5_to_complex(vs[0][g], vs[1][g], vs[2][g], vs[3][g], vs[4][g]) for g in range(N)]
            )

    cf_data: list[tuple[list[Poly], list[tuple[Poly, Poly]], bool, int, int, int, int]] = [None] * N  # type: ignore
    m_effs = [0] * N
    d_maxs = [0] * N
    ranks = [0] * N
    R_mid = (n + 1) // 2
    C_mid = n + 1 - R_mid

    for g in range(N):
        vec = vecs[g]
        ranks[g] = matrix_rank_modp([[vec[i + j] for j in range(C_mid)] for i in range(R_mid)], p, tbl.inv_tbl)
        a_list, convs, is_zero = cf_expansion(vec, p, tbl.inv_tbl)
        k = select_reduced_basis_index(convs, n, is_zero)
        if is_zero:
            m_raw = 0
            m_eff = n
            d_max = n
        else:
            degs = [len(a) - 1 for a in a_list]
            dq_last = len(convs[-1][1]) - 1
            m_raw = max(degs)
            m_eff = max(m_raw, n - dq_last)
            dk1 = len(convs[k + 1][1]) - 1
            d_max = n - dk1
        cf_data[g] = (a_list, convs, is_zero, k, m_raw, m_eff, d_max)
        m_effs[g] = m_eff
        d_maxs[g] = d_max

    return {
        "p": p,
        "n": n,
        "N": N,
        "vecs": vecs,
        "ranks": ranks,
        "cf_data": cf_data,
        "m_effs": m_effs,
        "d_maxs": d_maxs,
        "gamma_d_list": gamma_d_list,
        "gamma_d_exact": gamma_d_exact,
        "gamma_d_cpx": gamma_d_cpx,
        "weights": build_collar_weights(n),
    }


# ---------------------------------------------------------------------------
# Section 2 (Part 1): Exhaustive Verification of Exact Dual CF-Collar Theorem
# ---------------------------------------------------------------------------

def run_part1_verify(tbl: PrimePolyTable, contexts: dict[int, dict[str, object]], n_list: list[int]) -> None:
    p = tbl.p
    inv_tbl = tbl.inv_tbl
    print("\n" + "=" * 104)
    print(f"[PART 1] F_{p}[T] (n = {n_list[0]}..{n_list[-1]}) Exhaustive Verification: Exact Dual CF-Collar Collapse")
    print("=" * 104)

    total_phys_checks = 0
    total_fourier_zero_checks = 0
    total_dmax_checks = 0
    total_collar_checks = 0
    worst_cpx_err = 0.0

    for n in n_list:
        t0 = time.time()
        ctx = contexts[n]
        N: int = ctx["N"]  # type: ignore
        vecs: list[list[int]] = ctx["vecs"]  # type: ignore
        cf_data = ctx["cf_data"]  # type: ignore
        m_effs: list[int] = ctx["m_effs"]  # type: ignore
        d_maxs: list[int] = ctx["d_maxs"]  # type: ignore
        gd_list: list[list[int]] = ctx["gamma_d_list"]  # type: ignore
        gd_exact: list[object] = ctx["gamma_d_exact"]  # type: ignore
        gd_cpx: list[list[complex]] = ctx["gamma_d_cpx"]  # type: ignore
        weights = ctx["weights"]  # type: ignore

        # 1. Pointwise sum_{d=0}^n Gamma_d(F) == 0
        for f_i in range(N):
            s = sum(gd_list[d][f_i] for d in range(n + 1))
            assert s == 0, f"Pointwise sum != 0 at F_{p} n={n} f={f_i}: {s}"
        total_phys_checks += N

        # 2. Fourier exact algebraic sum_{d=0}^n Gamma_d_hat(gamma) == 0 in Z[w_p]
        for g in range(N):
            if p == 3:
                sa = sum(gd_exact[d][0][g] for d in range(n + 1))  # type: ignore
                sb = sum(gd_exact[d][1][g] for d in range(n + 1))  # type: ignore
                assert sa == 0 and sb == 0, f"Fourier Z[w_3] sum != 0 at n={n}, g={g}: {(sa, sb)}"
            else:
                sums = [sum(gd_exact[d][r][g] for d in range(n + 1)) for r in range(5)]  # type: ignore
                assert all(sums[r] == sums[4] for r in range(4)), f"Fourier Z[w_5] sum != 0 at n={n}, g={g}: {sums}"
        total_fourier_zero_checks += N

        # 3. Verify d_max(gamma), V_d(gamma) emptiness above d_max, tight bound, and Hankel kernel size
        do_bruteforce_vd = (p == 3 and n <= 6) or (p == 5 and n <= 4)
        do_lattice_fft_d_min = 1 if ((p == 3 and n <= 7) or (p == 5 and n <= 5)) else max(2, n // 2 - 1)
        vd_lattice_checks = 0
        vd_fft_checks = 0

        for g in range(N):
            vec = vecs[g]
            gamma_star = poly_trim([vec[n - 1 - j] for j in range(n)])
            _al, convs, is_zero, k, _mr, me, dm = cf_data[g]  # type: ignore
            Qk = convs[k][1]
            Qkp1 = convs[k + 1][1]

            # Tight bound check:
            # For gamma != 0: d_max <= floor((n + m_eff - 1) / 2) < (n + m_eff) / 2
            if is_zero:
                assert dm == n and me == n and dm == (n + me) // 2
            else:
                assert dm <= (n + me - 1) // 2 and 2 * dm < n + me, (
                    f"d_max bound violated at F_{p} n={n} g={g}: d_max={dm}, m_eff={me}"
                )

            # Check Gamma_d_hat(gamma) == 0 identically in Z[w_p] for all d > d_max(gamma)
            for d in range(dm + 1, n + 1):
                if p == 3:
                    assert gd_exact[d][0][g] == 0 and gd_exact[d][1][g] == 0  # type: ignore
                else:
                    vs = gd_exact[d]  # type: ignore
                    assert all(vs[r][g] == vs[4][g] for r in range(4))

            # Check Hankel kernel emptiness / non-emptiness and exact cardinality formula
            # q^d * |V_d(gamma)| = q^{max(d_max(gamma), n - d)} for 0 <= d <= d_max(gamma)
            if do_bruteforce_vd:
                d_max_brute = -1
                for d in range(n + 1):
                    deg_nd = n - d
                    lo, hi = tbl.p_pows[deg_nd], 2 * tbl.p_pows[deg_nd]
                    cnt_brute = 0
                    sum_bins = [0] * p
                    for q_idx in range(lo, hi):
                        q_poly = tbl.polys[q_idx]
                        if norm_inf_alpha_q_lt_qd(gamma_star, q_poly, n, d, p):
                            cnt_brute += 1
                            mq = tbl.mu[q_idx]
                            if mq != 0:
                                phase = 0
                                for j in range(deg_nd):
                                    phase += vec[d + j] * q_poly[j]
                                sum_bins[phase % p] += mq
                    if cnt_brute > 0:
                        d_max_brute = d
                        expected_sz = p ** (max(dm, n - d) - d)
                        assert cnt_brute == expected_sz, (
                            f"Brute |V_d| mismatch at n={n}, g={g}, d={d}: {cnt_brute} != {expected_sz}"
                        )
                        vd_lattice_checks += 1
                        # Verify Z[w_p] equality with exact FFT
                        scale = tbl.p_pows[d]
                        if p == 3:
                            assert scale * (sum_bins[0] - sum_bins[2]) == gd_exact[d][0][g]  # type: ignore
                            assert scale * (sum_bins[1] - sum_bins[2]) == gd_exact[d][1][g]  # type: ignore
                        else:
                            for r in range(4):
                                assert scale * (sum_bins[r] - sum_bins[4]) == gd_exact[d][r][g] - gd_exact[d][4][g]  # type: ignore
                        vd_fft_checks += 1
                    else:
                        assert d > dm
                assert d_max_brute == dm, f"d_max brute {d_max_brute} != CF {dm}"
            else:
                # For larger n: check exact Hankel kernel rank for all d = 1..n-1 AND d = n
                d_max_hk = 0
                for d in range(1, n):
                    cols = n - d + 1
                    rk_h = matrix_rank_modp([[vec[i + j] for j in range(cols)] for i in range(d)], p, inv_tbl)
                    dim_aff = cols - rk_h
                    # Non-monic subspace has all q_vec[cols-1] == 0: check via top-row condition / CF
                    dk1 = len(Qkp1) - 1
                    if is_zero:
                        has_monic = True
                        expected_dim_aff = n - d + 1
                    else:
                        has_monic = dk1 <= n - d
                        cnt_a = max(0, dk1 - d)
                        cnt_b = (n - d - dk1 + 1) if has_monic else 0
                        expected_dim_aff = cnt_a + cnt_b
                    assert dim_aff == expected_dim_aff, f"Hankel dim mismatch at n={n} g={g} d={d}"
                    if has_monic:
                        d_max_hk = d
                        vd_lattice_checks += 1
                if is_zero:
                    d_max_hk = n
                assert d_max_hk == dm
                # Check CF lattice sum against exact FFT on d >= do_lattice_fft_d_min
                for d in range(max(1, do_lattice_fft_d_min), dm + 1):
                    if d == n:
                        continue
                    elems = enumerate_vd_elements(tbl, vec, Qk, Qkp1, is_zero, n, d, sqf_only=False)
                    expected_sz = p ** (max(dm, n - d) - d)
                    assert len(elems) == expected_sz
                    bins = [0] * p
                    for _qi, ph, mq in elems:
                        if mq:
                            bins[ph] += mq
                    scale = tbl.p_pows[d]
                    if p == 3:
                        assert scale * (bins[0] - bins[2]) == gd_exact[d][0][g]  # type: ignore
                        assert scale * (bins[1] - bins[2]) == gd_exact[d][1][g]  # type: ignore
                    else:
                        for r in range(4):
                            assert scale * (bins[r] - bins[4]) == gd_exact[d][r][g] - gd_exact[d][4][g]  # type: ignore
                    vd_fft_checks += 1

            total_dmax_checks += 1

        # 4. Verify Dual Collar Identity across ALL weight profiles (< 1e-12 AND exact rational check)
        max_err_by_w: list[tuple[str, int, int, float]] = []
        for w_name, w_list, d1, d2, kind in weights:
            # Verify support boundary
            assert all(w_list[d] == 1.0 for d in range(d1 + 1))
            assert all(w_list[d] == 0.0 for d in range(d2, n + 1))

            gamma_w_phys = [0.0] * N
            for d in range(d2):
                wd = w_list[d]
                if wd != 0.0:
                    gd = gd_list[d]
                    for f_i in range(N):
                        if gd[f_i]:
                            gamma_w_phys[f_i] += wd * gd[f_i]
            w_hat_fft = fft_fp_complex(gamma_w_phys, p, n)

            max_err_w = 0.0
            for g in range(N):
                dm = d_maxs[g]
                # Dual collar sum: - sum_{d = d1 + 1}^{d_max(gamma)} (1 - w(d)) * Gamma_d_hat(gamma)
                if p == 3:
                    ca = 0.0
                    cb = 0.0
                    for d in range(d1 + 1, dm + 1):
                        fac = -(1.0 - w_list[d])
                        if fac != 0.0:
                            ca += fac * gd_exact[d][0][g]  # type: ignore
                            cb += fac * gd_exact[d][1][g]  # type: ignore
                    collar_val = ca + cb * W3
                else:
                    cs = [0.0] * 5
                    for d in range(d1 + 1, dm + 1):
                        fac = -(1.0 - w_list[d])
                        if fac != 0.0:
                            vs = gd_exact[d]  # type: ignore
                            for r in range(5):
                                cs[r] += fac * vs[r][g]
                    collar_val = (
                        (cs[0] - cs[4])
                        + (cs[1] - cs[4]) * W5_POWS[1]
                        + (cs[2] - cs[4]) * W5_POWS[2]
                        + (cs[3] - cs[4]) * W5_POWS[3]
                    )

                err1 = abs(w_hat_fft[g] - collar_val)
                # Also check direct complex sum - sum (1-w(d)) * gd_cpx[d][g]
                cpx_collar = 0j
                for d in range(d1 + 1, dm + 1):
                    fac = -(1.0 - w_list[d])
                    if fac != 0.0:
                        cpx_collar += fac * gd_cpx[d][g]
                err2 = abs(w_hat_fft[g] - cpx_collar)
                err = max(err1, err2)
                if err > max_err_w:
                    max_err_w = err

                # Exact cleared-denominator integer check for sharp / piecewise-linear weights
                if kind in ("sharp", "pl"):
                    delta = d2 - d1
                    if p == 3:
                        lhs_a = sum(round(w_list[d] * delta) * gd_exact[d][0][g] for d in range(d2))  # type: ignore
                        lhs_b = sum(round(w_list[d] * delta) * gd_exact[d][1][g] for d in range(d2))  # type: ignore
                        rhs_a = -sum(round((1.0 - w_list[d]) * delta) * gd_exact[d][0][g] for d in range(d1 + 1, dm + 1))  # type: ignore
                        rhs_b = -sum(round((1.0 - w_list[d]) * delta) * gd_exact[d][1][g] for d in range(d1 + 1, dm + 1))  # type: ignore
                        assert lhs_a == rhs_a and lhs_b == rhs_b
                    else:
                        vs_lhs = [sum(round(w_list[d] * delta) * gd_exact[d][r][g] for d in range(d2)) for r in range(5)]  # type: ignore
                        vs_rhs = [-sum(round((1.0 - w_list[d]) * delta) * gd_exact[d][r][g] for d in range(d1 + 1, dm + 1)) for r in range(5)]  # type: ignore
                        for r in range(4):
                            assert (vs_lhs[r] - vs_lhs[4]) == (vs_rhs[r] - vs_rhs[4])

                total_collar_checks += 1

            assert max_err_w < 1e-12, f"Collar discrepancy >= 1e-12 at F_{p} n={n} {w_name}: {max_err_w}"
            if max_err_w > worst_cpx_err:
                worst_cpx_err = max_err_w
            max_err_by_w.append((w_name, d1, d2, max_err_w))

        err_summary = ", ".join(f"{wn}: {er:.2e}" for wn, _d1, _d2, er in max_err_by_w[:4])
        print(
            f"  F_{p}, n={n}: N={N:5d}, sum(Gamma_d)==0 (phys & Z[w_{p}]), "
            f"d_max checks={N:5d}, V_d/FFT checks=({vd_lattice_checks:,}/{vd_fft_checks:,}), "
            f"max_err=[{err_summary}] ({time.time()-t0:.2f}s)"
        )

    print(
        f"  [PASS] F_{p} total checks: phys={total_phys_checks:,}, Z[w_{p}]_zero={total_fourier_zero_checks:,}, "
        f"d_max={total_dmax_checks:,}, weight_collar={total_collar_checks:,}, "
        f"worst_cpx_err={worst_cpx_err:.3e} (< 1e-12), mismatches=0"
    )


# ---------------------------------------------------------------------------
# Section 3 (Part 2A & 2B): Major / Minor Arc Split & Exact K_h Split
# ---------------------------------------------------------------------------

def compute_w_hat_from_exact(ctx: dict[str, object], w_list: list[float], d2: int) -> tuple[list[float], list[complex]]:
    N: int = ctx["N"]  # type: ignore
    gd_list: list[list[int]] = ctx["gamma_d_list"]  # type: ignore
    gd_cpx: list[list[complex]] = ctx["gamma_d_cpx"]  # type: ignore

    gamma_w = [0.0] * N
    for d in range(d2):
        wd = w_list[d]
        if wd != 0.0:
            gd = gd_list[d]
            for f_i in range(N):
                if gd[f_i]:
                    gamma_w[f_i] += wd * gd[f_i]

    w_hat = [0j] * N
    for d in range(d2):
        wd = w_list[d]
        if wd != 0.0:
            ghd = gd_cpx[d]
            for g in range(N):
                w_hat[g] += wd * ghd[g]
    return gamma_w, w_hat


def run_part2ab_arcs_and_kh(tbl: PrimePolyTable, contexts: dict[int, dict[str, object]], n_list: list[int]) -> None:
    p = tbl.p
    w_pows = W3_POWS if p == 3 else W5_POWS

    print("\n" + "=" * 104)
    print(f"[PART 2A] F_{p}[T] (n = {n_list[0]}..{n_list[-1]}) Major/Minor Arc Split & L^2 Decay Across K in {{1,2,3,4}}")
    print("=" * 104)

    # First print arc count / fraction table independent of weights
    print("\n  [Table 2A-1] Exact CF Arc Partition Counts (Minor: m_eff <= K, Major: m_eff > K) vs CF Heuristic:")
    print(
        f"  {'n':>2s} | {'N':>6s} | {'K':>1s} | {'#min':>6s} | {'#maj':>6s} | {'maj_frac':>8s} | "
        f"{'heur(1-(1-q^-K)^s)':>18s} | {'K_step_ratio':>12s} | {'r>=3_in_maj':>11s}"
    )
    print("  " + "-" * 92)

    for n in n_list:
        ctx = contexts[n]
        N: int = ctx["N"]  # type: ignore
        m_effs: list[int] = ctx["m_effs"]  # type: ignore
        ranks: list[int] = ctx["ranks"]  # type: ignore
        s_steps = ((p - 1) / p) * n
        prev_maj_frac = None
        for K in (1, 2, 3, 4):
            n_min = sum(1 for me in m_effs if me <= K)
            n_maj = N - n_min
            n_maj_r3 = sum(1 for g in range(N) if m_effs[g] > K and ranks[g] >= 3)
            mf = n_maj / N
            heur = 1.0 - ((1.0 - (p ** (-K))) ** s_steps)
            ratio_str = f"{(prev_maj_frac / mf):12.3f}" if (prev_maj_frac is not None and mf > 0) else "         ---"
            r3_frac_str = f"{(n_maj_r3 / n_maj):11.4f}" if n_maj > 0 else "        ---"
            print(f"  {n:2d} | {N:6d} | {K:1d} | {n_min:6d} | {n_maj:6d} | {mf:8.5f} | {heur:18.5f} | {ratio_str} | {r3_frac_str}")
            prev_maj_frac = mf

    # Second: L^2 share, kurtosis, and peaks across weights & K
    print("\n  [Table 2A-2] Spectral L^2 Share, Relative Energy (L2_maj / maj_frac), Kurtosis & Peak / q^(n/2):")
    for n in n_list:
        ctx = contexts[n]
        N: int = ctx["N"]  # type: ignore
        q_half = p ** (n / 2.0)
        m_effs: list[int] = ctx["m_effs"]  # type: ignore
        ranks: list[int] = ctx["ranks"]  # type: ignore
        weights = ctx["weights"]  # type: ignore

        # Select representative weights: gevrey(0.15,0.45), strict W=1,2,3, floor W=1
        sel_weights = [
            w for w in weights
            if w[0] == "gevrey(0.15,0.45)" or w[0].startswith("strict_") or (w[0].startswith("floor_") and "_W=1" in w[0])
        ]
        # Only print detailed per-K rows for n >= 5 (F_3) or n >= 4 (F_5), plus compact summary for n=3,4
        if (p == 3 and n < 5) or (p == 5 and n < 4):
            sel_weights = [w for w in sel_weights if w[0] == "gevrey(0.15,0.45)" or "_W=1" in w[0]]

        print(f"\n  >>> F_{p}[T], n = {n} (|M_n| = {N}, q^(n/2) = {q_half:.3f}) <<<")
        print(
            f"  {'Weight':20s} | {'D1,D2':>5s} | {'E[f^2]':>6s} | {'kurt':>6s} | {'K':>1s} | "
            f"{'maj_frac':>8s} | {'L2_maj':>8s} | {'L2_step':>7s} | {'L2_min':>8s} | {'L2m/mf':>7s} | {'pk_min':>7s} | {'pk_maj':>7s}"
        )
        print("  " + "-" * 122)

        for w_name, w_list, d1, d2, _kind in sel_weights:
            gamma_w, w_hat = compute_w_hat_from_exact(ctx, w_list, d2)
            ns_arr = [z.real * z.real + z.imag * z.imag for z in w_hat]
            tot_l2 = sum(ns_arr)
            e_f2 = sum(v * v for v in gamma_w) / N
            m2_all = tot_l2 / N
            m4_all = sum(x * x for x in ns_arr) / N
            kurt_all = m4_all / (m2_all * m2_all) if m2_all > 0 else 0.0

            # Also compute Hankel r<=2 L2 share for comparison
            l2_hk_maj = sum(ns_arr[g] for g in range(N) if ranks[g] <= 2) / tot_l2

            prev_l2_maj = None
            for K in (1, 2, 3, 4):
                cnt_maj = 0
                l2_maj_sum = 0.0
                mx_min_sq = 0.0
                mx_maj_sq = 0.0
                for g in range(N):
                    ns = ns_arr[g]
                    if m_effs[g] > K:
                        cnt_maj += 1
                        l2_maj_sum += ns
                        if ns > mx_maj_sq:
                            mx_maj_sq = ns
                    else:
                        if ns > mx_min_sq:
                            mx_min_sq = ns
                mf = cnt_maj / N
                l2_maj = l2_maj_sum / tot_l2
                l2_min = 1.0 - l2_maj
                rel = (l2_maj / mf) if mf > 0 else 0.0
                l2_step_str = f"{(prev_l2_maj / l2_maj):7.3f}" if (prev_l2_maj is not None and l2_maj > 0) else "    ---"
                prev_l2_maj = l2_maj
                pk_min = math.sqrt(mx_min_sq) / q_half
                pk_maj = math.sqrt(mx_maj_sq) / q_half
                print(
                    f"  {w_name:20s} | {d1:2d},{d2:<2d} | {e_f2:6.3f} | {kurt_all:6.3f} | {K:1d} | "
                    f"{mf:8.5f} | {l2_maj:8.5f} | {l2_step_str} | {l2_min:8.5f} | {rel:7.3f} | {pk_min:7.4f} | {pk_maj:7.4f}"
                )
            print(f"  {'  [Hankel r<=2 ref]':20s} | {'':>5s} | {'':>6s} | {'':>6s} | - | "
                  f"{sum(1 for r in ranks if r<=2)/N:8.5f} | {l2_hk_maj:8.5f} | {'---':>7s} | {1-l2_hk_maj:8.5f} |")

    # Part 2B: Exact K_h correlation split (m_eff > K vs m_eff <= K)
    print("\n" + "=" * 104)
    print(f"[PART 2B] F_{p}[T] Exact K_h Correlation Split (Major m_eff > K vs Minor m_eff <= K)")
    print("=" * 104)

    kh_n_list = [n for n in n_list if (p == 3 and n >= 6) or (p == 5 and n >= 4)]
    for n in kh_n_list:
        ctx = contexts[n]
        N: int = ctx["N"]  # type: ignore
        m_effs: list[int] = ctx["m_effs"]  # type: ignore
        weights = ctx["weights"]  # type: ignore
        base_mn = tbl.p_pows[n]

        h_specs = [
            ("h=1", (1,)),
            ("h=T+1", (1, 1)),
            (f"h=T^{n-1}+1", tuple([1] + [0] * (n - 2) + [1])),
        ]

        # Precompute shift offsets, coprime masks, and inner product phases mod p
        h_pre: list[tuple[str, Poly, int, list[int], list[int], list[int]]] = []
        for h_label, h_poly in h_specs:
            h_idx = poly_to_int(h_poly, p)
            h_vec = [h_poly[j] if j < len(h_poly) else 0 for j in range(n)]
            shift_off = [0] * N
            j_mask = [1] * N
            for f_i in range(N):
                f_poly = tbl.polys[base_mn + f_i]
                fh_poly = poly_add_modp(f_poly, h_poly, p)
                shift_off[f_i] = poly_to_int(fh_poly, p) - base_mn
                if h_idx != 1 and len(poly_gcd_modp(f_poly, h_poly, p, tbl.inv_tbl)) > 1:
                    j_mask[f_i] = 0
            ip_h = [sum(ctx["vecs"][g][j] * h_vec[j] for j in range(n)) % p for g in range(N)]  # type: ignore
            h_pre.append((h_label, h_poly, h_idx, shift_off, j_mask, ip_h))

        sel_kh_weights = [
            w for w in weights
            if w[0] == "gevrey(0.15,0.45)" or w[0].startswith("strict_D2=" + str((n + 1) // 2) + "_W=1")
            or w[0].startswith("strict_D2=" + str((n + 1) // 2) + "_W=2")
        ]
        print(f"\n  >>> F_{p}[T], n = {n} (N = {N}) K_h Major/Minor Split <<<")
        print(
            f"  {'Weight':18s} | {'Shift':9s} | {'Mode':5s} | {'K':>1s} | {'K_h(tot)':>12s} | "
            f"{'K_h(maj)':>12s} | {'K_h(min)':>12s} | {'|maj|/sum|.|':>12s} | {'L1_maj_sh':>9s}"
        )
        print("  " + "-" * 108)

        inv_n2 = 1.0 / (N * N)
        for w_name, w_list, _d1, d2, _kind in sel_kh_weights:
            gamma_w, w_hat = compute_w_hat_from_exact(ctx, w_list, d2)
            for h_label, _hp, h_idx, shift_off, j_mask, ip_h in h_pre:
                j_gamma_w = [gamma_w[i] * j_mask[i] for i in range(N)]
                j_w_hat = w_hat if h_idx == 1 else fft_fp_complex(j_gamma_w, p, n)

                modes = [("J=1", w_hat, gamma_w)]
                if h_idx != 1:
                    modes.append(("J=cop", j_w_hat, j_gamma_w))

                for mode_name, left_hat, left_phys in modes:
                    phys_k = sum(left_phys[i] * gamma_w[shift_off[i]] for i in range(N)) / N
                    terms = [0.0] * N
                    abs_terms = [0.0] * N
                    for g in range(N):
                        phase = w_pows[ip_h[g]]
                        terms[g] = (left_hat[g] * w_hat[g].conjugate() * phase).real * inv_n2
                        abs_terms[g] = abs(left_hat[g] * w_hat[g]) * inv_n2
                    tot_check = sum(terms)
                    assert abs(tot_check - phys_k) < 1e-11, f"Plancherel mismatch {tot_check} vs {phys_k}"

                    for K in (1, 2, 3, 4):
                        k_maj = 0.0
                        k_min = 0.0
                        l1_maj = 0.0
                        l1_min = 0.0
                        for g in range(N):
                            if m_effs[g] > K:
                                k_maj += terms[g]
                                l1_maj += abs_terms[g]
                            else:
                                k_min += terms[g]
                                l1_min += abs_terms[g]
                        den_k = abs(k_maj) + abs(k_min)
                        k_share = abs(k_maj) / den_k if den_k > 0 else 0.0
                        l1_tot = l1_maj + l1_min
                        l1_share = l1_maj / l1_tot if l1_tot > 0 else 0.0
                        print(
                            f"  {w_name:18s} | {h_label:9s} | {mode_name:5s} | {K:1d} | {phys_k:+12.5e} | "
                            f"{k_maj:+12.5e} | {k_min:+12.5e} | {k_share:12.5f} | {l1_share:9.5f}"
                        )


# ---------------------------------------------------------------------------
# Section 4 (Part 2C & 2D): Dual Collar Kernel Size & (Q_1, Q_2) Cancellation
# ---------------------------------------------------------------------------

def run_part2cd_collar_and_pairs(tbl: PrimePolyTable, contexts: dict[int, dict[str, object]], n_list: list[int]) -> None:
    p = tbl.p
    w_pows = W3_POWS if p == 3 else W5_POWS

    print("\n" + "=" * 104)
    print(f"[PART 2C] F_{p}[T] Dual Collar Kernel |V_d(gamma)|, Trivial Collar Bound vs True |Gamma_w_hat|")
    print("=" * 104)

    target_ns = [n for n in n_list if (p == 3 and n >= 5) or (p == 5 and n >= 4)]
    for n in target_ns:
        ctx = contexts[n]
        N: int = ctx["N"]  # type: ignore
        q_half = p ** (n / 2.0)
        cf_data = ctx["cf_data"]  # type: ignore
        m_effs: list[int] = ctx["m_effs"]  # type: ignore
        d_maxs: list[int] = ctx["d_maxs"]  # type: ignore
        gd_cpx: list[list[complex]] = ctx["gamma_d_cpx"]  # type: ignore
        weights = ctx["weights"]  # type: ignore

        # Precompute exact q^d * |V_d(gamma)| and q^d * |V_d^{sqf}(gamma)| on minor-arc range d >= d_low_min
        # For any g with m_eff <= 4 and d in [d_low_min, d_max(g)]
        d_low_min = min(w[2] + 1 for w in weights)  # lowest possible D1+1
        # Store q^d |V_d| and q^d |V_d^sqf| per (g, d) for g with m_eff <= 4
        qd_vd_all: list[list[float]] = [[0.0] * (n + 1) for _ in range(N)]
        qd_vd_sqf: list[list[float]] = [[0.0] * (n + 1) for _ in range(N)]
        gd_abs_arr: list[list[float]] = [[abs(gd_cpx[d][g]) for d in range(n + 1)] for g in range(N)]

        for g in range(N):
            if m_effs[g] > 4:
                continue
            _al, convs, is_zero, k, _mr, _me, dm = cf_data[g]  # type: ignore
            Qk = convs[k][1]
            Qkp1 = convs[k + 1][1]
            for d in range(d_low_min, dm + 1):
                qd_vd_all[g][d] = float(p ** max(dm, n - d))
                if d == 0:
                    qd_vd_sqf[g][d] = float(len(tbl.sqf_list_by_deg[n]))
                elif d == n:
                    qd_vd_sqf[g][d] = float(p ** n)
                else:
                    cnt_sqf = count_vd_sqf_fast(tbl, Qk, Qkp1, is_zero, n, d)
                    qd_vd_sqf[g][d] = float((p ** d) * cnt_sqf)

        print(f"\n  >>> F_{p}[T], n = {n} (q^(n/2) = {q_half:.3f}) Dual Collar Bounds (Minor Arcs m_eff <= K) <<<")
        print(
            f"  {'Weight':20s} | {'D1+1':>4s} | {'K':>1s} | {'mx_d':>4s} | "
            f"{'MaxTrivV/qh':>11s} | {'MaxSqfV/qh':>10s} | {'MaxTriD/qh':>10s} | {'MaxTrue/qh':>10s} | "
            f"{'RMSTrivV/qh':>11s} | {'RMSSqfV/qh':>10s} | {'RMSTrue/qh':>10s}"
        )
        print("  " + "-" * 124)

        sel_2c = [w for w in weights if w[0] == "gevrey(0.15,0.45)" or w[0].startswith("strict_") or (w[0].startswith("floor_") and "_W=1" in w[0])]
        for w_name, w_list, d1, d2, _kind in sel_2c:
            _, w_hat = compute_w_hat_from_exact(ctx, w_list, d2)
            w_abs = [abs(z) for z in w_hat]
            one_m_w = [1.0 - w_list[d] for d in range(n + 1)]

            for K in (1, 2, 3, 4):
                idxs = [g for g in range(N) if m_effs[g] <= K]
                if not idxs:
                    continue
                mx_dmax = max(d_maxs[g] for g in idxs)
                mx_tv = 0.0
                mx_sq = 0.0
                mx_td = 0.0
                mx_tr = 0.0
                s2_tv = 0.0
                s2_sq = 0.0
                s2_tr = 0.0
                for g in idxs:
                    dm = d_maxs[g]
                    tv = 0.0
                    sq = 0.0
                    td = 0.0
                    for d in range(d1 + 1, dm + 1):
                        cm = one_m_w[d]
                        if cm != 0.0:
                            tv += cm * qd_vd_all[g][d]
                            sq += cm * qd_vd_sqf[g][d]
                            td += cm * gd_abs_arr[g][d]
                    tr = w_abs[g]
                    if tv > mx_tv:
                        mx_tv = tv
                    if sq > mx_sq:
                        mx_sq = sq
                    if td > mx_td:
                        mx_td = td
                    if tr > mx_tr:
                        mx_tr = tr
                    s2_tv += tv * tv
                    s2_sq += sq * sq
                    s2_tr += tr * tr
                cnt = len(idxs)
                print(
                    f"  {w_name:20s} | {d1+1:4d} | {K:1d} | {mx_dmax:4d} | "
                    f"{mx_tv/q_half:11.3f} | {mx_sq/q_half:10.3f} | {mx_td/q_half:10.3f} | {mx_tr/q_half:10.4f} | "
                    f"{math.sqrt(s2_tv/cnt)/q_half:11.3f} | {math.sqrt(s2_sq/cnt)/q_half:10.3f} | {math.sqrt(s2_tr/cnt)/q_half:10.4f}"
                )

    # Part 2D: (Q_1, Q_2) pair expansion & 6-stage cancellation hierarchy in K_h^{minor}
    print("\n" + "=" * 104)
    print(f"[PART 2D] F_{p}[T] Exact (Q_1, Q_2) Pair Expansion & 6-Stage Cancellation Hierarchy in K_h^minor")
    print("=" * 104)

    for n in target_ns:
        t0 = time.time()
        ctx = contexts[n]
        N: int = ctx["N"]  # type: ignore
        vecs: list[list[int]] = ctx["vecs"]  # type: ignore
        cf_data = ctx["cf_data"]  # type: ignore
        m_effs: list[int] = ctx["m_effs"]  # type: ignore
        d_maxs: list[int] = ctx["d_maxs"]  # type: ignore
        gd_cpx: list[list[complex]] = ctx["gamma_d_cpx"]  # type: ignore
        weights = ctx["weights"]  # type: ignore

        # Choose weights feasible for exhaustive (Q1, Q2) pair matrix:
        #   - gevrey(0.15,0.45) when D1+1 >= 2 and N_sqf(n - (D1+1))^2 <= 250000 (n <= 7 F3, n <= 5 F5)
        #   - narrow strict collars where n - (D1+1) <= 6 (F3) / <= 4 (F5), i.e., Delta=1,2 (and Delta=3 for F3 n<=7 or n=9)
        pair_weights: list[tuple[str, list[float], int, int, str]] = []
        for w_tup in weights:
            wn, wl, d1, d2, kd = w_tup
            if d1 + 1 == 0:
                continue
            max_deg_q = n - (d1 + 1)
            n_sqf_max = len(tbl.sqf_list_by_deg[max_deg_q])
            if wn == "gevrey(0.15,0.45)":
                if (p == 3 and n <= 7) or (p == 5 and n <= 5):
                    pair_weights.append(w_tup)
            elif wn.startswith("strict_") and n_sqf_max <= 500:
                # For F3 n=8, D2=4, Delta=3 => D1=1 => max_deg_q=6 (486 sqf, |V2_sqf| up to 54 -> skip Delta=3 at n=8 to stay fast)
                if p == 3 and n == 8 and (d2 - d1) >= 3:
                    continue
                pair_weights.append(w_tup)

        if not pair_weights:
            continue

        d_min_all = min(w[2] + 1 for w in pair_weights)
        d_max_global = max((d_maxs[g] for g in range(N) if m_effs[g] <= 4), default=0)

        # Precompute V_d^{sqf}(gamma) for all gamma with m_eff <= 4 and d in [d_min_all, d_maxs[g]]
        # Bucket minor-arc gammas by m_eff in {1, 2, 3, 4}
        gammas_by_me: dict[int, list[int]] = {1: [], 2: [], 3: [], 4: []}
        vd_sqf_cache: dict[tuple[int, int], list[tuple[int, int, int]]] = {}
        for g in range(N):
            me = m_effs[g]
            if me > 4:
                continue
            gammas_by_me[me].append(g)
            vec = vecs[g]
            _al, convs, is_zero, k, _mr, _me, dm = cf_data[g]  # type: ignore
            Qk = convs[k][1]
            Qkp1 = convs[k + 1][1]
            for d in range(d_min_all, dm + 1):
                vd_sqf_cache[(g, d)] = enumerate_vd_elements(tbl, vec, Qk, Qkp1, is_zero, n, d, sqf_only=True)

        h_specs = [
            ("h=1", (1,)),
            ("h=T+1", (1, 1)),
            (f"h=T^{n-1}+1", tuple([1] + [0] * (n - 2) + [1])),
        ]
        # Precompute <gamma, h> mod p for minor-arc gammas
        ip_h_by_shift: list[list[int]] = []
        for _hl, hp in h_specs:
            h_vec = [hp[j] if j < len(hp) else 0 for j in range(n)]
            ip_h_by_shift.append([sum(vecs[g][j] * h_vec[j] for j in range(n)) % p for g in range(N)])

        # Compute exact per-(d1, d2, shift_idx, K) pair statistics ONCE across all d1, d2 in [d_min_all, d_max_global]!
        # For each (d1, d2), we store for each (shift_idx, K):
        #   exact_sum_d12: complex (matches sum_{m_eff<=K} Gamma_d1_hat * conj(Gamma_d2_hat) * w^<g,h> / q^{2n})
        #   q1q2_tri_d12: float   (sum_{Q1, Q2} |mu(Q1)mu(Q2)| |Phi_{h,K}^{(d1,d2)}(Q1, Q2)|)
        #   q1q2_diag_tri: float  (diagonal Q1==Q2 contribution to q1q2_tri when d1 == d2)
        #   q1q2_diag_signed: complex (diagonal Q1==Q2 signed contribution when d1 == d2)
        #   active_pairs_cnt, cancelled_pairs_cnt
        pair_stats: dict[tuple[int, int, int, int], tuple[complex, float, float, complex, int, int]] = {}

        inv_n2 = 1.0 / (N * N)
        num_h = len(h_specs)

        for d1 in range(d_min_all, d_max_global + 1):
            sqf1_list = tbl.sqf_list_by_deg[n - d1]
            n_sqf1 = len(sqf1_list)
            mu1 = [tbl.mu[q_idx] for q_idx in sqf1_list]
            for d2 in range(d_min_all, d_max_global + 1):
                sqf2_list = tbl.sqf_list_by_deg[n - d2]
                n_sqf2 = len(sqf2_list)
                mu2 = [tbl.mu[q_idx] for q_idx in sqf2_list]
                total_slots = n_sqf1 * n_sqf2
                if total_slots == 0:
                    continue

                # Flat arrays of size total_slots * p for each shift
                bins_by_s = [[0] * (total_slots * p) for _ in range(num_h)]
                triv_cnt_arr = [0] * total_slots
                stride_q1 = n_sqf2 * p
                scale_d12 = (p ** (d1 + d2)) * inv_n2

                for K in (1, 2, 3, 4):
                    for g in gammas_by_me[K]:
                        if d_maxs[g] < d1 or d_maxs[g] < d2:
                            continue
                        el1 = vd_sqf_cache[(g, d1)]
                        el2 = vd_sqf_cache[(g, d2)]
                        if not el1 or not el2:
                            continue
                        ph_h0 = ip_h_by_shift[0][g]
                        ph_h1 = ip_h_by_shift[1][g]
                        ph_h2 = ip_h_by_shift[2][g]
                        b0 = bins_by_s[0]
                        b1 = bins_by_s[1]
                        b2 = bins_by_s[2]

                        for q1_id, ph1, _mq1 in el1:
                            row_triv = q1_id * n_sqf2
                            row_bin = q1_id * stride_q1
                            for q2_id, ph2, _mq2 in el2:
                                triv_cnt_arr[row_triv + q2_id] += 1
                                dph = ph1 - ph2
                                off = row_bin + q2_id * p
                                b0[off + (dph + ph_h0) % p] += 1
                                b1[off + (dph + ph_h1) % p] += 1
                                b2[off + (dph + ph_h2) % p] += 1

                    # Read off cumulative (d1, d2, s_idx, K) metrics
                    same_d = (d1 == d2)
                    for s_idx in range(num_h):
                        bs = bins_by_s[s_idx]
                        ex_sum = 0j
                        tri_sum = 0.0
                        diag_tri = 0.0
                        diag_signed = 0j
                        act_cnt = 0
                        canc_cnt = 0
                        for q1_id in range(n_sqf1):
                            m1 = mu1[q1_id]
                            row_triv = q1_id * n_sqf2
                            row_bin = q1_id * stride_q1
                            for q2_id in range(n_sqf2):
                                tcnt = triv_cnt_arr[row_triv + q2_id]
                                if tcnt == 0:
                                    continue
                                act_cnt += 1
                                off = row_bin + q2_id * p
                                if p == 3:
                                    c0, c1, c2 = bs[off], bs[off + 1], bs[off + 2]
                                    z = z_w3_to_complex(c0 - c2, c1 - c2)
                                else:
                                    c4 = bs[off + 4]
                                    z = z_w5_to_complex(bs[off] - c4, bs[off + 1] - c4, bs[off + 2] - c4, bs[off + 3] - c4, 0)
                                mag_z = abs(z)
                                if mag_z < tcnt - 1e-9:
                                    canc_cnt += 1
                                phi_val = scale_d12 * z
                                abs_phi = scale_d12 * mag_z
                                sgn = m1 * mu2[q2_id]
                                ex_sum += sgn * phi_val
                                tri_sum += abs_phi
                                if same_d and q1_id == q2_id:
                                    diag_tri += abs_phi
                                    diag_signed += sgn * phi_val
                        pair_stats[(d1, d2, s_idx, K)] = (ex_sum, tri_sum, diag_tri, diag_signed, act_cnt, canc_cnt)

        # Now assemble all 6 stages for each weight in pair_weights, K, and shift h
        print(f"\n  >>> F_{p}[T], n = {n} (time precomp = {time.time()-t0:.2f}s) (Q_1, Q_2) Cancellation Hierarchy <<<")
        print(
            f"  {'Weight':18s} | {'Shift':9s} | {'K':>1s} | {'|K_h^min|':>10s} | {'M2_min':>10s} | "
            f"{'B_d_tri':>10s} | {'B_Q1Q2_tri':>10s} | {'B_triv_sqf':>10s} | {'B_triv_all':>10s} | "
            f"{'par=|K|/Q1Q2':>12s} | {'osc=Q1Q2/sqf':>12s} | {'diag_Q=Q':>10s}"
        )
        print("  " + "-" * 144)

        for w_name, w_list, d1_w, d2_w, _kind in pair_weights:
            _, w_hat = compute_w_hat_from_exact(ctx, w_list, d2_w)
            one_m_w = [1.0 - w_list[d] for d in range(n + 1)]
            d_start = d1_w + 1

            for s_idx, (h_label, _hp) in enumerate(h_specs):
                ip_arr = ip_h_by_shift[s_idx]
                for K in (1, 2, 3, 4):
                    idxs = [g for g in range(N) if m_effs[g] <= K]
                    if not idxs:
                        continue
                    # 1. Exact K_h^minor & M2_min & B_d_tri & B_triv_sqf & B_triv_all
                    kh_min_cpx = 0j
                    m2_min = 0.0
                    b_d_tri = 0.0
                    b_triv_sqf = 0.0
                    b_triv_all = 0.0
                    for g in idxs:
                        wh = w_hat[g]
                        ns = wh.real * wh.real + wh.imag * wh.imag
                        kh_min_cpx += ns * w_pows[ip_arr[g]] * inv_n2
                        m2_min += ns * inv_n2
                        dm = d_maxs[g]
                        s_d = 0.0
                        s_sqf = 0.0
                        s_all = 0.0
                        for d in range(d_start, dm + 1):
                            cm = one_m_w[d]
                            if cm != 0.0:
                                s_d += cm * abs(gd_cpx[d][g])
                                s_sqf += cm * (p ** d) * len(vd_sqf_cache[(g, d)])
                                s_all += cm * float(p ** max(dm, n - d))
                        b_d_tri += (s_d * s_d) * inv_n2
                        b_triv_sqf += (s_sqf * s_sqf) * inv_n2
                        b_triv_all += (s_all * s_all) * inv_n2

                    # 2. Exact (Q1, Q2) pair reconstruction & assertion against kh_min_cpx
                    kh_pair_check = 0j
                    b_q1q2_tri = 0.0
                    diag_tri_tot = 0.0
                    for da in range(d_start, d_max_global + 1):
                        ca = one_m_w[da]
                        if ca == 0.0:
                            continue
                        for db in range(d_start, d_max_global + 1):
                            cb = one_m_w[db]
                            if cb == 0.0:
                                continue
                            key = (da, db, s_idx, K)
                            if key not in pair_stats:
                                continue
                            ex_s, tri_s, d_tri, _d_sgn, _ac, _cc = pair_stats[key]
                            wt = ca * cb
                            kh_pair_check += wt * ex_s
                            b_q1q2_tri += wt * tri_s
                            diag_tri_tot += wt * d_tri

                    assert abs(kh_pair_check - kh_min_cpx) < 1e-12, (
                        f"(Q1, Q2) sum mismatch at F_{p} n={n} {w_name} {h_label} K={K}: "
                        f"{kh_pair_check} vs {kh_min_cpx}"
                    )
                    abs_kh = abs(kh_min_cpx.real)
                    par_ratio = abs_kh / b_q1q2_tri if b_q1q2_tri > 0 else 0.0
                    osc_ratio = b_q1q2_tri / b_triv_sqf if b_triv_sqf > 0 else 0.0
                    print(
                        f"  {w_name:18s} | {h_label:9s} | {K:1d} | {abs_kh:10.4e} | {m2_min:10.4e} | "
                        f"{b_d_tri:10.4e} | {b_q1q2_tri:10.4e} | {b_triv_sqf:10.4e} | {b_triv_all:10.4e} | "
                        f"{par_ratio:12.5f} | {osc_ratio:12.5f} | {diag_tri_tot:10.4e}"
                    )


# ---------------------------------------------------------------------------
# Section 5: Main Driver & Honest Red-Team Verdict
# ---------------------------------------------------------------------------

def main() -> None:
    t0 = time.time()
    print("=" * 104)
    print("EXP 15: EXACT DUAL CF-COLLAR COLLAPSE THEOREM & (Q_1, Q_2) PARITY AUDIT (F_3 n=3..9, F_5 n=3..6)")
    print("=" * 104)

    t1 = time.time()
    tbl3 = PrimePolyTable(3, 9)
    tbl5 = PrimePolyTable(5, 6)
    # Independent Pellet-Stickelberger self-check
    for tbl, chk_n in [(tbl3, 4), (tbl5, 3)]:
        for d_chk in range(1, chk_n + 1):
            lo, hi = tbl.p_pows[d_chk], 2 * tbl.p_pows[d_chk]
            for idx in range(lo, hi):
                assert tbl.mu[idx] == mu_pellet_stickelberger_check(tbl.p, tbl.polys[idx], tbl.inv_tbl)
    print(f"Built & Pellet-Stickelberger verified F_3 (deg<=9) and F_5 (deg<=6) tables in {time.time()-t1:.2f}s")

    t2 = time.time()
    ctx3 = {n: build_pn_context(tbl3, n) for n in range(3, 10)}
    ctx5 = {n: build_pn_context(tbl5, n) for n in range(3, 7)}
    print(f"Built exact Gamma_d FFTs (d=0..n) and CF contexts in {time.time()-t2:.2f}s")

    # Part 1: Exact Dual CF-Collar Theorem Verification
    run_part1_verify(tbl3, ctx3, list(range(3, 10)))
    run_part1_verify(tbl5, ctx5, list(range(3, 7)))

    # Part 2A & 2B: Major/Minor Arc Split & K_h Split
    run_part2ab_arcs_and_kh(tbl3, ctx3, list(range(3, 10)))
    run_part2ab_arcs_and_kh(tbl5, ctx5, list(range(3, 7)))

    # Part 2C & 2D: Collar Kernel Scaling & (Q_1, Q_2) Pair Cancellation
    run_part2cd_collar_and_pairs(tbl3, ctx3, list(range(3, 10)))
    run_part2cd_collar_and_pairs(tbl5, ctx5, list(range(3, 7)))

    # Part 3: Honest Red-Team Verdict
    print("\n" + "=" * 104)
    print("[PART 3] HONEST RED-TEAM VERDICT ON THE EXACT DUAL CF-COLLAR COLLAPSE")
    print("=" * 104)
    print("  1. ALGEBRAIC MIRACLE VERIFIED (0 MISMATCHES):")
    print("     - sum_{d=0}^n Gamma_d_hat(gamma) == 0 in Z[w_p] and d_max(gamma) <= floor((n+m_eff-1)/2)")
    print("       (for gamma != 0) hold unconditionally with 0 exceptions across all F_3 (n=3..9) & F_5 (n=3..6).")
    print("     - On every minor arc m_eff(gamma) <= K, [0, D1] (including all of prop:low-diagonal) evaporates")
    print("       identically, trapping Gamma_w_hat inside d in [D1 + 1, floor((n + K - 1) / 2)].")
    print("  2. RED-TEAM VERDICT #1 — MAJOR-ARC m_eff > K DECAY & WEIL/CF CONTROL AT q = 3:")
    print("     - At FIXED K in {1,2,3,4}, Major-Arc count fraction follows 1 - (1 - q^{-K})^{(1-1/q)n},")
    print("       so as n grows, fixed-K Major-Arc mass GROWS toward 1 rather than decaying (e.g. F_3 K=1:")
    print("       55.56% at n=3 -> 96.24% count / 96.26% gevrey L^2 at n=9; F_5 K=1: 36.00% at n=3 -> 68.36% at n=6)!")
    print("     - At FIXED n, increasing K drops maj_frac as O_q(n*q^{-K}) once q^K >> n, with relative energy")
    print("       L2_maj / maj_frac staying O(1) (~0.33-1.89x across weights; e.g. F_3 n=9 gevrey L2_maj:")
    print("       0.9626 -> 0.4795 -> 0.1416 -> 0.0324). Achieving L2_maj = O(n^{-5}) unconditionally requires")
    print("       growing K(n) >= C * log_q n (so q^K >> n^{11} for M_4 Cauchy-Schwarz, keeping (n+K)/2 = n/2 + O(log n)).")
    print("     - Crucial Weil/CF limitation: m_eff > K is NOT purely classical small-modulus major arcs (r <= 2)!")
    print("       At F_3 n=9 K=4, 810/891 (90.91%) of m_eff > 4 sits at Hankel rank r >= 3 (intermediate convergents")
    print("       deg Q_j = Theta(n) with one deg a_{j+1} > K). Classical Weil/Hayes bounds fail at conductor")
    print("       deg Q_j = Theta(n) down to q = 3, so controlling L2(m_eff > K) STILL needs M_4 or bilinear dispersion.")
    print("  3. RED-TEAM VERDICT #2 — MINOR-ARC TRIVIAL COLLAR BOUND & HIDDEN (Q_1, Q_2) PARITY BARRIER:")
    print("     - Exact closed form: q^d |V_d(gamma)| = q^{max(d_max(gamma), n - d)} for all 0 <= d <= d_max(gamma).")
    print("     - Linear collar D1 = (1/2 - 2*delta)*n (width Delta = 2*delta*n): trivial collar bound explodes as")
    print("       q^{n/2 + 2*delta*n} (e.g. F_3 n=9 gevrey(0.15,0.45): MaxTrivV/q^{n/2} = 6.709..20.565 vs True <= 1.9897).")
    print("     - Sublinear Gevrey collar Delta = O(n/log^C n) (or G^2 minimum Delta >= C*log^2 n): still gives")
    print("       q^{n/2 + Delta} = q^{n/2 + Omega(log^2 n)}, a superpolynomial blowup over q^{n/2}!")
    print("     - Sharp narrow collar (Delta = 1): kills G^2 upper-corner decay (kurtosis jumps to 7.874 at F_3 n=9),")
    print("       yet q^{d_max} = q^{(n+K)/2} still blows up by q^{K/2} = poly(n) when K ~ C*log_q n.")
    print("     - (Q_1, Q_2) pair expansion in K_h^{minor}: pure gamma-oscillation (B_{Q1,Q2-tri}) achieves moderate")
    print("       reduction over B_{triv-sqf}, BUT B_{Q1,Q2-tri} stays Theta(1) (e.g. F_3 n=9 W=3 K=4: 0.930..1.087;")
    print("       F_5 n=6 W=2 K=4: 1.277..1.384), because ~q^n coprime (Q_1, Q_2) pairs of deg ~ n/2 solve")
    print("       E_1 Q_1 + h = E_2 Q_2! Nearly all decay to |K_h^{minor}| ~ 10^{-4}..10^{-2} comes from mu(Q_1)*mu(Q_2)")
    print("       parity cancellation (par = 0.00009..0.00566). Even at W=1 (sharp), K=2,3 collapse to |V_5|=1")
    print("       diagonal Q_1 = Q_2 (par = 0.74..0.83), and K=4 grows B_{Q1,Q2-tri} to 0.033..0.092.")
    print("     - Conclusion: Dual CF-Collar Collapse CANNOT bypass prop:low-diagonal alone — it trades low-degree")
    print("       prop:low-diagonal for a half-degree (Q_1, Q_2) Mobius parity barrier inside the thin collar")
    print("       (where Segre O(1,1) also requires L >= 2*delta*n and large q_0).")
    print(f"\nTotal runtime: {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
