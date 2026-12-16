#!/usr/bin/env python3
"""
exp31_q3_pieceB_lattice_5_8_dispersion.py
Author: nap

Odd-q Compact-Box Lab -- Experiment 31:
Q3 Piece-B Frobenius-Lattice 5/8-Dispersion Proof Pioneer & Obstruction Audit
(Adversarial Protocol: 2 -> 6 -> 3/4 -> 5 -> 7 over fixed q = 3)

Target Question:
  Can Piece B (deg P^+(G) in (m, 2m], especially two-medium-prime P_1 P_2 R at
  ~14.72% where G = D_1 D_2 admits max(deg D_1, deg D_2) <= 5/8 deg G) be pushed
  to an UNCONDITIONAL fixed-q=3 exponential-decay theorem via Characteristic-3
  Frobenius cube-root linearization?

Core Linear-Lattice Mechanism in Characteristic 3:
  Over joint (A_1, A_2) with A_2 monic of deg m, deg A_1 <= m, gcd(A_1, A_2) = 1:
    G(A_1, A_2) = T A_2^3 - A_1^3  (monic, squarefree, deg G = 3m + 1).
  For any squarefree divisor D_1 | G of degree d_1, x -> x^3 is bijective on
  (F_3[T]/(D_1))^x, yielding a UNIQUE alpha_{D_1} := T^{1/3} mod D_1 such that:
    D_1 | (T A_2^3 - A_1^3)  <==>  A_1 === alpha_{D_1} * A_2 (mod D_1).
  Hence solutions (A_1, A_2) in F_3[T]_{<=m}^2 form an exact F_3-lattice
  Lambda_{D_1} of size ~ 3^{2m - d_1}, while D_2 = G / D_1 has degree
  d_2 = 3m + 1 - d_1 and Minkowski reduction yields D_2(p_1, p_2) = p_1^3 Q_1 + p_2^3 Q_2.

Sections:
  Part 0: Exact Linear-Lattice Bijection, Minkowski Basis Reduction, Quotient
          Factorization D_2 = p_1^3 Q_1 + p_2^3 Q_2, & Kl_2 + psi_{A2} Cross-Checks (m=2,3,4).
  Part 1: Step-6 Exact Fraction Exponent Audit & Empirical Verification (m=2,3,4):
          (A) Direct D_1-lattice dispersion: exact stall thresholds (d_1 > m vs
              d_1 > 4m/3 vs dense 5/8 dispersion) under X^{-1/3} lattice sparsity.
          (B) Swapped order (D_2-first vs D_1-first), Minkowski shortest-vector
              degree distribution (m=3,4), 2D lattice Poisson, & D_2-coupling /
              rank-1 lattice ceiling.
          (C) Coupled M_glob (3^m & 3^{2m} y-sum) vs T_avg (S', A_1) & per-D_1
              matrices M_{D_1} across Piece-B d_1-slices ([m+1, 1.5m] vs (1.5m, 15m/8]).
  Part 2: Red-Team Fake Universes (CubeLock_Lattice_Fake, f_evil,
          Balanced_Semiprime_Fake) & Strictly Frozen Held-Out Separation
          (m=2 design -> unseen m=3 & m=4 slices) + Step-7 Boundary Map & Verdict.
"""

from __future__ import annotations

import atexit
import cmath
import ctypes
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)


# ---------------------------------------------------------------------------
# Section 0: Exact F_3[T] Reference Arithmetic, Frobenius Cube-Root, & Minkowski
# ---------------------------------------------------------------------------

Poly = tuple[int, ...]
W3 = cmath.exp(2j * math.pi / 3.0)


def poly_trim(coeffs: list[int] | tuple[int, ...]) -> Poly:
    i = len(coeffs) - 1
    while i >= 0 and coeffs[i] % 3 == 0:
        i -= 1
    return () if i < 0 else tuple(c % 3 for c in coeffs[: i + 1])


def poly_add(a: Poly, b: Poly) -> Poly:
    la, lb = len(a), len(b)
    n = la if la >= lb else lb
    return poly_trim([((a[i] if i < la else 0) + (b[i] if i < lb else 0)) % 3 for i in range(n)])


def poly_sub(a: Poly, b: Poly) -> Poly:
    la, lb = len(a), len(b)
    n = la if la >= lb else lb
    return poly_trim([((a[i] if i < la else 0) - (b[i] if i < lb else 0)) % 3 for i in range(n)])


def poly_scale(a: Poly, c: int) -> Poly:
    c %= 3
    if c == 0 or not a:
        return ()
    if c == 1:
        return a
    return tuple((2 * x) % 3 for x in a)


def poly_mul(a: Poly, b: Poly) -> Poly:
    if not a or not b:
        return ()
    res = [0] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        if ai:
            for j, bj in enumerate(b):
                if bj:
                    res[i + j] += ai * bj
    return poly_trim(res)


def poly_cube(a: Poly) -> Poly:
    if not a:
        return ()
    res = [0] * (3 * len(a) - 2)
    for i, c in enumerate(a):
        res[3 * i] = c
    return tuple(res)


def poly_deriv(a: Poly) -> Poly:
    if len(a) <= 1:
        return ()
    return poly_trim([((i % 3) * a[i]) % 3 for i in range(1, len(a))])


def poly_divmod(a: Poly, b: Poly) -> tuple[Poly, Poly]:
    if not b:
        raise ZeroDivisionError("Polynomial division by zero")
    da, db = len(a) - 1, len(b) - 1
    if da < db:
        return (), a
    rem = list(a)
    q = [0] * (da - db + 1)
    inv_lc = b[db]
    for k in range(da - db, -1, -1):
        rc = rem[k + db] % 3
        if rc:
            c = (rc * inv_lc) % 3
            q[k] = c
            for j, bj in enumerate(b):
                if bj:
                    rem[k + j] = (rem[k + j] - c * bj) % 3
    return poly_trim(q), poly_trim(rem)


def poly_mod(a: Poly, b: Poly) -> Poly:
    return poly_divmod(a, b)[1]


def poly_monic(a: Poly) -> Poly:
    if not a:
        return ()
    if a[-1] == 1:
        return a
    return tuple((2 * c) % 3 for c in a)


def poly_gcd(a: Poly, b: Poly) -> Poly:
    while b:
        _, r = poly_divmod(a, b)
        a, b = b, r
    return poly_monic(a)


def poly_inv_mod(a: Poly, m: Poly) -> Poly | None:
    or_, r = poly_mod(a, m), m
    os_, s = (1,), ()
    while r:
        q, rem = poly_divmod(or_, r)
        or_, r = r, rem
        os_, s = s, poly_sub(os_, poly_mul(q, s))
    if len(or_) != 1:
        return None
    inv_c = or_[0]
    return poly_mod(tuple((c * inv_c) % 3 for c in os_), m)


def itop(idx: int) -> Poly:
    if idx == 0:
        return ()
    c: list[int] = []
    while idx > 0:
        c.append(idx % 3)
        idx //= 3
    return tuple(c)


def ptoi(p: Poly) -> int:
    v = 0
    for c in reversed(p):
        v = v * 3 + c
    return v


def poly_str(p: Poly) -> str:
    if not p:
        return "0"
    terms = []
    for k in range(len(p) - 1, -1, -1):
        c = p[k]
        if not c:
            continue
        if k == 0:
            terms.append(str(c))
        elif k == 1:
            terms.append("T" if c == 1 else "2T")
        else:
            terms.append(f"T^{k}" if c == 1 else f"2T^{k}")
    return "+".join(terms)


def res_inf_coeff(r: Poly, G: Poly) -> int:
    dG = len(G) - 1
    if dG <= 0:
        return 0
    rm = poly_mod(r, G)
    return rm[dG - 1] if len(rm) == dG else 0


def chi3_elem(x: int) -> int:
    r = x % 3
    return 0 if r == 0 else (1 if r == 1 else -1)


def chi3_poly(u: Poly, p: Poly) -> int:
    u = poly_mod(u, p)
    v = 1
    while len(p) > 1:
        if not u:
            return 0
        if (len(p) - 1) & 1:
            v *= chi3_elem(u[-1]) * ((-1) ** (len(u) - 1))
        u_mon = poly_monic(u)
        u, p = poly_mod(p, u_mon), u_mon
    return v


def fft3_cpx(arr: list[complex], d: int) -> list[complex]:
    a = list(arr)
    step = 1
    for _ in range(d):
        stride = step * 3
        for base in range(0, len(a), stride):
            for i in range(step):
                x0, x1, x2 = a[base + i], a[base + i + step], a[base + i + 2 * step]
                a[base + i] = x0 + x1 + x2
                a[base + i + step] = x0 + x1 * W3 + x2 * (W3 * W3)
                a[base + i + 2 * step] = x0 + x1 * (W3 * W3) + x2 * W3
        step = stride
    return a


def ddf_degs_sqf(f: Poly) -> list[int]:
    """Return sorted irreducible factor degrees of squarefree f in F_3[T]."""
    w = poly_monic(f)
    if len(w) <= 1:
        return []
    xp: Poly = (0, 1)
    xq: Poly = xp
    degs: list[int] = []
    k = 1
    while len(w) - 1 >= 2 * k:
        xq = poly_mod(poly_cube(xq), w)
        g = poly_gcd(w, poly_sub(xq, poly_mod(xp, w)))
        dg = len(g) - 1
        if dg > 0:
            w, _ = poly_divmod(w, g)
            for _ in range(dg // k):
                degs.append(k)
        k += 1
    if len(w) > 1:
        degs.append(len(w) - 1)
    degs.sort()
    return degs


def ddf_factor_sqf(f: Poly) -> list[Poly]:
    """Exact Distinct-Degree + Cantor-Zassenhaus factorization of squarefree monic f in F_3[T]."""
    w = poly_monic(f)
    if len(w) <= 1:
        return []
    xp: Poly = (0, 1)
    xq: Poly = xp
    facs: list[Poly] = []
    rng = random.Random(20261214)
    k = 1
    while len(w) - 1 >= 2 * k:
        xq = poly_mod(poly_cube(xq), w)
        g = poly_gcd(w, poly_sub(xq, poly_mod(xp, w)))
        dg = len(g) - 1
        if dg > 0:
            w, _ = poly_divmod(w, g)
            if dg == k:
                facs.append(g)
            else:
                stack = [g]
                exp = (3 ** k - 1) // 2
                while stack:
                    h = stack.pop()
                    if len(h) - 1 == k:
                        facs.append(h)
                        continue
                    while True:
                        a = poly_trim([rng.randrange(3) for _ in range(len(h) - 1)])
                        if not a:
                            continue
                        g1 = poly_gcd(a, h)
                        if 1 <= len(g1) - 1 < len(h) - 1:
                            q1, _ = poly_divmod(h, g1)
                            stack.append(g1)
                            stack.append(q1)
                            break
                        res: Poly = (1,)
                        b = a
                        e = exp
                        while e > 0:
                            if e & 1:
                                res = poly_mod(poly_mul(res, b), h)
                            b = poly_mod(poly_mul(b, b), h)
                            e >>= 1
                        g2 = poly_gcd(poly_sub(res, (1,)), h)
                        if 1 <= len(g2) - 1 < len(h) - 1:
                            q2, _ = poly_divmod(h, g2)
                            stack.append(g2)
                            stack.append(q2)
                            break
        k += 1
    if len(w) > 1:
        facs.append(w)
    return sorted(facs, key=lambda p: (len(p), p))


def frob_cuberoot_prime(P: Poly) -> Poly:
    """Unique alpha_P = T^{3^{deg(P)-1}} mod P satisfying alpha_P^3 == T (mod P)."""
    r = len(P) - 1
    assert r >= 1
    cur: Poly = poly_mod((0, 1), P)
    for _ in range(r - 1):
        cur = poly_mod(poly_cube(cur), P)
    return cur


def frob_cuberoot_crt(facs: list[Poly], D1: Poly) -> Poly:
    """CRT-combine alpha_{P_i} across primes P_i | D_1 (squarefree) to unique alpha_{D1} mod D_1."""
    if len(facs) == 1:
        return frob_cuberoot_prime(facs[0])
    acc: Poly = ()
    for P in facs:
        ap = frob_cuberoot_prime(P)
        cof, _ = poly_divmod(D1, P)
        inv_cof = poly_inv_mod(cof, P)
        assert inv_cof is not None
        term = poly_mul(poly_mod(poly_mul(ap, inv_cof), P), cof)
        acc = poly_add(acc, term)
    return poly_mod(acc, D1)


def shift_poly(p: Poly, k: int) -> Poly:
    if not p or k == 0:
        return p
    return (0,) * k + p


def lattice_vec_norm(u: Poly, v: Poly) -> int:
    return max(len(u) - 1, len(v) - 1)


def minkowski_reduce_f3(alpha: Poly, D1: Poly) -> tuple[tuple[Poly, Poly], tuple[Poly, Poly], int, int]:
    """
    Exact ultrametric Lagrange-Gauss / Minkowski reduction of the rank-2 F_3[T]-lattice
      Lambda_tilde_{D1} = {(A_1, A_2) in F_3[T]^2 : A_1 === alpha * A_2 (mod D1)}
    generated by (D1, 0) and (alpha, 1).
    Returns ((u1, v1), (u2, v2), mu1, mu2) with mu1 <= mu2, mu1 + mu2 = deg(D1),
    and F_3-linearly independent leading coefficient vectors at degrees mu1, mu2.
    """
    b1 = (D1, ())
    b2 = (poly_mod(alpha, D1), (1,))

    def lead_pair(vec: tuple[Poly, Poly], deg_n: int) -> tuple[int, int]:
        u, v = vec
        cu = u[deg_n] if deg_n < len(u) else 0
        cv = v[deg_n] if deg_n < len(v) else 0
        return (cu, cv)

    while True:
        n1 = lattice_vec_norm(b1[0], b1[1])
        n2 = lattice_vec_norm(b2[0], b2[1])
        if n1 > n2:
            b1, b2 = b2, b1
            n1, n2 = n2, n1
        if n1 < 0:
            break
        l1 = lead_pair(b1, n1)
        l2 = lead_pair(b2, n2)
        c_hit = 0
        for c in (1, 2):
            if (c * l1[0]) % 3 == l2[0] and (c * l1[1]) % 3 == l2[1]:
                c_hit = c
                break
        if c_hit == 0:
            break
        shift_k = n2 - n1
        sub_u = shift_poly(poly_scale(b1[0], c_hit), shift_k)
        sub_v = shift_poly(poly_scale(b1[1], c_hit), shift_k)
        b2 = (poly_sub(b2[0], sub_u), poly_sub(b2[1], sub_v))

    mu1 = lattice_vec_norm(b1[0], b1[1])
    mu2 = lattice_vec_norm(b2[0], b2[1])
    return b1, b2, mu1, mu2


def agl1_orbit(p: Poly) -> tuple[Poly, ...]:
    d = len(p) - 1
    orb = set()
    for a in (1, 2):
        for b in (0, 1, 2):
            acc: Poly = ()
            lin: Poly = (b, a)
            pwr: Poly = (1,)
            for c in p:
                if c:
                    acc = poly_add(acc, tuple((c * x) % 3 for x in pwr))
                pwr = poly_mul(pwr, lin)
            orb.add(poly_monic(acc))
    assert all(len(x) - 1 == d for x in orb)
    return tuple(sorted(orb))


def kl_direct_sqf_poly(b: Poly, M: Poly) -> int:
    """Direct evaluation of K_M(b) = sum_{z mod M} chi_M(z^2 - 1) omega_3^{res_inf(b z / M)}."""
    d = len(M) - 1
    q = 3 ** d
    acc = 0j
    for zi in range(q):
        z = itop(zi)
        cz = chi3_poly(poly_sub(poly_mul(z, z), (1,)), M)
        if cz:
            rc = res_inf_coeff(poly_mul(b, z), M)
            acc += cz * (W3 ** rc)
    assert abs(acc.imag) < 1e-7
    return round(acc.real)


def build_kl3_table_poly(P: Poly) -> list[complex]:
    """Exact normalized Kl_3(c; P) = |P|^{-1} sum_{x,y!=0} e_P(x + y + c/(xy)) for deg P <= 5."""
    d = len(P) - 1
    q = 3 ** d
    pow3 = [3 ** i for i in range(d + 1)]
    inv_t = [0] * q
    for a in range(1, q):
        if inv_t[a]:
            continue
        ia = poly_inv_mod(itop(a), P)
        assert ia is not None
        ib = ptoi(ia)
        inv_t[a] = ib
        inv_t[ib] = a

    M = [[res_inf_coeff((0,) * (i + j) + (1,), P) for j in range(d)] for i in range(d)]
    arr_inv = [0j] * q
    for y_idx in range(1, q):
        iy = inv_t[y_idx]
        c_top = (iy // pow3[d - 1]) % 3
        arr_inv[y_idx] = W3 ** c_top
    spec_kl2 = fft3_cpx(arr_inv, d)
    u_to_k = [0] * q
    for u_idx in range(q):
        uc = [(u_idx // pow3[i]) % 3 for i in range(d)]
        k_idx = 0
        for j in range(d):
            kj = sum(uc[i] * M[i][j] for i in range(d)) % 3
            k_idx += kj * pow3[j]
        u_to_k[u_idx] = k_idx

    arr_kl2_inv = [0j] * q
    for v_idx in range(1, q):
        u_idx = inv_t[v_idx]
        arr_kl2_inv[v_idx] = spec_kl2[u_to_k[u_idx]]
    spec_kl3 = fft3_cpx(arr_kl2_inv, d)
    return [spec_kl3[u_to_k[c_idx]] / float(q) for c_idx in range(q)]


def mp_tr2(sig2: float, m4: float, nr: int, nc: int) -> float:
    return (sig2 * sig2) * nr * nc * max(0, nr + nc - 2) + m4 * nr * nc


def mp_tr3(sig2: float, m4: float, m6: float, nr: int, nc: int) -> float:
    rc = nr * nc
    return (
        rc * m6
        + 3.0 * rc * max(0, nr + nc - 2) * m4 * sig2
        + rc * (nr * nr + 3 * nr * nc + nc * nc - 6 * (nr + nc) + 7) * (sig2 ** 3)
    )


def tred2_tqli_py(mat: list[list[float]]) -> list[float]:
    """Pure-Python symmetric eigensolver returning eigenvalues descending."""
    n = len(mat)
    if n == 0:
        return []
    if n == 1:
        return [mat[0][0]]
    z = [row[:] for row in mat]
    d = [0.0] * n
    e = [0.0] * n
    for i in range(n - 1, 0, -1):
        l = i - 1
        h = 0.0
        scale = 0.0
        if l > 0:
            for k in range(l + 1):
                scale += abs(z[i][k])
            if scale == 0.0:
                e[i] = z[i][l]
            else:
                for k in range(l + 1):
                    z[i][k] /= scale
                    h += z[i][k] * z[i][k]
                f = z[i][l]
                g = -math.sqrt(h) if f >= 0.0 else math.sqrt(h)
                e[i] = scale * g
                h -= f * g
                z[i][l] = f - g
                f = 0.0
                for j in range(l + 1):
                    z[j][i] = z[i][j] / h
                    g = 0.0
                    for k in range(j + 1):
                        g += z[j][k] * z[i][k]
                    for k in range(j + 1, l + 1):
                        g += z[k][j] * z[i][k]
                    e[j] = g / h
                    f += e[j] * z[i][j]
                hh = f / (h + h)
                for j in range(l + 1):
                    f = z[i][j]
                    e[j] = g = e[j] - hh * f
                    for k in range(j + 1):
                        z[j][k] -= f * e[k] + g * z[i][k]
        else:
            e[i] = z[i][l]
        d[i] = h
    d[0] = 0.0
    e[0] = 0.0
    for i in range(n):
        d[i] = z[i][i]
    for i in range(1, n):
        e[i - 1] = e[i]
    e[n - 1] = 0.0
    for l in range(n):
        it_cnt = 0
        while True:
            m = l
            while m < n - 1:
                dd = abs(d[m]) + abs(d[m + 1])
                if abs(e[m]) + dd == dd or abs(e[m]) <= 1e-14 * max(1.0, dd):
                    break
                m += 1
            if m == l:
                break
            it_cnt += 1
            if it_cnt > 120:
                break
            g = (d[l + 1] - d[l]) / (2.0 * e[l])
            r = math.hypot(g, 1.0)
            g = d[m] - d[l] + e[l] / (g + math.copysign(r, g))
            s = 1.0
            c = 1.0
            p = 0.0
            i = m - 1
            while i >= l:
                f = s * e[i]
                b = c * e[i]
                r = math.hypot(f, g)
                e[i + 1] = r
                if r == 0.0:
                    d[i + 1] -= p
                    e[m] = 0.0
                    break
                s = f / r
                c = g / r
                g = d[i + 1] - p
                r = (d[i] - g) * s + 2.0 * c * b
                p = s * r
                d[i + 1] = g + p
                g = c * r - b
                i -= 1
            if r == 0.0 and i >= l:
                continue
            d[l] -= p
            e[l] = g
            e[m] = 0.0
    return sorted((max(0.0, v) if v > -1e-9 else v for v in d), reverse=True)


def analyze_real_matrix_py(M: list[list[float]], compute_tr3: bool = False) -> dict[str, Any]:
    """Pure-Python analyzer for small/medium real matrices (cross-check & T_avg)."""
    R = len(M)
    C = len(M[0]) if R > 0 else 0
    if R == 0 or C == 0:
        return {"R": R, "C": C, "frob2": 0.0, "tr2": 0.0, "tr3": 0.0, "sv1": 0.0, "sv2": 0.0,
                "mp": 0.0, "sv1_mp": 0.0, "tr2_mp": 0.0, "tr2_over_mp": 0.0, "tr3_over_mp": 0.0,
                "diag_row": 0.0, "diag_col": 0.0}
    m2 = m4 = m6 = 0.0
    row_sq = [0.0] * R
    col_sq = [0.0] * C
    for r in range(R):
        rs = 0.0
        mr = M[r]
        for c in range(C):
            v = mr[c]
            v2 = v * v
            rs += v2
            col_sq[c] += v2
            m2 += v2
            m4 += v2 * v2
            m6 += v2 * v2 * v2
        row_sq[r] = rs
    diag_row_sum = sum(x * x for x in row_sq)
    diag_col_sum = sum(x * x for x in col_sq)
    if R <= C:
        A = [[0.0] * R for _ in range(R)]
        for i in range(R):
            mi = M[i]
            for j in range(i, R):
                mj = M[j]
                s = sum(mi[c] * mj[c] for c in range(C))
                A[i][j] = A[j][i] = s
    else:
        A = [[0.0] * C for _ in range(C)]
        for i in range(C):
            for j in range(i, C):
                s = sum(M[r][i] * M[r][j] for r in range(R))
                A[i][j] = A[j][i] = s
    sz = len(A)
    tr2 = sum(A[i][j] * A[i][j] for i in range(sz) for j in range(sz))
    tr3 = 0.0
    if compute_tr3:
        for i in range(sz):
            ri = A[i]
            tr3 += ri[i] * sum(x * x for x in ri)
            for j in range(i + 1, sz):
                tr3 += 2.0 * ri[j] * sum(ri[k] * A[j][k] for k in range(sz))
    evals = tred2_tqli_py(A)
    sv1 = math.sqrt(max(0.0, evals[0]))
    sv2 = math.sqrt(max(0.0, evals[1])) if len(evals) > 1 else 0.0
    sig2 = m2 / (R * C)
    mm4 = m4 / (R * C)
    mm6 = m6 / (R * C)
    mp = math.sqrt(sig2) * (math.sqrt(R) + math.sqrt(C))
    t2mp = mp_tr2(sig2, mm4, R, C)
    t3mp = mp_tr3(sig2, mm4, mm6, R, C)
    return {
        "R": R, "C": C, "frob2": m2, "tr2": tr2, "tr3": tr3, "sv1": sv1, "sv2": sv2,
        "mp": mp, "sv1_mp": sv1 / mp if mp > 0 else 0.0,
        "tr2_mp": t2mp, "tr2_over_mp": tr2 / t2mp if t2mp > 0 else 0.0,
        "tr3_over_mp": tr3 / t3mp if (compute_tr3 and t3mp > 0) else 0.0,
        "diag_row": diag_row_sum / tr2 if tr2 > 0 else 0.0,
        "diag_col": diag_col_sum / tr2 if tr2 > 0 else 0.0,
    }


def analyze_cpx_small_matrix(rows: list[list[complex]], n_cols: int, iters: int = 24) -> dict[str, Any]:
    """Exact complex matrix spectral & trace analyzer for medium matrices (e.g. M_{D1})."""
    R = len(rows)
    if R == 0 or n_cols == 0:
        return {"R": R, "C": n_cols, "sv1": 0.0, "mp": 0.0, "sv1_mp": 0.0, "frob2": 0.0,
                "tr2": 0.0, "tr2_mp": 0.0, "diag_row": 0.0, "diag_col": 0.0, "ov_v": 0.0, "sum_val": 0.0}
    m2 = m4 = 0.0
    row_sq = [0.0] * R
    col_sq = [0.0] * n_cols
    for r in range(R):
        rs = 0.0
        rr = rows[r]
        for c in range(n_cols):
            v2 = rr[c].real * rr[c].real + rr[c].imag * rr[c].imag
            rs += v2
            col_sq[c] += v2
            m2 += v2
            m4 += v2 * v2
        row_sq[r] = rs
    diag_row_sum = sum(x * x for x in row_sq)
    diag_col_sum = sum(x * x for x in col_sq)
    if R <= n_cols:
        K = [[0j] * R for _ in range(R)]
        for i in range(R):
            ri = rows[i]
            for j in range(i, R):
                rj = rows[j]
                s = sum(ri[c] * rj[c].conjugate() for c in range(n_cols))
                K[i][j] = s
                K[j][i] = s.conjugate()
        tr2 = sum(x.real * x.real + x.imag * x.imag for row in K for x in row)
        if R <= 81:
            K_lift = [[0.0] * (2 * R) for _ in range(2 * R)]
            for i in range(R):
                for j in range(R):
                    re_v, im_v = K[i][j].real, K[i][j].imag
                    K_lift[i][j] = re_v
                    K_lift[i + R][j + R] = re_v
                    K_lift[i][j + R] = -im_v
                    K_lift[i + R][j] = im_v
            evals = tred2_tqli_py(K_lift)
            sv1 = math.sqrt(max(0.0, evals[0]))
            v1 = [0j] * n_cols
        else:
            rng = random.Random(20261214)
            u = [complex(rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0)) for _ in range(R)]
            nu = math.sqrt(sum(abs(x) ** 2 for x in u))
            u = [x / nu for x in u]
            lam1 = 0.0
            for _ in range(iters):
                w = [sum(K[i][j] * u[j] for j in range(R)) for i in range(R)]
                lam1 = math.sqrt(sum(abs(x) ** 2 for x in w))
                if lam1 == 0.0:
                    break
                u = [x / lam1 for x in w]
            sv1 = math.sqrt(max(0.0, lam1))
            v1 = [sum(rows[i][c].conjugate() * u[i] for i in range(R)) / sv1 for c in range(n_cols)] if sv1 > 1e-12 else [0j] * n_cols
    else:
        G = [[0j] * n_cols for _ in range(n_cols)]
        for i in range(n_cols):
            for j in range(i, n_cols):
                s = sum(rows[r][i].conjugate() * rows[r][j] for r in range(R))
                G[i][j] = s
                G[j][i] = s.conjugate()
        tr2 = sum(x.real * x.real + x.imag * x.imag for row in G for x in row)
        rng = random.Random(20261214)
        v = [complex(rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0)) for _ in range(n_cols)]
        nv = math.sqrt(sum(abs(x) ** 2 for x in v))
        v = [x / nv for x in v]
        lam1 = 0.0
        for _ in range(iters):
            w = [sum(G[i][j] * v[j] for j in range(n_cols)) for i in range(n_cols)]
            lam1 = math.sqrt(sum(abs(x) ** 2 for x in w))
            if lam1 == 0.0:
                break
            v = [x / lam1 for x in w]
        sv1 = math.sqrt(max(0.0, lam1))
        v1 = v

    sig2 = m2 / (R * n_cols)
    mm4 = m4 / (R * n_cols)
    mp = math.sqrt(sig2) * (math.sqrt(R) + math.sqrt(n_cols))
    t2mp = mp_tr2(sig2, mm4, R, n_cols)
    ov_v = abs(sum(v1)) / math.sqrt(n_cols)
    sum_val = abs(sum(sum(r) for r in rows))
    return {
        "R": R, "C": n_cols, "sv1": sv1, "mp": mp, "sv1_mp": sv1 / mp if mp > 0 else 0.0,
        "frob2": m2, "tr2": tr2, "tr2_mp": tr2 / t2mp if t2mp > 0 else 0.0,
        "diag_row": diag_row_sum / tr2 if tr2 > 0 else 0.0,
        "diag_col": diag_col_sum / tr2 if tr2 > 0 else 0.0,
        "ov_v": ov_v, "sum_val": sum_val,
    }


# ---------------------------------------------------------------------------
# Section 0B: C/OpenMP SWAR Accelerator (Compiled in OS Temp, Auto-Cleaned)
# ---------------------------------------------------------------------------

C_ACCEL_SOURCE = r"""
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <omp.h>

#if defined(_WIN32)
  #define EXPORT __declspec(dllexport)
#else
  #define EXPORT
#endif

static uint64_t SWAR_M1 = 0ULL;
static int POW3[21];
static int8_t *g_mu_tbl = NULL;
static int g_mu_max_deg = 0;

typedef struct {
    int deg;
    int idx;
    uint64_t sw;
    int kl_off;
} PrimeInfo;

static PrimeInfo *g_primes = NULL;
static int g_n_primes = 0;
static int g_prime_id_map[19683];
static int32_t *g_kl_pool = NULL;
static uint16_t *g_ym_pool = NULL;
static int g_ym_m = -1;

static inline uint64_t itosw(int32_t idx) {
    uint64_t x = 0ULL;
    int k = 0;
    while (idx > 0) {
        int r = idx % 3;
        idx /= 3;
        if (r) x |= ((uint64_t)r << (3 * k));
        k++;
    }
    return x;
}

static inline int32_t swtoi(uint64_t x) {
    int32_t v = 0, p3 = 1;
    while (x) {
        v += (int32_t)(x & 3ULL) * p3;
        x >>= 3;
        p3 *= 3;
    }
    return v;
}

static inline int sw_deg(uint64_t x) {
    if (!x) return -1;
    return (63 - __builtin_clzll(x)) / 3;
}

static inline uint64_t sw_add(uint64_t a, uint64_t b) {
    uint64_t s = a + b;
    uint64_t ge3 = ((s >> 2) | ((s >> 1) & s)) & SWAR_M1;
    return s - (ge3 * 3ULL);
}

static inline uint64_t sw_neg(uint64_t a) {
    uint64_t nz = (a | (a >> 1)) & SWAR_M1;
    return (nz * 3ULL) - a;
}

static inline uint64_t sw_sub(uint64_t a, uint64_t b) {
    return sw_add(a, sw_neg(b));
}

static inline uint64_t sw_mul(uint64_t a, uint64_t b) {
    uint64_t acc = 0ULL;
    while (b) {
        int k = __builtin_ctzll(b) / 3;
        uint64_t c = (b >> (3 * k)) & 3ULL;
        b &= ~(3ULL << (3 * k));
        uint64_t term = (c == 1ULL) ? (a << (3 * k)) : sw_add(a << (3 * k), a << (3 * k));
        acc = sw_add(acc, term);
    }
    return acc;
}

static inline uint64_t sw_cube(uint64_t a) {
    uint64_t res = 0ULL;
    while (a) {
        int k = __builtin_ctzll(a) / 3;
        uint64_t c = (a >> (3 * k)) & 3ULL;
        a &= ~(3ULL << (3 * k));
        res |= (c << (9 * k));
    }
    return res;
}

static uint64_t sw_divmod(uint64_t a, uint64_t b, uint64_t *rem_out) {
    int db = sw_deg(b);
    uint64_t lc_inv = (b >> (3 * db)) & 3ULL;
    uint64_t q = 0ULL, r = a;
    while (r) {
        int dr = sw_deg(r);
        if (dr < db) break;
        uint64_t rc = (r >> (3 * dr)) & 3ULL;
        uint64_t c = (rc * lc_inv) % 3ULL;
        int sh = dr - db;
        q |= (c << (3 * sh));
        uint64_t sub = (c == 1ULL) ? (b << (3 * sh)) : sw_add(b << (3 * sh), b << (3 * sh));
        r = sw_sub(r, sub);
    }
    if (rem_out) *rem_out = r;
    return q;
}

static inline uint64_t sw_mod(uint64_t a, uint64_t b) {
    uint64_t r;
    sw_divmod(a, b, &r);
    return r;
}

static inline uint64_t sw_monic(uint64_t a) {
    if (!a) return 0ULL;
    int da = sw_deg(a);
    uint64_t lc = (a >> (3 * da)) & 3ULL;
    return (lc == 1ULL) ? a : sw_add(a, a);
}

static uint64_t sw_gcd(uint64_t a, uint64_t b) {
    while (b) {
        uint64_t r;
        sw_divmod(a, b, &r);
        a = b; b = r;
    }
    return sw_monic(a);
}

static uint64_t sw_inv_mod(uint64_t a, uint64_t m) {
    uint64_t or_ = sw_mod(a, m), r = m;
    uint64_t os_ = 1ULL, s = 0ULL;
    while (r) {
        uint64_t rem;
        uint64_t q = sw_divmod(or_, r, &rem);
        or_ = r; r = rem;
        uint64_t ns = sw_sub(os_, sw_mul(q, s));
        os_ = s; s = ns;
    }
    if (sw_deg(or_) != 0) return 0ULL;
    uint64_t inv_c = or_ & 3ULL;
    uint64_t scaled = (inv_c == 1ULL) ? os_ : sw_add(os_, os_);
    return sw_mod(scaled, m);
}

static int sw_res_inf(uint64_t r, uint64_t G, int dG) {
    uint64_t rm = sw_mod(r, G);
    return (int)((rm >> (3 * (dG - 1))) & 3ULL);
}

static int chi_swar_full(uint64_t u, uint64_t p) {
    int dp = sw_deg(p);
    u = sw_mod(u, p);
    int v = 1;
    while (dp > 0) {
        if (!u) return 0;
        int du = sw_deg(u);
        uint64_t lc = (u >> (3 * du)) & 3ULL;
        if (dp & 1) {
            int s_lc = (lc == 1ULL) ? 1 : -1;
            int s_deg = (du & 1) ? -1 : 1;
            v *= s_lc * s_deg;
        }
        uint64_t u_mon = (lc == 1ULL) ? u : sw_add(u, u);
        u = sw_mod(p, u_mon);
        p = u_mon;
        dp = du;
    }
    return v;
}

static void fft3_zw3(int64_t *ra, int64_t *rb, int d) {
    int N = POW3[d], step = 1;
    for (int lvl = 0; lvl < d; lvl++) {
        int stride = step * 3;
        for (int base = 0; base < N; base += stride) {
            for (int i = 0; i < step; i++) {
                int i0 = base + i, i1 = i0 + step, i2 = i0 + 2 * step;
                int64_t a0 = ra[i0], b0 = rb[i0];
                int64_t a1 = ra[i1], b1 = rb[i1];
                int64_t a2 = ra[i2], b2 = rb[i2];
                int64_t a1w = -b1, b1w = a1 - b1;
                int64_t a1w2 = b1 - a1, b1w2 = -a1;
                int64_t a2w = -b2, b2w = a2 - b2;
                int64_t a2w2 = b2 - a2, b2w2 = -a2;
                ra[i0] = a0 + a1 + a2;     rb[i0] = b0 + b1 + b2;
                ra[i1] = a0 + a1w + a2w2;  rb[i1] = b0 + b1w + b2w2;
                ra[i2] = a0 + a1w2 + a2w;  rb[i2] = b0 + b1w2 + b2w;
            }
        }
        step = stride;
    }
}

static void build_single_prime_kl_tbl(uint64_t P_sw, int d, int32_t *out_tbl) {
    int N = POW3[d];
    int64_t *ra = (int64_t*)calloc((size_t)N, sizeof(int64_t));
    int64_t *rb = (int64_t*)calloc((size_t)N, sizeof(int64_t));
    for (int z_idx = 0; z_idx < N; z_idx++) {
        uint64_t z = itosw(z_idx);
        ra[z_idx] = (int64_t)chi_swar_full(sw_sub(sw_mul(z, z), 1ULL), P_sw);
    }
    fft3_zw3(ra, rb, d);
    int M[10][10];
    for (int i = 0; i < d; i++)
        for (int j = 0; j < d; j++)
            M[i][j] = sw_res_inf(1ULL << (3 * (i + j)), P_sw, d);
    for (int a_idx = 0; a_idx < N; a_idx++) {
        int ac[10], tmp = a_idx;
        for (int i = 0; i < d; i++) { ac[i] = tmp % 3; tmp /= 3; }
        int k_idx = 0, p3 = 1;
        for (int j = 0; j < d; j++) {
            int s = 0;
            for (int i = 0; i < d; i++) s += ac[i] * M[i][j];
            k_idx += (s % 3) * p3;
            p3 *= 3;
        }
        out_tbl[a_idx] = (int32_t)ra[k_idx];
    }
    free(ra); free(rb);
}

EXPORT int q3_init(int max_mu_deg) {
    SWAR_M1 = 0ULL;
    for (int i = 0; i < 21; i++) SWAR_M1 |= (1ULL << (3 * i));
    POW3[0] = 1;
    for (int i = 1; i <= 20; i++) POW3[i] = POW3[i - 1] * 3;

    g_mu_max_deg = max_mu_deg;
    int sz = POW3[max_mu_deg + 1];
    uint8_t *is_irr = (uint8_t*)calloc((size_t)sz, sizeof(uint8_t));
    if (g_mu_tbl) free(g_mu_tbl);
    g_mu_tbl = (int8_t*)calloc((size_t)sz, sizeof(int8_t));
    uint64_t *sw_tbl = (uint64_t*)malloc((size_t)sz * sizeof(uint64_t));
    if (!is_irr || !g_mu_tbl || !sw_tbl) return -1;

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < sz; i++) sw_tbl[i] = itosw(i);

    for (int d = 1; d <= max_mu_deg; d++) {
        int lo = POW3[d], hi = 2 * POW3[d];
        for (int idx = lo; idx < hi; idx++) is_irr[idx] = 1;
    }
    g_mu_tbl[1] = 1;

    for (int d = 1; d <= max_mu_deg; d++) {
        int lo = POW3[d], hi = 2 * POW3[d];
        for (int p_idx = lo; p_idx < hi; p_idx++) {
            if (!is_irr[p_idx]) continue;
            uint64_t p_sw = sw_tbl[p_idx];
            if (d <= max_mu_deg / 2) {
                for (int md = 1; md <= max_mu_deg - d; md++) {
                    int mlo = POW3[md], mhi = 2 * POW3[md];
                    for (int m_idx = mlo; m_idx < mhi; m_idx++) {
                        is_irr[swtoi(sw_mul(p_sw, sw_tbl[m_idx]))] = 0;
                    }
                }
            }
            for (int md = max_mu_deg - d; md >= 0; md--) {
                int mlo = POW3[md], mhi = 2 * POW3[md];
                for (int m_idx = mlo; m_idx < mhi; m_idx++) {
                    int8_t mv = g_mu_tbl[m_idx];
                    if (mv != 0) g_mu_tbl[swtoi(sw_mul(p_sw, sw_tbl[m_idx]))] = -mv;
                }
            }
        }
    }

    for (int i = 0; i < 19683; i++) g_prime_id_map[i] = -1;
    int max_pdeg = (max_mu_deg < 8) ? max_mu_deg : 8;
    int cnt = 0, pool_sz = 0;
    for (int d = 1; d <= max_pdeg; d++) {
        int lo = POW3[d], hi = 2 * POW3[d];
        for (int idx = lo; idx < hi; idx++) {
            if (is_irr[idx]) { cnt++; pool_sz += POW3[d]; }
        }
    }
    if (g_primes) free(g_primes);
    if (g_kl_pool) free(g_kl_pool);
    g_primes = (PrimeInfo*)malloc((size_t)cnt * sizeof(PrimeInfo));
    g_kl_pool = (int32_t*)malloc((size_t)pool_sz * sizeof(int32_t));
    g_n_primes = cnt;

    int pid = 0, off = 0;
    for (int d = 1; d <= max_pdeg; d++) {
        int lo = POW3[d], hi = 2 * POW3[d];
        for (int idx = lo; idx < hi; idx++) {
            if (is_irr[idx]) {
                g_primes[pid].deg = d;
                g_primes[pid].idx = idx;
                g_primes[pid].sw = sw_tbl[idx];
                g_primes[pid].kl_off = off;
                g_prime_id_map[idx] = pid;
                pid++;
                off += POW3[d];
            }
        }
    }

    #pragma omp parallel for schedule(dynamic, 4)
    for (int i = 0; i < g_n_primes; i++) {
        build_single_prime_kl_tbl(g_primes[i].sw, g_primes[i].deg, g_kl_pool + g_primes[i].kl_off);
    }
    free(is_irr); free(sw_tbl);
    return g_n_primes;
}

EXPORT int q3_get_mu(int32_t idx) {
    if (!g_mu_tbl || idx < 0 || idx >= POW3[g_mu_max_deg + 1]) return 0;
    return (int)g_mu_tbl[idx];
}

EXPORT int q3_get_prime_idx(int pid) {
    return (pid >= 0 && pid < g_n_primes) ? g_primes[pid].idx : -1;
}

EXPORT int q3_get_prime_deg(int pid) {
    return (pid >= 0 && pid < g_n_primes) ? g_primes[pid].deg : -1;
}

EXPORT int q3_get_pid_for_poly(int32_t p_idx) {
    if (p_idx < 0 || p_idx >= 19683) return -1;
    return g_prime_id_map[p_idx];
}

EXPORT void q3_prepare_ym_cache(int m) {
    int ny = POW3[2 * m];
    if (g_ym_m == m && g_ym_pool != NULL) return;
    if (g_ym_pool) free(g_ym_pool);
    g_ym_pool = (uint16_t*)malloc((size_t)g_n_primes * ny * sizeof(uint16_t));
    uint64_t *y_sw = (uint64_t*)malloc((size_t)ny * sizeof(uint64_t));
    for (int yi = 0; yi < ny; yi++) y_sw[yi] = itosw(yi);
    #pragma omp parallel for schedule(dynamic, 8)
    for (int pid = 0; pid < g_n_primes; pid++) {
        uint64_t P_sw = g_primes[pid].sw;
        uint16_t *dst = g_ym_pool + (size_t)pid * ny;
        for (int yi = 0; yi < ny; yi++) dst[yi] = (uint16_t)swtoi(sw_mod(y_sw[yi], P_sw));
    }
    free(y_sw);
    g_ym_m = m;
}

typedef struct {
    int32_t a2_idx;
    int32_t a1_idx;
    uint64_t G_sw;
    int dmax;
    int omega;
    int mu_g;
    int cat;       // 1=A, 2=B, 3=S
    int is_p1p2r;  // 1 if >=2 primes > m and dmax <= 2m
    int d_min;     // balanced CRT min(deg D1, deg D2)
    int d_max;     // balanced CRT max(deg D1, deg D2)
    int in_58;     // 1 if d_max <= 5/8 * (3m+1)
    int32_t d1_idx;
    int32_t d2_idx;
    int32_t sigma2_primal;
    int32_t sigma2_evil;
    int32_t sigma2_hT;
    int32_t sigma2_evil_hT;
    int n_facs;
    int32_t fac_degs[12];
    int32_t fac_pids[12];
} CopPairInfo;

static inline int poly_has_prime_of_deg(uint64_t F, int n, int target_deg) {
    int lo_m = POW3[target_deg], hi_m = 2 * POW3[target_deg];
    uint64_t f_rem = F;
    for (int pid = 0; pid < g_n_primes; pid++) {
        int dp = g_primes[pid].deg;
        if (dp > target_deg) break;
        uint64_t rm;
        uint64_t q = sw_divmod(f_rem, g_primes[pid].sw, &rm);
        if (rm == 0ULL) {
            if (dp == target_deg) return 1;
            f_rem = q;
            int dr = sw_deg(f_rem);
            if (dr == target_deg) {
                int32_t ri = swtoi(f_rem);
                if (ri >= lo_m && ri < hi_m) return 1;
            }
            if (dr < target_deg) return 0;
        }
        if (2 * dp > sw_deg(f_rem)) break;
    }
    int dr = sw_deg(f_rem);
    if (dr == target_deg) {
        int32_t ri = swtoi(f_rem);
        if (ri >= lo_m && ri < hi_m) return 1;
    }
    (void)n;
    return 0;
}

EXPORT int q3_scan_all_pairs(int m, CopPairInfo *out_pairs, int compute_primal) {
    int ny0 = POW3[m];
    int nA1 = POW3[m + 1];
    int nA0 = POW3[m + 1];
    int n = 3 * m + 2;
    int mid_lo = n / 2;
    int degG = 3 * m + 1;
    double cut_58 = 5.0 * (double)degG / 8.0;

    uint64_t *a0_cube = (uint64_t*)malloc((size_t)nA0 * sizeof(uint64_t));
    for (int i = 0; i < nA0; i++) a0_cube[i] = sw_cube(itosw(i));
    uint64_t *a1_sw = (uint64_t*)malloc((size_t)nA1 * sizeof(uint64_t));
    uint64_t *a1_cube = (uint64_t*)malloc((size_t)nA1 * sizeof(uint64_t));
    for (int i = 0; i < nA1; i++) {
        a1_sw[i] = itosw(i);
        a1_cube[i] = sw_cube(a1_sw[i]);
    }

    int count = 0;
    for (int a2_off = 0; a2_off < ny0; a2_off++) {
        int32_t a2_idx = ny0 + a2_off;
        uint64_t A2_sw = itosw(a2_idx);
        for (int a1_idx = 0; a1_idx < nA1; a1_idx++) {
            if (sw_gcd(a1_sw[a1_idx], A2_sw) == 1ULL) {
                out_pairs[count].a2_idx = a2_idx;
                out_pairs[count].a1_idx = a1_idx;
                count++;
            }
        }
    }

    #pragma omp parallel for schedule(dynamic, 32)
    for (int idx = 0; idx < count; idx++) {
        CopPairInfo *info = &out_pairs[idx];
        uint64_t A2_sw = itosw(info->a2_idx);
        uint64_t TA23 = sw_cube(A2_sw) << 3;
        uint64_t G_sw = sw_sub(TA23, a1_cube[info->a1_idx]);
        info->G_sw = G_sw;

        uint64_t rem = G_sw;
        int n_facs = 0, d_rem = degG;
        for (int pid = 0; pid < g_n_primes; pid++) {
            int dp = g_primes[pid].deg;
            if (2 * dp > d_rem) break;
            uint64_t r_mod;
            uint64_t q = sw_divmod(rem, g_primes[pid].sw, &r_mod);
            if (r_mod == 0ULL) {
                info->fac_degs[n_facs] = dp;
                info->fac_pids[n_facs] = pid;
                n_facs++;
                rem = q;
                d_rem -= dp;
            }
        }
        if (d_rem > 0) {
            info->fac_degs[n_facs] = d_rem;
            info->fac_pids[n_facs] = (d_rem <= 8) ? g_prime_id_map[swtoi(rem)] : -1;
            n_facs++;
        }
        info->n_facs = n_facs;
        info->omega = n_facs;
        info->mu_g = (n_facs & 1) ? -1 : 1;

        int dmax = 0, med_cnt = 0;
        for (int i = 0; i < n_facs; i++) {
            int d = info->fac_degs[i];
            if (d > dmax) dmax = d;
            if (d > m) med_cnt++;
        }
        info->dmax = dmax;
        if (dmax > 2 * m) info->cat = 1;
        else if (dmax > m) info->cat = 2;
        else info->cat = 3;
        info->is_p1p2r = (info->cat == 2 && med_cnt >= 2) ? 1 : 0;

        int best_mask = 0, best_max = degG + 1, best_d1 = degG + 1;
        for (int mask = 1; mask < (1 << n_facs) - 1; mask++) {
            int s1 = 0;
            for (int i = 0; i < n_facs; i++) if ((mask >> i) & 1) s1 += info->fac_degs[i];
            int s2 = degG - s1;
            int mx = (s1 >= s2) ? s1 : s2;
            if (mx < best_max || (mx == best_max && s1 <= s2 && s1 < best_d1)) {
                best_max = mx; best_d1 = s1; best_mask = mask;
            }
        }
        if (best_mask == 0) {
            info->d_min = 0; info->d_max = degG; info->in_58 = 0;
            info->d1_idx = 1; info->d2_idx = -1;
        } else {
            uint64_t D1 = 1ULL, D2 = 1ULL;
            int s1 = 0, s2 = 0;
            for (int i = 0; i < n_facs; i++) {
                uint64_t fsw = (info->fac_pids[i] >= 0) ? g_primes[info->fac_pids[i]].sw : rem;
                if ((best_mask >> i) & 1) { D1 = sw_mul(D1, fsw); s1 += info->fac_degs[i]; }
                else { D2 = sw_mul(D2, fsw); s2 += info->fac_degs[i]; }
            }
            if (s1 > s2) {
                uint64_t tmp = D1; D1 = D2; D2 = tmp;
                int ts = s1; s1 = s2; s2 = ts;
            }
            info->d_min = s1; info->d_max = s2;
            info->in_58 = ((double)s2 <= cut_58) ? 1 : 0;
            info->d1_idx = (s1 <= 8) ? swtoi(D1) : -1;
            info->d2_idx = (s2 <= 8) ? swtoi(D2) : -1;
        }

        info->sigma2_primal = 0; info->sigma2_evil = 0;
        info->sigma2_hT = 0;     info->sigma2_evil_hT = 0;
        if (compute_primal && (info->cat == 2 || m <= 3)) {
            uint64_t base_f = sw_add(a1_cube[info->a1_idx] << 3, sw_cube(A2_sw) << 6);
            int32_t sp = 0, se = 0, sht = 0, seht = 0;
            for (int a0 = 0; a0 < nA0; a0++) {
                uint64_t F = sw_add(a0_cube[a0], base_f);
                int32_t f_i = swtoi(F);
                int32_t c0 = f_i % 3;
                int32_t f1_i = f_i - c0 + ((c0 + 1) % 3);
                int32_t c1 = (f_i / 3) % 3;
                int32_t fT_i = f_i - 3 * c1 + 3 * ((c1 + 1) % 3);
                int m0 = g_mu_tbl[f_i], m1 = g_mu_tbl[f1_i], mT = g_mu_tbl[fT_i];
                sp += m0 * m1;
                sht += m0 * mT;
                if (m0 != 0) {
                    int e0 = poly_has_prime_of_deg(F, n, mid_lo) ? 1 : -1;
                    if (m1 != 0) {
                        int e1 = poly_has_prime_of_deg(sw_add(F, 1ULL), n, mid_lo) ? 1 : -1;
                        se += e0 * e1;
                    }
                    if (mT != 0) {
                        int eT = poly_has_prime_of_deg(sw_add(F, 8ULL), n, mid_lo) ? 1 : -1;
                        seht += e0 * eT;
                    }
                }
            }
            info->sigma2_primal = sp; info->sigma2_evil = se;
            info->sigma2_hT = sht;    info->sigma2_evil_hT = seht;
        }
    }
    free(a0_cube); free(a1_sw); free(a1_cube);
    return count;
}

// Compute exact kl_vec, unitary real M_real, T_{A2}(S', A1) rows, and Red-Team fake column sums!
EXPORT int q3_build_pieceB_full(
    int m,
    const CopPairInfo *tasks,
    int n_tasks,
    const int32_t *pair_y,      // length 2 * n_pairs
    int n_pairs,
    const int32_t *surr_pids,   // length 2*m + 1: fixed prime pid for each deg 1..2m
    double *M_real_out,         // n_tasks * ny (nullable)
    double *T_rows_out,         // n_tasks * ny0 (nullable, integer T_{A2}(S', A1) per task)
    double *per_a2_cs_true_re,  // ny0 * ny (nullable)
    double *per_a2_cs_true_im,  // ny0 * ny (nullable)
    double *per_a2_cs_cl_re,    // ny0 * ny (nullable)
    double *per_a2_cs_cl_im,    // ny0 * ny (nullable)
    double *per_a2_cs_bsf_re,   // ny0 * ny (nullable)
    double *per_a2_cs_bsf_im,   // ny0 * ny (nullable)
    double *per_a2_im2_cl,      // ny0 (unphased imag energy sum for CubeLock, nullable)
    double *per_a2_tot2_cl,     // ny0 (total energy sum for CubeLock, nullable)
    double *per_a2_im2_bsf,     // ny0 (unphased imag energy sum for Balanced_Semiprime, nullable)
    double *per_a2_tot2_bsf,    // ny0 (total energy sum for Balanced_Semiprime, nullable)
    int32_t *mism_out           // [kl0_mism, dual_mism, t0_mism, im_mism]
) {
    int ny = POW3[2 * m];
    int ny0 = POW3[m];
    double s2 = sqrt(2.0);
    double inv_ny0 = 1.0 / (double)ny0;
    double inv_sny0 = pow(3.0, -0.5 * m);
    double w_re[3] = {1.0, -0.5, -0.5};
    double w_im[3] = {0.0, 0.5 * sqrt(3.0), -0.5 * sqrt(3.0)};
    double sqrt_G = sqrt((double)POW3[3 * m + 1]);
    int kl0_mism = 0, dual_mism = 0, t0_mism = 0, im_mism = 0;

    uint64_t *y_sw = (uint64_t*)malloc((size_t)ny * sizeof(uint64_t));
    for (int yi = 0; yi < ny; yi++) y_sw[yi] = itosw(yi);

    uint16_t *ym_a2_all = (uint16_t*)malloc((size_t)ny0 * ny * sizeof(uint16_t));
    uint16_t *y1_buck_all = (uint16_t*)malloc((size_t)ny0 * ny0 * ny0 * sizeof(uint16_t));
    double *U_re_all = (double*)malloc((size_t)ny0 * ny0 * ny0 * sizeof(double));
    double *U_im_all = (double*)malloc((size_t)ny0 * ny0 * ny0 * sizeof(double));

    #pragma omp parallel for schedule(static)
    for (int a2_off = 0; a2_off < ny0; a2_off++) {
        uint64_t A2_sw = itosw(ny0 + a2_off);
        uint16_t *ym = ym_a2_all + (size_t)a2_off * ny;
        for (int yi = 0; yi < ny; yi++) ym[yi] = (uint16_t)swtoi(sw_mod(y_sw[yi], A2_sw));

        uint16_t *bk = y1_buck_all + (size_t)a2_off * ny0 * ny0;
        double *ur = U_re_all + (size_t)a2_off * ny0 * ny0;
        double *ui = U_im_all + (size_t)a2_off * ny0 * ny0;
        for (int y0i = 0; y0i < ny0; y0i++) {
            uint64_t y0s = y_sw[y0i];
            for (int y1i = 0; y1i < ny0; y1i++) {
                bk[y0i * ny0 + y1i] = (uint16_t)swtoi(sw_add(y0s, sw_mul(A2_sw, y_sw[y1i])));
            }
            for (int si = 0; si < ny0; si++) {
                int rc = sw_res_inf(sw_mul(y_sw[si], y0s), A2_sw, m);
                ur[si * ny0 + y0i] = inv_sny0 * w_re[rc];
                ui[si * ny0 + y0i] = -inv_sny0 * w_im[rc];
            }
        }
    }
    free(y_sw);

    #pragma omp parallel reduction(+:kl0_mism,dual_mism,t0_mism,im_mism)
    {
        int32_t *kl_vec = (int32_t*)malloc((size_t)ny * sizeof(int32_t));
        uint16_t *mul_tbl = (uint16_t*)malloc(6561 * sizeof(uint16_t));
        double *ph_re = (double*)malloc((size_t)ny0 * sizeof(double));
        double *ph_im = (double*)malloc((size_t)ny0 * sizeof(double));
        double *wre = (double*)malloc((size_t)ny0 * sizeof(double));
        double *wim = (double*)malloc((size_t)ny0 * sizeof(double));

        #pragma omp for schedule(dynamic, 8)
        for (int ti = 0; ti < n_tasks; ti++) {
            const CopPairInfo *tk = &tasks[ti];
            int a2_off = tk->a2_idx - ny0;
            uint64_t A2_sw = itosw(tk->a2_idx);
            uint64_t A1_sw = itosw(tk->a1_idx);
            uint64_t Q_sw = sw_inv_mod(A1_sw, A2_sw);
            for (int ri = 0; ri < ny0; ri++) {
                int rc = sw_res_inf(sw_mul(itosw(ri), Q_sw), A2_sw, m);
                ph_re[ri] = w_re[rc];
                ph_im[ri] = w_im[rc];
            }
            for (int yi = 0; yi < ny; yi++) kl_vec[yi] = 1;
            for (int fi = 0; fi < tk->n_facs; fi++) {
                int pid = tk->fac_pids[fi];
                if (pid < 0) continue;
                uint64_t P_sw = g_primes[pid].sw;
                int q_p = POW3[g_primes[pid].deg];
                uint64_t dummy_r;
                uint64_t other = sw_divmod(tk->G_sw, P_sw, &dummy_r);
                uint64_t ob = sw_inv_mod(other, P_sw);
                mul_tbl[0] = 0;
                for (int a = 1; a < q_p; a++) mul_tbl[a] = (uint16_t)swtoi(sw_mod(sw_mul(itosw(a), ob), P_sw));
                const int32_t *kt = g_kl_pool + g_primes[pid].kl_off;
                const uint16_t *ym_p = g_ym_pool + (size_t)pid * ny;
                for (int yi = 0; yi < ny; yi++) kl_vec[yi] *= kt[mul_tbl[ym_p[yi]]];
            }
            if (kl_vec[0] != tk->mu_g) kl0_mism++;

            const uint16_t *ym_a2 = ym_a2_all + (size_t)a2_off * ny;
            double row_sum = 0.0;

            int sp1 = (surr_pids && tk->d_min >= 1 && tk->d_min <= 2 * m) ? surr_pids[tk->d_min] : -1;
            int sp2 = (surr_pids && tk->d_max >= 1 && tk->d_max <= 2 * m) ? surr_pids[tk->d_max] : -1;
            const int32_t *kt_s1 = (sp1 >= 0) ? (g_kl_pool + g_primes[sp1].kl_off) : NULL;
            const int32_t *kt_s2 = (sp2 >= 0) ? (g_kl_pool + g_primes[sp2].kl_off) : NULL;
            const uint16_t *ym_s1 = (sp1 >= 0) ? (g_ym_pool + (size_t)sp1 * ny) : NULL;
            const uint16_t *ym_s2 = (sp2 >= 0) ? (g_ym_pool + (size_t)sp2 * ny) : NULL;
            double weil_cap = (double)(1 << tk->omega) * sqrt_G;

            double l_im2_cl = 0.0, l_tot2_cl = 0.0, l_im2_bsf = 0.0, l_tot2_bsf = 0.0;
            for (int yi = 0; yi < ny; yi++) {
                int r_a2 = ym_a2[yi];
                double pr = ph_re[r_a2], pi = ph_im[r_a2];
                double kv = (double)kl_vec[yi];
                double tre = pr * kv, tim = pi * kv;
                row_sum += tre;
                if (per_a2_cs_true_re) {
                    #pragma omp atomic
                    per_a2_cs_true_re[(size_t)a2_off * ny + yi] += tre;
                    #pragma omp atomic
                    per_a2_cs_true_im[(size_t)a2_off * ny + yi] += tim;
                }
                if (per_a2_cs_cl_re) {
                    double akv = fabs(kv);
                    double cl_re = (yi == 0) ? kv : (0.35 * tre + 0.65 * akv);
                    double cl_im = (yi == 0) ? 0.0 : (0.35 * tim);
                    #pragma omp atomic
                    per_a2_cs_cl_re[(size_t)a2_off * ny + yi] += cl_re;
                    #pragma omp atomic
                    per_a2_cs_cl_im[(size_t)a2_off * ny + yi] += cl_im;
                    // Unphase by conj(psi_{A2}) = (pr - i pi)
                    double u_re = pr * cl_re + pi * cl_im;
                    double u_im = pr * cl_im - pi * cl_re;
                    l_im2_cl += u_im * u_im;
                    l_tot2_cl += u_re * u_re + u_im * u_im;
                }
                if (per_a2_cs_bsf_re && kt_s1 && kt_s2) {
                    double vs = fabs((double)kt_s1[ym_s1[yi]] * (double)kt_s2[ym_s2[yi]]);
                    if (vs > weil_cap) vs = weil_cap;
                    double bsf_re = (yi == 0) ? kv : (0.55 * tre + 0.45 * vs);
                    double bsf_im = (yi == 0) ? 0.0 : (0.55 * tim);
                    #pragma omp atomic
                    per_a2_cs_bsf_re[(size_t)a2_off * ny + yi] += bsf_re;
                    #pragma omp atomic
                    per_a2_cs_bsf_im[(size_t)a2_off * ny + yi] += bsf_im;
                    double u_re = pr * bsf_re + pi * bsf_im;
                    double u_im = pr * bsf_im - pi * bsf_re;
                    l_im2_bsf += u_im * u_im;
                    l_tot2_bsf += u_re * u_re + u_im * u_im;
                }
            }
            if (per_a2_im2_cl) {
                #pragma omp atomic
                per_a2_im2_cl[a2_off] += l_im2_cl;
                #pragma omp atomic
                per_a2_tot2_cl[a2_off] += l_tot2_cl;
            }
            if (per_a2_im2_bsf) {
                #pragma omp atomic
                per_a2_im2_bsf[a2_off] += l_im2_bsf;
                #pragma omp atomic
                per_a2_tot2_bsf[a2_off] += l_tot2_bsf;
            }
            if (fabs(row_sum / (double)ny - (double)tk->sigma2_primal) > 1e-6) dual_mism++;

            if (M_real_out) {
                double *dst = M_real_out + (size_t)ti * ny;
                dst[0] = (double)kl_vec[0];
                for (int pi_i = 0; pi_i < n_pairs; pi_i++) {
                    int yp = pair_y[2 * pi_i];
                    int r_a2 = ym_a2[yp];
                    double kv = (double)kl_vec[yp];
                    dst[1 + 2 * pi_i] = s2 * ph_re[r_a2] * kv;
                    dst[1 + 2 * pi_i + 1] = -s2 * ph_im[r_a2] * kv;
                }
            }
            if (T_rows_out) {
                const uint16_t *bk = y1_buck_all + (size_t)a2_off * ny0 * ny0;
                for (int y0i = 0; y0i < ny0; y0i++) {
                    int32_t s_kl = 0;
                    const uint16_t *bky = bk + (size_t)y0i * ny0;
                    for (int y1i = 0; y1i < ny0; y1i++) s_kl += kl_vec[bky[y1i]];
                    double sc = (double)s_kl * inv_ny0;
                    wre[y0i] = ph_re[y0i] * sc;
                    wim[y0i] = ph_im[y0i] * sc;
                }
                const double *ur = U_re_all + (size_t)a2_off * ny0 * ny0;
                const double *ui = U_im_all + (size_t)a2_off * ny0 * ny0;
                double *tdst = T_rows_out + (size_t)ti * ny0;
                for (int si = 0; si < ny0; si++) {
                    const double *urs = ur + (size_t)si * ny0;
                    const double *uis = ui + (size_t)si * ny0;
                    double tr = 0.0, tim_v = 0.0;
                    for (int y0i = 0; y0i < ny0; y0i++) {
                        tr += urs[y0i] * wre[y0i] - uis[y0i] * wim[y0i];
                        tim_v += urs[y0i] * wim[y0i] + uis[y0i] * wre[y0i];
                    }
                    tr *= inv_sny0;
                    tim_v *= inv_sny0;
                    if (fabs(tim_v) > 1e-6) im_mism++;
                    tdst[si] = floor(tr + 0.5);
                }
                if ((int32_t)llround(tdst[0]) != tk->sigma2_primal) t0_mism++;
            }
        }
        free(kl_vec); free(mul_tbl); free(ph_re); free(ph_im); free(wre); free(wim);
    }

    free(ym_a2_all); free(y1_buck_all); free(U_re_all); free(U_im_all);
    if (mism_out) {
        mism_out[0] = kl0_mism; mism_out[1] = dual_mism;
        mism_out[2] = t0_mism;  mism_out[3] = im_mism;
    }
    return 0;
}

static void tred2_tqli_c(int n, double *a_in, double *evals_out, double *evecs_out) {
    double *z = (double*)malloc((size_t)n * n * sizeof(double));
    double *d = (double*)malloc((size_t)n * sizeof(double));
    double *e = (double*)malloc((size_t)n * sizeof(double));
    memcpy(z, a_in, (size_t)n * n * sizeof(double));
    for (int i = n - 1; i > 0; i--) {
        int l = i - 1;
        double h = 0.0, scale = 0.0;
        if (l > 0) {
            for (int k = 0; k <= l; k++) scale += fabs(z[i * n + k]);
            if (scale == 0.0) {
                e[i] = z[i * n + l];
            } else {
                for (int k = 0; k <= l; k++) { z[i * n + k] /= scale; h += z[i * n + k] * z[i * n + k]; }
                double f = z[i * n + l];
                double g = (f >= 0.0) ? -sqrt(h) : sqrt(h);
                e[i] = scale * g;
                h -= f * g;
                z[i * n + l] = f - g;
                f = 0.0;
                for (int j = 0; j <= l; j++) {
                    z[j * n + i] = z[i * n + j] / h;
                    g = 0.0;
                    for (int k = 0; k <= j; k++) g += z[j * n + k] * z[i * n + k];
                    for (int k = j + 1; k <= l; k++) g += z[k * n + j] * z[i * n + k];
                    e[j] = g / h;
                    f += e[j] * z[i * n + j];
                }
                double hh = f / (h + h);
                for (int j = 0; j <= l; j++) {
                    f = z[i * n + j];
                    e[j] = g = e[j] - hh * f;
                    for (int k = 0; k <= j; k++) z[j * n + k] -= f * e[k] + g * z[i * n + k];
                }
            }
        } else {
            e[i] = z[i * n + l];
        }
        d[i] = h;
    }
    d[0] = 0.0; e[0] = 0.0;
    for (int i = 0; i < n; i++) {
        int l = i;
        if (d[i] != 0.0) {
            for (int j = 0; j < l; j++) {
                double g = 0.0;
                for (int k = 0; k < l; k++) g += z[i * n + k] * z[k * n + j];
                for (int k = 0; k < l; k++) z[k * n + j] -= g * z[k * n + i];
            }
        }
        d[i] = z[i * n + i];
        z[i * n + i] = 1.0;
        for (int j = 0; j < l; j++) { z[j * n + i] = 0.0; z[i * n + j] = 0.0; }
    }
    for (int i = 1; i < n; i++) e[i - 1] = e[i];
    e[n - 1] = 0.0;

    for (int l = 0; l < n; l++) {
        int it_cnt = 0;
        while (1) {
            int m = l;
            while (m < n - 1) {
                double dd = fabs(d[m]) + fabs(d[m + 1]);
                if (fabs(e[m]) + dd == dd || fabs(e[m]) <= 1e-14 * (dd > 1.0 ? dd : 1.0)) break;
                m++;
            }
            if (m == l) break;
            if (++it_cnt > 120) break;
            double g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            double r = hypot(g, 1.0);
            g = d[m] - d[l] + e[l] / (g + copysign(r, g));
            double s = 1.0, c = 1.0, p = 0.0;
            int i = m - 1;
            for (; i >= l; i--) {
                double f = s * e[i];
                double b = c * e[i];
                r = hypot(f, g);
                e[i + 1] = r;
                if (r == 0.0) { d[i + 1] -= p; e[m] = 0.0; break; }
                s = f / r; c = g / r;
                g = d[i + 1] - p;
                r = (d[i] - g) * s + 2.0 * c * b;
                p = s * r;
                d[i + 1] = g + p;
                g = c * r - b;
                for (int k = 0; k < n; k++) {
                    f = z[k * n + i + 1];
                    z[k * n + i + 1] = s * z[k * n + i] + c * f;
                    z[k * n + i] = c * z[k * n + i] - s * f;
                }
            }
            if (r == 0.0 && i >= l) continue;
            d[l] -= p; e[l] = g; e[m] = 0.0;
        }
    }
    int *order = (int*)malloc((size_t)n * sizeof(int));
    for (int i = 0; i < n; i++) order[i] = i;
    for (int i = 0; i < n; i++) {
        int best = i;
        for (int j = i + 1; j < n; j++) if (d[order[j]] > d[order[best]]) best = j;
        int tmp = order[i]; order[i] = order[best]; order[best] = tmp;
    }
    for (int i = 0; i < n; i++) {
        double v = d[order[i]];
        evals_out[i] = (v > -1e-9 && v < 0.0) ? 0.0 : v;
        if (evecs_out) for (int r = 0; r < n; r++) evecs_out[i * n + r] = z[r * n + order[i]];
    }
    free(order); free(z); free(d); free(e);
}

EXPORT void q3_analyze_real_matrix(
    const double *M,
    int R,
    int C,
    int M_stride,
    int compute_tr3,
    double *out_stats // [frob2, m4_sum, m6_sum, tr2, tr3, sv1, sv2, diag_row, diag_col, ov_v, ov_u, res1]
) {
    if (R <= 0 || C <= 0) {
        for (int i = 0; i < 12; i++) out_stats[i] = 0.0;
        return;
    }
    double *row_sq = (double*)calloc((size_t)R, sizeof(double));
    double *col_sq = (double*)calloc((size_t)C, sizeof(double));
    double frob2 = 0.0, m4_sum = 0.0, m6_sum = 0.0;
    for (int r = 0; r < R; r++) {
        const double *mr = M + (size_t)r * M_stride;
        double v0 = mr[0];
        double v0_2 = v0 * v0;
        double rs = v0_2;
        col_sq[0] += v0_2;
        m4_sum += v0_2 * v0_2;
        m6_sum += v0_2 * v0_2 * v0_2;
        for (int c = 1; c + 1 < C; c += 2) {
            double a = mr[c], b = mr[c + 1];
            double z2 = 0.5 * (a * a + b * b); // exact |z(r, y)|^2 = |z(r, -y)|^2
            rs += 2.0 * z2;
            col_sq[c] += z2;
            col_sq[c + 1] += z2;
            double z4 = z2 * z2;
            m4_sum += 2.0 * z4;
            m6_sum += 2.0 * z4 * z2;
        }
        row_sq[r] = rs;
        frob2 += rs;
    }
    double diag_row_sum = 0.0;
    for (int r = 0; r < R; r++) diag_row_sum += row_sq[r] * row_sq[r];
    double diag_col_sum = col_sq[0] * col_sq[0];
    for (int c = 1; c + 1 < C; c += 2) {
        double cs = col_sq[c]; // equals col_sq[c+1], representing y and -y separately
        diag_col_sum += 2.0 * cs * cs;
    }

    int use_row_gram = (R <= C) ? 1 : 0;
    int sz = use_row_gram ? R : C;
    double *A = (double*)calloc((size_t)sz * sz, sizeof(double));
    if (use_row_gram) {
        #pragma omp parallel for schedule(dynamic, 16)
        for (int i = 0; i < R; i++) {
            const double *mi = M + (size_t)i * M_stride;
            for (int j = i; j < R; j++) {
                const double *mj = M + (size_t)j * M_stride;
                double s = 0.0;
                #pragma omp simd reduction(+:s)
                for (int c = 0; c < C; c++) s += mi[c] * mj[c];
                A[(size_t)i * sz + j] = s;
            }
        }
    } else {
        #pragma omp parallel for schedule(dynamic, 16)
        for (int i = 0; i < C; i++) {
            for (int j = i; j < C; j++) {
                double s = 0.0;
                for (int r = 0; r < R; r++) {
                    const double *mr = M + (size_t)r * M_stride;
                    s += mr[i] * mr[j];
                }
                A[(size_t)i * sz + j] = s;
            }
        }
    }
    for (int i = 0; i < sz; i++)
        for (int j = i + 1; j < sz; j++)
            A[(size_t)j * sz + i] = A[(size_t)i * sz + j];

    double tr2 = 0.0;
    #pragma omp parallel for schedule(static) reduction(+:tr2)
    for (int i = 0; i < sz; i++) {
        const double *ri = A + (size_t)i * sz;
        double s = 0.0;
        #pragma omp simd reduction(+:s)
        for (int j = 0; j < sz; j++) s += ri[j] * ri[j];
        tr2 += s;
    }

    double tr3 = 0.0;
    if (compute_tr3) {
        const int BS = 64;
        double diag_3 = 0.0;
        #pragma omp parallel for schedule(static) reduction(+:diag_3)
        for (int i = 0; i < sz; i++) {
            const double *ri = A + (size_t)i * sz;
            double s = 0.0;
            #pragma omp simd reduction(+:s)
            for (int k = 0; k < sz; k++) s += ri[k] * ri[k];
            diag_3 += ri[i] * s;
        }
        double sum_off = 0.0;
        #pragma omp parallel reduction(+:sum_off)
        {
            double *blk = (double*)malloc((size_t)BS * BS * sizeof(double));
            #pragma omp for schedule(dynamic, 1)
            for (int ii = 0; ii < sz; ii += BS) {
                int ie = (ii + BS < sz) ? (ii + BS) : sz;
                for (int jj = ii; jj < sz; jj += BS) {
                    int je = (jj + BS < sz) ? (jj + BS) : sz;
                    memset(blk, 0, (size_t)BS * BS * sizeof(double));
                    for (int kk = 0; kk < sz; kk += BS) {
                        int ke = (kk + BS < sz) ? (kk + BS) : sz;
                        for (int i = ii; i < ie; i++) {
                            const double * restrict ri = A + (size_t)i * sz;
                            double * restrict bi = blk + (size_t)(i - ii) * BS;
                            for (int j = jj; j < je; j++) {
                                const double * restrict rj = A + (size_t)j * sz;
                                double s = 0.0;
                                #pragma omp simd reduction(+:s)
                                for (int k = kk; k < ke; k++) s += ri[k] * rj[k];
                                bi[j - jj] += s;
                            }
                        }
                    }
                    double ls = 0.0;
                    for (int i = ii; i < ie; i++) {
                        const double *ri = A + (size_t)i * sz;
                        const double *bi = blk + (size_t)(i - ii) * BS;
                        int j0 = (ii == jj) ? (i + 1) : jj;
                        for (int j = j0; j < je; j++) ls += ri[j] * bi[j - jj];
                    }
                    sum_off += ls;
                }
            }
            free(blk);
        }
        tr3 = diag_3 + 2.0 * sum_off;
    }

    double lam1 = 0.0, lam2 = 0.0, res1 = 0.0;
    double *top_vec = (double*)calloc((size_t)sz, sizeof(double));
    if (sz <= 100) {
        double *evals = (double*)malloc((size_t)sz * sizeof(double));
        double *evecs = (double*)malloc((size_t)sz * sz * sizeof(double));
        tred2_tqli_c(sz, A, evals, evecs);
        lam1 = evals[0];
        lam2 = (sz > 1) ? evals[1] : 0.0;
        memcpy(top_vec, evecs, (size_t)sz * sizeof(double));
        free(evals); free(evecs);
    } else {
        int ks = (140 < sz) ? 140 : sz;
        double *Q = (double*)malloc((size_t)ks * sz * sizeof(double));
        double *alphas = (double*)calloc((size_t)ks, sizeof(double));
        double *betas = (double*)calloc((size_t)ks, sizeof(double));
        double *z = (double*)malloc((size_t)sz * sizeof(double));

        uint64_t rng = 20261214ULL;
        double nrm2 = 0.0;
        for (int i = 0; i < sz; i++) {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            double u1 = ((rng >> 11) + 0.5) * (1.0 / 9007199254740992.0);
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            double u2 = ((rng >> 11) + 0.5) * (1.0 / 9007199254740992.0);
            double gval = sqrt(-2.0 * log(u1)) * cos(6.28318530717958647692 * u2);
            Q[i] = gval; nrm2 += gval * gval;
        }
        double inv_n = 1.0 / sqrt(nrm2);
        for (int i = 0; i < sz; i++) Q[i] *= inv_n;

        int mk = 0;
        for (int k = 0; k < ks; k++) {
            const double *qk = Q + (size_t)k * sz;
            #pragma omp parallel for schedule(static)
            for (int i = 0; i < sz; i++) {
                const double *ri = A + (size_t)i * sz;
                double s = 0.0;
                #pragma omp simd reduction(+:s)
                for (int j = 0; j < sz; j++) s += ri[j] * qk[j];
                z[i] = s;
            }
            double ak = 0.0;
            for (int i = 0; i < sz; i++) ak += qk[i] * z[i];
            alphas[k] = ak; mk = k + 1;
            for (int pass = 0; pass < 2; pass++) {
                for (int j = 0; j <= k; j++) {
                    const double *qj = Q + (size_t)j * sz;
                    double proj = 0.0;
                    #pragma omp simd reduction(+:proj)
                    for (int i = 0; i < sz; i++) proj += qj[i] * z[i];
                    if (proj != 0.0) {
                        #pragma omp simd
                        for (int i = 0; i < sz; i++) z[i] -= proj * qj[i];
                    }
                }
            }
            double bn2 = 0.0;
            for (int i = 0; i < sz; i++) bn2 += z[i] * z[i];
            double b = sqrt(bn2);
            if (k + 1 < ks) {
                if (b < 1e-12) break;
                betas[k] = b;
                double ib = 1.0 / b;
                double *qn = Q + (size_t)(k + 1) * sz;
                for (int i = 0; i < sz; i++) qn[i] = z[i] * ib;
            }
        }
        double *T = (double*)calloc((size_t)mk * mk, sizeof(double));
        for (int i = 0; i < mk; i++) {
            T[i * mk + i] = alphas[i];
            if (i + 1 < mk) T[i * mk + i + 1] = T[(i + 1) * mk + i] = betas[i];
        }
        double *tevals = (double*)malloc((size_t)mk * sizeof(double));
        double *tevecs = (double*)malloc((size_t)mk * mk * sizeof(double));
        tred2_tqli_c(mk, T, tevals, tevecs);
        lam1 = tevals[0]; lam2 = (mk > 1) ? tevals[1] : 0.0;
        for (int k = 0; k < mk; k++) {
            double c = tevecs[k];
            const double *qk = Q + (size_t)k * sz;
            for (int i = 0; i < sz; i++) top_vec[i] += c * qk[i];
        }
        double tn2 = 0.0;
        for (int i = 0; i < sz; i++) tn2 += top_vec[i] * top_vec[i];
        double itn = 1.0 / sqrt(tn2);
        for (int i = 0; i < sz; i++) top_vec[i] *= itn;
        double rn2 = 0.0;
        #pragma omp parallel for schedule(static) reduction(+:rn2)
        for (int i = 0; i < sz; i++) {
            const double *ri = A + (size_t)i * sz;
            double s = 0.0;
            for (int j = 0; j < sz; j++) s += ri[j] * top_vec[j];
            double d = s - lam1 * top_vec[i];
            rn2 += d * d;
        }
        res1 = (lam1 > 0.0) ? (sqrt(rn2) / lam1) : 0.0;
        free(Q); free(alphas); free(betas); free(z); free(T); free(tevals); free(tevecs);
    }

    double sv1 = sqrt(lam1 > 0.0 ? lam1 : 0.0);
    double sv2 = sqrt(lam2 > 0.0 ? lam2 : 0.0);
    double *u1 = (double*)calloc((size_t)R, sizeof(double));
    double *v1 = (double*)calloc((size_t)C, sizeof(double));
    if (use_row_gram) {
        memcpy(u1, top_vec, (size_t)R * sizeof(double));
        if (sv1 > 1e-12) {
            for (int c = 0; c < C; c++) {
                double s = 0.0;
                for (int r = 0; r < R; r++) s += M[(size_t)r * M_stride + c] * u1[r];
                v1[c] = s / sv1;
            }
        }
    } else {
        memcpy(v1, top_vec, (size_t)C * sizeof(double));
        if (sv1 > 1e-12) {
            for (int r = 0; r < R; r++) {
                const double *mr = M + (size_t)r * M_stride;
                double s = 0.0;
                for (int c = 0; c < C; c++) s += mr[c] * v1[c];
                u1[r] = s / sv1;
            }
        }
    }
    double ov_u = 0.0;
    for (int r = 0; r < R; r++) ov_u += u1[r];
    ov_u = fabs(ov_u) / sqrt((double)R);
    double ov_v_raw = v1[0];
    double s2 = sqrt(2.0);
    for (int c = 1; c < C; c += 2) ov_v_raw += s2 * v1[c];
    double ov_v = fabs(ov_v_raw) / sqrt((double)C);

    out_stats[0] = frob2;
    out_stats[1] = m4_sum;
    out_stats[2] = m6_sum;
    out_stats[3] = tr2;
    out_stats[4] = tr3;
    out_stats[5] = sv1;
    out_stats[6] = sv2;
    out_stats[7] = diag_row_sum / (tr2 > 0.0 ? tr2 : 1.0);
    out_stats[8] = diag_col_sum / (tr2 > 0.0 ? tr2 : 1.0);
    out_stats[9] = ov_v;
    out_stats[10] = ov_u;
    out_stats[11] = res1;

    free(row_sq); free(col_sq); free(A); free(top_vec); free(u1); free(v1);
}
"""


_DLL_CACHE: dict[str, Any] = {}
_TMP_DIRS: list[Path] = []


def _cleanup_tmp() -> None:
    for d in _TMP_DIRS:
        shutil.rmtree(d, ignore_errors=True)


atexit.register(_cleanup_tmp)


class CopPairInfoStruct(ctypes.Structure):
    _fields_ = [
        ("a2_idx", ctypes.c_int32),
        ("a1_idx", ctypes.c_int32),
        ("G_sw", ctypes.c_uint64),
        ("dmax", ctypes.c_int),
        ("omega", ctypes.c_int),
        ("mu_g", ctypes.c_int),
        ("cat", ctypes.c_int),
        ("is_p1p2r", ctypes.c_int),
        ("d_min", ctypes.c_int),
        ("d_max", ctypes.c_int),
        ("in_58", ctypes.c_int),
        ("d1_idx", ctypes.c_int32),
        ("d2_idx", ctypes.c_int32),
        ("sigma2_primal", ctypes.c_int32),
        ("sigma2_evil", ctypes.c_int32),
        ("sigma2_hT", ctypes.c_int32),
        ("sigma2_evil_hT", ctypes.c_int32),
        ("n_facs", ctypes.c_int),
        ("fac_degs", ctypes.c_int32 * 12),
        ("fac_pids", ctypes.c_int32 * 12),
    ]


def get_c_accel() -> ctypes.CDLL:
    if "lib" in _DLL_CACHE:
        return _DLL_CACHE["lib"]
    gcc = shutil.which("gcc")
    if not gcc:
        raise RuntimeError("gcc not found in PATH; MinGW gcc with OpenMP is required.")
    tmp_dir = Path(tempfile.mkdtemp(prefix="exp31_c_"))
    _TMP_DIRS.append(tmp_dir)
    c_path = tmp_dir / "exp31_accel.c"
    ext = ".dll" if os.name == "nt" else ".so"
    lib_path = tmp_dir / f"exp31_accel{ext}"
    c_path.write_text(C_ACCEL_SOURCE, encoding="utf-8", newline="\n")
    cmd = [gcc, "-O3", "-fopenmp", "-march=native", "-shared", str(c_path), "-o", str(lib_path), "-lm"]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"gcc compile failed:\n{res.stderr}\n{res.stdout}")
    if os.name == "nt" and hasattr(os, "add_dll_directory"):
        _DLL_CACHE["h1"] = os.add_dll_directory(str(Path(gcc).parent))
        _DLL_CACHE["h2"] = os.add_dll_directory(str(tmp_dir))
    lib = ctypes.CDLL(str(lib_path))

    dp = ctypes.POINTER(ctypes.c_double)
    ip = ctypes.POINTER(ctypes.c_int32)
    cp = ctypes.POINTER(CopPairInfoStruct)

    lib.q3_init.argtypes = [ctypes.c_int]
    lib.q3_init.restype = ctypes.c_int
    lib.q3_get_mu.argtypes = [ctypes.c_int32]
    lib.q3_get_mu.restype = ctypes.c_int
    lib.q3_get_prime_idx.argtypes = [ctypes.c_int]
    lib.q3_get_prime_idx.restype = ctypes.c_int
    lib.q3_get_prime_deg.argtypes = [ctypes.c_int]
    lib.q3_get_prime_deg.restype = ctypes.c_int
    lib.q3_get_pid_for_poly.argtypes = [ctypes.c_int32]
    lib.q3_get_pid_for_poly.restype = ctypes.c_int
    lib.q3_prepare_ym_cache.argtypes = [ctypes.c_int]
    lib.q3_prepare_ym_cache.restype = None
    lib.q3_scan_all_pairs.argtypes = [ctypes.c_int, cp, ctypes.c_int]
    lib.q3_scan_all_pairs.restype = ctypes.c_int
    lib.q3_build_pieceB_full.argtypes = [
        ctypes.c_int, cp, ctypes.c_int, ip, ctypes.c_int, ip,
        dp, dp, dp, dp, dp, dp, dp, dp, dp, dp, dp, dp, ip,
    ]
    lib.q3_build_pieceB_full.restype = ctypes.c_int
    lib.q3_analyze_real_matrix.argtypes = [dp, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, dp]
    lib.q3_analyze_real_matrix.restype = None

    _DLL_CACHE["lib"] = lib
    return lib


def make_y_pairs_for_m(m: int) -> tuple[list[int], list[int], list[int]]:
    """
    Order {y, -y} pairs for deg y < 2m so ALL deg y < m pairs come FIRST!
    Thus columns 0 .. 3^m - 1 of M_real match the 3^m-col deg y < m submatrix.
    """
    ny = 3 ** (2 * m)
    ny0 = 3 ** m
    neg_idx = [0] * ny
    for yi in range(ny):
        p = itop(yi)
        neg_idx[yi] = ptoi(tuple((3 - c) % 3 for c in p))
    seen = [False] * ny
    seen[0] = True
    pairs: list[int] = []
    for yi in range(1, ny0):
        if seen[yi]:
            continue
        yn = neg_idx[yi]
        assert yn < ny0 and yn != yi
        seen[yi] = seen[yn] = True
        pairs.extend([yi, yn])
    n_pairs_lo = len(pairs) // 2
    assert 1 + 2 * n_pairs_lo == ny0
    for yi in range(ny0, ny):
        if seen[yi]:
            continue
        yn = neg_idx[yi]
        assert yn >= ny0 and yn != yi
        seen[yi] = seen[yn] = True
        pairs.extend([yi, yn])
    n_pairs = len(pairs) // 2
    assert 1 + 2 * n_pairs == ny
    return pairs, neg_idx, [n_pairs_lo, n_pairs]


def c_analyze_real(M_buf: Any, R: int, C: int, stride: int, compute_tr3: bool) -> dict[str, Any]:
    lib = get_c_accel()
    stats = (ctypes.c_double * 12)()
    lib.q3_analyze_real_matrix(M_buf, R, C, stride, 1 if compute_tr3 else 0, stats)
    frob2, m4_sum, m6_sum, tr2, tr3, sv1, sv2, d_row, d_col, ov_v, ov_u, res1 = [stats[i] for i in range(12)]
    sig2 = frob2 / (R * C) if (R * C) > 0 else 0.0
    mm4 = m4_sum / (R * C) if (R * C) > 0 else 0.0
    mm6 = m6_sum / (R * C) if (R * C) > 0 else 0.0
    mp = math.sqrt(sig2) * (math.sqrt(R) + math.sqrt(C))
    t2mp = mp_tr2(sig2, mm4, R, C)
    t3mp = mp_tr3(sig2, mm4, mm6, R, C)
    return {
        "R": R, "C": C, "frob2": frob2, "tr2": tr2, "tr3": tr3, "sv1": sv1, "sv2": sv2,
        "mp": mp, "sv1_mp": sv1 / mp if mp > 0 else 0.0,
        "tr2_mp": t2mp, "tr2_over_mp": tr2 / t2mp if t2mp > 0 else 0.0,
        "tr3_mp": t3mp, "tr3_over_mp": tr3 / t3mp if (compute_tr3 and t3mp > 0) else 0.0,
        "diag_row": d_row, "diag_col": d_col, "ov_v": ov_v, "ov_u": ov_u, "res1": res1,
    }


def extract_submatrix_and_analyze(
    M_full: Any, stride: int, row_indices: list[int], C_cols: int, compute_tr3: bool
) -> dict[str, Any]:
    R_sub = len(row_indices)
    if R_sub == 0:
        return {"R": 0, "C": C_cols, "sv1": 0.0, "sv1_mp": 0.0, "tr2_over_mp": 0.0,
                "tr3_over_mp": 0.0, "diag_row": 0.0, "diag_col": 0.0, "ov_v": 0.0, "frob2": 0.0, "tr2": 0.0, "tr3": 0.0}
    sub_buf = (ctypes.c_double * (R_sub * C_cols))()
    row_bytes = C_cols * ctypes.sizeof(ctypes.c_double)
    base_addr = ctypes.addressof(M_full)
    dst_addr = ctypes.addressof(sub_buf)
    d_sz = ctypes.sizeof(ctypes.c_double)
    for idx_s, r_orig in enumerate(row_indices):
        ctypes.memmove(dst_addr + idx_s * row_bytes, base_addr + r_orig * stride * d_sz, row_bytes)
    return c_analyze_real(sub_buf, R_sub, C_cols, C_cols, compute_tr3)


# ---------------------------------------------------------------------------
# Section 1: Part 0 -- Exact Linear-Lattice Bijection & Quotient Factor Audit
# ---------------------------------------------------------------------------

def run_part0_lattice_and_factor_audit(lib: ctypes.CDLL) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 116)
    print("[PART 0] Exact Frobenius Cube-Root Linear-Lattice Bijection, Minkowski Basis, & Quotient Checks (m = 2, 3, 4)")
    print("=" * 116)

    n_primes_c = lib.q3_init(14)
    print(f"  [0A] Compiled C/OpenMP SWAR accelerator & initialized FastF3Sieve(14), Kl_2 cache ({n_primes_c} primes deg<=8).")

    # Reference cross-check of C mu and DDF against Python on m=2, 3
    m_data: dict[int, dict[str, Any]] = {}
    all_checks = 0
    frob_alpha_cache: dict[tuple[int, ...], Poly] = {}

    def get_alpha_d1(facs_idx: list[int], D1: Poly) -> Poly:
        key = tuple(sorted(facs_idx))
        if key in frob_alpha_cache:
            return frob_alpha_cache[key]
        fac_polys = [itop(fi) for fi in facs_idx]
        alpha = frob_cuberoot_crt(fac_polys, D1)
        # Verify alpha^3 === T (mod D1)
        assert poly_mod(poly_cube(alpha), D1) == poly_mod((0, 1), D1)
        frob_alpha_cache[key] = alpha
        return alpha

    for m in (2, 3, 4):
        ny0 = 3 ** m
        nA1 = 3 ** (m + 1)
        max_cop = 2 * (3 ** (2 * m))
        arr = (CopPairInfoStruct * max_cop)()
        cnt = lib.q3_scan_all_pairs(m, arr, 1)
        assert cnt == max_cop
        lib.q3_prepare_ym_cache(m)

        # Cross-check sample DDF and mu on m=2,3
        if m <= 3:
            for ti in range(0, cnt, 1 if m == 2 else 7):
                tk = arr[ti]
                G = itop(0)  # reconstruct G = T A2^3 - A1^3 in Python
                A2 = itop(tk.a2_idx)
                A1 = itop(tk.a1_idx)
                G_py = poly_sub((0,) + poly_cube(A2), poly_cube(A1))
                facs_py = ddf_factor_sqf(G_py)
                degs_c = sorted(tk.fac_degs[: tk.n_facs])
                assert degs_c == [len(p) - 1 for p in facs_py]
                assert tk.mu_g == (-1 if len(facs_py) % 2 else 1)
                all_checks += 1

        # Partition coprime pairs and verify Frobenius cube-root lattice A_1 === alpha_{D1} A_2 (mod D_1)
        pb_indices: list[int] = []
        d1_to_cop_pairs: dict[int, list[tuple[int, Poly, Poly, Poly]]] = defaultdict(list)
        # Also test ALL divisors D_1 of Piece B pairs on m=2,3 across d_1 = 1..2m!
        div_by_d1_all: dict[int, set[tuple[int, int, int]]] = defaultdict(set)
        cat_counts = Counter()
        p1p2r_cnt = 0
        pb58_cnt = 0
        p1p2r_58_cnt = 0
        mink_by_d1: dict[int, tuple[tuple[Poly, Poly], tuple[Poly, Poly], int, int, Poly]] = {}

        for ti in range(cnt):
            tk = arr[ti]
            cat_counts[tk.cat] += 1
            if tk.cat != 2:
                continue
            pb_indices.append(ti)
            if tk.is_p1p2r:
                p1p2r_cnt += 1
            if tk.in_58:
                pb58_cnt += 1
                if tk.is_p1p2r:
                    p1p2r_58_cnt += 1

            A2 = itop(tk.a2_idx)
            A1 = itop(tk.a1_idx)
            G = poly_sub((0,) + poly_cube(A2), poly_cube(A1))

            # Canonical balanced split D1 (d_min <= 1.5m), D2 (d_max <= 2m)
            fac_p_idxs = [lib.q3_get_prime_idx(tk.fac_pids[fi]) for fi in range(tk.n_facs)]
            assert all(x > 0 for x in fac_p_idxs)
            fac_polys = [itop(x) for x in fac_p_idxs]
            # Verify both D1 and D2!
            D1_p = itop(tk.d1_idx)
            D2_p = itop(tk.d2_idx)
            assert poly_mul(D1_p, D2_p) == G
            # Extract prime factors dividing D1_p and D2_p
            f1_idxs = [x for x, fp in zip(fac_p_idxs, fac_polys) if not poly_mod(D1_p, fp)]
            f2_idxs = [x for x, fp in zip(fac_p_idxs, fac_polys) if not poly_mod(D2_p, fp)]

            for dp_poly, fp_idxs in ((D1_p, f1_idxs), (D2_p, f2_idxs)):
                alpha = get_alpha_d1(fp_idxs, dp_poly)
                assert poly_mod(poly_sub(A1, poly_mul(alpha, A2)), dp_poly) == ()
                all_checks += 1
                dp_idx = ptoi(dp_poly)
                d1_to_cop_pairs[dp_idx].append((ti, A1, A2, dp_poly))
                if dp_idx not in mink_by_d1:
                    b1, b2, mu1, mu2 = minkowski_reduce_f3(alpha, dp_poly)
                    assert mu1 + mu2 == len(dp_poly) - 1
                    assert mu2 <= m, f"Unexpected mu2={mu2} > m={m} for occurring D1={poly_str(dp_poly)}"
                    det_p = poly_sub(poly_mul(b1[0], b2[1]), poly_mul(b2[0], b1[1]))
                    assert poly_monic(det_p) == dp_poly
                    mink_by_d1[dp_idx] = (b1, b2, mu1, mu2, alpha)
                    all_checks += 2

            # On m=2, 3, also record ALL squarefree divisors D_1 | G of deg 1..2m for d_1/m curve!
            if m <= 3:
                nf = tk.n_facs
                for mask in range(1, (1 << nf) - 1):
                    d_sub = (1,)
                    sub_idxs: list[int] = []
                    for fi in range(nf):
                        if (mask >> fi) & 1:
                            d_sub = poly_mul(d_sub, fac_polys[fi])
                            sub_idxs.append(fac_p_idxs[fi])
                    deg_sub = len(d_sub) - 1
                    if 1 <= deg_sub <= 2 * m:
                        alpha_s = get_alpha_d1(sub_idxs, d_sub)
                        assert poly_mod(poly_sub(A1, poly_mul(alpha_s, A2)), d_sub) == ()
                        ds_idx = ptoi(d_sub)
                        div_by_d1_all[deg_sub].add((ds_idx, tk.a1_idx, tk.a2_idx))
                        if ds_idx not in mink_by_d1:
                            b1, b2, mu1, mu2 = minkowski_reduce_f3(alpha_s, d_sub)
                            assert mu1 + mu2 == deg_sub and mu2 <= m
                            mink_by_d1[ds_idx] = (b1, b2, mu1, mu2, alpha_s)

        # Verify exact Minkowski lattice box count == 3^{2m+2-d1}, monic count == 3^{2m+1-d1},
        # and Characteristic-3 quotient D_2(p_1, p_2) = p_1^3 Q_1 + p_2^3 Q_2!
        lat_verif_cnt = 0
        q_poly_mism = 0
        d1_sample_list = list(mink_by_d1.keys()) if m <= 3 else list(mink_by_d1.keys())[:250]
        for dp_idx in d1_sample_list:
            D1_p = itop(dp_idx)
            d1_deg = len(D1_p) - 1
            b1, b2, mu1, mu2, alpha = mink_by_d1[dp_idx]
            (u1, v1), (u2, v2) = b1, b2
            Q1, r1 = poly_divmod(poly_sub((0,) + poly_cube(v1), poly_cube(u1)), D1_p)
            Q2, r2 = poly_divmod(poly_sub((0,) + poly_cube(v2), poly_cube(u2)), D1_p)
            assert not r1 and not r2
            deg_p1 = m - mu1
            deg_p2 = m - mu2
            assert deg_p1 >= 0 and deg_p2 >= 0
            n_p1 = 3 ** (deg_p1 + 1)
            n_p2 = 3 ** (deg_p2 + 1)
            assert n_p1 * n_p2 == 3 ** (2 * m + 2 - d1_deg)
            monic_cnt = 0
            cop_cnt = 0
            box_seen = set()
            for i1 in range(n_p1):
                p1 = itop(i1)
                p1_3 = poly_cube(p1)
                p1u1 = poly_mul(p1, u1)
                p1v1 = poly_mul(p1, v1)
                for i2 in range(n_p2):
                    p2 = itop(i2)
                    A1 = poly_add(p1u1, poly_mul(p2, u2))
                    A2 = poly_add(p1v1, poly_mul(p2, v2))
                    assert len(A1) - 1 <= m and len(A2) - 1 <= m
                    assert poly_mod(poly_sub(A1, poly_mul(alpha, A2)), D1_p) == ()
                    box_seen.add((A1, A2))
                    if len(A2) - 1 == m and A2[-1] == 1:
                        monic_cnt += 1
                        G_lat = poly_sub((0,) + poly_cube(A2), poly_cube(A1))
                        D2_dir, rem_g = poly_divmod(G_lat, D1_p)
                        D2_lin = poly_add(poly_mul(p1_3, Q1), poly_mul(poly_cube(p2), Q2))
                        if rem_g or D2_dir != D2_lin:
                            q_poly_mism += 1
                        if poly_gcd(A1, A2) == (1,):
                            cop_cnt += 1
            assert len(box_seen) == 3 ** (2 * m + 2 - d1_deg)
            assert monic_cnt == 3 ** (2 * m + 1 - d1_deg)
            assert q_poly_mism == 0
            lat_verif_cnt += 1
            all_checks += 4

        # Build Piece B real matrix M_real, T_rows, and Red-Team fake per-A2 stats in C/OpenMP!
        n_pb = len(pb_indices)
        ny = 3 ** (2 * m)
        pb_tasks = (CopPairInfoStruct * n_pb)()
        for idx_p, orig_ti in enumerate(pb_indices):
            pb_tasks[idx_p] = arr[orig_ti]
        pair_y, neg_y_idx, pair_splits = make_y_pairs_for_m(m)
        c_pair_y = (ctypes.c_int32 * len(pair_y))(*pair_y)

        # Surrogate primes deg 1..2m for Balanced_Semiprime_Fake (first prime of each deg)
        surr_pids_arr = (ctypes.c_int32 * (2 * m + 1))(*([-1] * (2 * m + 1)))
        for ds in range(1, 2 * m + 1):
            lo_s, hi_s = 3 ** ds, 2 * (3 ** ds)
            for p_cand in range(lo_s, hi_s):
                pid_c = lib.q3_get_pid_for_poly(p_cand)
                if pid_c >= 0:
                    surr_pids_arr[ds] = pid_c
                    break
            assert surr_pids_arr[ds] >= 0

        M_real_pb = (ctypes.c_double * (n_pb * ny))()
        T_rows_pb = (ctypes.c_double * (n_pb * ny0))()
        cs_true_re = (ctypes.c_double * (ny0 * ny))()
        cs_true_im = (ctypes.c_double * (ny0 * ny))()
        cs_cl_re = (ctypes.c_double * (ny0 * ny))()
        cs_cl_im = (ctypes.c_double * (ny0 * ny))()
        cs_bsf_re = (ctypes.c_double * (ny0 * ny))()
        cs_bsf_im = (ctypes.c_double * (ny0 * ny))()
        im2_cl = (ctypes.c_double * ny0)()
        tot2_cl = (ctypes.c_double * ny0)()
        im2_bsf = (ctypes.c_double * ny0)()
        tot2_bsf = (ctypes.c_double * ny0)()
        mism = (ctypes.c_int32 * 4)()

        t_b = time.perf_counter()
        lib.q3_build_pieceB_full(
            m, pb_tasks, n_pb, c_pair_y, pair_splits[1], surr_pids_arr,
            M_real_pb, T_rows_pb,
            cs_true_re, cs_true_im, cs_cl_re, cs_cl_im, cs_bsf_re, cs_bsf_im,
            im2_cl, tot2_cl, im2_bsf, tot2_bsf, mism
        )
        assert mism[0] == 0 and mism[1] == 0 and mism[2] == 0 and mism[3] == 0, f"C mismatches: {list(mism)}"
        all_checks += 4 * n_pb

        # Pure-Python Kl_2(y^2; D1 D2) == K_{D1}(y D2^{-1}) K_{D2}(y D1^{-1}) & M_cpx vs M_real check on m=2!
        if m == 2:
            y_polys_2 = [itop(yi) for yi in range(ny)]
            pair_y_2 = pair_y
            n_pairs_2 = pair_splits[1]
            inv_s2 = 1.0 / math.sqrt(2.0)
            M_cpx_m2: list[list[complex]] = [[0j] * ny for _ in range(n_pb)]
            for idx_p in range(n_pb):
                base = idx_p * ny
                M_cpx_m2[idx_p][0] = complex(M_real_pb[base], 0.0)
                for pi_i in range(n_pairs_2):
                    yp_i, ym_i = pair_y_2[2 * pi_i], pair_y_2[2 * pi_i + 1]
                    vr = M_real_pb[base + 1 + 2 * pi_i] * inv_s2
                    vi = -M_real_pb[base + 1 + 2 * pi_i + 1] * inv_s2
                    M_cpx_m2[idx_p][yp_i] = complex(vr, vi)
                    M_cpx_m2[idx_p][ym_i] = complex(vr, -vi)
                tk = pb_tasks[idx_p]
                A2, A1 = itop(tk.a2_idx), itop(tk.a1_idx)
                G = poly_sub((0,) + poly_cube(A2), poly_cube(A1))
                D1, D2 = itop(tk.d1_idx), itop(tk.d2_idx)
                D2_inv, D1_inv = poly_inv_mod(D2, D1), poly_inv_mod(D1, D2)
                Q_A2 = poly_inv_mod(A1, A2)
                assert D2_inv is not None and D1_inv is not None and Q_A2 is not None
                for yi in range(0, ny, 1 if idx_p < 10 else 3):
                    yp = y_polys_2[yi]
                    k1 = kl_direct_sqf_poly(poly_mul(yp, D2_inv), D1)
                    k2 = kl_direct_sqf_poly(poly_mul(yp, D1_inv), D2)
                    k_dir = k1 * k2
                    if idx_p < 6 and yi in (0, 1, 17):
                        assert k_dir == kl_direct_sqf_poly(yp, G)
                    ph = W3 ** res_inf_coeff(poly_mul(yp, Q_A2), A2)
                    assert abs(M_cpx_m2[idx_p][yi] - ph * k_dir) < 1e-9
                assert abs(sum(x.real for x in M_cpx_m2[idx_p]) / ny - tk.sigma2_primal) < 1e-9
            st_cpx = analyze_cpx_small_matrix(M_cpx_m2, ny)
            st_real = c_analyze_real(M_real_pb, n_pb, ny, ny, False)
            assert abs(st_cpx["sv1"] - st_real["sv1"]) / max(1.0, st_real["sv1"]) < 1e-11
            assert abs(st_cpx["tr2"] - st_real["tr2"]) / max(1.0, st_real["tr2"]) < 1e-11
            assert abs(st_cpx["tr2_mp"] - st_real["tr2_over_mp"]) < 1e-9
            all_checks += n_pb * ny

        print(f"  [0B m={m}] Cop={cnt:5d} (A={cat_counts[1]:4d}, B={n_pb:4d} [5/8={pb58_cnt:4d} ({pb58_cnt/n_pb:.1%}), "
              f"P1P2R={p1p2r_cnt:4d} ({p1p2r_cnt/cnt:.2%}, 5/8={p1p2r_58_cnt/max(1,p1p2r_cnt):.1%})], S={cat_counts[3]:3d}) | "
              f"LatChecks={lat_verif_cnt} (0 mism, mu2<=m: 100%) | C_build={time.perf_counter()-t_b:.2f}s")

        m_data[m] = {
            "m": m, "n": 3 * m + 2, "ny0": ny0, "ny": ny, "nA1": nA1, "cnt": cnt,
            "all_pairs": arr, "pb_indices": pb_indices, "pb_tasks": pb_tasks, "n_pb": n_pb,
            "pair_y": pair_y, "neg_y_idx": neg_y_idx, "pair_splits": pair_splits,
            "M_real_pb": M_real_pb, "T_rows_pb": T_rows_pb,
            "cs_true_re": cs_true_re, "cs_true_im": cs_true_im,
            "cs_cl_re": cs_cl_re, "cs_cl_im": cs_cl_im,
            "cs_bsf_re": cs_bsf_re, "cs_bsf_im": cs_bsf_im,
            "im2_cl": im2_cl, "tot2_cl": tot2_cl, "im2_bsf": im2_bsf, "tot2_bsf": tot2_bsf,
            "mink_by_d1": mink_by_d1, "d1_to_cop_pairs": d1_to_cop_pairs,
            "div_by_d1_all": div_by_d1_all,
        }

    print(f"  Part 0 completed cleanly: {all_checks} exact checks, 0 mismatches ({time.perf_counter() - t0:.2f}s).\n")
    return m_data


# ---------------------------------------------------------------------------
# Section 2: Part 1 -- Step-6 Fraction Exponent Audit (A), (B), (C)
# ---------------------------------------------------------------------------

def run_part1_step6_and_mechanisms(lib: ctypes.CDLL, m_data: dict[int, dict[str, Any]]) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 116)
    print("[PART 1] Step-6 Exact Fraction Exponent Audit & Empirical Lattice Dispersion (A), (B), (C)")
    print("=" * 116)

    # -----------------------------------------------------------------------
    # 1A: Direct D_1-Lattice Dispersion -- Exact Fraction Exponents & Stall Points
    # -----------------------------------------------------------------------
    print("\n  [1A] Step-6 Exact Fraction Exponent Table for Direct D_1-Lattice Dispersion (beta = d_1 / m in [1, 2]):")
    print("       Benchmarks (in powers of 3^m): Trivial = 3, Weil-triv = 7/2, Target (3^{n/6}) = 5/2.")
    print("       Ambient X = 3^{3m}, Lattice |Lambda_{D1}| ~ 3^{(2-beta)m} (X^{-1/3} sparsity penalty vs dense 3^{(3-beta)m}).")
    betas = [
        ("1", Fraction(1, 1)),
        ("9/8 (3/8 degG)", Fraction(9, 8)),
        ("6/5", Fraction(6, 5)),
        ("5/4", Fraction(5, 4)),
        ("4/3 (sqrt|D1|)", Fraction(4, 3)),
        ("3/2 (1/2 degG)", Fraction(3, 2)),
        ("5/3", Fraction(5, 3)),
        ("15/8 (5/8 degG)", Fraction(15, 8)),
        ("2 (2/3 degG)", Fraction(2, 1)),
    ]

    # Exact Fraction identities & crossovers
    assert Fraction(5, 2) + Fraction(1, 2) == Fraction(3, 1)  # CS-(A1) diag hits 3 at beta=1
    assert Fraction(2, 1) - Fraction(4, 3) == Fraction(4, 3) / 2  # |Lambda| == sqrt(|D1|) at beta=4/3
    assert Fraction(2, 1) * Fraction(4, 3) - Fraction(2, 1) == Fraction(2, 1) - Fraction(4, 3)  # 1D dual == primal at 4/3
    assert Fraction(3, 1) - Fraction(15, 8) == Fraction(9, 8)  # 5/8 upper -> 3/8 lower

    print(f"  {'beta=d1/m':16s} | {'dimLam':>6s} | {'d2/m':>6s} | {'sqrtD1':>6s} | {'CS_A1_Diag':>10s} | "
          f"{'CS_A1_Off_yC':>12s} | {'CS_A2_ADiag':>11s} | {'CS_A2_Off':>9s} | {'2D_Pois_D1':>10s}")
    print("  " + "-" * 108)
    for lbl, b in betas:
        dim_lam = Fraction(2, 1) - b
        d2_m = Fraction(3, 1) - b
        sqrt_d1 = b / 2
        # CS-(A1): (D1, y) outside -> Diag = -2 + 1/2*( (2+b) + (2+b) + (2-b) + 3 ) = (5+b)/2
        cs_a1_diag = (Fraction(5, 1) + b) / 2
        # CS-(A1) off-diag even if K_{D1} vanished & y completed mod D2*D2' (deg 6-2b): 4 - b/2 (vs 3)
        cs_a1_off_yc = max(Fraction(3, 1), Fraction(4, 1) - b / 2)
        # CS-(A2): D1 only outside -> A1A2-diag (primal <= 3^m) = 2 + b/2; off-diag pins D1 | A1 A2'-A1' A2 -> 3
        cs_a2_adiag = Fraction(2, 1) + b / 2
        cs_a2_off = Fraction(3, 1)
        # 2D Lattice Poisson mod D1 (normalized by 3^{-2m} * 3^{2m+d1}): bound = 3^{-2m} * 3^{2m+d1} * 3^{1.5 d1}? Wait:
        # Per (D1, y): 2D Poisson mod D1 gives 3^{1.5*b}; summed over (D1, y) with 3^{-2m} = 3^{2.5*b}? Wait:
        # Compare 2D Poisson mod D1 (3^{1.5*b}) vs trivial Weil sum on Lambda_{D1} (3^{2 - b + b/2 + (3-b)/2}? No: D1-factor alone 3^{2 - b/2})
        # Global bound if K_{D2} were constant 3^{(3-b)/2}: 3^{-2m} * 3^{2m + b} * 3^{1.5 b + (3-b)/2} = 3^{3/2 + 2b}:
        pois_2d_d1 = Fraction(3, 2) + 2 * b  # beats trivial 7/2 only for b < 1! (and vs lattice 2 - b/2: 1.5b < 2 - b/2 <=> b < 1)
        print(f"  {lbl:16s} | {str(dim_lam):>6s} | {str(d2_m):>6s} | {str(sqrt_d1):>6s} | {str(cs_a1_diag):>10s} | "
              f"{str(cs_a1_off_yc):>12s} | {str(cs_a2_adiag):>11s} | {str(cs_a2_off):>9s} | {str(pois_2d_d1):>10s}")

    # Empirical check on m = 2, 3 across d_1 = 1 .. 2m of (D_1, y)-outer CS diagonal vs off-diagonal!
    print("\n  [1A-Emp] Exact Empirical CS-(A1) [(D_1, y) outside, Lambda_{D_1} inside] Diagonal vs Off-Diagonal (m=2, 3):")
    print(f"    {'m':>1s} | {'d1':>2s} | {'d1/m':>5s} | {'#D1_occ':>7s} | {'Mean|Lam|':>9s} | {'Triv_exp':>8s} | "
          f"{'CS_Diag_exp':>11s} | {'CS_Full_exp':>11s} | {'Off/Diag':>8s} | {'Actual_Sum':>10s}")
    print("    " + "-" * 96)

    for m in (2, 3):
        md = m_data[m]
        ny = md["ny"]
        pb_tasks = md["pb_tasks"]
        # Map (a1_idx, a2_idx) -> row index in M_real_pb and reconstruct exact complex rows for fast lookup
        pair_to_pb = {(pb_tasks[i].a1_idx, pb_tasks[i].a2_idx): i for i in range(md["n_pb"])}
        M_re = md["M_real_pb"]
        # Reconstruct complex M_cpx[ti][yi] from M_real_pb using pair_y
        M_cpx: list[list[complex]] = [[0j] * ny for _ in range(md["n_pb"])]
        pair_y = md["pair_y"]
        n_pairs = md["pair_splits"][1]
        inv_s2 = 1.0 / math.sqrt(2.0)
        for ti in range(md["n_pb"]):
            base = ti * ny
            row_c = M_cpx[ti]
            row_c[0] = complex(M_re[base], 0.0)
            for pi_i in range(n_pairs):
                yp = pair_y[2 * pi_i]
                ym = pair_y[2 * pi_i + 1]
                vr = M_re[base + 1 + 2 * pi_i] * inv_s2
                vi = -M_re[base + 1 + 2 * pi_i + 1] * inv_s2
                row_c[yp] = complex(vr, vi)
                row_c[ym] = complex(vr, -vi)

        # Group Piece B divisors by d1 in 1..2m
        for d1 in range(1, 2 * m + 1):
            by_d1: dict[int, list[int]] = defaultdict(list)
            for ds_idx, a1_i, a2_i in md["div_by_d1_all"][d1]:
                by_d1[ds_idx].append(pair_to_pb[(a1_i, a2_i)])
            n_d1_occ = len(by_d1)
            n_d1_sqf = len(by_d1)  # occurring squarefree D1
            mean_lam = sum(len(v) for v in by_d1.values()) / max(1, n_d1_occ)
            tot_diag = 0.0
            tot_full = 0.0
            tot_triv = 0.0
            tot_sum = 0j
            for r_list in by_d1.values():
                for r_i in r_list:
                    rc = M_cpx[r_i]
                    tot_diag += sum(x.real * x.real + x.imag * x.imag for x in rc)
                    tot_triv += sum(abs(x) for x in rc)
                    tot_sum += sum(rc)
                for yi in range(ny):
                    s_y = sum(M_cpx[r_i][yi] for r_i in r_list)
                    tot_full += s_y.real * s_y.real + s_y.imag * s_y.imag
            n_out = n_d1_occ * ny
            cs_diag_v = math.sqrt(n_out * tot_diag) / ny
            cs_full_v = math.sqrt(n_out * tot_full) / ny
            triv_v = tot_triv / ny
            act_v = abs(tot_sum) / ny
            print(f"    {m:1d} | {d1:2d} | {d1/m:5.2f} | {n_d1_occ:7d} | {mean_lam:9.2f} | "
                  f"{math.log(max(1.0, triv_v), 3)/m:8.3f} | {math.log(max(1.0, cs_diag_v), 3)/m:11.3f} | "
                  f"{math.log(max(1.0, cs_full_v), 3)/m:11.3f} | {(tot_full - tot_diag)/max(1.0, tot_diag):+8.3f} | "
                  f"{act_v:10.1f}")
        md["M_cpx"] = M_cpx

    # -----------------------------------------------------------------------
    # 1B: Swapped Order (D_2 vs D_1) & Minkowski Basis Reduction Distribution
    # -----------------------------------------------------------------------
    print("\n  [1B] Swapped Order (D_2-first vs D_1-first) & Minkowski Shortest-Vector Distribution (m = 3, 4):")
    # Census on m=2,3,4 exact + m=8,12 MC-1000 of (d_min/m, d_max/m) on Piece B & P1P2R
    rng = random.Random(20261214)
    print(f"    {'m':>2s} | {'degG':>4s} | {'PieceB%':>7s} | {'P1P2R%':>7s} | {'B_<=5/8':>7s} | {'P1P2R_<=5/8':>11s} | "
          f"{'d_min>m (B)':>11s} | {'d_min<=degG/2':>13s} | {'d_max in (1.5,15/8]':>19s}")
    print("    " + "-" * 104)
    for m_c in (2, 3, 4, 8, 12):
        degG = 3 * m_c + 1
        cut_58 = 5.0 * degG / 8.0
        tot = pb = p12 = pb58 = p12_58 = dmin_gt_m = dmin_le_half = dmax_band = 0
        if m_c <= 4:
            md = m_data[m_c]
            tot = md["cnt"]
            for i in range(md["n_pb"]):
                tk = md["pb_tasks"][i]
                pb += 1
                if tk.is_p1p2r:
                    p12 += 1
                if tk.in_58:
                    pb58 += 1
                    if tk.is_p1p2r:
                        p12_58 += 1
                if tk.d_min > m_c:
                    dmin_gt_m += 1
                if tk.d_min <= degG // 2:
                    dmin_le_half += 1
                if 1.5 * m_c < tk.d_max <= 15.0 * m_c / 8.0 + 1e-9:
                    dmax_band += 1
        else:
            while tot < 1000:
                A2 = tuple([rng.randrange(3) for _ in range(m_c)] + [1])
                A1 = poly_trim([rng.randrange(3) for _ in range(m_c + 1)])
                if poly_gcd(A1, A2) != (1,):
                    continue
                G = poly_sub((0,) + poly_cube(A2), poly_cube(A1))
                degs = ddf_degs_sqf(G)
                tot += 1
                mp = max(degs)
                if m_c < mp <= 2 * m_c:
                    pb += 1
                    if sum(1 for d in degs if d > m_c) >= 2:
                        p12 += 1
                    sums = {0}
                    for d in degs:
                        sums |= {s + d for s in sums}
                    d_min = max(s for s in sums if s <= degG // 2)
                    d_max = degG - d_min
                    if d_max <= cut_58:
                        pb58 += 1
                        if sum(1 for d in degs if d > m_c) >= 2:
                            p12_58 += 1
                    if d_min > m_c:
                        dmin_gt_m += 1
                    if d_min <= degG // 2:
                        dmin_le_half += 1
                    if 1.5 * m_c < d_max <= 15.0 * m_c / 8.0 + 1e-9:
                        dmax_band += 1
        print(f"    {m_c:2d} | {degG:4d} | {pb/tot:6.2%} | {p12/tot:6.2%} | {pb58/pb:6.2%} | {p12_58/max(1,p12):10.2%} | "
              f"{dmin_gt_m/pb:10.2%} | {dmin_le_half/pb:12.2%} | {dmax_band/pb:18.2%}")

    # Minkowski shortest-vector degree distribution across ALL occurring Piece B D_1 on m=3, 4!
    print("\n  [1B-Mink] Exact Minkowski Shortest-Vector Distribution (mu_1 <= mu_2, mu_1 + mu_2 = d_1) on Occurring Piece-B D_1 (m=3, 4):")
    for m_c in (3, 4):
        md = m_data[m_c]
        by_d1_mu: dict[int, Counter[tuple[int, int]]] = defaultdict(Counter)
        for dp_idx, (_, _, mu1, mu2, _) in md["mink_by_d1"].items():
            d1_deg = len(itop(dp_idx)) - 1
            if m_c < d1_deg <= 2 * m_c:
                by_d1_mu[d1_deg][(mu1, mu2)] += 1
        print(f"    m={m_c} (max_5/8_floor = {int(5*(3*m_c+1)//8)}, 15m/16 = {15*m_c/16:.2f} < m={m_c}):")
        for d1_deg in sorted(by_d1_mu):
            cc = by_d1_mu[d1_deg]
            tot_d = sum(cc.values())
            rank1_ceil = sum(v for (_, mu2), v in cc.items() if mu2 == m_c)
            mu1_max = max(mu1 for mu1, _ in cc)
            assert mu1_max <= d1_deg // 2
            dist_s = ", ".join(f"({u1},{u2}):{v}" for (u1, u2), v in sorted(cc.items()))
            print(f"      d1={d1_deg} (|Lam_box|=3^{2*m_c+2-d1_deg}={3**(2*m_c+2-d1_deg):3d}, |Lam_cop|~3^{2*m_c-d1_deg}={3**(2*m_c-d1_deg):2d}): "
                  f"occ_D1={tot_d:4d}, mu2==m (rank-1 p2-const ceiling)={rank1_ceil:3d} ({rank1_ceil/tot_d:5.1%}) | {dist_s}")

    # Check random squarefree D_1 vs occurring D_1:
    # At m=3, d1=5: deg(T v^3 - u^3) <= 4 for norm<=1 => mu1>=2 => mu2<=3 ALWAYS!
    # At m=4, d1=7: deg(T v^3 - u^3) = 7 is POSSIBLE for norm=2 => mu1=2, mu2=5 > m=4 (0 coprime deg-4 pairs)!
    for m_ck, d1_ck in ((3, 5), (4, 7)):
        r_tot = r_empty = 0
        for d1_idx in range(3 ** d1_ck, 2 * (3 ** d1_ck)):
            if lib.q3_get_mu(d1_idx) == 0:
                continue
            r_tot += 1
            D1_p = itop(d1_idx)
            facs = ddf_factor_sqf(D1_p)
            alpha = frob_cuberoot_crt(facs, D1_p)
            _, _, mu1, mu2 = minkowski_reduce_f3(alpha, D1_p)
            if mu2 > m_ck:
                r_empty += 1
        print(f"    m={m_ck}, d1={d1_ck} random squarefree D1 census: {r_tot} sqf polys, {r_empty} ({r_empty/r_tot:.1%}) "
              f"have mu2 > m={m_ck} (0 coprime pairs in box!), while 100% of occurring Piece-B D1 satisfy mu2 <= m.")

    # Empirical D_2-coupling test in Minkowski coordinates (p_1, p_2) on m=3, 4
    print("\n  [1B-D2Coupling] Minkowski Coordinate Cancellation Test: K_{D1}(y D2^{-1}) vs Full (psi_{A2} K_{D1} K_{D2}):")
    for m_c in (3, 4):
        md = m_data[m_c]
        cand_d1 = [
            (dp_idx, lst) for dp_idx, lst in md["d1_to_cop_pairs"].items()
            if m_c < (len(itop(dp_idx)) - 1) <= int(15 * m_c // 8) and len(lst) >= 3
        ]
        cand_d1.sort(key=lambda x: (-len(x[1]), x[0]))
        pb_tasks = md["pb_tasks"]
        pair_to_pb = {(pb_tasks[i].a1_idx, pb_tasks[i].a2_idx): i for i in range(md["n_pb"])}
        y_sub = [itop(yi) for yi in range(1, min(27, md["ny"]))]
        k1_ratios, full_ratios = [], []
        for dp_idx, lst in cand_d1[:8]:
            D1_p = itop(dp_idx)
            if len(D1_p) - 1 <= 5:
                k1_vals_sum = []
                for yp in y_sub[:9]:
                    acc_k1 = 0
                    triv_k1 = 0
                    for _, A1, A2, _ in lst:
                        G = poly_sub((0,) + poly_cube(A2), poly_cube(A1))
                        D2, _ = poly_divmod(G, D1_p)
                        D2_inv = poly_inv_mod(D2, D1_p)
                        assert D2_inv is not None
                        v1 = kl_direct_sqf_poly(poly_mul(yp, D2_inv), D1_p)
                        acc_k1 += v1
                        triv_k1 += abs(v1)
                    if triv_k1 > 0:
                        k1_vals_sum.append(abs(acc_k1) / triv_k1)
                if k1_vals_sum:
                    k1_ratios.append(sum(k1_vals_sum) / len(k1_vals_sum))
            sum_sig = 0.0
            triv_sig = 0.0
            for _, A1, A2, _ in lst:
                pb_ri = pair_to_pb[(ptoi(A1), ptoi(A2))]
                s2 = pb_tasks[pb_ri].sigma2_primal
                sum_sig += s2
                triv_sig += abs(s2)
            if triv_sig > 0:
                full_ratios.append(abs(sum_sig) / triv_sig)
        k1_str = f"{sum(k1_ratios)/len(k1_ratios):.3f}" if k1_ratios else "n/a"
        print(f"    m={m_c}: top lattice sizes={[len(x[1]) for x in cand_d1[:5]]} | K_D1-only cancel={k1_str}, "
              f"lattice Sigma2 |sum|/sum||={sum(full_ratios)/max(1,len(full_ratios)):.3f} (no rank-2 saving)")

    # -----------------------------------------------------------------------
    # 1C: Coupled M_glob (3^m & 3^{2m} y-sum) vs T_avg (S', A_1) & Per-D1 M_{D1}
    # -----------------------------------------------------------------------
    print("\n  [1C] Coupled M_glob (3^m & 3^{2m} y-sum) vs T_avg (S', A_1) & Per-D_1 Matrices Across d_1-Slices (m=2, 3, 4):")

    # First: Per-D_1 matrix M_{D1} (rows = Lambda_{D1}^{cop}, cols = 3^{2m} vs 3^m y-sum) on m=2, 3, 4
    print("\n    [1C-PerD1] Per-D_1 Lattice Matrices M_{D1} (|Lambda_{D1}^{cop}| x 3^{2m} & 3^m y<m) on d_1-Slices (m=2, 3, 4):")
    print(f"    {'m':>1s} | {'Slice':14s} | {'#D1':>4s} | {'MeanR':>6s} | {'C=3^2m sv1/MP':>13s} | {'Diag_col%':>9s} | "
          f"{'CS/Triv_pts':>11s} | {'C=3^m sv1/MP':>12s}")
    print("    " + "-" * 94)
    for m_c in (2, 3, 4):
        md = m_data[m_c]
        ny = md["ny"]
        ny0 = md["ny0"]
        M_real_pb = md["M_real_pb"]
        pb_tasks = md["pb_tasks"]
        pair_to_pb = {(pb_tasks[i].a1_idx, pb_tasks[i].a2_idx): i for i in range(md["n_pb"])}
        slices_d1: dict[str, list[list[int]]] = defaultdict(list)
        for dp_idx, lst in md["d1_to_cop_pairs"].items():
            d1_deg = len(itop(dp_idx)) - 1
            if len(lst) < 2:
                continue
            r_idxs = [pair_to_pb[(ptoi(A1_p), ptoi(A2_p))] for (_, A1_p, A2_p, _) in lst]
            if d1_deg <= int(1.5 * m_c):
                slices_d1["[m+1, 1.5m]"].append(r_idxs)
            elif d1_deg <= int(15 * m_c // 8) + 1:
                slices_d1["(1.5m, 15/8+e]"].append(r_idxs)
        for sl_name, r_groups in sorted(slices_d1.items()):
            sv1_mps, d_cols, cs_trivs, sv1_mps_lo = [], [], [], []
            for r_idxs in r_groups[:35]:
                st_f = extract_submatrix_and_analyze(M_real_pb, ny, r_idxs, ny, False)
                st_l = extract_submatrix_and_analyze(M_real_pb, ny, r_idxs, ny0, False)
                sv1_mps.append(st_f["sv1_mp"])
                d_cols.append(st_f["diag_col"])
                cs_v = math.sqrt(len(r_idxs) * ny) * st_f["sv1"] / ny
                triv_v = len(r_idxs) * (3 ** (m_c + 1))
                cs_trivs.append(cs_v / triv_v)
                sv1_mps_lo.append(st_l["sv1_mp"])
            n_g = len(r_groups)
            mean_r = sum(len(g) for g in r_groups) / n_g
            print(f"    {m_c:1d} | {sl_name:14s} | {n_g:4d} | {mean_r:6.2f} | {sum(sv1_mps)/len(sv1_mps):13.3f} | "
                  f"{100*sum(d_cols)/len(d_cols):8.2f}% | {sum(cs_trivs)/len(cs_trivs):11.3f} | "
                  f"{sum(sv1_mps_lo)/len(sv1_mps_lo):12.3f}")

    # Second: Coupled Global M_glob (3^{2m} AND 3^m y-sum) vs T_avg (S', A_1) on Piece-B d_1-Slices across m=2, 3, 4!
    print("\n    [1C-Glob] Global M_glob (3^{2m} & 3^m y-cols) vs T_avg(S', A_1) Across Piece-B d_1-Slices (m = 2, 3, 4):")
    print(f"    {'m':>1s} | {'Slice':16s} | {'R_pb':>5s} | {'M2m:sv1/MP':>10s} | {'CS_op/3^3m':>10s} | {'Tr2/MP':>6s} | "
          f"{'Tr3/MP':>6s} | {'DiagC%':>6s} | {'DiagR%':>6s} | {'M3m:sv1/MP':>10s} || "
          f"{'T:sv1/MP':>8s} | {'T:Tr2/MP':>8s} | {'T:R_A2':>6s} | {'CS_T/3^2.5m':>11s}")
    print("    " + "-" * 145)

    glob_summary: dict[tuple[int, str], dict[str, Any]] = {}
    for m_c in (2, 3, 4):
        md = m_data[m_c]
        ny = md["ny"]
        ny0 = md["ny0"]
        nA1 = md["nA1"]
        n_pb = md["n_pb"]
        pb_tasks = md["pb_tasks"]
        M_real_pb = md["M_real_pb"]
        T_rows_pb = md["T_rows_pb"]

        # Define Piece-B slices cleanly
        idx_all = list(range(n_pb))
        idx_58 = [i for i in range(n_pb) if pb_tasks[i].in_58]
        idx_p12 = [i for i in range(n_pb) if pb_tasks[i].is_p1p2r]
        # d_min in [m+1, floor(1.5m)] vs d_max in (1.5m, 15m/8] vs d_max == 2m
        idx_dmin_le15 = [i for i in range(n_pb) if m_c < pb_tasks[i].d_min <= int(1.5 * m_c)]
        idx_dmax_58band = [i for i in range(n_pb) if 1.5 * m_c < pb_tasks[i].d_max <= int(5 * (3 * m_c + 1) // 8) and pb_tasks[i].d_max < 2 * m_c]
        idx_dmax_2m = [i for i in range(n_pb) if pb_tasks[i].d_max == 2 * m_c]

        slice_defs = [
            ("PieceB_ALL", idx_all),
            ("PieceB_<=5/8", idx_58),
            ("PieceB_P1P2R", idx_p12),
            ("dmin_[m+1,1.5m]", idx_dmin_le15),
            ("dmax_(1.5m,15/8)", idx_dmax_58band),
            ("dmax_2m_edge", idx_dmax_2m),
        ]
        b3m = float(3 ** (3 * m_c))
        b25m = 3.0 ** (2.5 * m_c)

        for sl_name, r_idxs in slice_defs:
            if not r_idxs:
                continue
            # Compute Tr3 for ALL slices at m=2,3 and for key slices at m=4 (fast in 32-core C!)
            do_tr3 = (m_c <= 3) or (sl_name in ("PieceB_ALL", "PieceB_P1P2R", "dmax_(1.5m,15/8)", "dmax_2m_edge"))
            st_2m = extract_submatrix_and_analyze(M_real_pb, ny, r_idxs, ny, do_tr3)
            st_1m = extract_submatrix_and_analyze(M_real_pb, ny, r_idxs, ny0, False)

            # Build T_avg(S', A_1) and same-A2 sum ||T_{A2}||_F^2 for this slice
            T_avg = [[0.0] * nA1 for _ in range(ny0)]
            T_by_a2_cols: dict[tuple[int, int], list[float]] = {}
            sum_f2_t = 0.0
            for ri in r_idxs:
                tk = pb_tasks[ri]
                c = tk.a1_idx
                base_t = ri * ny0
                col_f2 = 0.0
                for si in range(ny0):
                    tv = T_rows_pb[base_t + si]
                    T_avg[si][c] += tv
                    col_f2 += tv * tv
                sum_f2_t += col_f2
            st_T = analyze_real_matrix_py(T_avg, compute_tr3=False)
            r_a2 = st_T["frob2"] / max(1e-12, sum_f2_t)
            cs_m = math.sqrt(len(r_idxs) * ny) * st_2m["sv1"] / ny
            cs_T_op = math.sqrt(float(nA1)) * st_T["sv1"]
            tr3_s = f"{st_2m['tr3_over_mp']:6.3f}" if do_tr3 else "   -- "

            print(f"    {m_c:1d} | {sl_name:16s} | {len(r_idxs):5d} | {st_2m['sv1_mp']:10.4f} | {cs_m/b3m:10.4f} | "
                  f"{st_2m['tr2_over_mp']:6.3f} | {tr3_s} | {100*st_2m['diag_col']:5.1f}% | {100*st_2m['diag_row']:5.1f}% | "
                  f"{st_1m['sv1_mp']:10.4f} || {st_T['sv1_mp']:8.4f} | {st_T['tr2_over_mp']:8.4f} | "
                  f"{r_a2:6.3f} | {cs_T_op/b25m:11.4f}")

            glob_summary[(m_c, sl_name)] = {
                "R": len(r_idxs), "st_2m": st_2m, "st_1m": st_1m, "st_T": st_T,
                "r_a2": r_a2, "cs_m_over_3m": cs_m / b3m, "cs_T_over_25m": cs_T_op / b25m,
            }
        print("    " + "-" * 145)

    print(f"  Part 1 completed cleanly in {time.perf_counter() - t0:.2f}s.\n")
    return {"glob_summary": glob_summary}


# ---------------------------------------------------------------------------
# Section 3: Part 2 -- Red-Team Fake Universes & Held-Out Separation + Verdict
# ---------------------------------------------------------------------------

def run_part2_redteam_and_verdict(
    lib: ctypes.CDLL, m_data: dict[int, dict[str, Any]], p1_data: dict[str, Any]
) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 116)
    print("[PART 2] Red-Team Fake Universes & Frozen Held-Out Separation (m=2 Design -> m=3, 4 Held-Out) + Step-7 Verdict")
    print("=" * 116)

    # Precompute Kl_3 tables for primes of degree <= 5 (fast!)
    kl3_cache: dict[Poly, list[complex]] = {}

    def get_kl3_tbl(P: Poly) -> list[complex]:
        if P not in kl3_cache:
            kl3_cache[P] = build_kl3_table_poly(P)
        return kl3_cache[P]

    # Precompute per-A_2 observable ingredients for ALL 4 universes:
    #   TRUE, CubeLock_Lattice_Fake, f_evil, Balanced_Semiprime_Fake
    def eval_slices_for_m(m_c: int, slices: list[tuple[str, list[Poly]]]) -> list[tuple[str, dict[str, dict[str, float]]]]:
        md = m_data[m_c]
        ny = md["ny"]
        ny0 = md["ny0"]
        pb_tasks = md["pb_tasks"]
        n_pb = md["n_pb"]

        # Group Piece B rows by A2
        rows_by_a2: dict[Poly, list[int]] = defaultdict(list)
        for ti in range(n_pb):
            rows_by_a2[itop(pb_tasks[ti].a2_idx)].append(ti)

        # Precompute per-A2:
        #   - primal sums (sum_sig1, sum_evil1, sum_hT, sum_evil_hT, n_rows)
        #   - col_sum vectors for TRUE, CubeLock, f_evil (TRUE + Delta), Balanced_Semiprime
        #   - Kl_3 CRT coherence on D_min (primes deg <= 5) for TRUE, CubeLock, f_evil, Balanced_Semiprime
        #   - unphased imag ratio im2, tot2 for TRUE, CubeLock, f_evil, Balanced_Semiprime
        y_sub_kl3 = [itop(yi) for yi in range(1, min(27, ny))]
        # First prime of each deg 1..5 for surrogate Kl_3
        surr_p_by_deg: dict[int, Poly] = {}
        for ds in range(1, 6):
            for p_cand in range(3 ** ds, 2 * (3 ** ds)):
                if lib.q3_get_pid_for_poly(p_cand) >= 0:
                    surr_p_by_deg[ds] = itop(p_cand)
                    break

        per_a2: dict[Poly, dict[str, Any]] = {}
        cs_t_re, cs_t_im = md["cs_true_re"], md["cs_true_im"]
        cs_cl_re, cs_cl_im = md["cs_cl_re"], md["cs_cl_im"]
        cs_bsf_re, cs_bsf_im = md["cs_bsf_re"], md["cs_bsf_im"]
        im2_cl_arr, tot2_cl_arr = md["im2_cl"], md["tot2_cl"]
        im2_bsf_arr, tot2_bsf_arr = md["im2_bsf"], md["tot2_bsf"]
        M_re_pb = md["M_real_pb"]
        pair_y = md["pair_y"]
        n_pairs = md["pair_splits"][1]
        inv_s2 = 1.0 / math.sqrt(2.0)

        for a2_off in range(ny0):
            A2 = itop(ny0 + a2_off)
            r_idxs = rows_by_a2.get(A2, [])
            nr_a2 = len(r_idxs)
            off_y = a2_off * ny

            vec_true = [complex(cs_t_re[off_y + yi], cs_t_im[off_y + yi]) for yi in range(ny)]
            vec_cl = [complex(cs_cl_re[off_y + yi], cs_cl_im[off_y + yi]) for yi in range(ny)]
            vec_bsf = [complex(cs_bsf_re[off_y + yi], cs_bsf_im[off_y + yi]) for yi in range(ny)]

            # f_evil: replace y-mean of each row by sigma2_evil => shift column sum by sum(sigma2_evil - sigma2_primal)
            sum_sig1 = sum(pb_tasks[ti].sigma2_primal for ti in r_idxs)
            sum_evil1 = sum(pb_tasks[ti].sigma2_evil for ti in r_idxs)
            sum_hT = sum(pb_tasks[ti].sigma2_hT for ti in r_idxs)
            sum_evil_hT = sum(pb_tasks[ti].sigma2_evil_hT for ti in r_idxs)
            delta_sum = float(sum_evil1 - sum_sig1)
            vec_evil = [v + delta_sum for v in vec_true]

            # Unphased imag fraction sum for f_evil across rows of this A2 (Delta_r * conj(psi_{A2})):
            # Notice sum_{yi} M_true(r, yi) * conj(psi) is real, so imag part of M_evil * conj(psi) is ONLY Delta_r * Im(conj(psi))!
            # Wait: also compute total row energy from M_real_pb for accurate denominator
            tot2_true_a2 = 0.0
            for ti in r_idxs:
                base = ti * ny
                tot2_true_a2 += sum(M_re_pb[base + k] ** 2 for k in range(ny))
            im2_evil_a2 = 0.0
            for ti in r_idxs:
                tk = pb_tasks[ti]
                dr = float(tk.sigma2_evil - tk.sigma2_primal)
                if dr != 0.0:
                    # Exact sum of sin^2 = (3/4) * (2/3 * ny)? Actually in Z/3Z, psi != 1 on ~2/3 of y => Im(conj(psi))^2 = 3/4
                    im2_evil_a2 += (dr * dr) * (0.5 * ny)

            # Char-3 Kl_3 CRT coherence on D_min (or deg <= 5 prime factors of D_min)
            kl3_t_list, kl3_cl_list, kl3_bsf_list = [], [], []
            step_kl3 = 1 if m_c <= 3 else max(1, nr_a2 // 8)
            for ti in r_idxs[::step_kl3]:
                tk = pb_tasks[ti]
                A1 = itop(tk.a1_idx)
                D1 = itop(tk.d1_idx)
                facs_d1 = ddf_factor_sqf(D1)
                f_used = [fp for fp in facs_d1 if len(fp) - 1 <= 5]
                if not f_used:
                    continue
                D_sub = (1,)
                for fp in f_used:
                    D_sub = poly_mul(D_sub, fp)
                Q_A2 = poly_inv_mod(A1, A2)
                assert Q_A2 is not None
                # Also surrogate prime of deg = min(5, tk.d_min)
                Q_surr = surr_p_by_deg[min(5, len(D_sub) - 1)]
                tk3_surr = get_kl3_tbl(Q_surr)

                vals_t, vals_cl, vals_bsf = [], [], []
                for yp in y_sub_kl3:
                    ph = W3 ** res_inf_coeff(poly_mul(yp, Q_A2), A2)
                    kv = 1.0 + 0j
                    for fp in f_used:
                        oth, _ = poly_divmod(D_sub, fp)
                        ob = poly_inv_mod(oth, fp) if len(oth) > 1 else (1,)
                        assert ob is not None
                        ob3 = poly_mod(poly_cube(ob), fp)
                        kv *= get_kl3_tbl(fp)[ptoi(poly_mod(poly_mul(yp, ob3), fp))]
                    vals_t.append(ph * kv)
                    vals_cl.append(abs(kv))
                    vs_k3 = abs(tk3_surr[ptoi(poly_mod(yp, Q_surr))])
                    vals_bsf.append(0.55 * ph * kv + 0.45 * vs_k3)
                kl3_t_list.append(abs(sum(vals_t)) / len(vals_t))
                kl3_cl_list.append(sum(vals_cl) / len(vals_cl))
                kl3_bsf_list.append(abs(sum(vals_bsf)) / len(vals_bsf))

            per_a2[A2] = {
                "nr": nr_a2,
                "vec_true": vec_true, "vec_cl": vec_cl, "vec_evil": vec_evil, "vec_bsf": vec_bsf,
                "tot2_true": tot2_true_a2, "im2_evil": im2_evil_a2,
                "im2_cl": float(im2_cl_arr[a2_off]), "tot2_cl": float(tot2_cl_arr[a2_off]),
                "im2_bsf": float(im2_bsf_arr[a2_off]), "tot2_bsf": float(tot2_bsf_arr[a2_off]),
                "kl3_t": sum(kl3_t_list) / max(1, len(kl3_t_list)),
                "kl3_cl": sum(kl3_cl_list) / max(1, len(kl3_cl_list)),
                "kl3_bsf": sum(kl3_bsf_list) / max(1, len(kl3_bsf_list)),
                "sum_sig1": sum_sig1, "sum_evil1": sum_evil1,
                "sum_hT": sum_hT, "sum_evil_hT": sum_evil_hT,
            }

        # Evaluate each slice
        out_slices: list[tuple[str, dict[str, dict[str, float]]]] = []
        nA0_cnt = 3 ** (m_c + 1)
        for sl_name, a2_list in slices:
            nr_sl = sum(per_a2[a]["nr"] for a in a2_list)
            s_res: dict[str, dict[str, float]] = {}
            for uname in ("TRUE", "CubeLock_Lattice_Fake", "f_evil", "Balanced_Semiprime_Fake"):
                v_key = {"TRUE": "vec_true", "CubeLock_Lattice_Fake": "vec_cl",
                         "f_evil": "vec_evil", "Balanced_Semiprime_Fake": "vec_bsf"}[uname]
                c_sum = [0j] * ny
                for a in a2_list:
                    va = per_a2[a][v_key]
                    for yi in range(ny):
                        c_sum[yi] += va[yi]
                c_hat = fft3_cpx(c_sum, 2 * m_c)
                e_hat = sum(x.real * x.real + x.imag * x.imag for x in c_hat)
                dc_eta0 = ((c_hat[0].real ** 2 + c_hat[0].imag ** 2) / e_hat) if e_hat > 0 else 0.0
                # Normalized global row-sum excess |Sigma_PB(slice)| / (nr_sl * 3^{m+1})
                # Note sum_y c_sum[y] / ny == exact Sigma_PB(slice) for TRUE & f_evil!
                sig_pb = abs(sum(c_sum)) / ny
                bias_dc = sig_pb / max(1.0, float(nr_sl * nA0_cnt))

                if uname == "TRUE":
                    im_frac = 0.0
                    kl3_v = sum(per_a2[a]["kl3_t"] * per_a2[a]["nr"] for a in a2_list) / max(1, nr_sl)
                    hT_bias = abs(sum(per_a2[a]["sum_hT"] for a in a2_list)) / max(1.0, float(nr_sl * nA0_cnt))
                elif uname == "CubeLock_Lattice_Fake":
                    im2 = sum(per_a2[a]["im2_cl"] for a in a2_list)
                    tot2 = sum(per_a2[a]["tot2_cl"] for a in a2_list)
                    im_frac = math.sqrt(im2 / max(1e-12, tot2))
                    kl3_v = sum(per_a2[a]["kl3_cl"] * per_a2[a]["nr"] for a in a2_list) / max(1, nr_sl)
                    hT_bias = abs(sum(per_a2[a]["sum_hT"] for a in a2_list)) / max(1.0, float(nr_sl * nA0_cnt))
                elif uname == "f_evil":
                    im2 = sum(per_a2[a]["im2_evil"] for a in a2_list)
                    tot2 = sum(per_a2[a]["tot2_true"] for a in a2_list)
                    im_frac = math.sqrt(im2 / max(1e-12, tot2))
                    kl3_v = sum(per_a2[a]["kl3_t"] * per_a2[a]["nr"] for a in a2_list) / max(1, nr_sl)
                    hT_bias = abs(sum(per_a2[a]["sum_evil_hT"] for a in a2_list)) / max(1.0, float(nr_sl * nA0_cnt))
                else:  # Balanced_Semiprime_Fake
                    im2 = sum(per_a2[a]["im2_bsf"] for a in a2_list)
                    tot2 = sum(per_a2[a]["tot2_bsf"] for a in a2_list)
                    im_frac = math.sqrt(im2 / max(1e-12, tot2))
                    kl3_v = sum(per_a2[a]["kl3_bsf"] * per_a2[a]["nr"] for a in a2_list) / max(1, nr_sl)
                    hT_bias = abs(sum(per_a2[a]["sum_hT"] for a in a2_list)) / max(1.0, float(nr_sl * nA0_cnt))

                # Two Independent Observables:
                #   Obs 1 (Dual y-DC Spectral Flatness + Primal Normalized Excess): dc_eta0 + 2.0 * bias_dc
                #   Obs 2 (Unphased Psi Reality + Char-3 Kl_3 CRT Coherence + Primal h=T Parity Bias):
                #          im_frac + kl3_v + 2.0 * hT_bias
                obs1 = dc_eta0 + 2.0 * bias_dc
                obs2 = im_frac + kl3_v + 2.0 * hT_bias
                s_res[uname] = {
                    "dc_eta0": dc_eta0, "bias_dc": bias_dc, "im_frac": im_frac,
                    "kl3": kl3_v, "hT_bias": hT_bias, "obs1": obs1, "obs2": obs2,
                }
            out_slices.append((sl_name, s_res))
        return out_slices

    def build_a2_slices(m_c: int) -> list[tuple[str, list[Poly]]]:
        a2s = [itop(3 ** m_c + off) for off in range(3 ** m_c)]
        slices: list[tuple[str, list[Poly]]] = []
        if m_c == 2:
            slices.append(("m2_FULL(9)", a2s))
            for c in (0, 1, 2):
                slices.append((f"m2_a1!={c}(6)", [a for a in a2s if a[1] != c]))
                slices.append((f"m2_A2(0)!={c}(6)", [a for a in a2s if a[0] != c]))
        else:
            for c in (0, 1, 2):
                slices.append((f"m{m_c}_a{m_c-1}={c}({3**(m_c-1)})", [a for a in a2s if a[m_c - 1] == c]))
                slices.append((f"m{m_c}_A2(0)={c}({3**(m_c-1)})", [a for a in a2s if a[0] == c]))
            if m_c == 3:
                orbs = sorted({agl1_orbit(a) for a in a2s}, key=lambda o: (len(o), o))
                unseen = sorted(a for o in (orbs[0], orbs[5], orbs[6]) for a in o)
                slices.append((f"m3_unseen_orbs({len(unseen)})", unseen))
            slices.append((f"m{m_c}_FULL({len(a2s)})", a2s))
        return slices

    des_m2 = eval_slices_for_m(2, build_a2_slices(2))
    ho_m3 = eval_slices_for_m(3, build_a2_slices(3))
    ho_m4 = eval_slices_for_m(4, build_a2_slices(4))

    fakes = ("CubeLock_Lattice_Fake", "f_evil", "Balanced_Semiprime_Fake")
    # Calibrate frozen thresholds STRICTLY on m = 2 design slices!
    max_t1 = max(r["TRUE"]["obs1"] for _, r in des_m2)
    min_f1 = min(r[fn]["obs1"] for _, r in des_m2 for fn in fakes)
    tau_1 = 0.5 * (max_t1 + min_f1)

    max_t2 = max(r["TRUE"]["obs2"] for _, r in des_m2)
    min_f2 = min(r[fn]["obs2"] for _, r in des_m2 for fn in fakes)
    tau_2 = 0.5 * (max_t2 + min_f2)

    assert max_t1 < tau_1 < min_f1, f"Design m=2 Obs1 overlap: TRUE_max={max_t1} vs FAKE_min={min_f1}"
    assert max_t2 < tau_2 < min_f2, f"Design m=2 Obs2 overlap: TRUE_max={max_t2} vs FAKE_min={min_f2}"

    print(f"  [2A] Frozen Thresholds Calibrated STRICTLY on m = 2 Design ({len(des_m2)} slices):")
    print(f"       Obs 1 (y-DC Flatness + Norm Bias < {tau_1:.4f}): TRUE=[{min(r['TRUE']['obs1'] for _,r in des_m2):.4f}..{max_t1:.4f}] vs Fakes min={min_f1:.4f}")
    print(f"       Obs 2 (Unphased Im + Kl_3 + h=T < {tau_2:.4f}): TRUE=[{min(r['TRUE']['obs2'] for _,r in des_m2):.4f}..{max_t2:.4f}] vs Fakes min={min_f2:.4f}")

    ho_results: dict[str, tuple[int, int, int, int]] = {}
    for lbl_ho, res_list in [("HELD-OUT m=3 (8 slices)", ho_m3), ("HELD-OUT m=4 (7 slices)", ho_m4)]:
        nsl = len(res_list)
        p1_t = sum(1 for _, r in res_list if r["TRUE"]["obs1"] < tau_1)
        p1_f = sum(1 for _, r in res_list for fn in fakes if r[fn]["obs1"] >= tau_1)
        p2_t = sum(1 for _, r in res_list if r["TRUE"]["obs2"] < tau_2)
        p2_f = sum(1 for _, r in res_list for fn in fakes if r[fn]["obs2"] >= tau_2)
        print(f"\n  [2B] {lbl_ho}:")
        print(f"       Obs 1: TRUE={p1_t}/{nsl} [{min(r['TRUE']['obs1'] for _,r in res_list):.4f}..{max(r['TRUE']['obs1'] for _,r in res_list):.4f}] | "
              f"FAKE rej={p1_f}/{3*nsl} (min={min(r[fn]['obs1'] for _,r in res_list for fn in fakes):.4f})")
        print(f"       Obs 2: TRUE={p2_t}/{nsl} [{min(r['TRUE']['obs2'] for _,r in res_list):.4f}..{max(r['TRUE']['obs2'] for _,r in res_list):.4f}] | "
              f"FAKE rej={p2_f}/{3*nsl} (min={min(r[fn]['obs2'] for _,r in res_list for fn in fakes):.4f})")
        _, full_r = res_list[-1]
        for uname in ("TRUE",) + fakes:
            u = full_r[uname]
            print(f"         FULL {uname:24s}: dc_eta0={u['dc_eta0']:.5f}, bias={u['bias_dc']:.4f}, im_frac={u['im_frac']:.4f}, "
                  f"kl3={u['kl3']:.4f}, hT={u['hT_bias']:.4f} | Obs1={u['obs1']:.4f}, Obs2={u['obs2']:.4f}")
        assert p1_t == nsl and p1_f == 3 * nsl, f"{lbl_ho} Obs1 leak: {p1_t}/{nsl}, {p1_f}/{3*nsl}"
        assert p2_t == nsl and p2_f == 3 * nsl, f"{lbl_ho} Obs2 leak: {p2_t}/{nsl}, {p2_f}/{3*nsl}"
        ho_results[lbl_ho] = (p1_t, p1_f, p2_t, p2_f)

    # -----------------------------------------------------------------------
    # 2C: Step-7 Honest Go / Partial-Go / No-Go Verdict & (d1/m, d2/m) Boundary Map
    # -----------------------------------------------------------------------
    gs = p1_data["glob_summary"]
    pb4 = gs[(4, "PieceB_ALL")]
    p12_4 = gs[(4, "PieceB_P1P2R")]
    d58_4 = gs.get((4, "dmax_(1.5m,15/8)"), gs[(4, "PieceB_<=5/8")])

    print("\n" + "=" * 116)
    print("[STEP 7] Honest Red-Team Verdict & Exact (d_1/m, d_2/m) Phase-Boundary Map (q = 3 Piece B)")
    print("=" * 116)
    print("  1. VERDICT ON STANDALONE PIECE-B FROBENIUS-LATTICE 5/8-DISPERSION:  NO-GO (Fixed-D_1 / Single-Slice CS)")
    print("     VERDICT ON JOINT M_glob / T_avg COUPLED WITH PIECE B:             PARTIAL GO (Clean MP bulk, needs k>=3 / R_A2=O(1))")
    print("     OVERALL ANSWER TO @429349613's +14.72% UNCONDITIONAL QUESTION:    NO-GO for extending S114 via D_1-lattice dispersion alone.")
    print("")
    print("  2. EXACT MATHEMATICAL WHY (3 Independent Exact Obstructions):")
    print("     (i)  Outer-Diagonal CS Stall at d_1 > m (beta > 1): Because G = T A_2^3 - A_1^3 has X^{-1/3} fiber sparsity")
    print("          (3^{2m} coprime pairs inside 3^{3m+1} monics), Lambda_{D1} has size ~ 3^{2m - d_1}. Applying CS over (D_1, y)")
    print("          gives diagonal exponent (5 + d_1/m)/2 * m, which equals trivial 3m ALREADY at d_1 = m and exceeds 3m for ALL d_1 > m!")
    print("          Even CS over D_1 alone leaves off-diagonal (A_1,A_2)!=(A_1',A_2') decoupled in y, y' with D_1 pinned to")
    print("          divisors of A_1 A_2' - A_1' A_2 (deg <= 2m), stalling at 3^{3m}.")
    print("     (ii) Weil / Dual-Lattice Threshold at d_1 > 4m/3 (beta > 4/3): At d_1 > 4m/3, |Lambda_{D1}| = 3^{2m - d_1} drops")
    print("          strictly below sqrt(|D_1|) = 3^{d_1/2} (and below dual length 3^{2d_1 - 2m}), so 1D/2D Weil or Polya-Vinogradov")
    print("          modulo D_1 saves NOTHING even ignoring D_2 and psi_{A2}.")
    print("     (iii) Swapped Order & Minkowski Coordinates Hit D_2-Coupling + Rank-1 Ceiling: Swapping D_1 <-> D_2 forces")
    print("          min(d_1, d_2) in [m+1, 1.5m] (100% > m on ALL 5/8-factorable splits!). Minkowski reduction gives")
    print("          D_2(p_1, p_2) = p_1^3 Q_1 + p_2^3 Q_2 with mu_1 + mu_2 = d_1 and mu_2 <= m, so p_2 collapses to a")
    print("          constant (rank-1 ceiling) whenever mu_2 = m, while D_2 (deg >= 9m/8 > m) and A_2 vary with (p_1, p_2),")
    print("          blocking Poisson completion modulo D_2 and stalling 2D Poisson mod D_1 at d_1 = m.")
    print("")
    print("  3. EXACT (d_1/m, d_2/m) PHASE-BOUNDARY MAP (d_1 + d_2 = 3m + 1, Piece B = d_max in (m, 2m]):")
    print("     - [d_1/m <= 1,      d_2/m >= 2    ]: Piece A / smooth-divisor zone (Lambda_{D1} >= 3^m, rank-2 box >= |D1|; D2 > 2m rank-1).")
    print("     - (1 < d_1/m <= 4/3, 5/3 <= d_2/m < 2]: CS-(A1) diag (5+beta)/2 > 3 STALLS; |Lambda_{D1}| in [3^{2m/3}, 3^m) > sqrt(|D1|),")
    print("                                             still < sqrt(|D2|) and blocked by D_2-coupling.")
    print("     - (4/3 < d_1/m <= 3/2, 3/2 <= d_2/m < 5/3]: |Lambda_{D1}| < sqrt(|D1|); D_1-modulo dispersion completely sub-Weil;")
    print("                                             covers lower half of P_1 P_2 R.")
    print("     - (3/2 < d_1/m <= 15/8, 9/8 <= d_2/m < 3/2]: Upper 5/8 factorable shell (swap D_1<->D_2 sends to (1, 1.5]);")
    print("                                             |Lambda_{D1}| down to 3^{m/8}, rank-1 mu2==m ceiling frequent).")
    print("     - (15/8 < d_1/m <= 2,   1 <= d_2/m < 9/8]: Beyond 5/8 ceiling (tiny cofactor edge).")
    print("")
    print("  4. COUPLED JOINT M_glob & T_avg POSITIVE MARGIN (PARTIAL GO):")
    print(f"     - Keeping ALL (A_1, A_2) together inside M_glob & T_avg preserves clean MP dispersion across ALL Piece B slices at m=4:")
    print(f"       * PieceB_ALL  ({pb4['R']}x6561): M_glob sv1/MP={pb4['st_2m']['sv1_mp']:.4f}, CS/3^3m={pb4['cs_m_over_3m']:.4f}, Tr3/MP={pb4['st_2m']['tr3_over_mp']:.3f} | "
          f"T_avg sv1/MP={pb4['st_T']['sv1_mp']:.4f}, R_A2={pb4['r_a2']:.3f}, CS_T/3^2.5m={pb4['cs_T_over_25m']:.4f}")
    print(f"       * PieceB_P1P2R({p12_4['R']}x6561): M_glob sv1/MP={p12_4['st_2m']['sv1_mp']:.4f}, CS/3^3m={p12_4['cs_m_over_3m']:.4f}, Tr3/MP={p12_4['st_2m']['tr3_over_mp']:.3f} | "
          f"T_avg sv1/MP={p12_4['st_T']['sv1_mp']:.4f}, R_A2={p12_4['r_a2']:.3f}, CS_T/3^2.5m={p12_4['cs_T_over_25m']:.4f}")
    print(f"       * dmax_(1.5,15/8]({d58_4['R']}x6561): M_glob sv1/MP={d58_4['st_2m']['sv1_mp']:.4f}, CS/3^3m={d58_4['cs_m_over_3m']:.4f}, Tr3/MP={d58_4['st_2m']['tr3_over_mp']:.3f}")
    print(f"     - Held-Out Red-Team Audit: 100% separation across ALL 8 unseen m=3 slices & 7 unseen m=4 slices (0 leaks!).")
    print(f"  Part 2 completed cleanly in {time.perf_counter() - t0:.2f}s.\n")
    return {"tau_1": tau_1, "tau_2": tau_2, "ho_results": ho_results}


def main() -> None:
    t_start = time.perf_counter()
    print("Odd-q Compact-Box Lab -- Experiment 31: Q3 Piece-B Frobenius-Lattice 5/8-Dispersion Audit")
    print(f"Start: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")

    lib = get_c_accel()
    m_data = run_part0_lattice_and_factor_audit(lib)
    p1_data = run_part1_step6_and_mechanisms(lib, m_data)
    run_part2_redteam_and_verdict(lib, m_data, p1_data)

    print(f"ALL ASSERTIONS PASSED (0 mismatches, 0 held-out leaks). Total runtime: {time.perf_counter() - t_start:.2f}s. EXIT=0")


if __name__ == "__main__":
    main()
