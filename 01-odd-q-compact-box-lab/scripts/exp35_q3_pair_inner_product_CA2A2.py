#!/usr/bin/env python3
"""
exp35_q3_pair_inner_product_CA2A2.py
Author: nap

Odd-q Compact-Box Lab -- Experiment 35 (q = 3, n = 3m + 2):
Q3 Pair-Inner-Product C_{A2, A2'} Proof Architect (Off-Diagonal k = 1 Closure Audit)

Context:
  Exp 30 unconditionally proved Diag_{A2=A2'} <= 3^{4m+2} + C_eps * 3^{4.5m + eps*m}
  << 3^{5m - (0.5 - eps)*m} across 100% of fibers (Piece A + Piece B + Smooth).
  Only I_off = sum_{A2 != A2'} C_{A2, A2'} remains open to close k = 1 global 2-point Chowla
  at fixed q = 3 unconditionally. This experiment conducts an exhaustive exact + Red-Team
  analytic audit of C_{A2, A2'} and C_{A2, A2'}^W across m = 1..4 (72 / 702 / 6,480 pairs):

  1. Part 0 -- Exact Pairwise C_{A2, A2'} & C_{A2, A2'}^W Formulas & Delta A2 Stratification:
     - 0-mismatch verification of C_{A2, A2'} = <T_{A2}, T_{A2'}>_F and
       C_{A2, A2'}^W = 3^{-m} <W_{A2}, W_{A2'}>_F = <T_{L, A2}, T_{L, A2'}>_F in Z,
       plus exact theorem deg(A2' - A2) = 0 => C_{A2, A2'}^W == C_{A2, A2'}.
     - Stratification of C_T, C_W, |C_T|, max|C|, RMS|C|, and max|C|/RMS|C| by
       deg(A2' - A2) in {0, ..., m-1}, deg gcd(A2, A2'), cube Delta A2, and top-10 pairs.

  2. Part 1 -- Four Multi-Variable Step-6 Analytic Attacks (NOT Freezing A1) & Exponent Ledger:
     - (a) Joint (A1, y0) (2m+1 vars) in C_{A2, A2'}^W: exact 0-mismatch dual formula with
           cross-phase psi(y0 A1^{-1}(1/A2 - 1/A2')) = psi_{A2 A2'}(y0 Q12 Delta A2),
           exact psi cancellation (C^W vs C^{Khat}), and bilinear CS (y0-outer & A1-outer
           with diagonal/off-diagonal splits & 4th-moment CS).
     - (b) Joint (A1, u1, u2) algebraic telescoping & y0-orthogonality thresholds:
           0-mismatch proof of res_inf(y0 * (w_1/G_1 + Q_1/A2)) = res_inf(y0 * S'_1 / A2),
           exact (u1, u2) formulas for C_T and C_W, and exact y0-truncation thresholds
           deg(S1' A2' - S2' A2) < 2m - k across k = 0..m.
     - (c) Fixed-difference Delta A2 = A2' - A2 averaging (G1 - G2 = -T * (Delta A2)^3):
           exact cancellation inside sum_{A2} C_{A2, A2 + Delta A2} across all Delta A2 != 0.
     - (d) Shared-factor gcd(G1, G2) = gcd(G1, T * Delta A2) resonance audit across deg 0..m.
     - Rigorous Step-6 Fraction Exponent Ledger comparing all attacks against 3^{3m} / 3^{5m}.

  3. Part 2 -- Red-Team Fakes & Held-Out Separation (m = 2 -> m = 3, 4):
     - Adversarial Fakes: SmallDeltaA2_Resonant_Fake, CrossPhase_Locked_Fake, f_evil.
     - 2 frozen m = 2 observables tested on unseen m = 3 (incl. unseen AGL1 orbits) & m = 4 slices,
       followed by an honest Go / Conditional-Go / No-Go verdict.
"""

from __future__ import annotations

import cmath
import ctypes
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)


# ---------------------------------------------------------------------------
# Section 0: Exact F_3[T] Arithmetic, Sieve, & Pure-Python Reference Helpers
# ---------------------------------------------------------------------------

Poly = tuple[int, ...]
W3 = cmath.exp(2j * math.pi / 3.0)


def poly_trim(coeffs: list[int] | tuple[int, ...]) -> Poly:
    i = len(coeffs) - 1
    while i >= 0 and coeffs[i] % 3 == 0:
        i -= 1
    return () if i < 0 else tuple(c % 3 for c in coeffs[: i + 1])


def poly_str(p: Poly) -> str:
    if not p:
        return "0"
    terms: list[str] = []
    for i in range(len(p) - 1, -1, -1):
        c = p[i]
        if c == 0:
            continue
        if i == 0:
            terms.append(f"{c}")
        elif i == 1:
            terms.append("T" if c == 1 else "2T")
        else:
            terms.append(f"T^{i}" if c == 1 else f"2T^{i}")
    return "+".join(terms)


def poly_add(a: Poly, b: Poly) -> Poly:
    la, lb = len(a), len(b)
    n = la if la >= lb else lb
    return poly_trim([((a[i] if i < la else 0) + (b[i] if i < lb else 0)) % 3 for i in range(n)])


def poly_sub(a: Poly, b: Poly) -> Poly:
    la, lb = len(a), len(b)
    n = la if la >= lb else lb
    return poly_trim([((a[i] if i < la else 0) - (b[i] if i < lb else 0)) % 3 for i in range(n)])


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
    return a if a[-1] == 1 else tuple((2 * c) % 3 for c in a)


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


def is_poly_cube(p: Poly) -> bool:
    if not p:
        return True
    return all(p[i] == 0 for i in range(len(p)) if i % 3 != 0)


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


def agl1_orbit(p: Poly) -> tuple[Poly, ...]:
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
    return tuple(sorted(orb))


def build_chi_table(P: Poly) -> list[int]:
    d = len(P) - 1
    N = 3 ** d
    chi = [0] * N
    for idx in range(1, N):
        chi[idx] = chi3_poly(itop(idx), P)
    return chi


def fft3_cpx(arr: list[complex], d: int) -> list[complex]:
    n = 3 ** d
    out = list(arr)
    w1, w2 = W3, W3 * W3
    step = 1
    for _ in range(d):
        jump = step * 3
        for base in range(0, n, jump):
            for off in range(step):
                i0 = base + off
                i1 = i0 + step
                i2 = i1 + step
                x0, x1, x2 = out[i0], out[i1], out[i2]
                out[i0] = x0 + x1 + x2
                out[i1] = x0 + w1 * x1 + w2 * x2
                out[i2] = x0 + w2 * x1 + w1 * x2
        step = jump
    return out


class FastF3Sieve:
    def __init__(self, max_deg: int) -> None:
        self.max_deg = max_deg
        self.q_pows = [3 ** d for d in range(max_deg + 2)]
        n_total = self.q_pows[max_deg + 1]
        self.polys = [itop(i) for i in range(n_total)]
        self.is_irr = bytearray(n_total)
        for d in range(1, max_deg + 1):
            lo, hi = self.q_pows[d], 2 * self.q_pows[d]
            for idx in range(lo, hi):
                self.is_irr[idx] = 1
        for d in range(1, max_deg // 2 + 1):
            lo, hi = self.q_pows[d], 2 * self.q_pows[d]
            for pidx in range(lo, hi):
                if not self.is_irr[pidx]:
                    continue
                P = self.polys[pidx]
                for dq in range(d, max_deg - d + 1):
                    qlo, qhi = self.q_pows[dq], 2 * self.q_pows[dq]
                    for qidx in range(qlo, qhi):
                        self.is_irr[ptoi(poly_mul(P, self.polys[qidx]))] = 0


def build_V_laurent_perm(m: int, A2s: list[Poly]) -> tuple[list[list[complex]], list[int], dict[Poly, list[int]]]:
    ny0 = 3 ** m
    polys = [itop(i) for i in range(ny0)]
    Tm = (0,) * m + (1,)
    inv_sm2 = 3.0 ** (-m / 2.0)

    rev_idx = [0] * ny0
    for li in range(ny0):
        r = 0
        x = li
        for _ in range(m):
            r = r * 3 + (x % 3)
            x //= 3
        rev_idx[li] = r

    V = [[0j] * ny0 for _ in range(ny0)]
    for y0i in range(ny0):
        y0c = [(y0i // (3 ** j)) % 3 for j in range(m)]
        for li in range(ny0):
            lc = [(li // (3 ** (m - 1 - j))) % 3 for j in range(m)]
            dp = sum(y0c[j] * lc[j] for j in range(m)) % 3
            V[y0i][li] = inv_sm2 * (W3 ** dp)

    perm_L_to_Sp: dict[Poly, list[int]] = {}
    for A2 in A2s:
        perm = [0] * ny0
        for li in range(ny0):
            Sp, _ = poly_divmod(poly_mul(A2, polys[li]), Tm)
            perm[li] = ptoi(Sp)
        perm_L_to_Sp[A2] = perm
    return V, rev_idx, perm_L_to_Sp


def ols_slope(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / den if den > 0 else 0.0


# ---------------------------------------------------------------------------
# Section 1: C++ OpenMP Engine (Exact Z[w_3], Pair Grams, CS, & gcd(G1, G2))
# ---------------------------------------------------------------------------

CPP_ENGINE_SRC = r"""
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <omp.h>

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

extern "C" {

static inline void idx_to_poly(int idx, int8_t *c, int max_len, int &deg) {
    deg = -1;
    for (int i = 0; i < max_len; i++) {
        int r = idx % 3;
        c[i] = (int8_t)r;
        if (r != 0) deg = i;
        idx /= 3;
    }
}

static inline int poly_mod_monic_c(int8_t *a, int da, const int8_t *m, int dm) {
    if (dm <= 0) return -1;
    for (int k = da - dm; k >= 0; k--) {
        int rc = a[k + dm];
        if (rc) {
            for (int j = 0; j < dm; j++) {
                int mj = m[j];
                if (mj) {
                    int v = a[k + j] - rc * mj;
                    v %= 3;
                    if (v < 0) v += 3;
                    a[k + j] = (int8_t)v;
                }
            }
            a[k + dm] = 0;
        }
    }
    int d = (da < dm - 1) ? da : (dm - 1);
    while (d >= 0 && a[d] == 0) d--;
    return d;
}

static inline int poly_gcd_deg_c(const int8_t *a_in, int da_in, const int8_t *b_in, int db_in) {
    int8_t a[20], b[20], tmp[20];
    if (da_in < 0) return db_in;
    if (db_in < 0) return da_in;
    memcpy(a, a_in, (size_t)(da_in + 1));
    memcpy(b, b_in, (size_t)(db_in + 1));
    int da = da_in, db = db_in;
    while (db >= 0) {
        if (db == 0) return 0;
        // Make b monic before poly_mod_monic_c
        int inv_lc = b[db]; // 1 or 2 -> inverse in F_3 is itself!
        if (inv_lc == 2) {
            for (int i = 0; i <= db; i++) if (b[i]) b[i] = (int8_t)(3 - b[i]);
        }
        da = poly_mod_monic_c(a, da, b, db);
        if (da >= 0) memcpy(tmp, a, (size_t)(da + 1));
        memcpy(a, b, (size_t)(db + 1));
        if (da >= 0) memcpy(b, tmp, (size_t)(da + 1));
        int t = da;
        da = db;
        db = t;
    }
    return da;
}

static int chi3_poly_c(const int8_t *u_in, int du_in, const int8_t *p_in, int dp_in) {
    int8_t u[20], p[20], tmp[20];
    if (du_in < 0) return 0;
    memcpy(u, u_in, (size_t)(du_in + 1));
    memcpy(p, p_in, (size_t)(dp_in + 1));
    int du = du_in, dp = dp_in;
    du = poly_mod_monic_c(u, du, p, dp);
    int v = 1;
    while (dp > 0) {
        if (du < 0) return 0;
        if (dp & 1) {
            int ce = (u[du] == 1) ? 1 : -1;
            int sgn = (du & 1) ? -1 : 1;
            v *= ce * sgn;
        }
        if (u[du] == 2) {
            for (int i = 0; i <= du; i++) {
                if (u[i]) u[i] = (int8_t)(3 - u[i]);
            }
        }
        dp = poly_mod_monic_c(p, dp, u, du);
        if (dp >= 0) memcpy(tmp, p, (size_t)(dp + 1));
        memcpy(p, u, (size_t)(du + 1));
        if (dp >= 0) memcpy(u, tmp, (size_t)(dp + 1));
        int t = dp;
        dp = du;
        du = t;
    }
    return v;
}

// Fast exact m <= 3 T_A2 builder using OpenMP
EXPORT void build_T_le3_omp(
    int m,
    int nA2,
    int ny0,
    int nA1,
    const int32_t *A2_idx,
    const int8_t *cop_flat,
    const int32_t *sp_perm_flat,
    int32_t *out_T_flat
) {
    int nA0 = nA1;
    #pragma omp parallel for schedule(dynamic, 1)
    for (int ia = 0; ia < nA2; ia++) {
        int8_t A2[8];
        int dA2;
        idx_to_poly(A2_idx[ia], A2, m + 1, dA2);
        int8_t tA23[16];
        memset(tA23, 0, sizeof(tA23));
        for (int i = 0; i <= m; i++) tA23[3 * i + 1] = A2[i];

        std::vector<int8_t> A0A2_c(nA0 * 16, 0);
        for (int a0i = 0; a0i < nA0; a0i++) {
            int8_t A0[8];
            int dA0;
            idx_to_poly(a0i, A0, m + 1, dA0);
            int8_t *dst = &A0A2_c[a0i * 16];
            for (int i = 0; i <= dA0; i++) {
                if (A0[i]) {
                    for (int j = 0; j <= m; j++) {
                        dst[i + j] = (int8_t)((dst[i + j] + A0[i] * A2[j]) % 3);
                    }
                }
            }
        }

        for (int c = 0; c < nA1; c++) {
            if (!cop_flat[ia * nA1 + c]) {
                for (int si = 0; si < ny0; si++) out_T_flat[(ia * ny0 + si) * nA1 + c] = 0;
                continue;
            }
            int8_t A1[8];
            int dA1;
            idx_to_poly(c, A1, m + 1, dA1);
            int8_t A1_2[16];
            memset(A1_2, 0, sizeof(A1_2));
            for (int i = 0; i <= dA1; i++) {
                if (A1[i]) {
                    for (int j = 0; j <= dA1; j++) {
                        A1_2[i + j] = (int8_t)((A1_2[i + j] + A1[i] * A1[j]) % 3);
                    }
                }
            }
            int8_t G[16];
            int dG = 3 * m + 1;
            memcpy(G, tA23, sizeof(G));
            for (int i = 0; i <= dA1; i++) {
                int v = G[3 * i] - A1[i];
                if (v < 0) v += 3;
                G[3 * i] = (int8_t)v;
            }

            // Evaluate chi_G(x * (x + A2)) for all deg x <= 2m (3^{2m+1} values)
            int nu = 3 * ny0 * ny0;
            std::vector<int8_t> pair_x(nu, 0);
            for (int xi = 0; xi < nu; xi++) {
                int8_t x1[12], x2[12], prod[20];
                int dx1;
                idx_to_poly(xi, x1, 2 * m + 1, dx1);
                memset(x2, 0, sizeof(x2));
                int dx2 = -1;
                for (int i = 0; i <= 2 * m; i++) {
                    int v = (x1[i] + (i <= m ? A2[i] : 0)) % 3;
                    x2[i] = (int8_t)v;
                    if (v) dx2 = i;
                }
                if (dx1 < 0 || dx2 < 0) {
                    pair_x[xi] = 0;
                    continue;
                }
                memset(prod, 0, sizeof(prod));
                for (int i = 0; i <= dx1; i++) {
                    if (x1[i]) {
                        for (int j = 0; j <= dx2; j++) {
                            prod[i + j] = (int8_t)((prod[i + j] + x1[i] * x2[j]) % 3);
                        }
                    }
                }
                int dp = dx1 + dx2;
                while (dp >= 0 && prod[dp] == 0) dp--;
                pair_x[xi] = (int8_t)chi3_poly_c(prod, dp, G, dG);
            }

            int r1_idx = 0;
            {
                int8_t tmp[16];
                memcpy(tmp, A1_2, sizeof(tmp));
                int dtmp = 2 * m;
                while (dtmp >= 0 && tmp[dtmp] == 0) dtmp--;
                int dr = poly_mod_monic_c(tmp, dtmp, A2, m);
                for (int i = dr; i >= 0; i--) r1_idx = r1_idx * 3 + tmp[i];
            }

            int32_t raw[32];
            for (int si = 0; si < ny0; si++) {
                int8_t S[8];
                int dS;
                idx_to_poly(si, S, m, dS);
                int32_t acc = 0;
                for (int a0i = 0; a0i < nA0; a0i++) {
                    const int8_t *base = &A0A2_c[a0i * 16];
                    int xidx = 0;
                    int p3 = 1;
                    for (int i = 0; i <= 2 * m; i++) {
                        int c_i = base[i] + (i < m ? S[i] : 0);
                        c_i %= 3;
                        xidx += c_i * p3;
                        p3 *= 3;
                    }
                    acc += pair_x[xidx];
                }
                raw[si] = acc;
            }

            // S' -> S_raw = (A1^3 S' mod A2) - r1
            int32_t sub_idx[32];
            for (int si = 0; si < ny0; si++) {
                int8_t sa[8], sb[8];
                int da, db;
                idx_to_poly(si, sa, m, da);
                idx_to_poly(r1_idx, sb, m, db);
                int v = 0, p3 = 1;
                for (int i = 0; i < m; i++) {
                    int d = (sa[i] - sb[i] + 3) % 3;
                    v += d * p3;
                    p3 *= 3;
                }
                sub_idx[si] = v;
            }

            const int32_t *perm_c = &sp_perm_flat[(ia * nA1 + c) * ny0];
            for (int spi = 0; spi < ny0; spi++) {
                out_T_flat[(ia * ny0 + spi) * nA1 + c] = raw[sub_idx[perm_c[spi]]];
            }
        }
    }
}

// Fast batch chi_P table builder by squaring mod P (deg 1..8)
EXPORT void build_chi_tables_batch_omp(
    int n_primes,
    const int32_t *prime_idxs,
    const int32_t *prime_degs,
    const int32_t *prime_offs,
    int8_t *out_tables
) {
    int pow3[10] = {1, 3, 9, 27, 81, 243, 729, 2187, 6561, 19683};
    #pragma omp parallel for schedule(dynamic, 8)
    for (int pi = 0; pi < n_primes; pi++) {
        int d = prime_degs[pi];
        int N = pow3[d];
        int8_t P[12];
        int dP_chk;
        idx_to_poly(prime_idxs[pi], P, d + 1, dP_chk);
        int8_t *tbl = &out_tables[prime_offs[pi]];
        tbl[0] = 0;
        for (int k = 1; k < N; k++) tbl[k] = -1;

        for (int y = 1; y < N; y++) {
            int8_t yc[10];
            int tmp = y;
            for (int i = 0; i < d; i++) {
                yc[i] = (int8_t)(tmp % 3);
                tmp /= 3;
            }
            int8_t sq[20];
            memset(sq, 0, sizeof(sq));
            for (int i = 0; i < d; i++) {
                int ci = yc[i];
                if (!ci) continue;
                sq[2 * i] += (int8_t)(ci * ci);
                for (int j = i + 1; j < d; j++) {
                    if (yc[j]) sq[i + j] += (int8_t)(2 * ci * yc[j]);
                }
            }
            int ds = -1;
            for (int k = 2 * d - 2; k >= 0; k--) {
                int v = sq[k] % 3;
                sq[k] = (int8_t)v;
                if (v != 0 && ds < 0) ds = k;
            }
            poly_mod_monic_c(sq, ds, P, d);
            int sidx = 0;
            for (int k = d - 1; k >= 0; k--) sidx = sidx * 3 + sq[k];
            tbl[sidx] = 1;
        }
        if (d & 1) {
            for (int k = 1; k < N; k++) tbl[k] = (int8_t)(-tbl[k]);
        }
    }
}

// Fast geometry tables: res_Sp_y0, res_y0_Q, and sp_perm_flat
EXPORT void build_m_geom_tables_omp(
    int m,
    int nA2,
    int ny0,
    int nA1,
    const int32_t *A2_idx,
    const int8_t *cop_flat,
    const int32_t *Q_idx_flat,
    int8_t *out_res_Sp_y0,
    int8_t *out_res_y0_Q,
    int32_t *out_sp_perm
) {
    int pow3[7] = {1, 3, 9, 27, 81, 243, 729};
    #pragma omp parallel for schedule(dynamic, 1)
    for (int ia = 0; ia < nA2; ia++) {
        int8_t A2[8];
        int dA2;
        idx_to_poly(A2_idx[ia], A2, m + 1, dA2);

        for (int y0i = 0; y0i < ny0; y0i++) {
            int8_t y0[8];
            int dy0;
            idx_to_poly(y0i, y0, m, dy0);
            for (int si = 0; si < ny0; si++) {
                int8_t Sp[8];
                int dSp;
                idx_to_poly(si, Sp, m, dSp);
                if (dy0 < 0 || dSp < 0) {
                    out_res_Sp_y0[(ia * ny0 + y0i) * ny0 + si] = 0;
                    continue;
                }
                int8_t prod[16];
                memset(prod, 0, sizeof(prod));
                for (int i = 0; i <= dy0; i++) {
                    if (y0[i]) {
                        for (int j = 0; j <= dSp; j++) {
                            prod[i + j] = (int8_t)((prod[i + j] + y0[i] * Sp[j]) % 3);
                        }
                    }
                }
                int dp = dy0 + dSp;
                while (dp >= 0 && prod[dp] == 0) dp--;
                poly_mod_monic_c(prod, dp, A2, m);
                out_res_Sp_y0[(ia * ny0 + y0i) * ny0 + si] = prod[m - 1];
            }
        }

        for (int c = 0; c < nA1; c++) {
            if (!cop_flat[ia * nA1 + c]) continue;
            int8_t Q[8];
            int dQ;
            idx_to_poly(Q_idx_flat[ia * nA1 + c], Q, m, dQ);
            for (int y0i = 0; y0i < ny0; y0i++) {
                int8_t y0[8];
                int dy0;
                idx_to_poly(y0i, y0, m, dy0);
                if (dy0 < 0 || dQ < 0) {
                    out_res_y0_Q[(ia * nA1 + c) * ny0 + y0i] = 0;
                    continue;
                }
                int8_t prod[16];
                memset(prod, 0, sizeof(prod));
                for (int i = 0; i <= dy0; i++) {
                    if (y0[i]) {
                        for (int j = 0; j <= dQ; j++) {
                            prod[i + j] = (int8_t)((prod[i + j] + y0[i] * Q[j]) % 3);
                        }
                    }
                }
                int dp = dy0 + dQ;
                while (dp >= 0 && prod[dp] == 0) dp--;
                poly_mod_monic_c(prod, dp, A2, m);
                out_res_y0_Q[(ia * nA1 + c) * ny0 + y0i] = prod[m - 1];
            }

            // S' -> A1^3 S' mod A2
            int8_t A1[8];
            int dA1;
            idx_to_poly(c, A1, m + 1, dA1);
            int8_t a13_sh[20];
            int b_sh[6];
            for (int j = 0; j < m; j++) {
                memset(a13_sh, 0, sizeof(a13_sh));
                for (int i = 0; i <= dA1; i++) a13_sh[3 * i + j] = A1[i];
                int da = (dA1 >= 0) ? (3 * dA1 + j) : -1;
                int dr = poly_mod_monic_c(a13_sh, da, A2, m);
                int idx = 0;
                for (int k = dr; k >= 0; k--) idx = idx * 3 + a13_sh[k];
                b_sh[j] = idx;
            }
            int32_t *perm_c = &out_sp_perm[(ia * nA1 + c) * ny0];
            for (int spi = 0; spi < ny0; spi++) {
                int acc[6] = {0, 0, 0, 0, 0, 0};
                int x = spi;
                for (int j = 0; j < m; j++) {
                    int cj = x % 3;
                    x /= 3;
                    if (cj) {
                        int bj = b_sh[j];
                        for (int t = 0; t < m; t++) {
                            acc[t] = (acc[t] + cj * ((bj / pow3[t]) % 3)) % 3;
                        }
                    }
                }
                int v = 0;
                for (int t = m - 1; t >= 0; t--) v = v * 3 + acc[t];
                perm_c[spi] = v;
            }
        }
    }
}

// Fast full m=4 T_{A2} builder in OpenMP
EXPORT void build_m4_T_all_omp(
    int nA2,
    const int32_t *A2_idx,
    const int8_t *cop_flat,
    int n_le5,
    const int32_t *le5_pidx,
    const int32_t *le5_pdeg,
    const int32_t *le5_tbl_off,
    const int8_t *le5_tbl_flat,
    int n_gt5,
    const int32_t *gt5_pidx,
    const int32_t *gt5_pdeg,
    const int32_t *gt5_tbl_off,
    const int8_t *gt5_tbl_flat,
    const int32_t *sub5_flat,
    const int32_t *sub4_flat,
    const int32_t *add4_flat,
    int n_fac_steps,
    const int32_t *fac_idx,
    const int32_t *fac_pidx,
    const int32_t *fac_qidx,
    int n_non_monic,
    const int32_t *nm_idx2,
    const int32_t *nm_idx1,
    const int32_t *sp_perm_flat,
    int32_t *out_T_flat
) {
    const int nA1 = 243;
    const int ny0 = 81;

    // Precompute A1^3 mod P for all primes
    std::vector<int32_t> le5_a13(n_le5 * 243, 0);
    std::vector<int32_t> gt5_a13l(n_gt5 * 243, 0);
    std::vector<int32_t> gt5_a13h(n_gt5 * 243, 0);

    std::vector<int8_t> A13_poly(243 * 16, 0);
    std::vector<int> A13_deg(243, -1);
    std::vector<int8_t> A12_poly(243 * 16, 0);
    std::vector<int> A12_deg(243, -1);
    for (int c = 0; c < 243; c++) {
        int8_t A1[8];
        int dA1;
        idx_to_poly(c, A1, 5, dA1);
        for (int i = 0; i <= dA1; i++) A13_poly[c * 16 + 3 * i] = A1[i];
        A13_deg[c] = (dA1 >= 0) ? 3 * dA1 : -1;
        for (int i = 0; i <= dA1; i++) {
            if (A1[i]) {
                for (int j = 0; j <= dA1; j++) {
                    A12_poly[c * 16 + i + j] = (int8_t)((A12_poly[c * 16 + i + j] + A1[i] * A1[j]) % 3);
                }
            }
        }
        int d2 = (dA1 >= 0) ? 2 * dA1 : -1;
        while (d2 >= 0 && A12_poly[c * 16 + d2] == 0) d2--;
        A12_deg[c] = d2;
    }

    #pragma omp parallel for schedule(dynamic, 8)
    for (int i = 0; i < n_le5; i++) {
        int8_t P[12];
        int dP = le5_pdeg[i], dP_chk;
        idx_to_poly(le5_pidx[i], P, dP + 1, dP_chk);
        for (int c = 0; c < 243; c++) {
            int8_t tmp[16];
            memcpy(tmp, &A13_poly[c * 16], 16);
            int dr = poly_mod_monic_c(tmp, A13_deg[c], P, dP);
            int v = 0;
            for (int k = dr; k >= 0; k--) v = v * 3 + tmp[k];
            le5_a13[i * 243 + c] = v;
        }
    }

    #pragma omp parallel for schedule(dynamic, 16)
    for (int i = 0; i < n_gt5; i++) {
        int8_t P[12];
        int dP = gt5_pdeg[i], dP_chk;
        idx_to_poly(gt5_pidx[i], P, dP + 1, dP_chk);
        for (int c = 0; c < 243; c++) {
            int8_t tmp[16];
            memcpy(tmp, &A13_poly[c * 16], 16);
            int dr = poly_mod_monic_c(tmp, A13_deg[c], P, dP);
            int v = 0;
            for (int k = dr; k >= 0; k--) v = v * 3 + tmp[k];
            gt5_a13l[i * 243 + c] = v % 243;
            gt5_a13h[i * 243 + c] = v / 243;
        }
    }

    // Per-A2 geometry and T*A2^3 mod P
    std::vector<int32_t> le5_tv(nA2 * n_le5, 0);
    std::vector<int32_t> gt5_tvl(nA2 * n_gt5, 0);
    std::vector<int32_t> gt5_tvh(nA2 * n_gt5, 0);
    std::vector<int32_t> y_plus_a2_all(nA2 * 19683, 0);
    std::vector<int32_t> x_by_s_all(nA2 * 81 * 243, 0);
    std::vector<int32_t> r1_by_c_all(nA2 * 243, 0);

    #pragma omp parallel for schedule(dynamic, 1)
    for (int ia = 0; ia < nA2; ia++) {
        int8_t A2[8];
        int dA2;
        idx_to_poly(A2_idx[ia], A2, 5, dA2);
        int8_t tA23[16];
        memset(tA23, 0, sizeof(tA23));
        for (int i = 0; i <= 4; i++) tA23[3 * i + 1] = A2[i];

        for (int i = 0; i < n_le5; i++) {
            int8_t P[12], tmp[16];
            int dP = le5_pdeg[i], dP_chk;
            idx_to_poly(le5_pidx[i], P, dP + 1, dP_chk);
            memcpy(tmp, tA23, 16);
            int dr = poly_mod_monic_c(tmp, 13, P, dP);
            int v = 0;
            for (int k = dr; k >= 0; k--) v = v * 3 + tmp[k];
            le5_tv[ia * n_le5 + i] = v;
        }
        for (int i = 0; i < n_gt5; i++) {
            int8_t P[12], tmp[16];
            int dP = gt5_pdeg[i], dP_chk;
            idx_to_poly(gt5_pidx[i], P, dP + 1, dP_chk);
            memcpy(tmp, tA23, 16);
            int dr = poly_mod_monic_c(tmp, 13, P, dP);
            int v = 0;
            for (int k = dr; k >= 0; k--) v = v * 3 + tmp[k];
            gt5_tvl[ia * n_gt5 + i] = v % 243;
            gt5_tvh[ia * n_gt5 + i] = v / 243;
        }

        int a2_i = A2_idx[ia];
        int32_t *ypa = &y_plus_a2_all[ia * 19683];
        for (int y = 0; y < 19683; y++) {
            int ylo = y % 81;
            int yhi = y / 81;
            int vlo = add4_flat[ylo * 81 + (a2_i % 81)];
            // a2_i >= 81 and <= 161, so a2_i / 81 == 1! Wait: A2[4] == 1 -> T^4 coeff is 1!
            int y4 = (yhi % 3 + 1) % 3;
            int vhi = (yhi - (yhi % 3)) + y4;
            ypa[y] = vlo + 81 * vhi;
        }

        int32_t a0a2_idxs[243];
        for (int a0i = 0; a0i < 243; a0i++) {
            int8_t A0[8], prod[12];
            int dA0;
            idx_to_poly(a0i, A0, 5, dA0);
            memset(prod, 0, sizeof(prod));
            for (int i = 0; i <= dA0; i++) {
                if (A0[i]) {
                    for (int j = 0; j <= 4; j++) {
                        prod[i + j] = (int8_t)((prod[i + j] + A0[i] * A2[j]) % 3);
                    }
                }
            }
            int v = 0;
            for (int k = 8; k >= 0; k--) v = v * 3 + prod[k];
            a0a2_idxs[a0i] = v;
        }
        int32_t *xbs = &x_by_s_all[ia * 81 * 243];
        for (int s = 0; s < 81; s++) {
            for (int a0i = 0; a0i < 243; a0i++) {
                int base = a0a2_idxs[a0i];
                xbs[s * 243 + a0i] = add4_flat[(base % 81) * 81 + s] + 81 * (base / 81);
            }
        }
        for (int c = 0; c < 243; c++) {
            int8_t tmp[16];
            memcpy(tmp, &A12_poly[c * 16], 16);
            int dr = poly_mod_monic_c(tmp, A12_deg[c], A2, 4);
            int v = 0;
            for (int k = dr; k >= 0; k--) v = v * 3 + tmp[k];
            r1_by_c_all[ia * 243 + c] = v;
        }
    }

    #pragma omp parallel for schedule(dynamic, 32)
    for (int task = 0; task < nA2 * nA1; task++) {
        int ia = task / nA1;
        int c = task % nA1;
        int32_t *out_col_base = &out_T_flat[ia * ny0 * nA1];
        if (!cop_flat[task]) {
            for (int spi = 0; spi < ny0; spi++) out_col_base[spi * nA1 + c] = 0;
            continue;
        }
        int8_t chi_Y[19683];
        int8_t pair_Y[19683];
        int32_t raw[81];
        int32_t col_S[81];

        memset(chi_Y, 0, sizeof(chi_Y));
        chi_Y[1] = 1;
        chi_Y[2] = -1;

        const int32_t *tv_le5 = &le5_tv[ia * n_le5];
        for (int i = 0; i < n_le5; i++) {
            int tv = tv_le5[i];
            int a13 = le5_a13[i * 243 + c];
            int diff = sub5_flat[tv * 243 + a13];
            chi_Y[le5_pidx[i]] = le5_tbl_flat[le5_tbl_off[i] + diff];
        }
        const int32_t *tvl_gt5 = &gt5_tvl[ia * n_gt5];
        const int32_t *tvh_gt5 = &gt5_tvh[ia * n_gt5];
        for (int i = 0; i < n_gt5; i++) {
            int idx = sub5_flat[tvl_gt5[i] * 243 + gt5_a13l[i * 243 + c]] + 243 * sub4_flat[tvh_gt5[i] * 81 + gt5_a13h[i * 243 + c]];
            chi_Y[gt5_pidx[i]] = gt5_tbl_flat[gt5_tbl_off[i] + idx];
        }
        for (int i = 0; i < n_fac_steps; i++) {
            chi_Y[fac_idx[i]] = (int8_t)(chi_Y[fac_pidx[i]] * chi_Y[fac_qidx[i]]);
        }
        for (int i = 0; i < n_non_monic; i++) {
            chi_Y[nm_idx2[i]] = (int8_t)(-chi_Y[nm_idx1[i]]);
        }
        const int32_t *ypa = &y_plus_a2_all[ia * 19683];
        for (int y = 0; y < 19683; y++) {
            pair_Y[y] = (int8_t)(chi_Y[y] * chi_Y[ypa[y]]);
        }
        const int32_t *xbs = &x_by_s_all[ia * 81 * 243];
        for (int s = 0; s < 81; s++) {
            const int32_t *xs = &xbs[s * 243];
            int32_t acc = 0;
            for (int k = 0; k < 243; k++) acc += pair_Y[xs[k]];
            raw[s] = acc;
        }
        int r1 = r1_by_c_all[ia * 243 + c];
        for (int si = 0; si < 81; si++) {
            col_S[si] = raw[sub4_flat[si * 81 + r1]];
        }
        const int32_t *perm_c = &sp_perm_flat[(ia * nA1 + c) * 81];
        for (int spi = 0; spi < 81; spi++) {
            out_col_base[spi * nA1 + c] = col_S[perm_c[spi]];
        }
    }
}

// Part 2 Red-Team fast OpenMP helpers
EXPORT int compute_T_from_W_real_omp(
    int nA2,
    int ny0,
    int nA1,
    const int8_t *cop_flat,
    const int8_t *res_Sp_y0,
    const double *W_re_flat,
    double *out_T_flat
) {
    int err = 0;
    const double s32 = 0.86602540378443864676; // sqrt(3)/2
    const double inv_ny0 = 1.0 / (double)ny0;
    #pragma omp parallel for reduction(+:err) schedule(dynamic, 1)
    for (int ia = 0; ia < nA2; ia++) {
        const int8_t *rsy = &res_Sp_y0[ia * ny0 * ny0];
        const double *Wia = &W_re_flat[ia * ny0 * nA1];
        double *Tia = &out_T_flat[ia * ny0 * nA1];
        for (int c = 0; c < nA1; c++) {
            if (!cop_flat[ia * nA1 + c]) {
                for (int si = 0; si < ny0; si++) Tia[si * nA1 + c] = 0.0;
                continue;
            }
            for (int si = 0; si < ny0; si++) {
                double re = 0.0, im = 0.0;
                for (int y0 = 0; y0 < ny0; y0++) {
                    double wv = Wia[y0 * nA1 + c];
                    int r = rsy[y0 * ny0 + si];
                    if (r == 0) re += wv;
                    else if (r == 1) { re -= 0.5 * wv; im -= s32 * wv; }
                    else { re -= 0.5 * wv; im += s32 * wv; }
                }
                if (std::abs(im) > 1e-6) err += 1;
                Tia[si * nA1 + c] = re * inv_ny0;
            }
        }
    }
    return err;
}

EXPORT void compute_TL_and_im_omp(
    int m,
    int nA2,
    int ny0,
    int nA1,
    const double *T_flat,
    const int32_t *perm_L_to_Sp_flat,
    const int8_t *cop_flat,
    const int8_t *res_y0_Q,
    double *out_TL_flat,
    double *out_f2_T,
    double *out_im2,
    double *out_tot2
) {
    int pow3[7] = {1, 3, 9, 27, 81, 243, 729};
    const double s32 = 0.86602540378443864676;
    double wr[3] = {1.0, -0.5, -0.5};
    double wi[3] = {0.0, s32, -s32};

    #pragma omp parallel for schedule(dynamic, 1)
    for (int ia = 0; ia < nA2; ia++) {
        const double *Tm = &T_flat[ia * ny0 * nA1];
        const int32_t *perm = &perm_L_to_Sp_flat[ia * ny0];
        double *TL = &out_TL_flat[ia * ny0 * nA1];
        for (int li = 0; li < ny0; li++) {
            int si = perm[li];
            for (int c = 0; c < nA1; c++) TL[li * nA1 + c] = Tm[si * nA1 + c];
        }
        double f2 = 0.0;
        for (int k = 0; k < ny0 * nA1; k++) f2 += Tm[k] * Tm[k];
        out_f2_T[ia] = f2;

        // Precompute res_inf(L * y0 / T^m) for all (y0, L)
        double im2 = 0.0, tot2 = 0.0;
        for (int c = 0; c < nA1; c++) {
            if (!cop_flat[ia * nA1 + c]) continue;
            const int8_t *rq = &res_y0_Q[(ia * nA1 + c) * ny0];
            for (int y0 = 0; y0 < ny0; y0++) {
                int y0c[6];
                for (int j = 0; j < m; j++) y0c[j] = (y0 / pow3[j]) % 3;
                double wre = 0.0, wim = 0.0;
                for (int li = 0; li < ny0; li++) {
                    double tv = TL[li * nA1 + c];
                    if (tv == 0.0) continue;
                    int dp = 0;
                    for (int j = 0; j < m; j++) {
                        int lc_j = (li / pow3[m - 1 - j]) % 3;
                        dp += y0c[j] * lc_j;
                    }
                    dp %= 3;
                    wre += tv * wr[dp];
                    wim += tv * wi[dp];
                }
                int r = rq[y0];
                // conj(w^r) * (wre + i*wim)
                double cre = wr[r], cim = -wi[r];
                double ure = cre * wre - cim * wim;
                double uim = cre * wim + cim * wre;
                im2 += uim * uim;
                tot2 += ure * ure + uim * uim;
            }
        }
        out_im2[ia] = im2;
        out_tot2[ia] = tot2;
    }
}

EXPORT void eval_slice_obs_omp(
    int n_sl,
    int ny0,
    int nA1,
    const int32_t *sl_idx,
    const double *T_flat,
    const double *TL_flat,
    const double *f2_arr,
    double *out_vals // [frob2_T_avg, frob2_TL_avg, max_pair_T, max_pair_W, l1_T, l1_W]
) {
    int dim = ny0 * nA1;
    std::vector<double> ta(dim, 0.0), tla(dim, 0.0);
    for (int k = 0; k < n_sl; k++) {
        int ia = sl_idx[k];
        const double *Ti = &T_flat[ia * dim];
        const double *TLi = &TL_flat[ia * dim];
        for (int p = 0; p < dim; p++) {
            ta[p] += Ti[p];
            tla[p] += TLi[p];
        }
    }
    double f2_T_avg = 0.0, f2_TL_avg = 0.0;
    for (int p = 0; p < dim; p++) {
        f2_T_avg += ta[p] * ta[p];
        f2_TL_avg += tla[p] * tla[p];
    }

    int np = (n_sl * (n_sl - 1)) / 2;
    double max_pT = 0.0, max_pW = 0.0, l1_T = 0.0, l1_W = 0.0;
    #pragma omp parallel for reduction(max:max_pT, max_pW) reduction(+:l1_T, l1_W) schedule(dynamic, 16)
    for (int pid = 0; pid < np; pid++) {
        // Map linear pid -> (a, b) with 0 <= a < b < n_sl
        int a = 0, rem = pid;
        while (rem >= n_sl - 1 - a) {
            rem -= (n_sl - 1 - a);
            a++;
        }
        int b = a + 1 + rem;
        int ia = sl_idx[a];
        int ib = sl_idx[b];
        const double *Ta = &T_flat[ia * dim];
        const double *Tb = &T_flat[ib * dim];
        const double *TLa = &TL_flat[ia * dim];
        const double *TLb = &TL_flat[ib * dim];
        double dotT = 0.0, dotW = 0.0;
        for (int p = 0; p < dim; p++) {
            dotT += Ta[p] * Tb[p];
            dotW += TLa[p] * TLb[p];
        }
        double denom = std::sqrt(f2_arr[ia] * f2_arr[ib]);
        if (denom < 1e-12) denom = 1e-12;
        double aT = std::abs(dotT);
        double aW = std::abs(dotW);
        if (aT / denom > max_pT) max_pT = aT / denom;
        if (aW / denom > max_pW) max_pW = aW / denom;
        l1_T += 2.0 * aT;
        l1_W += 2.0 * aW;
    }
    out_vals[0] = f2_T_avg;
    out_vals[1] = f2_TL_avg;
    out_vals[2] = max_pT;
    out_vals[3] = max_pW;
    out_vals[4] = l1_T;
    out_vals[5] = l1_W;
}

// Compute exact Z[w_3] W_{A2} and integer Khat_{A2} from T_{A2}
EXPORT int compute_WK_exact_omp(
    int m,
    int nA2,
    int ny0,
    int nA1,
    const int32_t *T_flat,
    const int32_t *perm_L_to_Sp_flat,
    const int8_t *cop_flat,
    const int8_t *res_Sp_y0_by_A2,
    const int8_t *res_y0_Q_by_A2_A1,
    int32_t *out_TL_flat,
    int32_t *out_Wa_flat,
    int32_t *out_Wb_flat,
    int32_t *out_Khat_flat
) {
    int err_cnt = 0;
    #pragma omp parallel for reduction(+:err_cnt) schedule(dynamic, 1)
    for (int ia = 0; ia < nA2; ia++) {
        const int32_t *Tm = &T_flat[ia * ny0 * nA1];
        const int32_t *perm = &perm_L_to_Sp_flat[ia * ny0];
        const int8_t *res_sy = &res_Sp_y0_by_A2[ia * ny0 * ny0];
        int32_t *TL = &out_TL_flat[ia * ny0 * nA1];
        int32_t *Wa = &out_Wa_flat[ia * ny0 * nA1];
        int32_t *Wb = &out_Wb_flat[ia * ny0 * nA1];
        int32_t *Kh = &out_Khat_flat[ia * ny0 * nA1];

        for (int li = 0; li < ny0; li++) {
            int si = perm[li];
            for (int c = 0; c < nA1; c++) {
                TL[li * nA1 + c] = Tm[si * nA1 + c];
            }
        }

        for (int c = 0; c < nA1; c++) {
            if (!cop_flat[ia * nA1 + c]) {
                for (int y0 = 0; y0 < ny0; y0++) {
                    Wa[y0 * nA1 + c] = 0;
                    Wb[y0 * nA1 + c] = 0;
                    Kh[y0 * nA1 + c] = 0;
                }
                continue;
            }
            const int8_t *rq = &res_y0_Q_by_A2_A1[(ia * nA1 + c) * ny0];
            for (int y0 = 0; y0 < ny0; y0++) {
                int64_t c0 = 0, c1 = 0, c2 = 0;
                const int8_t *rs = &res_sy[y0 * ny0];
                for (int si = 0; si < ny0; si++) {
                    int32_t tv = Tm[si * nA1 + c];
                    int r = rs[si];
                    if (r == 0) c0 += tv;
                    else if (r == 1) c1 += tv;
                    else c2 += tv;
                }
                // W = c0 + c1*w + c2*(-1 - w) = (c0 - c2) + (c1 - c2)*w
                int32_t wa = (int32_t)(c0 - c2);
                int32_t wb = (int32_t)(c1 - c2);
                Wa[y0 * nA1 + c] = wa;
                Wb[y0 * nA1 + c] = wb;

                // Multiply by psi_{A2}(-y0 * Q) to get Khat (must have b == 0!)
                int neg_r = (3 - rq[y0]) % 3;
                int32_t ka = 0, kb = 0;
                if (neg_r == 0) { ka = wa; kb = wb; }
                else if (neg_r == 1) { ka = -wb; kb = wa - wb; }
                else { ka = wb - wa; kb = -wa; }
                if (kb != 0) err_cnt += 1;
                Kh[y0 * nA1 + c] = ka;
            }
        }
    }
    return err_cnt;
}

// Exhaustive pairwise C_T, C_W, C_Khat, dual psi check, CS bounds, y0-truncation k=0..m, & gcd(G1, G2)
EXPORT int analyze_all_pairs_omp(
    int m,
    int nA2,
    int ny0,
    int nA1,
    const int32_t *A2_idx,
    const int8_t *cop_flat,
    const int32_t *T_flat,
    const int32_t *TL_flat,
    const int32_t *Wa_flat,
    const int32_t *Wb_flat,
    const int32_t *Kh_flat,
    const int8_t *res_y0_Q_by_A2_A1,
    const int8_t *res_y0_Q12_Delta_check, // optional: nullptr if skipped
    int n_pairs,
    const int32_t *pair_i,
    const int32_t *pair_j,
    int64_t *out_CT,
    int64_t *out_CW,
    int64_t *out_CKh,
    int64_t *out_CT_s0,
    int64_t *out_CW_y0,
    int64_t *out_CW_k,       // n_pairs * (m + 1)
    double *out_cs_metrics,  // n_pairs * 10: [By0_W_D, By0_W_O, By0_K_D, By0_K_O, BA1_W_D, BA1_W_O, BA1_K_D, BA1_K_O, max_col_dotT, max_col_dotW]
    int64_t *out_gcdG_stats  // (m + 1) * 3: [col_cnt, signed_sum_T2, abs_sum_T2] per deg(gcd(G1,G2)) in 0..m
) {
    int err_cnt = 0;
    int pow3[7] = {1, 3, 9, 27, 81, 243, 729};
    int k_cnt = m + 1;

    // Precompute A1^3 and T*A2^3 coeffs for fast gcd(G1, G2)
    std::vector<int8_t> A1_3_c(nA1 * 16, 0);
    std::vector<int> A1_3_deg(nA1, -1);
    for (int c = 0; c < nA1; c++) {
        int8_t A1[8];
        int dA1;
        idx_to_poly(c, A1, m + 1, dA1);
        for (int i = 0; i <= dA1; i++) A1_3_c[c * 16 + 3 * i] = A1[i];
        A1_3_deg[c] = (dA1 >= 0) ? 3 * dA1 : -1;
    }
    std::vector<int8_t> tA23_c(nA2 * 16, 0);
    for (int ia = 0; ia < nA2; ia++) {
        int8_t A2[8];
        int dA2;
        idx_to_poly(A2_idx[ia], A2, m + 1, dA2);
        for (int i = 0; i <= m; i++) tA23_c[ia * 16 + 3 * i + 1] = A2[i];
    }

    int n_threads = omp_get_max_threads();
    std::vector<int64_t> gcd_thr(n_threads * k_cnt * 3, 0);

    #pragma omp parallel for reduction(+:err_cnt) schedule(dynamic, 16)
    for (int pid = 0; pid < n_pairs; pid++) {
        int tid = omp_get_thread_num();
        int64_t *g_loc = &gcd_thr[tid * k_cnt * 3];

        int i = pair_i[pid];
        int j = pair_j[pid];
        const int32_t *Ti = &T_flat[i * ny0 * nA1];
        const int32_t *Tj = &T_flat[j * ny0 * nA1];
        const int32_t *TLi = &TL_flat[i * ny0 * nA1];
        const int32_t *TLj = &TL_flat[j * ny0 * nA1];
        const int32_t *Wai = &Wa_flat[i * ny0 * nA1];
        const int32_t *Wbi = &Wb_flat[i * ny0 * nA1];
        const int32_t *Waj = &Wa_flat[j * ny0 * nA1];
        const int32_t *Wbj = &Wb_flat[j * ny0 * nA1];
        const int32_t *Khi = &Kh_flat[i * ny0 * nA1];
        const int32_t *Khj = &Kh_flat[j * ny0 * nA1];
        const int8_t *copi = &cop_flat[i * nA1];
        const int8_t *copj = &cop_flat[j * nA1];
        const int8_t *rqi = &res_y0_Q_by_A2_A1[i * nA1 * ny0];
        const int8_t *rqj = &res_y0_Q_by_A2_A1[j * nA1 * ny0];

        int8_t A2i_p[8], A2j_p[8], TdA2[8];
        int di, dj;
        idx_to_poly(A2_idx[i], A2i_p, m + 1, di);
        idx_to_poly(A2_idx[j], A2j_p, m + 1, dj);
        memset(TdA2, 0, sizeof(TdA2));
        int d_td = -1;
        for (int t = 0; t < m; t++) {
            int d = (A2j_p[t] - A2i_p[t] + 3) % 3;
            TdA2[t + 1] = (int8_t)d;
            if (d) d_td = t + 1;
        }

        int64_t sum_CT = 0, sum_CTL = 0, sum_CKh = 0;
        int64_t sum_CT_s0 = 0, sum_CW_y0 = 0;
        __int128 sum_CW_a = 0, sum_CW_b = 0;
        __int128 y0_W_a[81], y0_W_b[81];
        __int128 y0_K[81];
        for (int y0 = 0; y0 < ny0; y0++) {
            y0_W_a[y0] = 0;
            y0_W_b[y0] = 0;
            y0_K[y0] = 0;
        }

        __int128 diag_eq = 0;
        __int128 sum_BA1_W = 0, sum_BA1_K = 0;
        double max_col_T = 0.0, max_col_W = 0.0;

        int64_t cwk_a[6] = {0, 0, 0, 0, 0, 0};
        int64_t cwk_b[6] = {0, 0, 0, 0, 0, 0};

        for (int c = 0; c < nA1; c++) {
            if (!copi[c] || !copj[c]) continue;

            int64_t dotT = 0, dotTL = 0;
            for (int si = 0; si < ny0; si++) {
                int64_t vi = Ti[si * nA1 + c];
                int64_t vj = Tj[si * nA1 + c];
                dotT += vi * vj;
                int64_t li = TLi[si * nA1 + c];
                int64_t lj = TLj[si * nA1 + c];
                dotTL += li * lj;
            }
            sum_CT += dotT;
            sum_CTL += dotTL;
            sum_CT_s0 += (int64_t)Ti[c] * (int64_t)Tj[c];
            double adT = std::abs((double)dotT);
            double adW = std::abs((double)dotTL);
            if (adT > max_col_T) max_col_T = adT;
            if (adW > max_col_W) max_col_W = adW;

            // gcd(G1, G2) = gcd(G1, T * Delta A2)
            int8_t G1[16];
            for (int t = 0; t <= 3 * m + 1; t++) {
                int v = tA23_c[i * 16 + t] - A1_3_c[c * 16 + t];
                if (v < 0) v += 3;
                G1[t] = (int8_t)v;
            }
            int dg = poly_gcd_deg_c(G1, 3 * m + 1, TdA2, d_td);
            if (dg < 0 || dg > m) err_cnt += 1;
            else {
                g_loc[dg * 3 + 0] += 2;
                g_loc[dg * 3 + 1] += 2 * dotT;
                g_loc[dg * 3 + 2] += 2 * (dotT >= 0 ? dotT : -dotT);
            }

            // Dual sum over y0:
            // W_i * conj(W_j) and Phi * K_i * K_j
            const int8_t *rqi_c = &rqi[c * ny0];
            const int8_t *rqj_c = &rqj[c * ny0];
            __int128 col_W_a = 0, col_W_b = 0, col_K = 0;

            for (int y0 = 0; y0 < ny0; y0++) {
                int64_t ki = Khi[y0 * nA1 + c];
                int64_t kj = Khj[y0 * nA1 + c];
                int64_t kk = ki * kj;
                int64_t kk2 = kk * kk;
                diag_eq += (__int128)kk2;
                col_K += (__int128)kk;
                y0_K[y0] += (__int128)kk;
                sum_CKh += kk;

                int dp = (rqi_c[y0] - rqj_c[y0] + 3) % 3;
                int64_t pa = 0, pb = 0;
                if (dp == 0) { pa = kk; pb = 0; }
                else if (dp == 1) { pa = 0; pb = kk; }
                else { pa = -kk; pb = -kk; }

                // Cross-verify against W_i * conj(W_j) on every y0!
                int64_t wia = Wai[y0 * nA1 + c], wib = Wbi[y0 * nA1 + c];
                int64_t wja = Waj[y0 * nA1 + c], wjb = Wbj[y0 * nA1 + c];
                // conj(wja + wjb*w) = (wja - wjb) - wjb*w
                int64_t cwja = wja - wjb, cwjb = -wjb;
                // (wia + wib*w)*(cwja + cwjb*w) = (wia*cwja - wib*cwjb) + (wia*cwjb + wib*cwja - wib*cwjb)*w
                int64_t wprod_a = wia * cwja - wib * cwjb;
                int64_t wprod_b = wia * cwjb + wib * cwja - wib * cwjb;
                if (wprod_a != pa || wprod_b != pb) err_cnt += 1;

                col_W_a += (__int128)pa;
                col_W_b += (__int128)pb;
                y0_W_a[y0] += (__int128)pa;
                y0_W_b[y0] += (__int128)pb;
                sum_CW_a += (__int128)pa;
                sum_CW_b += (__int128)pb;
                if (y0 == 0) sum_CW_y0 += pa;

                // Prefix sum for deg y0 < k (k = 0..m)
                for (int k = 0; k <= m; k++) {
                    if (y0 < pow3[k]) {
                        cwk_a[k] += pa;
                        cwk_b[k] += pb;
                    }
                }
            }

            sum_BA1_W += col_W_a * col_W_a - col_W_a * col_W_b + col_W_b * col_W_b;
            sum_BA1_K += col_K * col_K;
        }

        // Exact check: sum_{y0, A1} Phi * K1 * K2 == 3^m * sum_{L, A1} TL_1 * TL_2
        if (sum_CW_b != 0) err_cnt += 1;
        if ((int64_t)sum_CW_a != (int64_t)ny0 * sum_CTL) err_cnt += 1;
        if (sum_CKh % ny0 != 0) err_cnt += 1;

        for (int k = 0; k <= m; k++) {
            if (cwk_b[k] != 0) err_cnt += 1;
            out_CW_k[pid * k_cnt + k] = cwk_a[k]; // equals 3^k * U_k = 3^m * C^W_{<=k}!
        }

        __int128 sum_By0_W = 0, sum_By0_K = 0;
        for (int y0 = 0; y0 < ny0; y0++) {
            sum_By0_W += y0_W_a[y0] * y0_W_a[y0] - y0_W_a[y0] * y0_W_b[y0] + y0_W_b[y0] * y0_W_b[y0];
            sum_By0_K += y0_K[y0] * y0_K[y0];
        }

        out_CT[pid] = sum_CT;
        out_CW[pid] = sum_CTL;
        out_CKh[pid] = sum_CKh / ny0;
        out_CT_s0[pid] = sum_CT_s0;
        out_CW_y0[pid] = sum_CW_y0 / ny0;

        double inv_ny0 = 1.0 / (double)ny0;
        double inv_ny0_2 = inv_ny0 * inv_ny0;
        // B_y0_CS^2 = (3^{-2m} * 3^m) * sum_{y0} |sum_{A1}|^2 = 3^{-m} * (D_A1eq + O_A1ne)
        out_cs_metrics[pid * 10 + 0] = (double)diag_eq * inv_ny0;
        out_cs_metrics[pid * 10 + 1] = (double)(sum_By0_W - diag_eq) * inv_ny0;
        out_cs_metrics[pid * 10 + 2] = (double)diag_eq * inv_ny0;
        out_cs_metrics[pid * 10 + 3] = (double)(sum_By0_K - diag_eq) * inv_ny0;
        // B_A1_CS^2 = (3^{-2m} * nA1) * sum_{A1} |sum_{y0}|^2 = (nA1 * 3^{-2m}) * (D_y0eq + O_y0ne)
        double a1_fac = (double)nA1 * inv_ny0_2;
        out_cs_metrics[pid * 10 + 4] = (double)diag_eq * a1_fac;
        out_cs_metrics[pid * 10 + 5] = (double)(sum_BA1_W - diag_eq) * a1_fac;
        out_cs_metrics[pid * 10 + 6] = (double)diag_eq * a1_fac;
        out_cs_metrics[pid * 10 + 7] = (double)(sum_BA1_K - diag_eq) * a1_fac;
        out_cs_metrics[pid * 10 + 8] = max_col_T;
        out_cs_metrics[pid * 10 + 9] = max_col_W;
    }

    for (int d = 0; d < k_cnt * 3; d++) out_gcdG_stats[d] = 0;
    for (int t = 0; t < n_threads; t++) {
        for (int d = 0; d < k_cnt * 3; d++) {
            out_gcdG_stats[d] += gcd_thr[t * k_cnt * 3 + d];
        }
    }
    return err_cnt;
}

} // extern "C"
"""

_DLL_DIR_HANDLES: list[Any] = []


def compile_cpp_lib(work_dir: Path) -> tuple[ctypes.CDLL, Path, Path]:
    gpp = shutil.which("g++")
    if gpp is None:
        raise RuntimeError("g++ not found in PATH; MinGW g++ with OpenMP is required.")
    cpp_path = work_dir / "exp35_accel.cpp"
    ext = ".dll" if os.name == "nt" else ".so"
    so_path = work_dir / f"exp35_accel{ext}"
    cpp_path.write_text(CPP_ENGINE_SRC, encoding="utf-8", newline="\n")
    flags = ["-O3", "-fopenmp", "-shared", str(cpp_path), "-o", str(so_path), "-lm"]
    if os.name != "nt":
        flags.insert(1, "-fPIC")
    proc = subprocess.run([gpp, *flags], capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"g++ compile failed:\n{proc.stderr}\n{proc.stdout}")
    if os.name == "nt" and hasattr(os, "add_dll_directory"):
        _DLL_DIR_HANDLES.append(os.add_dll_directory(str(Path(gpp).parent)))
        _DLL_DIR_HANDLES.append(os.add_dll_directory(str(work_dir)))
    lib = ctypes.CDLL(str(so_path))

    c_i8p = ctypes.POINTER(ctypes.c_int8)
    c_i32p = ctypes.POINTER(ctypes.c_int32)
    c_i64p = ctypes.POINTER(ctypes.c_int64)
    c_dp = ctypes.POINTER(ctypes.c_double)

    lib.build_T_le3_omp.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        c_i32p, c_i8p, c_i32p, c_i32p,
    ]
    lib.build_T_le3_omp.restype = None

    lib.build_chi_tables_batch_omp.argtypes = [
        ctypes.c_int, c_i32p, c_i32p, c_i32p, c_i8p,
    ]
    lib.build_chi_tables_batch_omp.restype = None

    lib.build_m_geom_tables_omp.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        c_i32p, c_i8p, c_i32p, c_i8p, c_i8p, c_i32p,
    ]
    lib.build_m_geom_tables_omp.restype = None

    lib.build_m4_T_all_omp.argtypes = [
        ctypes.c_int, c_i32p, c_i8p,
        ctypes.c_int, c_i32p, c_i32p, c_i32p, c_i8p,
        ctypes.c_int, c_i32p, c_i32p, c_i32p, c_i8p,
        c_i32p, c_i32p, c_i32p,
        ctypes.c_int, c_i32p, c_i32p, c_i32p,
        ctypes.c_int, c_i32p, c_i32p,
        c_i32p, c_i32p,
    ]
    lib.build_m4_T_all_omp.restype = None

    lib.compute_T_from_W_real_omp.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        c_i8p, c_i8p, c_dp, c_dp,
    ]
    lib.compute_T_from_W_real_omp.restype = ctypes.c_int

    lib.compute_TL_and_im_omp.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        c_dp, c_i32p, c_i8p, c_i8p,
        c_dp, c_dp, c_dp, c_dp,
    ]
    lib.compute_TL_and_im_omp.restype = None

    lib.eval_slice_obs_omp.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        c_i32p, c_dp, c_dp, c_dp, c_dp,
    ]
    lib.eval_slice_obs_omp.restype = None

    lib.compute_WK_exact_omp.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        c_i32p, c_i32p, c_i8p, c_i8p, c_i8p,
        c_i32p, c_i32p, c_i32p, c_i32p,
    ]
    lib.compute_WK_exact_omp.restype = ctypes.c_int

    lib.analyze_all_pairs_omp.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        c_i32p, c_i8p, c_i32p, c_i32p, c_i32p, c_i32p, c_i32p,
        c_i8p, c_i8p,
        ctypes.c_int, c_i32p, c_i32p,
        c_i64p, c_i64p, c_i64p, c_i64p, c_i64p, c_i64p,
        c_dp, c_i64p,
    ]
    lib.analyze_all_pairs_omp.restype = ctypes.c_int
    return lib, cpp_path, so_path


# ---------------------------------------------------------------------------
# Section 2: Exhaustive Builders for m = 1, 2, 3, 4 (0 Mismatches)
# ---------------------------------------------------------------------------

def build_m_data(m: int, lib: ctypes.CDLL, sieve8: FastF3Sieve) -> dict[str, Any]:
    ny0 = 3 ** m
    nA1 = 3 ** (m + 1)
    nA2 = ny0
    A2s = [sieve8.polys[i] for i in range(ny0, 2 * ny0)]
    A2_idx_list = list(range(ny0, 2 * ny0))
    all_A1s = [sieve8.polys[i] for i in range(nA1)]
    y0_polys = [sieve8.polys[i] for i in range(ny0)]

    V, rev_idx, perm_L_to_Sp = build_V_laurent_perm(m, A2s)

    cop_flat = [0] * (nA2 * nA1)
    Q_idx_flat = [0] * (nA2 * nA1)
    cop_cols_by_A2: dict[Poly, list[int]] = {}
    Q_by_pair: dict[tuple[int, int], Poly] = {}
    A13_all = [poly_cube(a1) for a1 in all_A1s]

    for ia, A2 in enumerate(A2s):
        cop_cols: list[int] = []
        for c, A1 in enumerate(all_A1s):
            if poly_gcd(A1, A2) == (1,):
                cop_flat[ia * nA1 + c] = 1
                cop_cols.append(c)
                Q = poly_inv_mod(A1, A2)
                assert Q is not None
                Q_by_pair[(ia, c)] = Q
                Q_idx_flat[ia * nA1 + c] = ptoi(Q)
        cop_cols_by_A2[A2] = cop_cols

    T_arr = (ctypes.c_int32 * (nA2 * ny0 * nA1))()
    A2_c_arr = (ctypes.c_int32 * nA2)(*A2_idx_list)
    cop_c_arr = (ctypes.c_int8 * len(cop_flat))(*cop_flat)
    Q_idx_c_arr = (ctypes.c_int32 * len(Q_idx_flat))(*Q_idx_flat)
    res_sy_c_arr = (ctypes.c_int8 * (nA2 * ny0 * ny0))()
    res_yq_c_arr = (ctypes.c_int8 * (nA2 * nA1 * ny0))()
    sp_perm_c_arr = (ctypes.c_int32 * (nA2 * nA1 * ny0))()

    lib.build_m_geom_tables_omp(
        m, nA2, ny0, nA1, A2_c_arr, cop_c_arr, Q_idx_c_arr,
        res_sy_c_arr, res_yq_c_arr, sp_perm_c_arr,
    )

    # Cross-check C++ geom tables against Python res_inf_coeff
    for ia in (0, nA2 - 1):
        A2 = A2s[ia]
        for y0i in (0, 1, ny0 - 1):
            for si in (0, 1, ny0 - 1):
                assert res_sy_c_arr[(ia * ny0 + y0i) * ny0 + si] == res_inf_coeff(poly_mul(y0_polys[si], y0_polys[y0i]), A2)
            for c in cop_cols_by_A2[A2][:3]:
                assert res_yq_c_arr[(ia * nA1 + c) * ny0 + y0i] == res_inf_coeff(poly_mul(y0_polys[y0i], Q_by_pair[(ia, c)]), A2)

    if m <= 3:
        lib.build_T_le3_omp(m, nA2, ny0, nA1, A2_c_arr, cop_c_arr, sp_perm_c_arr, T_arr)
    else:
        # m = 4 fast OpenMP sieve builder (batch chi tables + all 81 A2s in C++)
        primes_le8 = [idx for d in range(1, 9) for idx in range(sieve8.q_pows[d], 2 * sieve8.q_pows[d]) if sieve8.is_irr[idx]]
        is_p = [0] * 19683
        for pidx in primes_le8:
            is_p[pidx] = 1
        fac_steps: list[tuple[int, int, int]] = []
        for d in range(2, 9):
            for idx in range(sieve8.q_pows[d], 2 * sieve8.q_pows[d]):
                if is_p[idx]:
                    continue
                p_poly = sieve8.polys[idx]
                for pidx in primes_le8:
                    if len(sieve8.polys[pidx]) - 1 > d // 2:
                        break
                    q, r = poly_divmod(p_poly, sieve8.polys[pidx])
                    if not r:
                        fac_steps.append((idx, pidx, ptoi(q)))
                        break
        non_monic_pairs = [
            (ptoi(tuple((2 * c) % 3 for c in sieve8.polys[idx])), idx)
            for d in range(1, 9)
            for idx in range(sieve8.q_pows[d], 2 * sieve8.q_pows[d])
        ]

        le5_pidx_l, le5_pdeg_l, le5_off_l = [], [], []
        gt5_pidx_l, gt5_pdeg_l, gt5_off_l = [], [], []
        off_le5, off_gt5 = 0, 0
        for pidx in primes_le8:
            dP = len(sieve8.polys[pidx]) - 1
            if dP <= 5:
                le5_pidx_l.append(pidx)
                le5_pdeg_l.append(dP)
                le5_off_l.append(off_le5)
                off_le5 += 3 ** dP
            else:
                gt5_pidx_l.append(pidx)
                gt5_pdeg_l.append(dP)
                gt5_off_l.append(off_gt5)
                off_gt5 += 3 ** dP

        n_le5, n_gt5 = len(le5_pidx_l), len(gt5_pidx_l)
        le5_pidx_arr = (ctypes.c_int32 * n_le5)(*le5_pidx_l)
        le5_pdeg_arr = (ctypes.c_int32 * n_le5)(*le5_pdeg_l)
        le5_off_arr = (ctypes.c_int32 * n_le5)(*le5_off_l)
        le5_tbl_flat = (ctypes.c_int8 * off_le5)()
        lib.build_chi_tables_batch_omp(n_le5, le5_pidx_arr, le5_pdeg_arr, le5_off_arr, le5_tbl_flat)

        gt5_pidx_arr = (ctypes.c_int32 * n_gt5)(*gt5_pidx_l)
        gt5_pdeg_arr = (ctypes.c_int32 * n_gt5)(*gt5_pdeg_l)
        gt5_off_arr = (ctypes.c_int32 * n_gt5)(*gt5_off_l)
        gt5_tbl_flat = (ctypes.c_int8 * off_gt5)()
        lib.build_chi_tables_batch_omp(n_gt5, gt5_pidx_arr, gt5_pdeg_arr, gt5_off_arr, gt5_tbl_flat)

        # Cross-check C++ batch chi tables on sample primes of deg 1..8 against Python chi3_poly
        for pidx, dP, off_v, tbl_arr in (
            (le5_pidx_l[0], le5_pdeg_l[0], le5_off_l[0], le5_tbl_flat),
            (le5_pidx_l[-1], le5_pdeg_l[-1], le5_off_l[-1], le5_tbl_flat),
            (gt5_pidx_l[0], gt5_pdeg_l[0], gt5_off_l[0], gt5_tbl_flat),
            (gt5_pidx_l[-1], gt5_pdeg_l[-1], gt5_off_l[-1], gt5_tbl_flat),
        ):
            P = sieve8.polys[pidx]
            sgn = -1 if (dP & 1) else 1
            for r in (0, 1, 2, (3 ** dP) // 2, (3 ** dP) - 1):
                assert tbl_arr[off_v + r] == sgn * chi3_poly(itop(r), P)

        ADD4 = [[ptoi(poly_add(sieve8.polys[a], sieve8.polys[b])) for b in range(81)] for a in range(81)]
        SUB4 = [[ptoi(poly_sub(sieve8.polys[a], sieve8.polys[b])) for b in range(81)] for a in range(81)]
        SUB5 = [[ptoi(poly_sub(sieve8.polys[a], sieve8.polys[b])) for b in range(243)] for a in range(243)]
        sub5_flat = (ctypes.c_int32 * (243 * 243))(*[v for row in SUB5 for v in row])
        sub4_flat = (ctypes.c_int32 * (81 * 81))(*[v for row in SUB4 for v in row])
        add4_flat = (ctypes.c_int32 * (81 * 81))(*[v for row in ADD4 for v in row])
        n_fs = len(fac_steps)
        fac_idx_arr = (ctypes.c_int32 * n_fs)(*[x[0] for x in fac_steps])
        fac_pidx_arr = (ctypes.c_int32 * n_fs)(*[x[1] for x in fac_steps])
        fac_qidx_arr = (ctypes.c_int32 * n_fs)(*[x[2] for x in fac_steps])
        n_nm = len(non_monic_pairs)
        nm_idx2_arr = (ctypes.c_int32 * n_nm)(*[x[0] for x in non_monic_pairs])
        nm_idx1_arr = (ctypes.c_int32 * n_nm)(*[x[1] for x in non_monic_pairs])

        lib.build_m4_T_all_omp(
            nA2, A2_c_arr, cop_c_arr,
            n_le5, le5_pidx_arr, le5_pdeg_arr, le5_off_arr, le5_tbl_flat,
            n_gt5, gt5_pidx_arr, gt5_pdeg_arr, gt5_off_arr, gt5_tbl_flat,
            sub5_flat, sub4_flat, add4_flat,
            n_fs, fac_idx_arr, fac_pidx_arr, fac_qidx_arr,
            n_nm, nm_idx2_arr, nm_idx1_arr,
            sp_perm_c_arr, T_arr,
        )

    # Compute exact Z[w_3] W, T_L, and Khat via OpenMP
    perm_L_flat = [v for A2 in A2s for v in perm_L_to_Sp[A2]]
    perm_L_c_arr = (ctypes.c_int32 * len(perm_L_flat))(*perm_L_flat)

    TL_arr = (ctypes.c_int32 * (nA2 * ny0 * nA1))()
    Wa_arr = (ctypes.c_int32 * (nA2 * ny0 * nA1))()
    Wb_arr = (ctypes.c_int32 * (nA2 * ny0 * nA1))()
    Kh_arr = (ctypes.c_int32 * (nA2 * ny0 * nA1))()
    wk_errs = lib.compute_WK_exact_omp(
        m, nA2, ny0, nA1,
        T_arr, perm_L_c_arr, cop_c_arr, res_sy_c_arr, res_yq_c_arr,
        TL_arr, Wa_arr, Wb_arr, Kh_arr,
    )
    assert wk_errs == 0, f"Khat imaginary part nonzero at m={m}: {wk_errs}"

    # Pure-Python chi3_poly cross-check on T_{A2} & Khat_{A2}
    A0s = all_A1s
    py_t_chks = 0
    py_k_chks = 0
    a2_sample = range(nA2) if m <= 2 else (0, nA2 // 3, (2 * nA2) // 3, nA2 - 1)
    for ia in a2_sample:
        A2 = A2s[ia]
        A2_2 = poly_mul(A2, A2)
        tA23 = (0,) + poly_cube(A2)
        c_list = cop_cols_by_A2[A2] if m <= 2 else cop_cols_by_A2[A2][:4]
        for c in c_list:
            A1 = all_A1s[c]
            A1_2 = poly_mul(A1, A1)
            A1_3 = poly_cube(A1)
            G = poly_sub(tA23, A1_3)
            si_list = range(ny0) if m <= 2 else (0, 1, ny0 // 2, ny0 - 1)
            for si in si_list:
                S = poly_mod(poly_mul(A1_3, y0_polys[si]), A2)
                base_s = poly_sub(S, A1_2)
                dir_t = sum(
                    chi3_poly(poly_mul(poly_add(poly_mul(A0, A2), base_s), poly_add(poly_add(poly_mul(A0, A2), base_s), A2)), G)
                    for A0 in A0s
                )
                assert T_arr[(ia * ny0 + si) * nA1 + c] == dir_t
                py_t_chks += 1
            if m <= 3:
                invA2 = poly_inv_mod(A2, G)
                assert invA2 is not None
                nu = 3 ** (2 * m + 1)
                chi_u = [chi3_poly(poly_sub(poly_mul(itop(ui), itop(ui)), A2_2), G) for ui in range(nu)]
                for y0i in (0, 1, ny0 - 1):
                    y0_iA2 = poly_mod(poly_mul(y0_polys[y0i], invA2), G)
                    kh_dir = sum(chi_u[ui] * (W3 ** res_inf_coeff(poly_mul(y0_iA2, itop(ui)), G)) for ui in range(nu) if chi_u[ui])
                    assert abs(kh_dir.imag) < 1e-7
                    assert int(round(kh_dir.real)) == Kh_arr[(ia * ny0 + y0i) * nA1 + c]
                    py_k_chks += 1

    # Verify global exact checkpoints
    T_by_A2: dict[Poly, list[list[int]]] = {}
    Kh_by_A2: dict[Poly, list[list[int]]] = {}
    W_by_A2: dict[Poly, list[list[complex]]] = {}
    diag_T = 0
    T_avg = [[0] * nA1 for _ in range(ny0)]
    T_L_avg = [[0] * nA1 for _ in range(ny0)]
    for ia, A2 in enumerate(A2s):
        base = ia * ny0 * nA1
        Tm: list[list[int]] = []
        Km: list[list[int]] = []
        Wm: list[list[complex]] = []
        for si in range(ny0):
            r_off = base + si * nA1
            t_row = [int(T_arr[r_off + c]) for c in range(nA1)]
            k_row = [int(Kh_arr[r_off + c]) for c in range(nA1)]
            w_row = [complex(float(Wa_arr[r_off + c]), 0.0) + float(Wb_arr[r_off + c]) * W3 for c in range(nA1)]
            Tm.append(t_row)
            Km.append(k_row)
            Wm.append(w_row)
            ta = T_avg[si]
            tla = T_L_avg[si]
            for c in range(nA1):
                v = t_row[c]
                ta[c] += v
                diag_T += v * v
                tla[c] += int(TL_arr[r_off + c])
        T_by_A2[A2] = Tm
        Kh_by_A2[A2] = Km
        W_by_A2[A2] = Wm

    tot_T = sum(v * v for row in T_avg for v in row)
    tot_W = ny0 * sum(v * v for row in T_L_avg for v in row)
    sig_glob = sum(T_avg[0])

    exp_T_diag = {1: 120, 2: 32886, 3: 1881306, 4: 139251516}
    exp_T_tot = {1: 184, 2: 32780, 3: 2120660, 4: 134859366}
    exp_W_tot = {1: 552, 2: 322452, 3: 58927338, 4: 11315975886}
    exp_sig = {1: 21, 2: 132, 3: -318, 4: -501}
    assert diag_T == exp_T_diag[m]
    assert tot_T == exp_T_tot[m]
    assert tot_W == exp_W_tot[m]
    assert sig_glob == exp_sig[m]

    return {
        "m": m, "ny0": ny0, "nA1": nA1, "nA2": nA2,
        "A2s": A2s, "A2_c_arr": A2_c_arr, "all_A1s": all_A1s,
        "V": V, "rev_idx": rev_idx, "perm_L_to_Sp": perm_L_to_Sp,
        "cop_cols_by_A2": cop_cols_by_A2, "Q_by_pair": Q_by_pair,
        "T_by_A2": T_by_A2, "Kh_by_A2": Kh_by_A2, "W_by_A2": W_by_A2,
        "T_arr": T_arr, "TL_arr": TL_arr, "Wa_arr": Wa_arr, "Wb_arr": Wb_arr, "Kh_arr": Kh_arr,
        "cop_c_arr": cop_c_arr, "res_yq_c_arr": res_yq_c_arr, "res_sy_c_arr": res_sy_c_arr,
        "perm_L_c_arr": perm_L_c_arr,
        "diag_T": diag_T, "tot_T": tot_T, "tot_W": tot_W, "ioff_T": tot_T - diag_T, "ioff_W": tot_W - ny0 * diag_T,
        "sig_glob": sig_glob, "py_t_chks": py_t_chks, "py_k_chks": py_k_chks,
    }


# ---------------------------------------------------------------------------
# Section 3: Part 0 & Part 1 -- Exact Pairwise C_{A2, A2'}, Stratification, & 4 Mechanisms
# ---------------------------------------------------------------------------

def run_parts_0_and_1(kdata: dict[int, dict[str, Any]], lib: ctypes.CDLL) -> dict[int, dict[str, Any]]:
    print("=" * 124)
    print("[PART 0] Exact Pairwise C_{A2, A2'} & C_{A2, A2'}^W Formulas + Delta A2 Stratification (m = 1..4, 0 Mismatches)")
    print("=" * 124)
    t0 = time.perf_counter()

    results_by_m: dict[int, dict[str, Any]] = {}

    for m in (1, 2, 3, 4):
        kd = kdata[m]
        nA2 = kd["nA2"]
        ny0 = kd["ny0"]
        nA1 = kd["nA1"]
        A2s = kd["A2s"]

        pair_i_list: list[int] = []
        pair_j_list: list[int] = []
        for i in range(nA2):
            for j in range(i + 1, nA2):
                pair_i_list.append(i)
                pair_j_list.append(j)
        n_pairs = len(pair_i_list)

        pair_i_arr = (ctypes.c_int32 * n_pairs)(*pair_i_list)
        pair_j_arr = (ctypes.c_int32 * n_pairs)(*pair_j_list)
        out_CT = (ctypes.c_int64 * n_pairs)()
        out_CW = (ctypes.c_int64 * n_pairs)()
        out_CKh = (ctypes.c_int64 * n_pairs)()
        out_CT_s0 = (ctypes.c_int64 * n_pairs)()
        out_CW_y0 = (ctypes.c_int64 * n_pairs)()
        out_CW_k = (ctypes.c_int64 * (n_pairs * (m + 1)))()
        out_cs = (ctypes.c_double * (n_pairs * 10))()
        out_gcdG = (ctypes.c_int64 * ((m + 1) * 3))()

        err_cnt = lib.analyze_all_pairs_omp(
            m, nA2, ny0, nA1,
            kd["A2_c_arr"], kd["cop_c_arr"],
            kd["T_arr"], kd["TL_arr"], kd["Wa_arr"], kd["Wb_arr"], kd["Kh_arr"],
            kd["res_yq_c_arr"], None,
            n_pairs, pair_i_arr, pair_j_arr,
            out_CT, out_CW, out_CKh, out_CT_s0, out_CW_y0, out_CW_k,
            out_cs, out_gcdG,
        )
        assert err_cnt == 0, f"Pairwise C++ dual verification failed at m={m}: {err_cnt}"

        # Pure-Python checks on:
        # 1) C_W == 3^{-m} <W_i, W_j>_F == 3^{-m} sum_{A1, y0} psi_{A2*A2'}(y0 * Q12 * Delta A2) * Khat_i * Khat_j
        # 2) deg(Delta A2) == 0 => C_W == C_T identically
        # 3) gcd(G1, G2) == gcd(G1, T * Delta A2)
        dual_psi_chks = 0
        deg0_eq_chks = 0
        gcdG_eq_chks = 0
        sample_pids = range(n_pairs) if m <= 2 else list(range(0, n_pairs, max(1, n_pairs // 12)))

        for pid in sample_pids:
            i, j = pair_i_list[pid], pair_j_list[pid]
            A2i, A2j = A2s[i], A2s[j]
            dA2 = poly_sub(A2j, A2i)
            A2prod = poly_mul(A2i, A2j)
            L_lcm, _ = poly_divmod(A2prod, poly_gcd(A2i, A2j))
            dA2_red, _ = poly_divmod(dA2, poly_gcd(A2i, A2j))
            Wi, Wj = kd["W_by_A2"][A2i], kd["W_by_A2"][A2j]
            Ki, Kj = kd["Kh_by_A2"][A2i], kd["Kh_by_A2"][A2j]

            acc_w = 0j
            acc_psi = 0j
            acc_lcm = 0j
            pows3 = [3 ** t for t in range(m)]
            for c in range(nA1):
                if poly_gcd(kd["all_A1s"][c], A2prod) != (1,):
                    continue
                A1 = kd["all_A1s"][c]
                Q12 = poly_inv_mod(A1, A2prod)
                Qlcm = poly_inv_mod(A1, L_lcm)
                assert Q12 is not None and Qlcm is not None
                arg12 = poly_mod(poly_mul(Q12, dA2), A2prod)
                arglcm = poly_mod(poly_mul(Qlcm, dA2_red), L_lcm)
                b12 = [res_inf_coeff((0,) * t + arg12, A2prod) for t in range(m)]
                blcm = [res_inf_coeff((0,) * t + arglcm, L_lcm) for t in range(m)]
                for y0i in range(ny0):
                    acc_w += Wi[y0i][c] * Wj[y0i][c].conjugate()
                    kk = Ki[y0i][c] * Kj[y0i][c]
                    dp12 = sum(b12[t] * ((y0i // pows3[t]) % 3) for t in range(m)) % 3
                    dpl = sum(blcm[t] * ((y0i // pows3[t]) % 3) for t in range(m)) % 3
                    acc_psi += (W3 ** dp12) * kk
                    acc_lcm += (W3 ** dpl) * kk
            assert abs(acc_w.imag) < 1e-6 and abs(acc_psi.imag) < 1e-6 and abs(acc_lcm.imag) < 1e-6
            assert int(round(acc_w.real / ny0)) == out_CW[pid]
            assert int(round(acc_psi.real / ny0)) == out_CW[pid]
            assert int(round(acc_lcm.real / ny0)) == out_CW[pid]
            dual_psi_chks += 1

            # Check gcd(G1, G2) == gcd(G1, T * Delta A2)
            tA2i3 = (0,) + poly_cube(A2i)
            tA2j3 = (0,) + poly_cube(A2j)
            for c in (kd["cop_cols_by_A2"][A2i][0], kd["cop_cols_by_A2"][A2i][-1]):
                if poly_gcd(kd["all_A1s"][c], A2j) != (1,):
                    continue
                a13 = poly_cube(kd["all_A1s"][c])
                G1 = poly_sub(tA2i3, a13)
                G2 = poly_sub(tA2j3, a13)
                assert poly_sub(G1, G2) == (0,) + poly_cube(poly_sub(A2i, A2j))
                assert poly_gcd(G1, G2) == poly_gcd(G1, (0,) + dA2)
                gcdG_eq_chks += 1

        # Verify ALL deg(Delta A2) == 0 pairs satisfy C_W == C_T and CS bounds for ALL pairs
        for pid in range(n_pairs):
            i, j = pair_i_list[pid], pair_j_list[pid]
            dA2 = poly_sub(A2s[j], A2s[i])
            if len(dA2) - 1 == 0:
                assert out_CW[pid] == out_CT[pid], f"deg(Delta A2)=0 mismatch at m={m} pid={pid}"
                deg0_eq_chks += 1
            cw = abs(float(out_CW[pid]))
            by0_sq = out_cs[pid * 10 + 0] + out_cs[pid * 10 + 1]
            ba1_sq = out_cs[pid * 10 + 4] + out_cs[pid * 10 + 5]
            assert cw <= math.sqrt(max(0.0, by0_sq)) + 1e-4
            assert cw <= math.sqrt(max(0.0, ba1_sq)) + 1e-4

        # Verify global sums match exp28/exp29 exact totals
        assert 2 * sum(out_CT) == kd["ioff_T"]
        assert 2 * sum(out_CW) == kd["ioff_W"] // kd["ny0"]

        # Stratify by deg(Delta A2), deg gcd(A2, A2'), cube Delta A2, and fixed Delta A2!
        pair_records: list[dict[str, Any]] = []
        by_deg_dA2: dict[int, list[int]] = defaultdict(list)
        by_deg_gcd: dict[int, list[int]] = defaultdict(list)
        by_cube_dA2: dict[bool, list[int]] = defaultdict(list)
        by_fixed_dA2: dict[Poly, list[tuple[int, int, int, int]]] = defaultdict(list)

        diag_per_a2 = [sum(v * v for row in kd["T_by_A2"][A2] for v in row) for A2 in A2s]

        for pid in range(n_pairs):
            i, j = pair_i_list[pid], pair_j_list[pid]
            A2i, A2j = A2s[i], A2s[j]
            dA2_ij = poly_sub(A2j, A2i)
            dA2_ji = poly_sub(A2i, A2j)
            deg_d = len(dA2_ij) - 1
            deg_g = len(poly_gcd(A2i, A2j)) - 1
            is_cb = is_poly_cube(dA2_ij)
            ct = int(out_CT[pid])
            cw = int(out_CW[pid])
            ck = int(out_CKh[pid])
            ct_s0 = int(out_CT_s0[pid])
            cw_y0 = int(out_CW_y0[pid])

            by_deg_dA2[deg_d].append(pid)
            by_deg_gcd[deg_g].append(pid)
            by_cube_dA2[is_cb].append(pid)
            by_fixed_dA2[dA2_ij].append((i, j, ct, cw))
            by_fixed_dA2[dA2_ji].append((j, i, ct, cw))

            pair_diag = math.sqrt(float(diag_per_a2[i]) * float(diag_per_a2[j]))
            pair_records.append({
                "pid": pid, "i": i, "j": j, "A2i": A2i, "A2j": A2j, "dA2": dA2_ij,
                "deg_d": deg_d, "deg_g": deg_g, "is_cube": is_cb,
                "ct": ct, "cw": cw, "ck": ck, "ct_s0": ct_s0, "cw_y0": cw_y0,
                "pair_diag": pair_diag,
            })

        results_by_m[m] = {
            "m": m, "n_pairs": n_pairs, "n_ord_pairs": 2 * n_pairs,
            "pair_records": pair_records,
            "by_deg_dA2": dict(by_deg_dA2),
            "by_deg_gcd": dict(by_deg_gcd),
            "by_cube_dA2": dict(by_cube_dA2),
            "by_fixed_dA2": dict(by_fixed_dA2),
            "out_CT": out_CT, "out_CW": out_CW, "out_CKh": out_CKh,
            "out_CT_s0": out_CT_s0, "out_CW_y0": out_CW_y0, "out_CW_k": out_CW_k,
            "out_cs": out_cs, "out_gcdG": out_gcdG,
            "dual_psi_chks": dual_psi_chks, "deg0_eq_chks": deg0_eq_chks, "gcdG_eq_chks": gcdG_eq_chks,
            "diag_per_a2": diag_per_a2,
        }

    # Print Part 0 Summary & Stratification Tables
    print("  [0A] Exact Verification Summary (0 mismatches):")
    for m in (1, 2, 3, 4):
        kd = kdata[m]
        rm = results_by_m[m]
        print(f"    m={m} ({rm['n_ord_pairs']:4d} ordered pairs): py_T_chks={kd['py_t_chks']:4d}, py_K_chks={kd['py_k_chks']:3d}, "
              f"dual_psi_chks={rm['dual_psi_chks']:2d}, deg0(CW==CT)={rm['deg0_eq_chks']:3d}, gcdG_eq={rm['gcdG_eq_chks']:3d} | "
              f"Diag_T={kd['diag_T']}, Ioff_T={kd['ioff_T']:+}, Ioff_W/3^m={kd['ioff_W']//kd['ny0']:+}")

    def summarize_pids(rm: dict[str, Any], pids: list[int]) -> dict[str, float]:
        recs = rm["pair_records"]
        k = len(pids)
        if k == 0:
            return {"n_ord": 0, "sum_T": 0.0, "l1_T": 0.0, "rms_T": 0.0, "max_T": 0.0, "max_rms_T": 0.0,
                    "sum_W": 0.0, "l1_W": 0.0, "rms_W": 0.0, "max_W": 0.0, "max_rat_diag": 0.0}
        cts = [recs[p]["ct"] for p in pids]
        cws = [recs[p]["cw"] for p in pids]
        max_T = max(abs(x) for x in cts)
        max_W = max(abs(x) for x in cws)
        rms_T = math.sqrt(sum(x * x for x in cts) / k)
        rms_W = math.sqrt(sum(x * x for x in cws) / k)
        max_rat = max(abs(recs[p]["ct"]) / recs[p]["pair_diag"] for p in pids)
        return {
            "n_ord": 2 * k,
            "sum_T": 2.0 * sum(cts),
            "l1_T": 2.0 * sum(abs(x) for x in cts),
            "rms_T": rms_T,
            "max_T": float(max_T),
            "max_rms_T": max_T / max(1e-9, rms_T),
            "sum_W": 2.0 * sum(cws),
            "l1_W": 2.0 * sum(abs(x) for x in cws),
            "rms_W": rms_W,
            "max_W": float(max_W),
            "max_rat_diag": max_rat,
        }

    print("\n  [0B] Stratification of C_{A2, A2'} & C_{A2, A2'}^W by deg(A2' - A2) and deg gcd(A2, A2') (m = 2, 3, 4):")
    for m in (2, 3, 4):
        rm = results_by_m[m]
        kd = kdata[m]
        b3m = float(3 ** (3 * m))
        all_s = summarize_pids(rm, list(range(rm["n_pairs"])))
        print(f"    --- m = {m} (ordered_pairs={rm['n_ord_pairs']}, 3^(3m)={3**(3*m)}, Diag_T={kd['diag_T']}, "
              f"ALL RMS|C_T|={all_s['rms_T']:.1f} [3^{math.log(all_s['rms_T'],3):.3f}], max|C_T|/RMS={all_s['max_rms_T']:.2f}, max|C_T|/3^3m={all_s['max_T']/b3m:.4f}) ---")
        print(f"      {'Stratum':21s} | {'ord_pairs':>9s} | {'sum C_T':>12s} | {'L1_T/Diag':>9s} | {'RMS|C_T|':>9s} | {'max|C_T|':>9s} | "
              f"{'max/RMS':>7s} | {'max/pairD':>9s} | {'RMS|C_W|':>9s} | {'max|C_W|':>9s}")
        for d in sorted(rm["by_deg_dA2"].keys()):
            st = summarize_pids(rm, rm["by_deg_dA2"][d])
            print(f"      {f'deg(Delta A2)={d}':21s} | {st['n_ord']:9d} | {st['sum_T']:+12.0f} | {st['l1_T']/kd['diag_T']:9.4f} | "
                  f"{st['rms_T']:9.1f} | {st['max_T']:9.0f} | {st['max_rms_T']:7.2f} | {st['max_rat_diag']:9.4f} | "
                  f"{st['rms_W']:9.1f} | {st['max_W']:9.0f}")
        for dg in sorted(rm["by_deg_gcd"].keys()):
            st = summarize_pids(rm, rm["by_deg_gcd"][dg])
            lbl_g = f"deg gcd(A2,A2')={dg}"
            print(f"      {lbl_g:21s} | {st['n_ord']:9d} | {st['sum_T']:+12.0f} | {st['l1_T']/kd['diag_T']:9.4f} | "
                  f"{st['rms_T']:9.1f} | {st['max_T']:9.0f} | {st['max_rms_T']:7.2f} | {st['max_rat_diag']:9.4f} | "
                  f"{st['rms_W']:9.1f} | {st['max_W']:9.0f}")
        for cb in (True, False):
            st = summarize_pids(rm, rm["by_cube_dA2"].get(cb, []))
            lbl = "Delta A2 is CUBE" if cb else "Delta A2 non-cube"
            print(f"      {lbl:21s} | {st['n_ord']:9d} | {st['sum_T']:+12.0f} | {st['l1_T']/kd['diag_T']:9.4f} | "
                  f"{st['rms_T']:9.1f} | {st['max_T']:9.0f} | {st['max_rms_T']:7.2f} | {st['max_rat_diag']:9.4f} | "
                  f"{st['rms_W']:9.1f} | {st['max_W']:9.0f}")

    # Top-6 outlier pairs at m = 3 and m = 4
    print("\n  [0C] Top-5 Largest |C_{A2, A2'}| Pairs at m = 3 & m = 4 (Checking Outlier Structure):")
    for m in (3, 4):
        rm = results_by_m[m]
        all_s = summarize_pids(rm, list(range(rm["n_pairs"])))
        top5 = sorted(rm["pair_records"], key=lambda r: abs(r["ct"]), reverse=True)[:5]
        print(f"    m={m} (RMS|C_T|={all_s['rms_T']:.1f}):")
        for r in top5:
            print(f"      ({poly_str(r['A2i'])}, {poly_str(r['A2j'])}) | dA2={poly_str(r['dA2'])} (deg={r['deg_d']}, cube={r['is_cube']}) | "
                  f"deg_gcd={r['deg_g']} | C_T={r['ct']:+d} ({abs(r['ct'])/all_s['rms_T']:.2f}x RMS, {abs(r['ct'])/r['pair_diag']:.4f}x Diag_pair) | C_W={r['cw']:+d}")

    # -----------------------------------------------------------------------
    # PART 1: Four Multi-Variable Step-6 Analytic Attacks
    # -----------------------------------------------------------------------
    print("\n" + "=" * 124)
    print("[PART 1] Four Multi-Variable Step-6 Analytic Attacks on C_{A2, A2'} & Rigorous Exponent Ledger")
    print("=" * 124)

    # 1(a) Joint (A1, y0) (2m+1 vars) in C^W: psi cancellation + Bilinear CS (y0-outer vs A1-outer)
    print("  [1A] Mechanism (a) -- Joint (A1, y0) in C^W_{A2, A2'} = 3^{-m} sum_{A1,y0} psi(y0 A1^{-1}(1/A2 - 1/A2')) Khat_1 Khat_2")
    print("       (Note: equivalently 3^{-3m} sum psi * K_tilde_1 * K_tilde_2 where K_tilde = sum_{y1} Kl_2 = 3^m * Khat)")
    print(f"  {'m':>1s} | {'L1(C^W)/Diag':>12s} | {'L1(C^Kh)/Diag':>13s} | {'RMS(C^W)':>9s} | {'RMS(C^Kh)':>9s} | "
          f"{'|Ioff_W|/3^mD':>13s} | {'|Ioff_Kh|/3^mD':>14s} | {'RMS(By0_CS)':>11s} | {'RMS(BA1_CS)':>11s} | {'RMS(B4th)':>10s}")
    print("  " + "-" * 124)
    cs_summary_by_m: dict[int, dict[str, float]] = {}
    for m in (1, 2, 3, 4):
        rm = results_by_m[m]
        kd = kdata[m]
        np_ = rm["n_pairs"]
        diag_T = float(kd["diag_T"])
        cws = [float(x) for x in rm["out_CW"]]
        cks = [float(x) for x in rm["out_CKh"]]
        l1_W = 2.0 * sum(abs(x) for x in cws)
        l1_K = 2.0 * sum(abs(x) for x in cks)
        rms_W = math.sqrt(sum(x * x for x in cws) / np_)
        rms_K = math.sqrt(sum(x * x for x in cks) / np_)
        ioff_K = 2.0 * sum(cks)

        cs = rm["out_cs"]
        by0_W_tot = [math.sqrt(max(0.0, cs[p * 10 + 0] + cs[p * 10 + 1])) for p in range(np_)]
        by0_W_diag = [math.sqrt(max(0.0, cs[p * 10 + 0])) for p in range(np_)]
        by0_K_tot = [math.sqrt(max(0.0, cs[p * 10 + 2] + cs[p * 10 + 3])) for p in range(np_)]
        ba1_W_tot = [math.sqrt(max(0.0, cs[p * 10 + 4] + cs[p * 10 + 5])) for p in range(np_)]
        ba1_W_diag = [math.sqrt(max(0.0, cs[p * 10 + 4])) for p in range(np_)]
        ba1_K_tot = [math.sqrt(max(0.0, cs[p * 10 + 6] + cs[p * 10 + 7])) for p in range(np_)]
        # 4th-moment CS: |C^W| <= 3^{-m} sqrt(3^m * 3^{m+1}) sqrt(sum_{y0, A1} K1^2 K2^2) = sqrt(3 * sum K1^2 K2^2)
        b4th = [math.sqrt(max(0.0, 3.0 * cs[p * 10 + 0] * kd["ny0"])) for p in range(np_)]

        rms_by0_W = math.sqrt(sum(x * x for x in by0_W_tot) / np_)
        rms_by0_Wd = math.sqrt(sum(x * x for x in by0_W_diag) / np_)
        rms_by0_K = math.sqrt(sum(x * x for x in by0_K_tot) / np_)
        rms_ba1_W = math.sqrt(sum(x * x for x in ba1_W_tot) / np_)
        rms_ba1_Wd = math.sqrt(sum(x * x for x in ba1_W_diag) / np_)
        rms_ba1_K = math.sqrt(sum(x * x for x in ba1_K_tot) / np_)
        rms_b4th = math.sqrt(sum(x * x for x in b4th) / np_)
        mean_col_T = sum(cs[p * 10 + 8] for p in range(np_)) / np_

        cs_summary_by_m[m] = {
            "rms_W": rms_W, "rms_K": rms_K,
            "rms_by0_W": rms_by0_W, "rms_by0_Wd": rms_by0_Wd, "rms_by0_K": rms_by0_K,
            "rms_ba1_W": rms_ba1_W, "rms_ba1_Wd": rms_ba1_Wd, "rms_ba1_K": rms_ba1_K,
            "rms_b4th": rms_b4th, "l1_W": l1_W, "l1_K": l1_K, "mean_col_T": mean_col_T,
        }
        print(f"  {m:1d} | {l1_W/diag_T:12.4f} | {l1_K/diag_T:13.4f} | {rms_W:9.1f} | {rms_K:9.1f} | "
              f"{abs(kd['ioff_W']/kd['ny0'])/diag_T:13.4f} | {abs(ioff_K)/diag_T:14.4f} | "
              f"{rms_by0_W:11.1f} | {rms_ba1_W:11.1f} | {rms_b4th:10.1f}")

    print("\n       [1A-CS-Anatomy] Bilinear CS Diagonal vs Off-Diagonal & psi-Effect (log_3(RMS)/m across m = 2..4):")
    for m in (2, 3, 4):
        s = cs_summary_by_m[m]
        print(f"         m={m}: RMS(C^W)={s['rms_W']:8.1f} (3^{math.log(s['rms_W'],3)/m:.3f}m) | "
              f"By0_W={s['rms_by0_W']:9.1f} (3^{math.log(s['rms_by0_W'],3)/m:.3f}m, diag={s['rms_by0_Wd']:7.1f} [3^{math.log(s['rms_by0_Wd'],3)/m:.3f}m], no_psi={s['rms_by0_K']:9.1f}) | "
              f"BA1_W={s['rms_ba1_W']:9.1f} (3^{math.log(s['rms_ba1_W'],3)/m:.3f}m, diag={s['rms_ba1_Wd']:7.1f} [3^{math.log(s['rms_ba1_Wd'],3)/m:.3f}m], no_psi={s['rms_ba1_K']:9.1f}) | "
              f"B4th={s['rms_b4th']:9.1f} (3^{math.log(s['rms_b4th'],3)/m:.3f}m)")

    # 1(b) Exact (A1, u1, u2) algebraic telescoping & y0-orthogonality thresholds
    print("\n  [1B] Mechanism (b) -- Joint (A1, u1, u2) Algebraic Telescoping & y0-Orthogonality Thresholds:")
    tel_chks = 0
    u12_chks = 0
    uk_chks = 0
    for m in (1, 2):
        kd = kdata[m]
        ny0 = kd["ny0"]
        nA1 = kd["nA1"]
        nu = 3 ** (2 * m + 1)
        A2s = kd["A2s"]
        rm = results_by_m[m]
        # Verify telescoping res_inf(y0 * (w/G + Q/A2)) == res_inf(y0 * S'/A2) directly
        for ia in (0, len(A2s) - 1):
            A2 = A2s[ia]
            A2_2 = poly_mul(A2, A2)
            tA23 = (0,) + poly_cube(A2)
            for c in kd["cop_cols_by_A2"][A2][:3]:
                A1 = kd["all_A1s"][c]
                A1_2 = poly_mul(A1, A1)
                A1_3 = poly_cube(A1)
                Q = poly_inv_mod(A1, A2)
                invA1_3 = poly_inv_mod(A1_3, A2)
                assert Q is not None and invA1_3 is not None
                G = poly_sub(tA23, A1_3)
                invA2_G = poly_inv_mod(A2, G)
                assert invA2_G is not None
                for ui in range(0, nu, max(1, nu // 9)):
                    u = itop(ui)
                    w = poly_mod(poly_mul(invA2_G, u), G)
                    Sp = poly_mod(poly_mul(poly_add(u, A1_2), invA1_3), A2)
                    for y0i in range(ny0):
                        y0 = itop(y0i)
                        lhs = (res_inf_coeff(poly_mul(y0, w), G) + res_inf_coeff(poly_mul(y0, Q), A2)) % 3
                        rhs = res_inf_coeff(poly_mul(y0, Sp), A2)
                        assert lhs == rhs
                        tel_chks += 1

        # Verify exact (A1, u1, u2) formulas for C_T, C_W, and U_k (k=0..m) against C++ outputs
        pid_sample = range(rm["n_pairs"]) if m == 1 else (0, 5, 17, rm["n_pairs"] - 1)
        for pid in pid_sample:
            i = rm["pair_records"][pid]["i"]
            j = rm["pair_records"][pid]["j"]
            A2i, A2j = A2s[i], A2s[j]
            A2i_2, A2j_2 = poly_mul(A2i, A2i), poly_mul(A2j, A2j)
            tA2i3, tA2j3 = (0,) + poly_cube(A2i), (0,) + poly_cube(A2j)
            s_ct = 0
            s_uk = [0] * (m + 1)
            for c in range(nA1):
                A1 = kd["all_A1s"][c]
                if poly_gcd(A1, A2i) != (1,) or poly_gcd(A1, A2j) != (1,):
                    continue
                A1_2 = poly_mul(A1, A1)
                A1_3 = poly_cube(A1)
                G1, G2 = poly_sub(tA2i3, A1_3), poly_sub(tA2j3, A1_3)
                invA13_1 = poly_inv_mod(A1_3, A2i)
                invA13_2 = poly_inv_mod(A1_3, A2j)
                assert invA13_1 is not None and invA13_2 is not None
                # Bucket chi_{G1}(u1^2 - A2i^2) by S1'(u1, A1) and chi_{G2}(u2^2 - A2j^2) by S2'(u2, A1)
                b1 = [0] * ny0
                b2 = [0] * ny0
                for ui in range(nu):
                    u = itop(ui)
                    u_a12 = poly_add(u, A1_2)
                    s1p = ptoi(poly_mod(poly_mul(u_a12, invA13_1), A2i))
                    s2p = ptoi(poly_mod(poly_mul(u_a12, invA13_2), A2j))
                    b1[s1p] += chi3_poly(poly_sub(poly_mul(u, u), A2i_2), G1)
                    b2[s2p] += chi3_poly(poly_sub(poly_mul(u, u), A2j_2), G2)
                for s1 in range(ny0):
                    s_ct += b1[s1] * b2[s1]
                    p1 = poly_mul(itop(s1), A2j)
                    for s2 in range(ny0):
                        diff_p = poly_sub(p1, poly_mul(itop(s2), A2i))
                        deg_dp = len(diff_p) - 1
                        v12 = b1[s1] * b2[s2]
                        for k in range(m + 1):
                            if deg_dp < 2 * m - k:
                                s_uk[k] += v12
            assert s_ct == rm["out_CT"][pid]
            u12_chks += 1
            for k in range(m + 1):
                # out_CW_k[pid*(m+1) + k] = 3^k * U_k
                assert s_uk[k] * (3 ** k) == rm["out_CW_k"][pid * (m + 1) + k]
                uk_chks += 1

    print(f"       * Exact telescoping res_inf(y0*(w/G + Q/A2)) == res_inf(y0*S'/A2): {tel_chks} checks passed (0 mismatches).")
    print(f"       * Exact (A1, u1, u2) sum for C_T ({u12_chks} checks) & deg(S1' A2' - S2' A2) < 2m - k ({uk_chks} checks, 0 mismatches).")
    print("       * Exact y0-Orthogonality Threshold Scan across k = 0..m (deg y0 < k <=> deg(S1' A2' - S2' A2) < 2m - k):")
    for m in (2, 3, 4):
        rm = results_by_m[m]
        np_ = rm["n_pairs"]
        ny0 = kdata[m]["ny0"]
        parts_k: list[str] = []
        for k in range(m + 1):
            # C^W_{<=k} = out_CW_k / 3^m; U_k = out_CW_k / 3^k
            cwk_vals = [rm["out_CW_k"][p * (m + 1) + k] / float(ny0) for p in range(np_)]
            uk_vals = [rm["out_CW_k"][p * (m + 1) + k] / float(3 ** k) for p in range(np_)]
            rms_cwk = math.sqrt(sum(v * v for v in cwk_vals) / np_)
            rms_uk = math.sqrt(sum(v * v for v in uk_vals) / np_)
            parts_k.append(f"k={k}(deg<{2*m-k}): RMS(CW_k)={rms_cwk:.1f}[3^{math.log(max(1e-9,rms_cwk),3)/m:.3f}m], RMS(U_k)={rms_uk:.1f}")
        print(f"         m={m}: " + " | ".join(parts_k))

    # 1(c) Fixed-Difference Delta A2 = A2' - A2 Averaging
    print("\n  [1C] Mechanism (c) -- Fixed-Difference Delta A2 = A2' - A2 Averaging (G1 - G2 = -T*(Delta A2)^3):")
    print(f"  {'m':>1s} | {'#dA2':>5s} | {'L1_cross_T':>12s} | {'sum|Sig_dA2_T|':>14s} | {'|Sig|/L1(T)':>11s} | {'|Ioff_T|/sum|Sig|':>17s} | "
          f"{'RMS|Sig_dA2_T|':>14s} | {'|Sig|/L1(W)':>11s} | {'max|Sig_dA2|/RMS':>16s}")
    print("  " + "-" * 124)
    delta_summary: dict[int, dict[str, float]] = {}
    for m in (1, 2, 3, 4):
        rm = results_by_m[m]
        kd = kdata[m]
        fd = rm["by_fixed_dA2"]
        sig_T_list: list[float] = []
        abs_T_list: list[float] = []
        sig_W_list: list[float] = []
        abs_W_list: list[float] = []
        chk_ioff_T = 0
        chk_ioff_W = 0
        by_deg_fd: dict[int, list[tuple[float, float]]] = defaultdict(list)
        for dA2, entries in fd.items():
            sT = sum(e[2] for e in entries)
            aT = sum(abs(e[2]) for e in entries)
            sW = sum(e[3] for e in entries)
            aW = sum(abs(e[3]) for e in entries)
            chk_ioff_T += sT
            chk_ioff_W += sW
            sig_T_list.append(float(sT))
            abs_T_list.append(float(aT))
            sig_W_list.append(float(sW))
            abs_W_list.append(float(aW))
            by_deg_fd[len(dA2) - 1].append((float(sT), float(aT)))

        assert chk_ioff_T == kd["ioff_T"]
        assert chk_ioff_W == kd["ioff_W"] // kd["ny0"]

        l1_T = sum(abs_T_list)
        sum_abs_sig_T = sum(abs(x) for x in sig_T_list)
        l1_W = sum(abs_W_list)
        sum_abs_sig_W = sum(abs(x) for x in sig_W_list)
        rms_sig_T = math.sqrt(sum(x * x for x in sig_T_list) / len(sig_T_list))
        max_sig_T = max(abs(x) for x in sig_T_list)

        delta_summary[m] = {
            "l1_T": l1_T, "sum_abs_sig_T": sum_abs_sig_T,
            "rms_sig_T": rms_sig_T, "max_sig_T": max_sig_T,
            "sum_abs_sig_W": sum_abs_sig_W,
        }
        print(f"  {m:1d} | {len(fd):5d} | {l1_T:12.0f} | {sum_abs_sig_T:14.0f} | {sum_abs_sig_T/l1_T:11.4f} | "
              f"{abs(kd['ioff_T'])/max(1.0, sum_abs_sig_T):17.4f} | {rms_sig_T:14.1f} | {sum_abs_sig_W/l1_W:11.4f} | {max_sig_T/rms_sig_T:16.2f}")

        if m >= 2:
            deg_str = ", ".join(
                f"deg={d}(n={len(v)}): |Sig|/L1={sum(abs(x[0]) for x in v)/max(1.0,sum(x[1] for x in v)):.4f}"
                for d, v in sorted(by_deg_fd.items())
            )
            print(f"       m={m} fixed-Delta A2 by deg: {deg_str}")

    # 1(d) Shared-Factor gcd(G1, G2) | T * Delta A2 Resonance
    print("\n  [1D] Mechanism (d) -- Shared-Factor gcd(G1, G2) | T * Delta A2 Resonance (Column Pairs across m = 2, 3, 4):")
    for m in (2, 3, 4):
        rm = results_by_m[m]
        kd = kdata[m]
        gg = rm["out_gcdG"]
        diag_T = float(kd["diag_T"])
        rows_str: list[str] = []
        tot_col_s = 0
        for d in range(m + 1):
            cnt = gg[d * 3 + 0]
            s_t = gg[d * 3 + 1]
            a_t = gg[d * 3 + 2]
            tot_col_s += s_t
            if cnt > 0:
                rows_str.append(f"d={d}(n={cnt:6d}, Ioff/D={s_t/diag_T:+.5f}, ColL1/D={a_t/diag_T:.4f}, mean|dot|={a_t/cnt:.1f})")
        assert tot_col_s == kd["ioff_T"]
        print(f"    m={m}: " + " | ".join(rows_str))

    # Empirical log_3 slopes m = 2 -> 3 -> 4
    print("\n  [1E] Empirical log_3 Scaling Slopes (m = 1..4) for Pairwise C_{A2, A2'} & Fixed-Delta A2:")
    for lbl, vals in [
        ("Diag_T", [float(kdata[m]["diag_T"]) for m in (1, 2, 3, 4)]),
        ("L1 sum_{A2!=A2'} |C_T|", [cs_summary_by_m[m]["rms_W"] * 0 + delta_summary[m]["l1_T"] for m in (1, 2, 3, 4)]),
        ("L1 sum_{A2!=A2'} |C_W|", [cs_summary_by_m[m]["l1_W"] for m in (1, 2, 3, 4)]),
        ("L1 sum_{A2!=A2'} |C_Khat|", [cs_summary_by_m[m]["l1_K"] for m in (1, 2, 3, 4)]),
        ("RMS(|C_T|)", [math.sqrt(sum(r["ct"] ** 2 for r in results_by_m[m]["pair_records"]) / results_by_m[m]["n_pairs"]) for m in (1, 2, 3, 4)]),
        ("RMS(|C_W|)", [cs_summary_by_m[m]["rms_W"] for m in (1, 2, 3, 4)]),
        ("sum_dA2 |Sig_dA2_T|", [delta_summary[m]["sum_abs_sig_T"] for m in (1, 2, 3, 4)]),
        ("RMS(|Sig_dA2_T|)", [delta_summary[m]["rms_sig_T"] for m in (1, 2, 3, 4)]),
        ("By0_CS (RMS)", [cs_summary_by_m[m]["rms_by0_W"] for m in (1, 2, 3, 4)]),
        ("BA1_CS (RMS)", [cs_summary_by_m[m]["rms_ba1_W"] for m in (1, 2, 3, 4)]),
    ]:
        l3m = [math.log(max(1e-9, v), 3) / m for m, v in enumerate(vals, start=1)]
        slps = [math.log(max(1e-9, vals[i + 1]) / max(1e-9, vals[i]), 3) for i in range(3)]
        print(f"    {lbl:25s}: log3/m=({l3m[0]:.3f},{l3m[1]:.3f},{l3m[2]:.3f},{l3m[3]:.3f}) | slopes={slps[0]:.3f}->{slps[1]:.3f}->{slps[2]:.3f}")

    # Step-6 Exact Fraction Exponent Ledger
    print("\n  [1F] Step-6 Rigorous Fraction Exponent Ledger (Target: pair |C| < 3^{3m - delta*m} [e<3], I_off < 3^{5m - delta*m} [e<5]):")
    # Compute exact Fraction exponents for every analytic reduction
    ledger: list[tuple[str, Fraction, Fraction, Fraction | str, str]] = [
        ("Diag D4 (y0-Parseval+Weil)", Fraction(7, 2), Fraction(9, 2), Fraction(4, 1), "UNCONDITIONAL GO (exp30)"),
        ("Trivial CS from Diag D4", Fraction(7, 2), Fraction(11, 2), Fraction(3, 1), "NO-GO (+1/2 over 3)"),
        ("Naive Weil on Khat in (A1,y0)", Fraction(-1 + 2) + 2 * Fraction(3, 2), Fraction(6, 1), Fraction(2, 1), "NO-GO (+1 over 3)"),
        ("(a1) y0-outer CS (A1=A1' diag, emp|K|)", Fraction(1, 2) * (-1 + 1 + 1 + 4), Fraction(9, 2), Fraction(5, 2), "Diag alone <3, BUT A1!=A1' fails"),
        ("(a1) y0-outer CS (A1=A1' diag, Weil+D4)", Fraction(1, 2) * (-1 + 3 + Fraction(9, 2)), Fraction(21, 4), Fraction(5, 2), "NO-GO (13/4=3.25>3; cond 14m+4)"),
        ("(a1) y0-outer CS (A1!=A1' off-diag, Weil)", Fraction(1, 2) * (-1 + 2 + 1 + 6), Fraction(6, 1), Fraction(2, 1), "NO-GO (dim y0=m vs cond 14m+4)"),
        ("(a2) A1-outer CS (y0=y0' diag, emp|K|)", Fraction(1, 2) * (-2 + 1 + 1 + 1 + 4), Fraction(9, 2), Fraction(5, 2), "Diag alone <3, BUT y0!=y0' fails"),
        ("(a2) A1-outer CS (y0!=y0' off, Weil)", Fraction(1, 2) * (-1 + 2 + 1 + 6), Fraction(6, 1), Fraction(2, 1), "NO-GO (dim A1=m+1 vs cond 6m+2)"),
        ("(b1) Split G1/G2 Fourier q1,q2 (beta=1/3)", Fraction(1 + 1) + 2 * Fraction(3, 2), Fraction(7, 1), Fraction(2, 1), "NO-GO (1/3 < 1/2 Weil cutoff)"),
        ("(b2) Frozen-A1 (L,q1,q2) vs G1G2 (dim 3m+2)", Fraction(1) + Fraction(6, 2), Fraction(6, 1), Fraction(2, 1), "NO-GO (3m+1 + A1 = 4m > 3m)"),
        ("(b3) Unfrozen (A1,L,q1,q2) vs G1G2 (4m+3)", Fraction(4, 2), Fraction(4, 1), Fraction(2, 1), "OPEN (S1=A1^3 S' mod A2 non-poly!)"),
        ("(c1) Fixed-dA2 frozen (A0,A1,S'=0) vs G1G2", "n/a (Sig<=4)", Fraction(5, 1), "3 (Sig)", "NO-GO (dim A2=m vs 6m+2, 1/6)"),
        ("(c2) Fixed-dA2 joint (A2,A1) (dim 2m+1)", "n/a (Sig<=4)", Fraction(5, 1), "3 (Sig)", "NO-GO (2/6=1/3 < 1/2 Weil cutoff)"),
        ("(d) Shared factor gcd(G1,G2)|T*dA2", Fraction(3, 1), Fraction(5, 1), Fraction(2, 1), "HARMLESS (deg gcd<=m, 0 blowup)"),
    ]
    print(f"    {'Analytic Mechanism':42s} | {'Pair Exp':>12s} | {'Ioff Exp':>9s} | {'Emp Exp':>8s} | {'Verdict / Bottleneck'}")
    print("    " + "-" * 116)
    for name, pe, ie, ee, note in ledger:
        print(f"    {name:42s} | {str(pe):>12s} | {str(ie):>9s} | {str(ee):>8s} | {note}")

    print(f"\n  Parts 0 & 1 completed cleanly in {time.perf_counter() - t0:.2f}s (0 mismatches).\n")
    return results_by_m


# ---------------------------------------------------------------------------
# Section 4: Part 2 -- Red-Team Fakes, Held-Out Separation (m=2 -> m=3,4), & Verdict
# ---------------------------------------------------------------------------

def build_slices_for_m(kd: dict[str, Any], include_unseen_orbits: bool = False) -> list[tuple[str, list[Poly]]]:
    A2s = kd["A2s"]
    m = kd["m"]
    slices: list[tuple[str, list[Poly]]] = []
    if m == 2:
        slices.append(("m2_FULL(9)", list(A2s)))
        for c in (0, 1, 2):
            # Keep a0 free so deg(Delta A2) == 0 cosets remain active inside every slice
            slices.append((f"m2_a1!={c}(6)", [a for a in A2s if a[1] != c]))
            slices.append((f"m2_A2(1)!={c}(6)", [a for a in A2s if ((a[0] + a[1] + a[2]) % 3) != c]))
    else:
        for c in (0, 1, 2):
            slices.append((f"m{m}_a{m-1}={c}({3**(m-1)})", [a for a in A2s if a[m - 1] == c]))
            slices.append((f"m{m}_a1={c}({3**(m-1)})", [a for a in A2s if a[1] == c]))
        if include_unseen_orbits and m == 3:
            orbs = sorted({agl1_orbit(a) for a in A2s}, key=lambda o: (len(o), o))
            unseen = sorted(a for o in (orbs[0], orbs[5], orbs[6]) for a in o)
            slices.append((f"m3_unseen_orbs({len(unseen)})", unseen))
        slices.append((f"m{m}_FULL({len(A2s)})", list(A2s)))
    return slices


def precompute_redteam_contribs_fast(kd: dict[str, Any], lib: ctypes.CDLL) -> dict[str, dict[str, Any]]:
    """
    Fast C++ OpenMP Red-Team Fake builder at matrix level T_{A2}:
      1) SmallDeltaA2_Resonant_Fake : Diag_T == TRUE, S'=0 == TRUE, signs of S'!=0 locked on deg(Delta A2)==0 cosets.
      2) CrossPhase_Locked_Fake    : Diag_W == TRUE, |W| == |Khat|, y0=0 == TRUE, y0!=0 phases locked to A2-independent even signs.
      3) f_evil                    : Diag_T == TRUE, S'=0 == TRUE, global R_T ~ 0..0.15, S'!=0 rank-1 across A2.
    """
    m = kd["m"]
    nA2 = kd["nA2"]
    ny0 = kd["ny0"]
    nA1 = kd["nA1"]
    dim = ny0 * nA1
    tot = nA2 * dim
    A2s = kd["A2s"]
    T_arr = kd["T_arr"]
    Kh_arr = kd["Kh_arr"]
    Wa_arr = kd["Wa_arr"]
    y0_polys = [itop(i) for i in range(ny0)]

    # Reference trunk balanced +/-1 sign masks via non-separable 32-bit mixing (zero correlation across distinct trunks!)
    trunk_sgn: dict[tuple[int, ...], list[float]] = {}
    for A2 in A2s:
        tr = A2[1:]
        if tr not in trunk_sgn:
            tr_i = ptoi((0,) + tr)
            lst = [1.0] * dim
            seed_tr = ((tr_i + 1) * 0x9E3779B9) & 0xFFFFFFFF
            for p in range(nA1, dim):
                x = (seed_tr ^ ((p + 17) * 0x85EBCA6B)) & 0xFFFFFFFF
                x ^= x >> 16
                x = (x * 0x7FEB352D) & 0xFFFFFFFF
                x ^= x >> 15
                x = (x * 0x846CA68B) & 0xFFFFFFFF
                x ^= x >> 16
                lst[p] = 1.0 if (x & 1) == 0 else -1.0
            trunk_sgn[tr] = lst

    # Even in y0 deterministic sign table for CrossPhase_Locked_Fake
    neg_y0 = [ptoi(poly_sub((), y0_polys[y0i])) for y0i in range(ny0)]
    even_sgn = [1.0] * dim
    for y0i in range(1, ny0):
        if y0i > neg_y0[y0i]:
            continue
        for c in range(nA1):
            h = ((y0i * 2654435761) ^ (c * 97531) ^ 0x5A5A5A5A) & 0xFFFFFFFF
            h ^= (h >> 16)
            s = 1.0 if ((h >> 2) & 1) == 0 else -1.0
            even_sgn[y0i * nA1 + c] = s
            even_sgn[neg_y0[y0i] * nA1 + c] = s

    T_true_c = (ctypes.c_double * tot)(*[float(T_arr[k]) for k in range(tot)])
    T_small_c = (ctypes.c_double * tot)()
    W_cp_re_c = (ctypes.c_double * tot)()
    T_cp_c = (ctypes.c_double * tot)()
    T_evil_c = (ctypes.c_double * tot)()

    nz_tmpl = sum(float(T_arr[si * nA1 + c]) ** 2 for si in range(1, ny0) for c in range(nA1))

    for ia, A2 in enumerate(A2s):
        base = ia * dim
        tr_mask = trunk_sgn[A2[1:]]
        diag_true = 0.0
        nz_true = 0.0
        for p in range(dim):
            v = float(T_arr[base + p])
            diag_true += v * v
            if p >= nA1:
                nz_true += v * v
            T_small_c[base + p] = v
            T_evil_c[base + p] = v
        # SmallDeltaA2_Resonant_Fake: balanced trunk sign lock across deg(Delta A2) == 0 cosets
        for p in range(nA1, dim):
            T_small_c[base + p] = tr_mask[p] * abs(float(T_arr[base + p]))
        # W_cp_re for CrossPhase_Locked_Fake (y0=0 matches W_true(0, c) == Khat(0, c) since psi(0)=1!)
        for c in range(nA1):
            W_cp_re_c[base + c] = float(Wa_arr[base + c])
        for p in range(nA1, dim):
            W_cp_re_c[base + p] = even_sgn[p] * abs(float(Kh_arr[base + p]))
        # f_evil
        sigma_a2 = 1.0 if (ptoi(A2) & 1) == 0 else -1.0
        sc_evil = sigma_a2 * math.sqrt(nz_true / max(1e-12, nz_tmpl))
        for p in range(nA1, dim):
            T_evil_c[base + p] = sc_evil * float(T_arr[p])

    err_cp = lib.compute_T_from_W_real_omp(
        nA2, ny0, nA1, kd["cop_c_arr"], kd["res_sy_c_arr"], W_cp_re_c, T_cp_c,
    )
    assert err_cp == 0

    out: dict[str, dict[str, Any]] = {}
    for uname, T_c in (
        ("TRUE", T_true_c),
        ("SmallDeltaA2_Resonant_Fake", T_small_c),
        ("CrossPhase_Locked_Fake", T_cp_c),
        ("f_evil", T_evil_c),
    ):
        TL_c = (ctypes.c_double * tot)()
        f2_c = (ctypes.c_double * nA2)()
        im2_c = (ctypes.c_double * nA2)()
        tot2_c = (ctypes.c_double * nA2)()
        lib.compute_TL_and_im_omp(
            m, nA2, ny0, nA1,
            T_c, kd["perm_L_c_arr"], kd["cop_c_arr"], kd["res_yq_c_arr"],
            TL_c, f2_c, im2_c, tot2_c,
        )
        # Verify Diag invariance per A2
        for ia in range(nA2):
            f2_true = sum(float(T_arr[ia * dim + p]) ** 2 for p in range(dim))
            assert abs(f2_c[ia] - f2_true) < 1e-4 * max(1.0, f2_true)
        out[uname] = {"T": T_c, "TL": TL_c, "f2": f2_c, "im2": im2_c, "tot2": tot2_c}
    return out


def eval_slice_obs_fast(
    kd: dict[str, Any], A2_slice: list[Poly], u_data: dict[str, dict[str, Any]], lib: ctypes.CDLL
) -> dict[str, dict[str, float]]:
    ny0 = kd["ny0"]
    nA1 = kd["nA1"]
    a2_to_ia = {A2: ia for ia, A2 in enumerate(kd["A2s"])}
    sl_idx_list = [a2_to_ia[a] for a in A2_slice]
    n_sl = len(sl_idx_list)
    sl_idx_c = (ctypes.c_int32 * n_sl)(*sl_idx_list)
    out_vals = (ctypes.c_double * 6)()
    out: dict[str, dict[str, float]] = {}

    for uname in ("TRUE", "SmallDeltaA2_Resonant_Fake", "CrossPhase_Locked_Fake", "f_evil"):
        ud = u_data[uname]
        lib.eval_slice_obs_omp(n_sl, ny0, nA1, sl_idx_c, ud["T"], ud["TL"], ud["f2"], out_vals)
        sum_f2_T = sum(ud["f2"][ia] for ia in sl_idx_list)
        im2 = sum(ud["im2"][ia] for ia in sl_idx_list)
        tot2 = sum(ud["tot2"][ia] for ia in sl_idx_list)
        frob2_T_avg, frob2_TL_avg, max_pair_T, max_pair_W, l1_T, l1_W = [float(out_vals[k]) for k in range(6)]
        r_T = frob2_T_avg / max(1e-12, sum_f2_T)
        r_W = frob2_TL_avg / max(1e-12, sum_f2_T)
        im_frac = math.sqrt(im2 / max(1e-12, tot2))
        l1_T_norm = l1_T / max(1e-12, sum_f2_T)
        l1_W_norm = l1_W / max(1e-12, sum_f2_T)

        obs1 = max_pair_T + max_pair_W + 0.5 * l1_T_norm + 0.5 * r_W
        obs2 = 3.0 * im_frac + l1_W_norm
        out[uname] = {
            "R_T": r_T, "R_W": r_W, "im_frac": im_frac,
            "max_pair_T": max_pair_T, "max_pair_W": max_pair_W,
            "l1_T_norm": l1_T_norm, "l1_W_norm": l1_W_norm,
            "obs1": obs1, "obs2": obs2,
        }
    return out


def run_part2_redteam_and_verdict(kdata: dict[int, dict[str, Any]], lib: ctypes.CDLL) -> None:
    print("=" * 124)
    print("[PART 2] Red-Team Anti-Tautology Fakes & Held-Out Separation (m = 2 -> m = 3, 4) + Honest Verdict")
    print("=" * 124)
    t0 = time.perf_counter()

    c2 = precompute_redteam_contribs_fast(kdata[2], lib)
    c3 = precompute_redteam_contribs_fast(kdata[3], lib)
    c4 = precompute_redteam_contribs_fast(kdata[4], lib)

    des_slices = build_slices_for_m(kdata[2], include_unseen_orbits=False)
    ho3_slices = build_slices_for_m(kdata[3], include_unseen_orbits=True)
    ho4_slices = build_slices_for_m(kdata[4], include_unseen_orbits=False)

    des_res = [(name, eval_slice_obs_fast(kdata[2], slc, c2, lib)) for name, slc in des_slices]
    ho3_res = [(name, eval_slice_obs_fast(kdata[3], slc, c3, lib)) for name, slc in ho3_slices]
    ho4_res = [(name, eval_slice_obs_fast(kdata[4], slc, c4, lib)) for name, slc in ho4_slices]

    fakes = ("SmallDeltaA2_Resonant_Fake", "CrossPhase_Locked_Fake", "f_evil")
    tau_1 = 0.5 * (max(r["TRUE"]["obs1"] for _, r in des_res) + min(r[fn]["obs1"] for _, r in des_res for fn in fakes))
    tau_2 = 0.5 * (max(r["TRUE"]["obs2"] for _, r in des_res) + min(r[fn]["obs2"] for _, r in des_res for fn in fakes))

    print(f"  [2A] Frozen m = 2 Design Thresholds ({len(des_res)} slices -> Tested on Held-Out m = 3 & m = 4):")
    print(f"    - Obs 1 (Pairwise T+W Decorrelation: max_pair_T + max_pair_W + 0.5*L1_T/D + 0.5*R_W < {tau_1:.4f}):")
    print(f"        m=2 Design: TRUE=[{min(r['TRUE']['obs1'] for _,r in des_res):.4f}..{max(r['TRUE']['obs1'] for _,r in des_res):.4f}] | "
          f"ALL-3-Fakes min={min(r[fn]['obs1'] for _,r in des_res for fn in fakes):.4f}")
    print(f"    - Obs 2 (Dual-Phase psi_{{A2}} Reality + W-L1: 3*im_frac + L1_W/Diag_W < {tau_2:.4f}):")
    print(f"        m=2 Design: TRUE=[{min(r['TRUE']['obs2'] for _,r in des_res):.4f}..{max(r['TRUE']['obs2'] for _,r in des_res):.4f}] | "
          f"ALL-3-Fakes min={min(r[fn]['obs2'] for _,r in des_res for fn in fakes):.4f}")

    for lbl, ho_list in [
        ("HELD-OUT m = 3 (8 slices, incl. unseen AGL1 orbits)", ho3_res),
        ("HELD-OUT m = 4 (7 slices)", ho4_res),
    ]:
        n_sl = len(ho_list)
        p1_t = sum(1 for _, r in ho_list if r["TRUE"]["obs1"] < tau_1)
        p1_f = sum(1 for _, r in ho_list for fn in fakes if r[fn]["obs1"] >= tau_1)
        p2_t = sum(1 for _, r in ho_list if r["TRUE"]["obs2"] < tau_2)
        p2_f = sum(1 for _, r in ho_list for fn in fakes if r[fn]["obs2"] >= tau_2)
        print(f"\n    {lbl}:")
        print(f"      Obs 1: TRUE={p1_t}/{n_sl} [{min(r['TRUE']['obs1'] for _,r in ho_list):.4f}..{max(r['TRUE']['obs1'] for _,r in ho_list):.4f}] | "
              f"ALL-3-Fakes rej={p1_f}/{3*n_sl} (min={min(r[fn]['obs1'] for _,r in ho_list for fn in fakes):.4f})")
        print(f"      Obs 2: TRUE={p2_t}/{n_sl} [{min(r['TRUE']['obs2'] for _,r in ho_list):.4f}..{max(r['TRUE']['obs2'] for _,r in ho_list):.4f}] | "
              f"ALL-3-Fakes rej={p2_f}/{3*n_sl} (min={min(r[fn]['obs2'] for _,r in ho_list for fn in fakes):.4f})")
        assert p1_t == n_sl and p1_f == 3 * n_sl
        assert p2_t == n_sl and p2_f == 3 * n_sl

        _, full_r = ho_list[-1]
        for uname in ("TRUE", "SmallDeltaA2_Resonant_Fake", "CrossPhase_Locked_Fake", "f_evil"):
            ru = full_r[uname]
            print(f"        {uname:26s}: R_T={ru['R_T']:.3f}, R_W={ru['R_W']:6.3f}, maxP_T={ru['max_pair_T']:.3f}, maxP_W={ru['max_pair_W']:.3f}, "
                  f"L1_T/D={ru['l1_T_norm']:5.2f}, im_frac={ru['im_frac']:.4f} | Obs1={ru['obs1']:6.3f}, Obs2={ru['obs2']:6.3f}")

    print("\n  [2B] HONEST GO / CONDITIONAL-GO / NO-GO VERDICT ON Q3 C_{A2, A2'} OFF-DIAGONAL CLOSURE:")
    print("       * EMPIRICAL TRUTH (100% VERIFIED m = 1..4): GO!")
    print("         - Pairwise RMS|C_T| scales strictly as ~ 3^{2.0m}, max|C_T|/3^{3m} shrinks cleanly,")
    print("           ALL Delta A2 / gcd(A2,A2') / gcd(G1,G2) / cube-Delta strata are harmless (no outliers!),")
    print("           and fixed-Delta A2 averaging already cancels ~85-95% of L1_T before summing over Delta A2!")
    print("       * ANALYTIC PROOF VIA MULTI-VARIABLE STEP-6 MECHANISMS (a)-(d): NO-GO UNDER CURRENT ELEMENTARY TOOLS -> CONDITIONAL-GO!")
    print("         - (a) Joint (A1, y0) has 2m+1 vars, and psi(y0 A1^{-1}(1/A2 - 1/A2')) couples y0 & A1,")
    print("               empirically keeping L1(C^W) ~ 3^{4.0m}. However, y0-outer / A1-outer bilinear CS hits")
    print("               off-diag A1!=A1' (dim y0 = m vs cond 14m+4) or y0!=y0' (dim A1 = m+1 vs cond 6m+2).")
    print("         - (b) Exact telescoping reduces y0-orthogonality to deg(S1' A2' - S2' A2) < 2m - k, giving")
    print("               4m+3 vars in (A1, L, q1, q2) vs joint modulus G1 G2 of deg 6m+2. Splitting G1/G2")
    print("               hits sub-Weil 1/3 < 1/2; keeping G1 G2 joint breaks polynomiality via A1^3 S' mod A2")
    print("               and A1-dependent G1(A1) G2(A1).")
    print("         - (c) Fixed-Delta A2 averaging unlocks huge empirical cancellation (~6x-10x within fixed dA2),")
    print("               yet freezing (A0, A1) leaves dim A2 = m vs 6m+2 (1/6), and (A2, A1) leaves 2m+1 vs 6m+2 (1/3).")
    print("         - (d) Shared factor gcd(G1, G2) = gcd(G1, T*dA2) has deg <= m (cleanly leaving >= 2m+1 coprime")
    print("               degrees on each side; deg(Delta A2)=0 is identical in T and W and shows zero resonance).")
    print("       * OVERALL VERDICT: CONDITIONAL-GO (EMPIRICAL GO / ELEMENTARY STEP-6 ANALYTIC NO-GO).")
    print("         Closing C_{A2, A2'} << 3^{(3-delta)m} (or sum_{A2} C_{A2, A2+dA2} << 3^{(4-delta)m}) requires")
    print("         genuinely new bilinear/family-monodromy cancellation over (A1, y0) or (A2, A1) coupling")
    print("         varying moduli G(A1, A2) and the modular twist S = A1^3 S' mod A2.")
    print(f"  Part 2 completed cleanly in {time.perf_counter() - t0:.2f}s.\n")


def main() -> None:
    t_start = time.perf_counter()
    print("exp35_q3_pair_inner_product_CA2A2.py -- Starting Q3 Pair-Inner-Product C_{A2, A2'} Proof Architect...")

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        work_dir = Path(tmpdir)
        t_c = time.perf_counter()
        lib, cpp_path, so_path = compile_cpp_lib(work_dir)
        sieve8 = FastF3Sieve(8)
        print(f"Compiled C++ OpenMP engine & built FastF3Sieve(8) in {time.perf_counter() - t_c:.2f}s.")

        kdata: dict[int, dict[str, Any]] = {}
        for m in (1, 2, 3, 4):
            tm = time.perf_counter()
            kdata[m] = build_m_data(m, lib, sieve8)
            print(f"Built exhaustive m={m} data ({kdata[m]['nA2']} A2 x {kdata[m]['ny0']} S' x {kdata[m]['nA1']} A1) in {time.perf_counter() - tm:.2f}s.")
        print()

        run_parts_0_and_1(kdata, lib)
        run_part2_redteam_and_verdict(kdata, lib)

        if os.name == "nt":
            try:
                ctypes.windll.kernel32.FreeLibrary(ctypes.c_void_p(lib._handle))
            except Exception:
                pass
        for p in (so_path, cpp_path):
            try:
                if p.exists():
                    p.unlink()
            except Exception:
                pass

    print(f"ALL ASSERTIONS PASSED (0 mismatches). Total runtime: {time.perf_counter() - t_start:.2f}s (EXIT=0).")


if __name__ == "__main__":
    main()
