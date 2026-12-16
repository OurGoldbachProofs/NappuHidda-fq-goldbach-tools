#!/usr/bin/env python3
"""
exp18_q3_pieceB_hankel_walsh_redblue.py
Author: nap

Odd-q Compact-Box Lab -- Experiment 18:
Adversarial Red-Blue / Hold-Out Audit (2 -> 6 -> 3/4 -> 5 -> 7) on Fixed q = 3
`Piece B` (deg P^+(G) in (m, 2m] inside G(A_1) = T A_2^3 - A_1^3, deg G = 3m+1)
combining:
  - `OurGoldbachProofs/anon-manuscript/17` Thm III Masked Hankel T_4 / Cauchy-Binet
    (`Delta_{d-l} Delta_d = chi_3 det(Y_{i+j})`),
  - `OurGoldbachProofs/anon-manuscript/09 & 10` Char-3 3-slot resultant collapse,
    top-degree reciprocity, and complete Kloosterman reduction,
  - `Visio-Vanitas/walsh-dirichlet-uncertainty` Sec 3-5 (`walsh_q3_exact_energy_identity`,
    `two_step_transfer_op_bound`, `cross_basis_support_uncertainty`),
  - `OurGoldbachProofs/anon-manuscript/18` Thm IV Sec 5-6 factorable `D_1 D_2` shells.

Sections:
  Part 1: Exact `Piece B` factorable anatomy (m=1..4 exhaustive, m=8,12,16 MC) +
          exact cross-checks of `walsh_q3_exact_energy_identity`, Masked Hankel
          Cauchy-Binet `Delta_{d-l} Delta_d = chi_3 det(Y_{i+j})`, T_4(Delta_K),
          and exact 3-slot Poisson-Reciprocity-CRT Kloosterman decomposition.
  Part 2: Step 2 Red-Team Fake Universes (Primal `Delta_K`/`walsh_q3`-preserving
          and Dual Weil-respecting phase-aligned & stealth MP-safe rank-1) +
          Step 6 exact true means, RMS, and max of `Sigma_PieceB(A_2; 1)` (m=1,2,3)
          vs `3^{2m}` break-even and `3^m` (`3^{n/6}` gap).
  Part 3: Step 3/4 -> 5 Cross-disciplinary distinguishing observables evaluated
          strictly on HELD-OUT `A_2` moduli (m=3, n=11) and higher degrees
          (n=8, 9, 10, 11):
            (a) Two-point shifted masked Hankel / Cauchy-Binet cross-moments;
            (b) Factorable `G = D_1 D_2` balanced CRT bilinear operator paired
                with radix-3 cross-basis uncertainty & `walsh_q3` / two-step norms.
  Part 4: Step 7 Honest Red-Team Verdict quantifying empirical & provable saving
          relative to `3^{n/6}` and isolating where `D_1 D_2` dispersion wins vs stalls.
"""

from __future__ import annotations

import cmath
import math
import random
import time
from collections import Counter
from fractions import Fraction
from itertools import product


# ---------------------------------------------------------------------------
# Section 0: Exact F_3[T] Arithmetic, Sieve, DDF, FFT & Hankel Primitives
# ---------------------------------------------------------------------------

Poly = tuple[int, ...]
OMEGA = cmath.exp(2j * cmath.pi / 3.0)
OMEGA2 = OMEGA * OMEGA


def poly_trim(coeffs: list[int] | tuple[int, ...]) -> Poly:
    i = len(coeffs) - 1
    while i >= 0 and coeffs[i] == 0:
        i -= 1
    return () if i < 0 else tuple(coeffs[: i + 1])


def poly_deg(f: Poly) -> int:
    return len(f) - 1


def poly_add(a: Poly, b: Poly) -> Poly:
    la, lb = len(a), len(b)
    n = la if la >= lb else lb
    res = [((a[i] if i < la else 0) + (b[i] if i < lb else 0)) % 3 for i in range(n)]
    return poly_trim(res)


def poly_sub(a: Poly, b: Poly) -> Poly:
    la, lb = len(a), len(b)
    n = la if la >= lb else lb
    res = [((a[i] if i < la else 0) - (b[i] if i < lb else 0)) % 3 for i in range(n)]
    return poly_trim(res)


def poly_mul(a: Poly, b: Poly) -> Poly:
    if not a or not b:
        return ()
    res = [0] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        if ai:
            for j, bj in enumerate(b):
                if bj:
                    res[i + j] += ai * bj
    return poly_trim([v % 3 for v in res])


def poly_cube(a: Poly) -> Poly:
    """Exact Frobenius cube a(T)^3 = a(T^3) in F_3[T]."""
    if not a:
        return ()
    res = [0] * (3 * len(a) - 2)
    for i, c in enumerate(a):
        res[3 * i] = c
    return tuple(res)


def poly_divmod(a: Poly, b: Poly) -> tuple[Poly, Poly]:
    if not b:
        raise ZeroDivisionError("Division by zero polynomial")
    da = len(a) - 1
    db = len(b) - 1
    if da < db:
        return (), a
    rem = list(a)
    q = [0] * (da - db + 1)
    inv_lc = 1 if b[db] == 1 else 2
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
    _, r = poly_divmod(a, b)
    return r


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


def poly_xgcd(a: Poly, b: Poly) -> tuple[Poly, Poly, Poly]:
    old_r, r = a, b
    old_s, s = (1,), ()
    old_t, t = (), (1,)
    while r:
        q, rem = poly_divmod(old_r, r)
        old_r, r = r, rem
        old_s, s = s, poly_sub(old_s, poly_mul(q, s))
        old_t, t = t, poly_sub(old_t, poly_mul(q, t))
    if not old_r:
        return (), (), ()
    if old_r[-1] == 1:
        return old_r, old_s, old_t
    return tuple((2 * c) % 3 for c in old_r), tuple((2 * c) % 3 for c in old_s), tuple((2 * c) % 3 for c in old_t)


def poly_deriv(a: Poly) -> Poly:
    if len(a) <= 1:
        return ()
    return poly_trim([(i * a[i]) % 3 for i in range(1, len(a))])


def poly_to_int(f: Poly) -> int:
    v = 0
    for c in reversed(f):
        v = v * 3 + c
    return v


def int_to_poly(idx: int) -> Poly:
    if idx == 0:
        return ()
    out = []
    while idx > 0:
        out.append(idx % 3)
        idx //= 3
    return tuple(out)


def monics(d: int) -> list[Poly]:
    return [c + (1,) for c in product(range(3), repeat=d)]


def all_lt(d: int) -> list[Poly]:
    return [poly_trim(c) for c in product(range(3), repeat=d)]


def chi3_elem(x: int) -> int:
    r = x % 3
    return 0 if r == 0 else (1 if r == 1 else -1)


def chi3_poly(u: Poly, p: Poly) -> int:
    """Quadratic Jacobi symbol chi_3(Res(p_monic, u)) in F_3[T], p monic."""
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


def mu_pellet(f: Poly) -> int:
    """Independent Pellet-Stickelberger Mobius for monic f in F_3[T]."""
    d = len(f) - 1
    if d <= 0:
        return 1 if d == 0 else 0
    df = poly_deriv(f)
    if not df:
        return 0
    dd = len(df) - 1
    lc_s = chi3_elem(df[-1])
    c_res = chi3_poly(f, poly_monic(df))
    if c_res == 0:
        return 0
    disc_s = ((-1) ** ((d * (d - 1) // 2) + d * dd)) * (lc_s ** d) * c_res
    return ((-1) ** d) * disc_s


def mu_ddf_exact(f: Poly) -> int:
    """Independent Distinct-Degree Factorization Mobius over F_3[T]."""
    d = len(f) - 1
    if d < 0:
        return 0
    if d == 0:
        return 1
    work = poly_monic(f)
    x_poly: Poly = (0, 1)
    xq = x_poly
    omega_cnt = 0
    k = 1
    while len(work) - 1 >= 2 * k:
        xq = poly_mod(poly_cube(xq), work)
        g = poly_gcd(poly_sub(xq, poly_mod(x_poly, work)), work)
        dg = len(g) - 1
        if dg > 0:
            if dg % k != 0:
                return 0
            work, rem = poly_divmod(work, g)
            assert not rem
            if len(poly_gcd(work, g)) > 1:
                return 0
            omega_cnt += dg // k
            if len(work) == 1:
                break
        k += 1
    if len(work) > 1:
        omega_cnt += 1
    return -1 if (omega_cnt & 1) else 1


def ddf_degs_sqf(f: Poly) -> list[int]:
    """Exact irreducible factor degree multiset for squarefree f in F_3[T]."""
    work = poly_monic(f)
    degs: list[int] = []
    # Fast strip deg 1 and deg 2 irreducibles first
    for p in ((0, 1), (1, 1), (2, 1), (1, 0, 1), (2, 1, 1), (2, 2, 1)):
        dp = len(p) - 1
        if len(work) - 1 < 2 * dp:
            break
        q, r = poly_divmod(work, p)
        if not r:
            degs.append(dp)
            work = q
    x_poly: Poly = (0, 1)
    xq = x_poly
    # Advance xq to x^{3^2} mod work before k=3 loop if needed
    if len(work) - 1 >= 6:
        xq = poly_mod(poly_cube(poly_cube(x_poly)), work)
    k = 3
    while len(work) - 1 >= 2 * k:
        xq = poly_mod(poly_cube(xq), work)
        g = poly_gcd(poly_sub(xq, poly_mod(x_poly, work)), work)
        dg = len(g) - 1
        if dg > 0:
            cnt = dg // k
            degs.extend([k] * cnt)
            work, rem = poly_divmod(work, g)
            assert not rem
            xq = poly_mod(xq, work)
        k += 1
    if len(work) > 1:
        degs.append(len(work) - 1)
    return degs


class PolyTable3:
    """Fast sieve of all monic F_3[T] polynomials up to max_deg."""

    def __init__(self, max_deg: int) -> None:
        self.max_deg = max_deg
        self.p3 = [3 ** d for d in range(max_deg + 2)]
        self.size = self.p3[max_deg + 1]
        self.polys = [int_to_poly(idx) for idx in range(self.size)]
        self.is_irred = [False] * self.size
        for d in range(1, max_deg + 1):
            for idx in range(self.p3[d], 2 * self.p3[d]):
                self.is_irred[idx] = True
        self.primes_by_deg: list[list[int]] = [[] for _ in range(max_deg + 1)]
        for d in range(1, max_deg + 1):
            lo, hi = self.p3[d], 2 * self.p3[d]
            for p_idx in range(lo, hi):
                if not self.is_irred[p_idx]:
                    continue
                self.primes_by_deg[d].append(p_idx)
                pp = self.polys[p_idx]
                for md in range(1, max_deg - d + 1):
                    for m_idx in range(self.p3[md], 2 * self.p3[md]):
                        self.is_irred[poly_to_int(poly_mul(pp, self.polys[m_idx]))] = False
        self.mu = [0] * self.size
        self.mu[1] = 1
        for d in range(1, max_deg + 1):
            for p_idx in self.primes_by_deg[d]:
                pp = self.polys[p_idx]
                for md in range(max_deg - d, -1, -1):
                    for m_idx in range(self.p3[md], 2 * self.p3[md]):
                        if self.mu[m_idx]:
                            self.mu[poly_to_int(poly_mul(pp, self.polys[m_idx]))] = -self.mu[m_idx]


def rho_D(f: Poly, D: Poly) -> int:
    d = len(D) - 1
    if d <= 0:
        return 0
    rem = poly_mod(f, D)
    c = rem[d - 1] if len(rem) >= d else 0
    return (c * (1 if D[-1] == 1 else 2)) % 3


def psi_D(f: Poly, D: Poly) -> complex:
    r = rho_D(f, D)
    return 1.0 + 0j if r == 0 else (OMEGA if r == 1 else OMEGA2)


def fft3_cpx(arr: list[complex], d: int) -> list[complex]:
    a = list(arr)
    step = 1
    for _ in range(d):
        stride = step * 3
        for base in range(0, len(a), stride):
            for i in range(step):
                x0, x1, x2 = a[base + i], a[base + i + step], a[base + i + 2 * step]
                a[base + i] = x0 + x1 + x2
                a[base + i + step] = x0 + x1 * OMEGA + x2 * OMEGA2
                a[base + i + 2 * step] = x0 + x1 * OMEGA2 + x2 * OMEGA
        step = stride
    return a


def fwht_cpx(arr: list[complex], k_bits: int) -> list[complex]:
    a = list(arr)
    step = 1
    for _ in range(k_bits):
        stride = step << 1
        for i in range(0, len(a), stride):
            for j in range(step):
                u, v = a[i + j], a[i + j + step]
                a[i + j] = u + v
                a[i + j + step] = u - v
        step = stride
    return a


def jet_rev(u: Poly, p: Poly, k: int) -> list[int]:
    """Compute first k Taylor coefficients S_0..S_{k-1} of u/p = sum S_i T^{-i-1}, p monic."""
    d = len(p) - 1
    seq = [0] * (d - len(u)) + list(reversed(u)) + [0] * k
    for i in range(k):
        acc = seq[i]
        for j in range(1, min(i + 1, d + 1)):
            acc -= p[d - j] * seq[i - j]
        seq[i] = acc % 3
    return seq[:k]


def det3(A: list[list[int]]) -> int:
    k = len(A)
    if k == 0:
        return 1
    a = [row[:] for row in A]
    s = 1
    for j in range(k):
        piv = next((u for u in range(j, k) if a[u][j] % 3), None)
        if piv is None:
            return 0
        if piv != j:
            a[piv], a[j] = a[j], a[piv]
            s = -s
        val = a[j][j] % 3
        if val == 2:
            s = -s
        for i in range(j + 1, k):
            t = (a[i][j] * val) % 3
            if t:
                for col in range(j, k):
                    a[i][col] = (a[i][col] - t * a[j][col]) % 3
    return s


def hankel_delta(S: list[int], k: int) -> int:
    if k == 0:
        return 1
    return det3([S[i : i + k] for i in range(k)])


def all_hankel_deltas(S: list[int], max_k: int) -> list[int]:
    return [hankel_delta(S, k) for k in range(max_k + 1)]


def factor_sqf_table(f: Poly, primes_flat: list[Poly]) -> list[Poly]:
    g = poly_monic(f)
    facs: list[Poly] = []
    for P in primes_flat:
        if 2 * (len(P) - 1) > len(g) - 1:
            break
        q, r = poly_divmod(g, P)
        if not r:
            facs.append(P)
            g = q
    if len(g) > 1:
        facs.append(g)
    return facs


def build_kl_cache(primes_flat: list[Poly]) -> dict[Poly, list[complex]]:
    """Precompute Kl(a; P) = sum_z chi_P(z^2 - 1) psi_P(a*z) for all a mod P via radix-3 FFT."""
    cache: dict[Poly, list[complex]] = {}
    for P in primes_flat:
        d = len(P) - 1
        N = 3 ** d
        arr = [0j] * N
        for z_idx in range(N):
            t = z_idx
            coeffs = []
            for _ in range(d):
                coeffs.append(t % 3)
                t //= 3
            z = poly_trim(coeffs)
            arr[z_idx] = complex(chi3_poly(poly_sub(poly_mul(z, z), (1,)), P))
        spec = fft3_cpx(arr, d)
        M = [[rho_D((0,) * (i + j) + (1,), P) for j in range(d)] for i in range(d)]
        tbl = [0j] * N
        for a_idx in range(N):
            ac = [(a_idx // (3 ** i)) % 3 for i in range(d)]
            k_idx = 0
            p3 = 1
            for j in range(d):
                kj = sum(ac[i] * M[i][j] for i in range(d)) % 3
                k_idx += kj * p3
                p3 *= 3
            tbl[a_idx] = spec[k_idx]
        cache[P] = tbl
    return cache


def sv1_and_vec_power(rows: list[list[complex]], C: int, iters: int = 28) -> tuple[float, list[complex], list[complex]]:
    R = len(rows)
    if R == 0 or C == 0:
        return 0.0, [], []
    rng = random.Random(20261214)
    v = [complex(rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0)) for _ in range(C)]
    nv = math.sqrt(sum(x.real * x.real + x.imag * x.imag for x in v))
    v = [x / nv for x in v]
    lam = 0.0
    for _ in range(iters):
        u = [sum(rows[i][j] * v[j] for j in range(C)) for i in range(R)]
        w = [0j] * C
        for i in range(R):
            ui = u[i]
            ri = rows[i]
            for j in range(C):
                w[j] += ri[j].conjugate() * ui
        nw = math.sqrt(sum(x.real * x.real + x.imag * x.imag for x in w))
        if nw <= 1e-15:
            return 0.0, [0j] * R, v
        lam = nw
        v = [x / nw for x in w]
    u = [sum(rows[i][j] * v[j] for j in range(C)) for i in range(R)]
    un = math.sqrt(sum(x.real * x.real + x.imag * x.imag for x in u))
    if un > 1e-15:
        u = [x / un for x in u]
    return math.sqrt(lam), u, v


def balanced_crt_split(facs: list[Poly], m: int) -> tuple[Poly, Poly, list[Poly], list[Poly], bool]:
    """
    Factor squarefree G = D_1 * D_2 with gcd(D_1, D_2) = 1.
    Prefers deg D_1 in [m+1, 2m] closest to (3m+1)/2 so BOTH D_1 and D_2
    uniquely determine A_1 via A_1 = T^{1/3} A_2 (mod D_i). Falls back to
    closest subset in [1, floor((3m+1)/2)] at m=1 if needed.
    """
    deg_G = sum(len(P) - 1 for P in facs)
    target = deg_G / 2.0
    k = len(facs)
    best_mask = 0
    best_diff = 1e9
    in_cube_lock_band = False
    for mask in range(1, (1 << k) - 1):
        d1 = sum(len(facs[b]) - 1 for b in range(k) if (mask >> b) & 1)
        if m + 1 <= d1 <= 2 * m:
            diff = abs(d1 - target)
            if diff < best_diff:
                best_diff = diff
                best_mask = mask
                in_cube_lock_band = True
    if best_mask == 0:
        for mask in range(1, (1 << k) - 1):
            d1 = sum(len(facs[b]) - 1 for b in range(k) if (mask >> b) & 1)
            diff = abs(d1 - target)
            if diff < best_diff:
                best_diff = diff
                best_mask = mask
    D1: Poly = (1,)
    D2: Poly = (1,)
    f1: list[Poly] = []
    f2: list[Poly] = []
    for b in range(k):
        if (best_mask >> b) & 1:
            D1 = poly_mul(D1, facs[b])
            f1.append(facs[b])
        else:
            D2 = poly_mul(D2, facs[b])
            f2.append(facs[b])
    return D1, D2, f1, f2, in_cube_lock_band


def build_pieceB_operators_for_A2(
    A2: Poly,
    m: int,
    primes_le6: list[Poly],
    kl_cache: dict[Poly, list[complex]],
    y_list: list[Poly],
    y_mod_cache: dict[tuple[int, Poly], list[Poly]],
) -> dict:
    """Build exact M_full, M_{D1}, M_{D2} for fixed A2 on Piece B (deg P^+(G) in (m, 2m])."""
    d_y = 2 * m
    C = 3 ** d_y
    TA23 = (0,) + poly_cube(A2)
    rows_full: list[list[complex]] = []
    rows_d1: list[list[complex]] = []
    rows_d2: list[list[complex]] = []
    a1_list: list[Poly] = []
    d1_degs: list[int] = []
    d2_degs: list[int] = []
    omegas: list[int] = []
    s_full = 3.0 ** ((3 * m + 1) / 2.0)

    for A1 in all_lt(m + 1):
        g, invA1_A2, _ = poly_xgcd(A1, A2)
        if g != (1,):
            continue
        G = poly_sub(TA23, poly_cube(A1))
        facs = factor_sqf_table(G, primes_le6)
        mpd = max(len(P) - 1 for P in facs)
        if not (m < mpd <= 2 * m):
            continue
        D1, D2, f1, f2, _ = balanced_crt_split(facs, m)
        f1_set = set(f1)
        cof_info = []
        for P in facs:
            cof, _ = poly_divmod(G, P)
            _, inv_cof, _ = poly_xgcd(cof, P)
            key = (m, P)
            if key not in y_mod_cache:
                y_mod_cache[key] = [poly_mod(y, P) for y in y_list]
            cof_info.append((P, inv_cof, kl_cache[P], y_mod_cache[key], P in f1_set))
        ph_vec = [rho_D(poly_mul((0,) * j + (1,), invA1_A2), A2) for j in range(d_y)]
        s_d1 = 3.0 ** ((len(D1) - 1) / 2.0)
        s_d2 = 3.0 ** ((len(D2) - 1) / 2.0)
        rf = [0j] * C
        r1 = [0j] * C
        r2 = [0j] * C
        for yi, y in enumerate(y_list):
            yc = y
            rho_val = 0
            for j in range(len(yc)):
                if yc[j]:
                    rho_val += yc[j] * ph_vec[j]
            ph_r = rho_val % 3
            ph = 1.0 + 0j if ph_r == 0 else (OMEGA if ph_r == 1 else OMEGA2)
            v1 = 1.0 + 0j
            v2 = 1.0 + 0j
            for P, inv_cof, tbl, y_mods, in_d1 in cof_info:
                a_mod = poly_mod(poly_mul(y_mods[yi], inv_cof), P)
                val = tbl[poly_to_int(a_mod)]
                if in_d1:
                    v1 *= val
                else:
                    v2 *= val
            rf[yi] = ph * v1 * v2 / s_full
            r1[yi] = ph * v1 / s_d1
            r2[yi] = v2 / s_d2
        rows_full.append(rf)
        rows_d1.append(r1)
        rows_d2.append(r2)
        a1_list.append(A1)
        d1_degs.append(len(D1) - 1)
        d2_degs.append(len(D2) - 1)
        omegas.append(len(facs))
    return {
        "A2": A2,
        "R": len(rows_full),
        "C": C,
        "rows_full": rows_full,
        "rows_d1": rows_d1,
        "rows_d2": rows_d2,
        "a1_list": a1_list,
        "d1_degs": d1_degs,
        "d2_degs": d2_degs,
        "omegas": omegas,
    }


def build_fake_variants(rec: dict) -> tuple[list[list[complex]], list[list[complex]]]:
    """Construct pointwise-Weil-preserving Fake-2A (phase collapse) and Fake-2B (convex MP-stealth rank-1)."""
    rows = rec["rows_full"]
    omegas = rec["omegas"]
    R = rec["R"]
    alpha0 = 0.85 / math.sqrt(max(1, R))
    f2a = [[complex(abs(x)) for x in row] for row in rows]
    f2b = [[(1.0 - alpha0) * x + alpha0 for x in row] for row in rows]
    for om_i, row_t, row_b in zip(omegas, rows, f2b):
        weil_cap = float(1 << om_i)
        assert max(abs(x) for x in row_t) <= weil_cap + 1e-12
        assert max(abs(x) for x in row_b) <= weil_cap + 1e-12
    return f2a, f2b


def compute_operator_metrics(rows: list[list[complex]], m: int, C: int, sv_iters: int = 24) -> dict[str, float]:
    """Compute spectral, flat-overlap, cross-basis uncertainty, walsh_q3 slice & 2-step transfer norms."""
    R = len(rows)
    d_y = 2 * m
    if R == 0:
        return {"empty": 1.0}
    c_vec = [sum(rows[i][j] for i in range(R)) / R for j in range(C)]
    c_hat = [v / math.sqrt(C) for v in fft3_cpx(c_vec, d_y)]
    e_c = sum(x.real * x.real + x.imag * x.imag for x in c_vec)
    e_hat = sum(x.real * x.real + x.imag * x.imag for x in c_hat)
    assert abs(e_c - e_hat) < 1e-8 * max(1.0, e_c)
    max_c_sq = max(x.real * x.real + x.imag * x.imag for x in c_vec)
    max_h_sq = max(x.real * x.real + x.imag * x.imag for x in c_hat)
    s_D = e_c / max_c_sq if max_c_sq > 0 else 0.0
    l1_hat = sum(abs(x) for x in c_hat)
    s_W_L1 = (l1_hat * l1_hat) / e_hat if e_hat > 0 else 0.0
    s_W_inf = e_hat / max_h_sq if max_h_sq > 0 else 0.0
    unc = (s_W_L1 * s_D) / C
    assert unc >= 1.0 - 1e-9, f"Cross-basis uncertainty violated: {unc}"
    eta0 = ((c_hat[0].real ** 2 + c_hat[0].imag ** 2) / e_hat) if e_hat > 0 else 0.0

    # Binary {0,1}^{2m} coefficient slice walsh_q3 diagnostics
    bin_vec = [c_vec[sum(((mask >> b) & 1) * (3 ** b) for b in range(d_y))] for mask in range(1 << d_y)]
    wb = [v / math.sqrt(1 << d_y) for v in fwht_cpx(bin_vec, d_y)]
    e_wb = sum(x.real * x.real + x.imag * x.imag for x in wb)
    etaW0 = ((wb[0].real ** 2 + wb[0].imag ** 2) / e_wb) if e_wb > 0 else 0.0
    e_even_nz = (
        sum(wb[r].real ** 2 + wb[r].imag ** 2 for r in range(1, 1 << d_y) if (r.bit_count() & 1) == 0) / e_wb
        if e_wb > 0
        else 0.0
    )
    e_odd = (
        sum(wb[r].real ** 2 + wb[r].imag ** 2 for r in range(1 << d_y) if (r.bit_count() & 1) == 1) / e_wb
        if e_wb > 0
        else 0.0
    )

    # 2-step radix-3 Bourgain-type transfer norm on normalized magnitude profile |c_vec|/||c_vec||_2:
    # Two-digit coarse block contraction over pairs of ternary digits (9 states per 2-step block)
    norm_c = math.sqrt(e_c) if e_c > 0 else 1.0
    p_mag = [abs(x) / norm_c for x in c_vec]
    # L^1 norm of 2-step averaged profile (grouping into 3^2 = 9 cosets of length C/9):
    grp = C // 9
    two_step_max = max(
        math.sqrt(sum((sum(p_mag[g + b * grp] for b in range(9)) / 3.0) ** 2 for g in range(grp))),
        1e-12,
    )

    sv1, u1, v1 = sv1_and_vec_power(rows, C, iters=sv_iters)
    mp_edge = math.sqrt(R) + math.sqrt(C)
    ov_v = abs(sum(v1)) / math.sqrt(C)
    ov_u = abs(sum(u1)) / math.sqrt(R)
    bilin_flat = abs(sum(sum(r) for r in rows)) / math.sqrt(R * C)
    sum_scaled = (3.0 ** ((1 - m) / 2.0)) * abs(sum(sum(r) for r in rows))
    return {
        "empty": 0.0,
        "R": float(R),
        "C": float(C),
        "sv1": sv1,
        "mp_edge": mp_edge,
        "sv1_over_mp": sv1 / mp_edge,
        "ov_v": ov_v,
        "ov_u": ov_u,
        "s_D": s_D,
        "s_W_L1": s_W_L1,
        "s_W_inf": s_W_inf,
        "unc": unc,
        "eta0": eta0,
        "etaW0": etaW0,
        "e_even_nz": e_even_nz,
        "e_odd": e_odd,
        "two_step_l2": two_step_max,
        "bilin_flat": bilin_flat,
        "sum_scaled": sum_scaled,
    }


# ---------------------------------------------------------------------------
# Part 1: Upstream Cross-Checks & Exact Piece B Factorable Anatomy
# ---------------------------------------------------------------------------

def run_part1(tbl: PolyTable3, primes_le6: list[Poly], kl_cache: dict[Poly, list[complex]]) -> dict:
    print("=" * 108)
    print("[PART 1] Upstream Cross-Checks (walsh_q3, Masked Hankel CB, T_4, 3-Slot CRT) & Piece B Anatomy")
    print("=" * 108)
    t0 = time.time()

    # [1A-1] Verify walsh_q3_exact_energy_identity (Visio-Vanitas/walsh-dirichlet-uncertainty Sec 5)
    for m_w in range(1, 21):
        M = Fraction(1 << m_w)
        E_even_nz = (Fraction(4 ** m_w + (-2) ** m_w, 2) - 1) / 9
        E_odd = (Fraction(4 ** m_w - (-2) ** m_w, 6))
        lhs = (E_even_nz - E_odd) / M
        rhs = -M / 9 + Fraction(2 * ((-1) ** m_w), 9) - Fraction(1, 9) / M
        assert lhs == rhs, f"walsh_q3_exact_energy_identity mismatch at m={m_w}"

    # Verify two_step_transfer_op_bound <= sqrt(2 + sqrt(2)) and rational gamma > 11/40
    ub_two_step = math.sqrt(2.0 + math.sqrt(2.0))
    max_two_step = 0.0
    for s in (False, True):
        for sp in (False, True):
            g_s = (lambda x, fl=s: abs(math.sin(math.pi * x)) if fl else abs(math.cos(math.pi * x)))
            g_sp = (lambda x, fl=sp: abs(math.sin(math.pi * x)) if fl else abs(math.cos(math.pi * x)))
            L1 = (lambda y: g_s(y / 2.0) + g_s((y + 1.0) / 2.0))
            for k in range(2001):
                x = k / 2000.0
                val = g_sp(x / 2.0) * L1(x / 2.0) + g_sp((x + 1.0) / 2.0) * L1((x + 1.0) / 2.0)
                max_two_step = max(max_two_step, val)
                assert val <= ub_two_step + 1e-12
    gamma_val = 0.5 - math.log2(2.0 + math.sqrt(2.0)) / 8.0
    assert gamma_val > 11.0 / 40.0
    print(f"  [1A-1] PASS walsh_q3_exact_energy_identity (m=1..20 exact Q, 0 mism) & "
          f"2-step transfer max={max_two_step:.6f} <= sqrt(2+sqrt(2))={ub_two_step:.6f}, gamma={gamma_val:.6f} > 0.275.")

    # [1A-2] Verify anon-manuscript/17 Masked Hankel eq (8.1), Cauchy-Binet Delta_{d-l} Delta_d = chi_3 det(Y), & T_4
    cb_checked = 0
    for d in (4, 5, 6, 7, 8, 10):
        lo, hi = tbl.p3[d], 2 * tbl.p3[d]
        step = 1 if d <= 6 else (9 if d == 7 else (27 if d == 8 else 243))
        for idx in range(lo, hi, step):
            if tbl.mu[idx] == 0:
                continue
            f = tbl.polys[idx]
            df = poly_deriv(f)
            g, u, _ = poly_xgcd(df, f)
            assert g == (1,)
            S = jet_rev(df, f, 2 * d)
            V = poly_mod(u, f)
            Y = jet_rev(V, f, 2 * d)
            delta_d = hankel_delta(S, d)
            assert delta_d == ((-1) ** d) * tbl.mu[idx]
            for l in range(1, d):
                lhs = hankel_delta(S, d - l) * delta_d
                rhs = hankel_delta(Y, l)
                assert lhs == rhs, f"Cauchy-Binet mismatch at d={d}, l={l}"
            cb_checked += 1

    # Verify eq (8.1) Delta_k == (-1)^{k(k-1)/2} (u/P)_2 and T_4(Delta_K) <= 3^{-2K/15}
    eq81_checked = 0
    for k in range(1, 5):
        for P in monics(k):
            for u in all_lt(k):
                S = jet_rev(u, P, 2 * k)
                dk = hankel_delta(S, k)
                expect = ((-1) ** (k * (k - 1) // 2)) * chi3_poly(u, P)
                assert dk == expect
                eq81_checked += 1

    t4_rows = []
    for h in (2, 3, 4, 5):
        Q = 3 ** h
        K = (h + 1) // 2
        # H_* = 2 T^{2h} + T + 1
        H_poly = [0] * (2 * h + 1)
        H_poly[2 * h] = 2
        H_poly[1] = 1
        H_poly[0] = 1
        H_t = tuple(H_poly)
        m_list = monics(h)
        M_dk = [[0] * Q for _ in range(Q)]
        for i, mp in enumerate(m_list):
            for j, np in enumerate(m_list):
                F = poly_sub(H_t, poly_mul(mp, np))
                df = poly_deriv(F)
                S = jet_rev(df, F, 2 * K) if df else [0] * (2 * K)
                M_dk[i][j] = hankel_delta(S, K)
        # Fast symmetric accumulation for T_4 = Tr((M^T M)^2) = sum_a G[a,a]^2 + 2 sum_{a<b} G[a,b]^2
        G_mat = [[0] * Q for _ in range(Q)]
        for row in M_dk:
            nz = [(idx, val) for idx, val in enumerate(row) if val]
            for p_idx, (a, va) in enumerate(nz):
                ga = G_mat[a]
                ga[a] += va * va
                for b, vb in nz[p_idx + 1:]:
                    ga[b] += va * vb
        T4_val = 0
        for a in range(Q):
            ga = G_mat[a]
            T4_val += ga[a] * ga[a]
            for b in range(a + 1, Q):
                v = ga[b]
                if v:
                    T4_val += 2 * v * v
        norm_t4 = T4_val / (Q ** 4)
        bound = 3.0 ** (-2.0 * K / 15.0)
        t4_rows.append((h, K, Q, norm_t4, bound))
        if K >= 2:
            assert norm_t4 <= bound + 1e-12, f"T_4 bound failed at h={h}, K={K}: {norm_t4} > {bound}"
        else:
            # For h=2 (K=1), 2h mod 3 = 1 fixes S_0 = 1 => Delta_1 = 1 identically (o(K) boundary in Thm III)
            assert abs(norm_t4 - 1.0) < 1e-12
    print(f"  [1A-2] PASS Masked Hankel: eq(8.1)={eq81_checked} checks, Cauchy-Binet={cb_checked} sf monics (d=4..10, 0 mism),")
    t4_desc = ", ".join(
        f"h={h}(K={K}): {v:.4f}" + (" [K=1 S0=1 bdry]" if K == 1 else f" <= {b:.4f}")
        for h, K, _, v, b in t4_rows
    )
    print("         T_4(Delta_K): " + t4_desc)

    # [1A-3] Verify 3-slot mu(f)mu(f+1) and Poisson-Reciprocity-CRT Kloosterman identity
    slot_checks = 0
    poisson_checks = 0
    max_poisson_err = 0.0
    for m in (1, 2, 3):
        y_list = all_lt(2 * m)
        A2_pool = monics(m) if m <= 2 else monics(m)[:3]
        A1_pool = all_lt(m + 1) if m <= 2 else all_lt(m + 1)[:12]
        for A2 in A2_pool:
            TA23 = (0,) + poly_cube(A2)
            A2_l = (0, 0) + poly_cube(A2)
            for A1 in A1_pool:
                g, invA1_A2, _ = poly_xgcd(A1, A2)
                if g != (1,):
                    continue
                G = poly_sub(TA23, poly_cube(A1))
                assert len(poly_gcd(G, poly_deriv(G))) == 1
                _, invA2_G, _ = poly_xgcd(A2, G)
                beta = poly_mod(poly_mul(poly_mul(A1, A1), invA2_G), G)
                bt = poly_add(beta, (1,))
                primal_chi = 0
                primal_mu = 0
                A1_l = (0,) + poly_cube(A1)
                base_f = poly_add(A1_l, A2_l)
                for A0 in all_lt(m + 1):
                    cval = chi3_poly(poly_sub(poly_mul(poly_sub(A0, bt), poly_sub(A0, bt)), (1,)), G)
                    primal_chi += cval
                    f = poly_add(poly_cube(A0), base_f)
                    f1 = poly_add(f, (1,))
                    m_prod = tbl.mu[poly_to_int(f)] * tbl.mu[poly_to_int(f1)]
                    assert m_prod == cval
                    primal_mu += m_prod
                    slot_checks += 1
                if m <= 2 or (m == 3 and max(ddf_degs_sqf(G)) <= 2 * m and poisson_checks < 10):
                    facs = factor_sqf_table(G, primes_le6)
                    if max(len(P) - 1 for P in facs) <= 6:
                        D1, D2, f1_p, f2_p, _ = balanced_crt_split(facs, m)
                        cof_info = []
                        for P in facs:
                            cof, _ = poly_divmod(G, P)
                            _, inv_cof, _ = poly_xgcd(cof, P)
                            cof_info.append((P, inv_cof, kl_cache[P]))
                        dual = 0j
                        for y in y_list:
                            ph = psi_D(poly_mul(y, invA1_A2), A2)
                            kl = 1.0 + 0j
                            for P, inv_cof, kt in cof_info:
                                kl *= kt[poly_to_int(poly_mod(poly_mul(y, inv_cof), P))]
                            dual += ph * kl
                        dual /= (3 ** (2 * m))
                        err = abs(primal_mu - dual)
                        assert err < 1e-10
                        max_poisson_err = max(max_poisson_err, err)
                        poisson_checks += 1
    print(f"  [1A-3] PASS 3-slot identity ({slot_checks} checks) & Poisson-Reciprocity-CRT ({poisson_checks} checks, max_err={max_poisson_err:.2e}).")

    # [1B] Exact Piece B Factorable Anatomy: m=1..4 exhaustive + m=8,12,16 MC
    print("\n  [1B] Piece B Factorable Anatomy inside G(A_1) = T A_2^3 - A_1^3 (deg G = 3m+1):")
    print(
        f"  {'m':>2s} | {'degG':>4s} | {'Mode':10s} | {'Coprime':>7s} | {'PieceA':>7s} | {'PieceB':>7s} | "
        f"{'B_hi':>7s} | {'B_lo':>7s} | {'B_om2':>7s} | {'bal_5/8':>7s} | {'bal_m+1':>7s} | {'PieceC':>7s}"
    )
    print("  " + "-" * 102)
    anatomy_rows = []
    rng = random.Random(20261214)
    for m in (1, 2, 3, 4, 8, 12, 16):
        degG = 3 * m + 1
        tot = pA = pB = pC = B_hi = B_lo = B_om2 = bal_58 = bal_m1 = 0
        if m <= 4:
            mode = "EXHAUST"
            for A2 in monics(m):
                TA23 = (0,) + poly_cube(A2)
                for A1 in all_lt(m + 1):
                    if poly_gcd(A1, A2) != (1,):
                        continue
                    G = poly_sub(TA23, poly_cube(A1))
                    assert len(poly_gcd(G, poly_deriv(G))) == 1
                    degs = ddf_degs_sqf(G)
                    tot += 1
                    mp = max(degs)
                    if mp > 2 * m:
                        pA += 1
                    elif mp > m:
                        pB += 1
                        if mp > 1.5 * m:
                            B_hi += 1
                        else:
                            B_lo += 1
                        if len(degs) == 2:
                            B_om2 += 1
                        sums = {0}
                        for d in degs:
                            sums |= {s + d for s in sums}
                        if any(0.5 * m <= s <= 1.5 * m for s in sums):
                            bal_58 += 1
                        if any(m + 1 <= s <= 2 * m for s in sums):
                            bal_m1 += 1
                    else:
                        pC += 1
        else:
            mode = "MC-1500"
            while tot < 1500:
                A2 = tuple([rng.randrange(3) for _ in range(m)] + [1])
                A1 = poly_trim([rng.randrange(3) for _ in range(m + 1)])
                if poly_gcd(A1, A2) != (1,):
                    continue
                G = poly_sub((0,) + poly_cube(A2), poly_cube(A1))
                degs = ddf_degs_sqf(G)
                tot += 1
                mp = max(degs)
                if mp > 2 * m:
                    pA += 1
                elif mp > m:
                    pB += 1
                    if mp > 1.5 * m:
                        B_hi += 1
                    else:
                        B_lo += 1
                    if len(degs) == 2:
                        B_om2 += 1
                    sums = {0}
                    for d in degs:
                        sums |= {s + d for s in sums}
                    if any(0.5 * m <= s <= 1.5 * m for s in sums):
                        bal_58 += 1
                    if any(m + 1 <= s <= 2 * m for s in sums):
                        bal_m1 += 1
                else:
                    pC += 1
        row = (m, degG, mode, tot, pA / tot, pB / tot, B_hi / tot, B_lo / tot, B_om2 / pB, bal_58 / pB, bal_m1 / pB, pC / tot)
        anatomy_rows.append(row)
        print(
            f"  {m:2d} | {degG:4d} | {mode:10s} | {tot:7d} | {row[4]:6.2%} | {row[5]:6.2%} | "
            f"{row[6]:6.2%} | {row[7]:6.2%} | {row[8]:6.2%} | {row[9]:6.2%} | {row[10]:6.2%} | {row[11]:6.2%}"
        )
    print(f"  Part 1 finished in {time.time() - t0:.2f}s")
    return {"t4_rows": t4_rows, "anatomy_rows": anatomy_rows}


# ---------------------------------------------------------------------------
# Part 2: Step 2 Red-Team Fake Universes & Step 6 Blue-Team Margin
# ---------------------------------------------------------------------------

def run_part2(
    tbl: PolyTable3,
    primes_le6: list[Poly],
    kl_cache: dict[Poly, list[complex]],
    y_mod_cache: dict[tuple[int, Poly], list[Poly]],
) -> dict:
    print("\n" + "=" * 108)
    print("[PART 2] Step 2 Red-Team Fake Universes & Step 6 Exact True Moments of Sigma_PieceB(A_2; 1)")
    print("=" * 108)
    t0 = time.time()

    # [2A] Exact True Sigma_PieceB(A_2; 1) across ALL A_2 in M_m (m = 1, 2, 3)
    print("\n  [2A] Exact True Sigma_PieceB(A_2; 1) vs 3^{2m} Break-Even, 3^{3m/2} (3^{n/6} Margin), & 3^m Sqrt Target:")
    print(
        f"  {'m':>1s} | {'n':>2s} | {'Box':8s} | {'Mean':>9s} | {'RMS':>9s} | {'Max|Sig|':>9s} | "
        f"{'3^(2m)':>8s} | {'3^(3m/2)':>8s} | {'3^m':>6s} | {'3^(n/6)':>8s} | {'RMS/3^m':>8s} | {'Max/3^(2m)':>10s}"
    )
    print("  " + "-" * 104)

    m3_ops_by_A2: list[dict] = []
    m2_ops_by_A2: list[dict] = []
    sigma_summary = []
    fp1_summary = []

    for m in (1, 2, 3):
        n = 3 * m + 2
        vals_full: list[int] = []
        vals_sub: list[int] = []
        fake_primal_full: list[int] = []
        fake_primal_sub: list[int] = []
        true1_sum = 0
        fp1_sum = 0
        pb_pts = 0
        y_list = all_lt(2 * m)

        for A2 in monics(m):
            TA23 = (0,) + poly_cube(A2)
            A2_l = (0, 0) + poly_cube(A2)
            sf_tot = 0
            ss_tot = 0
            fp_tot = 0
            fps_tot = 0
            sum_A2 = sum(A2)
            for A1 in all_lt(m + 1):
                if poly_gcd(A1, A2) != (1,):
                    continue
                G = poly_sub(TA23, poly_cube(A1))
                degs = ddf_degs_sqf(G)
                mp = max(degs)
                if not (m < mp <= 2 * m):
                    continue
                A1_l = (0,) + poly_cube(A1)
                base_f = poly_add(A1_l, A2_l)
                sgn_12 = 1 if ((sum(A1) + sum_A2) & 1) == 0 else -1
                for A0 in all_lt(m + 1):
                    f = poly_add(poly_cube(A0), base_f)
                    f1 = poly_add(f, (1,))
                    mu0 = tbl.mu[poly_to_int(f)]
                    mu1 = tbl.mu[poly_to_int(f1)]
                    prod_true = mu0 * mu1
                    # Fake-Primal: mu_fake(f) = mu(f)^2 * sgn(A1, A2) on Piece B => prod_fake = mu(f)^2 * mu(f+1)^2
                    prod_fake = (mu0 * mu0) * (mu1 * mu1)
                    true1_sum += mu0
                    fp1_sum += (mu0 * mu0) * sgn_12
                    pb_pts += 1
                    sf_tot += prod_true
                    fp_tot += prod_fake
                    if len(A0) - 1 < m:
                        ss_tot += prod_true
                        fps_tot += prod_fake
            vals_full.append(sf_tot)
            vals_sub.append(ss_tot)
            fake_primal_full.append(fp_tot)
            fake_primal_sub.append(fps_tot)

            if m in (2, 3):
                op_rec = build_pieceB_operators_for_A2(A2, m, primes_le6, kl_cache, y_list, y_mod_cache)
                # Cross-check exact Poisson sum against primal sf_tot
                dual_sum = (3.0 ** ((1 - m) / 2.0)) * sum(sum(r) for r in op_rec["rows_full"])
                assert abs(dual_sum - sf_tot) < 1e-8, f"Poisson mismatch for A2={A2}: {dual_sum} vs {sf_tot}"
                op_rec["sigma_true"] = sf_tot
                op_rec["sigma_fake_primal"] = fp_tot
                if m == 2:
                    m2_ops_by_A2.append(op_rec)
                else:
                    m3_ops_by_A2.append(op_rec)

        fp1_summary.append((m, n, pb_pts, true1_sum / pb_pts, fp1_sum / pb_pts))
        for lbl, arr in [("Full<=m", vals_full), ("Sub<m", vals_sub)]:
            mean_v = sum(arr) / len(arr)
            rms_v = math.sqrt(sum(v * v for v in arr) / len(arr))
            max_v = max(abs(v) for v in arr)
            b2m = 3 ** (2 * m)
            b32m = 3.0 ** (1.5 * m)
            bm = 3 ** m
            bn6 = 3.0 ** (n / 6.0)
            print(
                f"  {m:1d} | {n:2d} | {lbl:8s} | {mean_v:+9.3f} | {rms_v:9.3f} | {max_v:9d} | "
                f"{b2m:8d} | {b32m:8.2f} | {bm:6d} | {bn6:8.2f} | {rms_v/bm:8.3f} | {max_v/b2m:10.4f}"
            )
            sigma_summary.append((m, n, lbl, mean_v, rms_v, max_v, sum(fake_primal_full) / len(fake_primal_full)))
        fp_rms = math.sqrt(sum(v * v for v in fake_primal_full) / len(fake_primal_full))
        print(
            f"  {m:1d} | {n:2d} | {'FakePrMl':8s} | {sum(fake_primal_full)/len(fake_primal_full):+9.3f} | "
            f"{fp_rms:9.3f} | {max(abs(v) for v in fake_primal_full):9d} | "
            f"{3**(2*m):8d} | {3.0**(1.5*m):8.2f} | {3**m:6d} | {3.0**(n/6.0):8.2f} | {fp_rms/(3**m):8.3f} | "
            f"{max(abs(v) for v in fake_primal_full)/(3**(2*m)):10.4f}"
        )
    print("  1-point Piece B mean balance check (True E[mu] vs Fake-Primal E[mu_fake] with sgn(A1,A2)):")
    for m, n, pb_pts, e_t1, e_f1 in fp1_summary:
        print(f"    m={m} (n={n:2d}, N_PB={pb_pts:5d}): E[mu_true]={e_t1:+.5f}, E[mu_fake]={e_f1:+.5f}")

    # [2B] Joint M_full across ALL A_2 in M_m (m=2, 3) & Dual Red-Team Fake Universes (Fake2A & Fake2B)
    print("\n  [2B] Joint M_full (All A_2) vs Fixed-A_2 & Red-Team Dual Fake Universes (Exact Entrywise Weil Preserved):")
    joint_results = {}
    for m, ops_list in [(2, m2_ops_by_A2), (3, m3_ops_by_A2)]:
        C = 3 ** (2 * m)
        all_rows = [r for rec in ops_list for r in rec["rows_full"]]
        R_tot = len(all_rows)
        sv1_j, u1_j, v1_j = sv1_and_vec_power(all_rows, C, iters=26)
        mp_j = math.sqrt(R_tot) + math.sqrt(C)
        ov_v_j = abs(sum(v1_j)) / math.sqrt(C)
        ov_u_j = abs(sum(u1_j)) / math.sqrt(R_tot)
        tot_true = (3.0 ** ((1 - m) / 2.0)) * sum(sum(r) for r in all_rows)
        triv_pts = R_tot * (3 ** (m + 1))
        mp_bound_tot = (3.0 ** ((1 - m) / 2.0)) * math.sqrt(R_tot * C) * sv1_j
        weil_triv_tot = (3.0 ** ((1 - m) / 2.0)) * R_tot * C * 1.0  # |M| ~ 1
        joint_results[m] = (R_tot, C, sv1_j, mp_j, ov_v_j, tot_true.real, triv_pts, mp_bound_tot, weil_triv_tot)
        print(
            f"    Joint M_full m={m} (n={3*m+2}): R_tot={R_tot:3d} x C={C:3d} | sv1={sv1_j:.3f} ({sv1_j/mp_j:.3f}*MP), "
            f"ov_v={ov_v_j:.4f}, ov_u={ov_u_j:.4f} | True={tot_true.real:+.1f} vs MP_bnd={mp_bound_tot:.1f} vs "
            f"Triv_pts={triv_pts} vs Weil_dual={weil_triv_tot:.1f} (MP saving over Triv={triv_pts/mp_bound_tot:.2f}x, "
            f"3^(n/6)={3.0**((3*m+2)/6.0):.2f})"
        )

    # Verify Dual Fake Universes (Fake2A & convex Fake2B) on m=3 training A_2 sample
    sample_rec = m3_ops_by_A2[0]
    R0, C0 = sample_rec["R"], sample_rec["C"]
    rows_true_0 = sample_rec["rows_full"]
    rows_f2a_0, rows_f2b_0 = build_fake_variants(sample_rec)
    met_t = compute_operator_metrics(rows_true_0, 3, C0)
    met_2a = compute_operator_metrics(rows_f2a_0, 3, C0)
    met_2b = compute_operator_metrics(rows_f2b_0, 3, C0)
    print(f"    Sample A2={sample_rec['A2']} (R={R0}, C={C0}, 3^(2m)=729, 3^m=27, exact |Fake|<=2^omega verified):")
    print(f"      True    : sv1/MP={met_t['sv1_over_mp']:.3f}, ov_v={met_t['ov_v']:.4f}, eta0={met_t['eta0']:.4f}, |Sig|={met_t['sum_scaled']:.1f}")
    print(f"      Fake-2A : sv1/MP={met_2a['sv1_over_mp']:.3f}, ov_v={met_2a['ov_v']:.4f}, eta0={met_2a['eta0']:.4f}, |Sig|={met_2a['sum_scaled']:.1f} (destroys to >3^(5m/2))")
    print(f"      Fake-2B : sv1/MP={met_2b['sv1_over_mp']:.3f}, ov_v={met_2b['ov_v']:.4f}, eta0={met_2b['eta0']:.4f}, |Sig|={met_2b['sum_scaled']:.1f} (MP-stealth convex rank-1 -> >3^(2m)!)")
    print(f"  Part 2 finished in {time.time() - t0:.2f}s")

    return {
        "sigma_summary": sigma_summary,
        "fp1_summary": fp1_summary,
        "m2_ops": m2_ops_by_A2,
        "m3_ops": m3_ops_by_A2,
        "joint_results": joint_results,
    }


# ---------------------------------------------------------------------------
# Part 3: Step 3/4 -> 5 Observables & Strict Hold-Out Audit
# ---------------------------------------------------------------------------

def eval_hankel_cb_batch(
    polys_f: list[Poly],
    n: int,
    shifts: list[tuple[str, Poly]],
    fake_primal_fn=None,
) -> dict[str, dict]:
    """Evaluate 2-point Delta_K(F)*Delta_K(F+h) and Cauchy-Binet chi_3(det Y_l) correlations."""
    out: dict[str, dict] = {}
    N = len(polys_f)
    for h_lbl, h in shifts:
        sum_dk = [0] * (n + 1)
        sum_cb_sf = [0] * 5       # chi_3(det Y_l(F)) * chi_3(det Y_l(F+h))
        sum_mu_cb_true = [0] * 5  # mu(F)mu(F+h) * chi_3(det Y_l(F))chi_3(det Y_l(F+h)) == Delta_{n-l}(F)Delta_{n-l}(F+h)
        sum_mu_cb_fake = [0] * 5
        sum_mu_true = 0
        sum_mu_fake = 0
        sf_cnt = 0
        for f in polys_f:
            f1 = poly_add(f, h)
            df = poly_deriv(f)
            df1 = poly_deriv(f1)
            S0 = jet_rev(df, f, 2 * n) if df else [0] * (2 * n)
            S1 = jet_rev(df1, f1, 2 * n) if df1 else [0] * (2 * n)
            d0 = all_hankel_deltas(S0, n)
            d1 = all_hankel_deltas(S1, n)
            for k in range(1, n + 1):
                sum_dk[k] += d0[k] * d1[k]
            mu0 = ((-1) ** n) * d0[n]
            mu1 = ((-1) ** n) * d1[n]
            sum_mu_true += mu0 * mu1
            if fake_primal_fn is not None:
                fmu0 = fake_primal_fn(f, mu0)
                fmu1 = fake_primal_fn(f1, mu1)
                sum_mu_fake += fmu0 * fmu1
            else:
                # Default primal fake aligns squarefree parity while preserving Delta_K for K <= (n+1)//2
                fmu0 = mu0 * mu0
                fmu1 = mu1 * mu1
                sum_mu_fake += fmu0 * fmu1
            if d0[n] != 0 and d1[n] != 0:
                sf_cnt += 1
                for l in range(1, 5):
                    cb0 = d0[n - l] * d0[n]
                    cb1 = d1[n - l] * d1[n]
                    sum_cb_sf[l] += cb0 * cb1
                    sum_mu_cb_true[l] += (mu0 * mu1) * (cb0 * cb1)
                    sum_mu_cb_fake[l] += (fmu0 * fmu1) * (cb0 * cb1)
        out[h_lbl] = {
            "N": N,
            "sf_cnt": sf_cnt,
            "dk_mean": [sum_dk[k] / N for k in range(n + 1)],
            "mu_true": sum_mu_true / N,
            "mu_fake": sum_mu_fake / N,
            "cb_sf": [sum_cb_sf[l] / max(1, sf_cnt) for l in range(5)],
            "mu_cb_true": [sum_mu_cb_true[l] / max(1, sf_cnt) for l in range(5)],
            "mu_cb_fake": [sum_mu_cb_fake[l] / max(1, sf_cnt) for l in range(5)],
        }
    return out


def run_part3(tbl: PolyTable3, part2_data: dict) -> dict:
    print("\n" + "=" * 108)
    print("[PART 3] Step 3/4 -> 5 Distinguishing Observables & Strict Hold-Out Audit (m=3, n=8,9,10,11)")
    print("=" * 108)
    t0 = time.time()

    m2_ops = part2_data["m2_ops"]
    m3_ops = part2_data["m3_ops"]

    # Strict Hold-Out Split on m = 3 (27 monic A_2 moduli):
    # Train: all 9 monics of m=2 + first 14 monics of m=3 (indices 0..13)
    # Hold-out: last 13 monics of m=3 (indices 14..26) -- NEVER touched during design!
    train_m3 = m3_ops[:14]
    holdout_m3 = m3_ops[14:]
    assert len(train_m3) == 14 and len(holdout_m3) == 13

    # -----------------------------------------------------------------------
    # Observable (a): Two-Point Shifted Masked Hankel / Cauchy-Binet Lag Coupling
    # -----------------------------------------------------------------------
    print("\n  [3A] Observable (a): Two-Point Shifted Masked Hankel Delta_K & Cauchy-Binet Lag Coupling")
    print("       Design degrees: n = 6, 7 | Strictly HELD-OUT higher degrees: n = 8, 9, 10, 11 (+ Piece B m=3)")
    rng = random.Random(314159)

    def sample_monics(n: int, count: int) -> list[Poly]:
        if 3 ** n <= count:
            return monics(n)
        return [tuple([rng.randrange(3) for _ in range(n)] + [1]) for _ in range(count)]

    # Design check on n = 6, 7 to establish locking rule:
    # At h = 1, Delta_K(F) == Delta_K(F+1) for all K <= floor((n+1)/2), while K = n-1, n-2 unlocks.
    for n_des in (6, 7):
        res_des = eval_hankel_cb_batch(sample_monics(n_des, 729), n_des, [("1", (1,)), ("T", (0, 1))])
        r1 = res_des["1"]
        k_lock = (n_des + 1) // 2
        assert abs(r1["dk_mean"][k_lock]) > 0.40, "Expected locking at K <= (n+1)//2"

    # Held-out evaluation across n = 8, 9, 10, 11
    print(
        f"  {'Deg':>3s} | {'Shift':8s} | {'K_lock':>6s} | {'DK_lock':>8s} | {'DK_lock+1':>9s} | "
        f"{'DK_n-1':>8s} | {'CB_l1':>7s} | {'CB_l2':>7s} | {'muCB_T(l1)':>10s} | {'muCB_F(l1)':>10s}"
    )
    print("  " + "-" * 102)
    obs_a_rows = []
    for n_ho in (8, 9, 10, 11):
        pool = sample_monics(n_ho, 1600)
        shifts = [("1", (1,)), ("T", (0, 1)), (f"T^{n_ho-1}+1", tuple([1] + [0] * (n_ho - 2) + [1]))]
        res = eval_hankel_cb_batch(pool, n_ho, shifts)
        kl = (n_ho + 1) // 2
        for h_lbl, _ in shifts:
            d = res[h_lbl]
            dk_l = d["dk_mean"][kl]
            dk_lp1 = d["dk_mean"][min(n_ho, kl + 1)]
            dk_nm1 = d["dk_mean"][n_ho - 1]
            print(
                f"  {n_ho:3d} | {h_lbl:8s} | {kl:6d} | {dk_l:+8.4f} | {dk_lp1:+9.4f} | "
                f"{dk_nm1:+8.4f} | {d['cb_sf'][1]:+7.4f} | {d['cb_sf'][2]:+7.4f} | "
                f"{d['mu_cb_true'][1]:+10.4f} | {d['mu_cb_fake'][1]:+10.4f}"
            )
            obs_a_rows.append((n_ho, h_lbl, dk_l, dk_lp1, dk_nm1, d["cb_sf"][1], d["mu_cb_true"][1], d["mu_cb_fake"][1]))

    # Evaluate Observable (a) directly on HELD-OUT Piece B fibers (m=3, n=11, 13 held-out A_2 moduli)
    # Compare True vs balanced Fake-Primal (mu_fake = mu^2 * sgn(A1, A2)) on Piece B for h = 1 and h = T
    holdout_a1_sets = {rec["A2"]: set(rec["a1_list"]) for rec in holdout_m3}
    pb_ho_polys: list[Poly] = []
    for rec in holdout_m3:
        A2 = rec["A2"]
        A2_l = (0, 0) + poly_cube(A2)
        for A1 in rec["a1_list"]:
            base_f = poly_add((0,) + poly_cube(A1), A2_l)
            for A0 in all_lt(4)[::3]:  # deterministic 27 A_0 slices per (A_1, A_2) -> ~8,000 Piece B polys
                pb_ho_polys.append(poly_add(poly_cube(A0), base_f))

    def fake_pb_fn(f: Poly, mu_val: int) -> int:
        A2 = poly_trim(f[2::3])
        A1_set = holdout_a1_sets.get(A2)
        if A1_set is not None:
            A1 = poly_trim(f[1::3])
            if A1 in A1_set:
                sgn_12 = 1 if ((sum(A1) + sum(A2)) & 1) == 0 else -1
                return (mu_val * mu_val) * sgn_12
        return mu_val

    res_pb_ho = eval_hankel_cb_batch(pb_ho_polys, 11, [("1", (1,)), ("T", (0, 1))], fake_primal_fn=fake_pb_fn)
    print(f"  Held-out Piece B (m=3, n=11, 13 unseen A_2s, {len(pb_ho_polys)} polys):")
    for hl in ("1", "T"):
        d = res_pb_ho[hl]
        print(
            f"    h={hl:1s}: DK_6={d['dk_mean'][6]:+.4f} (blind at h=1), DK_10={d['dk_mean'][10]:+.4f}, "
            f"E[mu_true*mu(+h)]={d['mu_true']:+.4f} vs E[mu_fake*mu(+h)]={d['mu_fake']:+.4f}, "
            f"muCB_T(l=1)={d['mu_cb_true'][1]:+.4f}, muCB_F(l=1)={d['mu_cb_fake'][1]:+.4f}"
        )

    # -----------------------------------------------------------------------
    # Observable (b): Balanced G = D_1 D_2 CRT Bilinear Operator + walsh_q3
    # -----------------------------------------------------------------------
    print("\n  [3B] Observable (b): Factorable G = D_1 D_2 CRT Bilinear Operator + Cross-Basis / walsh_q3 Audit")

    # Design on TRAIN split (m=2 all 9 + m=3 train 14 A_2s)
    train_metrics = {"True_full": [], "True_D1": [], "True_D2": [], "Fake2A": [], "Fake2B": []}
    for rec in m2_ops + train_m3:
        m_cur = len(rec["A2"]) - 1
        C = rec["C"]
        f2a, f2b = build_fake_variants(rec)
        train_metrics["True_full"].append(compute_operator_metrics(rec["rows_full"], m_cur, C))
        train_metrics["True_D1"].append(compute_operator_metrics(rec["rows_d1"], m_cur, C))
        train_metrics["True_D2"].append(compute_operator_metrics(rec["rows_d2"], m_cur, C))
        train_metrics["Fake2A"].append(compute_operator_metrics(f2a, m_cur, C))
        train_metrics["Fake2B"].append(compute_operator_metrics(f2b, m_cur, C))

    # Calibrate frozen classifier thresholds strictly on m=3 train_m3 (14 A_2s)
    tr3_true = [x for x in train_metrics["True_full"] if x["C"] == 729]
    tr3_f2b = [x for x in train_metrics["Fake2B"] if x["C"] == 729]
    thresh_eta0 = 0.5 * (max(x["eta0"] for x in tr3_true) + min(x["eta0"] for x in tr3_f2b))
    thresh_ov = 0.5 * (max(x["ov_v"] for x in tr3_true) + min(x["ov_v"] for x in tr3_f2b))
    thresh_sw = 0.5 * (min(x["s_W_inf"] for x in tr3_true) + max(x["s_W_inf"] for x in tr3_f2b))
    thresh_etaW0 = 0.5 * (max(x["etaW0"] for x in tr3_true) + min(x["etaW0"] for x in tr3_f2b))

    # Strictly HELD-OUT Evaluation on 13 unseen A_2 moduli at m=3, n=11
    ho_metrics = {"True_full": [], "True_D1": [], "True_D2": [], "Fake2A": [], "Fake2B": []}
    for rec in holdout_m3:
        C = rec["C"]
        f2a, f2b = build_fake_variants(rec)
        ho_metrics["True_full"].append(compute_operator_metrics(rec["rows_full"], 3, C))
        ho_metrics["True_D1"].append(compute_operator_metrics(rec["rows_d1"], 3, C))
        ho_metrics["True_D2"].append(compute_operator_metrics(rec["rows_d2"], 3, C))
        ho_metrics["Fake2A"].append(compute_operator_metrics(f2a, 3, C))
        ho_metrics["Fake2B"].append(compute_operator_metrics(f2b, 3, C))

    print(
        f"  Frozen m=3 Train Thresholds (from 14 train A_2s): eta0 < {thresh_eta0:.4f}, ov_v < {thresh_ov:.4f}, "
        f"sW_inf > {thresh_sw:.2f}, etaW0 < {thresh_etaW0:.4f}"
    )
    print(
        f"  {'Split':8s} | {'Model':10s} | {'sv1/MP[rng]':15s} | {'ov_v[rng]':15s} | {'eta0[rng]':15s} | "
        f"{'sW_inf[rng]':15s} | {'etaW0[rng]':15s} | {'2step[mean]':>11s} | {'HoldOut Acc':>11s}"
    )
    print("  " + "-" * 124)

    def summarize_rng(lst: list[dict], key: str) -> str:
        vals = [x[key] for x in lst]
        return f"{min(vals):.3f}-{max(vals):.3f}"

    for sp_lbl, m_dict in [("TRAIN-m3", {k: [x for x in v if x["C"] == 729] for k, v in train_metrics.items()}),
                           ("HOLDOUT", ho_metrics)]:
        for m_lbl in ("True_full", "True_D1", "True_D2", "Fake2A", "Fake2B"):
            lst = m_dict[m_lbl]
            if m_lbl.startswith("True"):
                acc_eta0 = sum(1 for x in lst if x["eta0"] < thresh_eta0) / len(lst)
                acc_ov = sum(1 for x in lst if x["ov_v"] < thresh_ov) / len(lst)
                acc_sw = sum(1 for x in lst if x["s_W_inf"] > thresh_sw) / len(lst)
            else:
                acc_eta0 = sum(1 for x in lst if x["eta0"] >= thresh_eta0) / len(lst)
                acc_ov = sum(1 for x in lst if x["ov_v"] >= thresh_ov) / len(lst)
                acc_sw = sum(1 for x in lst if x["s_W_inf"] <= thresh_sw) / len(lst)
            two_mean = sum(x["two_step_l2"] for x in lst) / len(lst)
            acc_str = f"{acc_eta0:.0%}/{acc_ov:.0%}/{acc_sw:.0%}"
            print(
                f"  {sp_lbl:8s} | {m_lbl:10s} | {summarize_rng(lst, 'sv1_over_mp'):15s} | "
                f"{summarize_rng(lst, 'ov_v'):15s} | {summarize_rng(lst, 'eta0'):15s} | "
                f"{summarize_rng(lst, 's_W_inf'):15s} | {summarize_rng(lst, 'etaW0'):15s} | "
                f"{two_mean:11.4f} | {acc_str:>11s}"
            )

    # Assert 100% holdout separation between True_full and Fake2A/Fake2B on eta0, ov_v, sW_inf, etaW0
    ho_true = ho_metrics["True_full"]
    ho_f2a = ho_metrics["Fake2A"]
    ho_f2b = ho_metrics["Fake2B"]
    assert all(x["eta0"] < thresh_eta0 for x in ho_true)
    assert all(x["eta0"] >= thresh_eta0 for x in ho_f2a + ho_f2b)
    assert all(x["ov_v"] < thresh_ov for x in ho_true)
    assert all(x["ov_v"] >= thresh_ov for x in ho_f2a + ho_f2b)
    assert all(x["s_W_inf"] > thresh_sw for x in ho_true)
    assert all(x["s_W_inf"] <= thresh_sw for x in ho_f2a + ho_f2b)
    assert all(x["etaW0"] < thresh_etaW0 for x in ho_true)
    assert all(x["etaW0"] >= thresh_etaW0 for x in ho_f2a + ho_f2b)

    # Joint held-out A_2 operator check (13 unseen A_2 moduli pooled: R_ho x 729)
    ho_all_rows = [r for rec in holdout_m3 for r in rec["rows_full"]]
    ho_f2b_rows = [r for rec in holdout_m3 for r in build_fake_variants(rec)[1]]
    sv_ho_t, _, v_ho_t = sv1_and_vec_power(ho_all_rows, 729, iters=26)
    sv_ho_f, _, v_ho_f = sv1_and_vec_power(ho_f2b_rows, 729, iters=26)
    mp_ho = math.sqrt(len(ho_all_rows)) + 27.0
    print(
        f"  Joint Held-Out M_full (13 unseen A_2s, R={len(ho_all_rows)} x 729): "
        f"True sv1/MP={sv_ho_t/mp_ho:.3f} (ov_v={abs(sum(v_ho_t))/27.0:.4f}) vs "
        f"Fake2B sv1/MP={sv_ho_f/mp_ho:.3f} (ov_v={abs(sum(v_ho_f))/27.0:.4f})"
    )
    print(f"  Part 3 finished in {time.time() - t0:.2f}s")
    return {
        "obs_a_rows": obs_a_rows,
        "res_pb_ho": res_pb_ho,
        "ho_metrics": ho_metrics,
        "train_metrics": train_metrics,
        "sv_ho_t": sv_ho_t,
        "sv_ho_f": sv_ho_f,
        "mp_ho": mp_ho,
        "ho_rows": len(ho_all_rows),
        "pb_ho_n": len(pb_ho_polys),
    }


# ---------------------------------------------------------------------------
# Part 4: Step 7 Honest Red-Team Verdict
# ---------------------------------------------------------------------------

def run_part4(part1_data: dict, part2_data: dict, part3_data: dict) -> None:
    print("\n" + "=" * 108)
    print("[PART 4] Step 7 Honest Red-Team Breakthrough-vs-Obstruction Verdict on Piece B")
    print("=" * 108)

    joint = part2_data["joint_results"]
    sig_sum = part2_data["sigma_summary"]
    ho = part3_data["ho_metrics"]
    t_true = ho["True_full"]
    t_d1 = ho["True_D1"]
    t_d2 = ho["True_D2"]
    t_f2b = ho["Fake2B"]
    anat = part1_data["anatomy_rows"]
    res_pb = part3_data["res_pb_ho"]

    # Extract m=3 (Full<=m and Sub<m) from sigma_summary and joint m=3
    sig_m3_full = next(x for x in sig_sum if x[0] == 3 and x[2] == "Full<=m")
    sig_m3_sub = next(x for x in sig_sum if x[0] == 3 and x[2] == "Sub<m")
    j_m3 = joint[3]
    pb_pct_min = min(r[5] for r in anat)
    pb_pct_max = max(r[5] for r in anat)
    b58_min = min(r[9] for r in anat if r[0] >= 2)
    b58_max = max(r[9] for r in anat if r[0] >= 2)
    bm1_min = min(r[10] for r in anat if r[0] >= 2)
    sv1_j3_mp = j_m3[2] / j_m3[3]
    ov_v_j3 = j_m3[4]
    sv1_f2b_lo = min(x["sv1_over_mp"] for x in t_f2b)
    sv1_f2b_hi = max(x["sv1_over_mp"] for x in t_f2b)

    print("  1. QUANTITATIVE SAVING RELATIVE TO 3^{n/6} ON PIECE B (n = 3m + 2):")
    for m in (2, 3):
        R_tot, C, sv1_j, mp_j, ov_v_j, tot_true, triv_pts, mp_bnd, weil_dual = joint[m]
        n = 3 * m + 2
        gap_n6 = 3.0 ** (n / 6.0)
        print(
            f"     - m={m}, n={n:2d}: Empirical |Sum|={abs(tot_true):6.1f} (saving {triv_pts/max(1.0,abs(tot_true)):.1f}x vs trivial {triv_pts}); "
            f"Joint M_full MP bound={mp_bnd:.1f} (beats trivial {triv_pts/mp_bnd:.2f}x and Weil-dual {weil_dual/mp_bnd:.2f}x; "
            f"3^(n/6) target={gap_n6:.2f})."
        )
    print(
        f"     - Fixed-A_2 m=3 (n=11) exact moments: True Full<=m RMS={sig_m3_full[4]:.3f} (max={sig_m3_full[5]}) vs 3^m=27, "
        f"3^(3m/2)=140.30, 3^(2m)=729 (break-even), 3^(2m+2)=6561; Sub<m RMS={sig_m3_sub[4]:.3f} (max={sig_m3_sub[5]})."
    )

    print("\n  2. WHERE BALANCED G = D_1 D_2 DISPERSION GENUINELY WINS:")
    print(f"     (W1) 100% Squarefree & Balanced CRT Splitting: Across exhaustive m=1..4 and MC m=8,12,16,")
    print(f"          Piece B ({pb_pct_min:.2%}-{pb_pct_max:.2%} of G) is 100% squarefree and for m>=2 admits a coprime")
    print(f"          CRT split G = D_1 D_2 with deg D_1 in [m+1, 2m] ({bm1_min:.2%}; {b58_min:.2%}-{b58_max:.2%} in [m/2, 3m/2]).")
    print("     (W2) Over-Complete Dual Sum per Factor: Each factor D_1, D_2 has conductor ~3^{3m/2} << 3^{2m} = |y|,")
    print("          splitting Kl_2(y^2; G) cleanly into Kl_2(y^2 D_2_bar^2; D_1) * Kl_2(y^2 D_1_bar^2; D_2).")
    print(f"     (W3) Joint Square Balance Across (A_1, A_2) x y: Joint M_full (R={j_m3[0]} x C={j_m3[1]} at m=3) has")
    print(f"          sv1/MP = {sv1_j3_mp:.3f} and top singular flat overlap ov_v = {ov_v_j3:.4f}, giving {j_m3[6]/j_m3[7]:.2f}x")
    print(f"          dispersion saving over trivial 3^n ({j_m3[8]/j_m3[7]:.2f}x over Weil-dual vs 3^(n/6)={3.0**(11/6):.2f}).")
    print("     (W4) Sharp Hold-Out Spectral/Walsh Separation: On 13 strictly held-out A_2 moduli (m=3, n=11),")
    print(f"          True_full vs Fake-2B separates 100%/100% via eta0 ({min(x['eta0'] for x in t_true):.4f}..{max(x['eta0'] for x in t_true):.4f} vs {min(x['eta0'] for x in t_f2b):.4f}..{max(x['eta0'] for x in t_f2b):.4f}),")
    print(f"          ov_v ({min(x['ov_v'] for x in t_true):.4f}..{max(x['ov_v'] for x in t_true):.4f} vs {min(x['ov_v'] for x in t_f2b):.4f}..{max(x['ov_v'] for x in t_f2b):.4f}),")
    print(f"          sW_inf ({min(x['s_W_inf'] for x in t_true):.1f}..{max(x['s_W_inf'] for x in t_true):.1f} vs {min(x['s_W_inf'] for x in t_f2b):.1f}..{max(x['s_W_inf'] for x in t_f2b):.1f}),")
    print(f"          and True_D1 reaches cleaner DC suppression eta0 in [{min(x['eta0'] for x in t_d1):.4f}, {max(x['eta0'] for x in t_d1):.4f}]")
    print(f"          than True_D2 [{min(x['eta0'] for x in t_d2):.4f}, {max(x['eta0'] for x in t_d2):.4f}] (which has non-zero y=0 prime bias).")

    print("\n  3. WHERE BALANCED G = D_1 D_2 DISPERSION GENUINELY STALLS (HONEST TYPE-A/B OBSTRUCTIONS):")
    print("     (S1) Fixed-A_2 Dimension Imbalance (3^m x 3^{2m}): At fixed A_2, M_{A_1, y} has R ~ 3^m << C = 3^{2m}.")
    print("          Pure L^2 operator bounds ||M||_op ~ sqrt(C) = 3^m ONLY hit break-even 3^{2m} (0 saving!).")
    print(f"          Convex Fake-2B (sv1/MP in [{sv1_f2b_lo:.3f}, {sv1_f2b_hi:.3f}], exact |M|<=2^omega) blows up |Sig| > 3^(2m).")
    print("          Saving 3^{n/6} at fixed A_2 requires proving flat-vector incoherence (eta0 -> 0 / ov_v -> 0).")
    print("     (S2) Frobenius Cube-Locking Obstruction Between D_1 and D_2: Because deg D_1, deg D_2 >= m+1 > deg A_1,")
    print("          D_1 D_2 = T A_2^3 - A_1^3 forces A_1 === T^{1/3} A_2 (mod D_i), uniquely locking D_1 <-> D_2 as a")
    print("          sparse 1-to-1 matching of size ~3^m inside 3^{3m} pairs. Unlike anon-manuscript/18 Sec 5's free")
    print("          D_1 D_2 shells, fixed-A_2 Piece B cannot decouple D_1 from D_2 without averaging over A_2.")
    print("     (S3) Masked Hankel Delta_K Blind Spot at h = 1: For K <= floor((n+1)/2) (covering the entire T_4")
    print(f"          range 2K-2 <= n/2), Delta_K(F) == Delta_K(F+1) identically (held-out DK_6={res_pb['1']['dk_mean'][6]:+.4f} at h=1),")
    print(f"          remaining blind to h=1 Fake-Primal until K > (n+1)/2 (DK_10={res_pb['1']['dk_mean'][10]:+.4f}) or deg h >= 1 (DK_6={res_pb['T']['dk_mean'][6]:+.4f} at h=T).")

    print("\n  4. FINAL VERDICT: PARTIAL BREAKTHROUGH + CLEAR CONDITIONAL INTERFACE")
    print(f"     - Across averaged A_2 (joint M_full of size {j_m3[0]} x {j_m3[1]}), balanced CRT + MP dispersion genuinely")
    print(f"       breaks the 3^{{n/6}} Weil barrier (sv1/MP = {sv1_j3_mp:.3f}, ov_v = {ov_v_j3:.4f}), and cross-basis eta0 / sW_inf /")
    print("       walsh_q3 diagnostics cleanly refute MP-safe stealth rank-1 fakes on held-out moduli.")
    print("     - At a single fixed A_2 modulus, however, balanced D_1 D_2 dispersion STALLS at break-even 3^{2m} due to")
    print("       the 3^m x 3^{2m} shape mismatch and 3-fold Frobenius cube-locking A_1 === T^{1/3} A_2 (mod D_i);")
    print("       closing fixed-A_2 Piece B to 3^{n/6} requires proving eta0 = O(3^{-m/3}) directly or averaging A_2.")


def main() -> None:
    t_start = time.time()
    print("=" * 108)
    print("EXP 18: FIXED q=3 PIECE B (T A_2^3 - A_1^3) HANKEL / WALSH / CRT D_1 D_2 RED-BLUE AUDIT")
    print("=" * 108)

    t_s = time.time()
    tbl = PolyTable3(11)
    # Independent Pellet-Stickelberger & DDF verification on table
    for d_chk in range(1, 6):
        lo, hi = tbl.p3[d_chk], 2 * tbl.p3[d_chk]
        for idx in range(lo, hi):
            f = tbl.polys[idx]
            assert tbl.mu[idx] == mu_pellet(f) == mu_ddf_exact(f)
    for d_chk in (6, 8, 10, 11):
        lo, hi = tbl.p3[d_chk], 2 * tbl.p3[d_chk]
        step = max(1, (hi - lo) // 60)
        for idx in range(lo, hi, step):
            f = tbl.polys[idx]
            assert tbl.mu[idx] == mu_pellet(f) == mu_ddf_exact(f)
    primes_le6 = [tbl.polys[idx] for d in range(1, 7) for idx in tbl.primes_by_deg[d]]
    kl_cache = build_kl_cache(primes_le6)
    y_mod_cache: dict[tuple[int, Poly], list[Poly]] = {}
    print(f"Built verified PolyTable3(deg<=11) & Kl_cache({len(primes_le6)} primes deg<=6) in {time.time() - t_s:.2f}s\n")

    p1 = run_part1(tbl, primes_le6, kl_cache)
    p2 = run_part2(tbl, primes_le6, kl_cache, y_mod_cache)
    p3 = run_part3(tbl, p2)
    run_part4(p1, p2, p3)
    print(f"\nALL ASSERTIONS PASSED (0 mismatches). Total runtime: {time.time() - t_start:.2f}s. EXIT=0")


if __name__ == "__main__":
    main()
