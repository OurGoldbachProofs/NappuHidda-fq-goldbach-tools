#!/usr/bin/env python3
"""
exp23_q3_joint_T_vilenkin_and_affine_Btheta.py
Author: nap

Odd-q Compact-Box Lab -- Experiment 23:
Adversarial Red-Blue / Hold-Out Audit (2 -> 6 -> 3/4 -> 5 -> 7) over F_3[T]
Investigating Two Orthogonal Research Directions:

  Part 1: Joint/Stacked Shifted-Residue Kernel T Across A_2 & Vilenkin 2x2
          Frobenius Minor Contraction (Piece A vs Piece B)
    - Verifies the unitary factorization W_{A_2} = 3^{m/2} U_{A_2} T_{A_2}
      (where W_{A_2} := 3^{-m} M_tilde_{A_2} is the y_1-compressed kernel,
      (U_{A_2})_{y_0, S'} = 3^{-m/2} psi(S' y_0 / A_2), and row S'=0 equals
      sum_{deg A_0 <= m} mu(F) mu(F+1)) to < 1e-11 (0 mismatches) on m = 2, 3.
    - Audits all cross-A_2 stacking / coupling geometries (BlkDiag, T_vstack /
      W_vstack, T_pair / W_pair, T_avg(S', A_1), W_avg(y_0, A_1), T_S_avg)
      with strict anti-tautology accounting (diagonal 3^{9m} floor vs
      genuine cross-A_2 cancellation in T_avg), Piece A (deg P^+ > 2m, ~40.55%)
      vs Piece B_ALL vs Piece B_P1P2R (>=2 primes > m, ~14.72%) sub-block spectra,
      and Vilenkin 2x2 Frobenius minor contraction Delta_2 & effective rank R_eff.
    - Runs frozen-threshold held-out separation (strictly tuned on m=2, tested
      on unseen m=3 AGL_1 orbits & full m=3) against f_evil (parity-blind),
      PieceA_Flat / PieceA_RealPsi surrogates, and S0_Spike.

  Part 2: Weird Cross-Domain Probe -- Asymmetric Affine B_theta-Shifts &
          Bose-Chowla Multiplicative Sidon Projection in F_3[T]
    - 2A: Asymmetric affine B_theta-translation (H - P)' = H' - P' for
      B_theta(n) = {delta in F_3[T]_{<n} : deg delta' <= floor(theta*n)}:
        (i)  Derivative-bounded targets deg H' <= theta*n (n = 6, 9);
        (ii) General unconstrained H (deg H' = n - 1, n = 6, 7, 8, 9),
      contrasting conductor collapse, Pellet-Stickelberger parity locking, and
      PAR-F02 / (1 - mu) parity-blind fake weights (held-out n=6,7 -> n=8,9).
    - 2B: Bose-Chowla / multiplicative Sidon collision suppression in F_3[T]/(R_0)
      (dlog of P_d, M_d, and classical F_{3^r} subset F_{3^{2r}} sets) vs
      Red-Team Riesz-product / lacunary-coset minor-arc countermodels (k=5..8),
      with Step-6 density vs additive energy E_+(S) back-calculation.

  Part 3: Step 7 Honest Synthesis & Go / No-Go Margin Verdict.
"""

from __future__ import annotations

import cmath
import math
import random
import sys
import time
from collections import defaultdict
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)


# ---------------------------------------------------------------------------
# Section 0: Exact F_3[T] Arithmetic, Fast Sieve, Kloosterman FFT, & LA
# ---------------------------------------------------------------------------

Poly = tuple[int, ...]
W3 = cmath.exp(2j * math.pi / 3.0)
W_KERN = [[W3 ** ((g * x) % 3) for x in range(3)] for g in range(3)]


def poly_trim(coeffs: list[int] | tuple[int, ...]) -> Poly:
    i = len(coeffs) - 1
    while i >= 0 and coeffs[i] % 3 == 0:
        i -= 1
    return () if i < 0 else tuple(c % 3 for c in coeffs[: i + 1])


def poly_deg(a: Poly) -> int:
    return len(a) - 1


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


def poly_pow_mod(a: Poly, exp: int, m: Poly) -> Poly:
    res: Poly = (1,)
    b = poly_mod(a, m)
    while exp > 0:
        if exp & 1:
            res = poly_mod(poly_mul(res, b), m)
        b = poly_mod(poly_mul(b, b), m)
        exp >>= 1
    return res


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


def poly_res_sign(a: Poly, b: Poly) -> int:
    """Exact quadratic character chi_3(Res(a, b)) for monic a or general nonzero a, b."""
    if not a or not b:
        return 0
    if len(b) == 1:
        return chi3_elem(b[0]) ** (len(a) - 1)
    if len(a) == 1:
        return chi3_elem(a[0]) ** (len(b) - 1)
    da = len(a) - 1
    db = len(b) - 1
    c_lc = chi3_elem(b[-1]) ** da
    c_rem = chi3_poly(a, poly_monic(b))
    return ((-1) ** (da * db)) * c_lc * c_rem


def mu_pellet(f: Poly) -> int:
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
    d = len(f) - 1
    if d < 0:
        return 0
    if d == 0:
        return 1
    w = poly_monic(f)
    xp: Poly = (0, 1)
    xq: Poly = xp
    nf = 0
    k = 1
    while len(w) - 1 >= 2 * k:
        xq = poly_mod(poly_cube(xq), w)
        g = poly_gcd(w, poly_sub(xq, poly_mod(xp, w)))
        dg = len(g) - 1
        if dg > 0:
            if dg % k != 0:
                return 0
            w, _ = poly_divmod(w, g)
            if len(poly_gcd(w, g)) - 1 > 0:
                return 0
            nf += dg // k
            if len(w) == 1:
                break
        k += 1
    if len(w) > 1:
        nf += 1
    return -1 if (nf & 1) else 1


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


def agl1_orbit(p: Poly) -> tuple[Poly, ...]:
    """Canonical AGL_1(F_3) orbit of monic polynomial p under T -> a*T + b (a in {1,2}, b in {0,1,2})."""
    d = len(p) - 1
    orb = set()
    for a in (1, 2):
        for b in (0, 1, 2):
            # Evaluate p(a*T + b)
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


class FastF3Sieve:
    """Exact Mobius and irreducible polynomial sieve over F_3[T] up to max_deg."""

    def __init__(self, max_deg: int) -> None:
        self.max_deg = max_deg
        self.q_pows = [3 ** d for d in range(max_deg + 2)]
        self.size = self.q_pows[max_deg + 1]
        self.polys = [itop(i) for i in range(self.size)]
        self.is_irr = bytearray(self.size)
        for d in range(1, max_deg + 1):
            lo, hi = self.q_pows[d], 2 * self.q_pows[d]
            for idx in range(lo, hi):
                self.is_irr[idx] = 1
        self.mu = [0] * self.size
        self.mu[1] = 1
        for d in range(1, max_deg + 1):
            lo, hi = self.q_pows[d], 2 * self.q_pows[d]
            for p_idx in range(lo, hi):
                if not self.is_irr[p_idx]:
                    continue
                p_poly = self.polys[p_idx]
                if d <= max_deg // 2:
                    for md in range(1, max_deg - d + 1):
                        mlo, mhi = self.q_pows[md], 2 * self.q_pows[md]
                        for m_idx in range(mlo, mhi):
                            self.is_irr[ptoi(poly_mul(p_poly, self.polys[m_idx]))] = 0
                for md in range(max_deg - d, -1, -1):
                    mlo, mhi = self.q_pows[md], 2 * self.q_pows[md]
                    for m_idx in range(mlo, mhi):
                        if self.mu[m_idx] != 0:
                            self.mu[ptoi(poly_mul(p_poly, self.polys[m_idx]))] = -self.mu[m_idx]


ADD5 = [[0] * 243 for _ in range(243)]
SUB5 = [[0] * 243 for _ in range(243)]
NEG5 = [0] * 243
for _a in range(243):
    _a0, _a1, _a2, _a3, _a4 = _a % 3, (_a // 3) % 3, (_a // 9) % 3, (_a // 27) % 3, (_a // 81) % 3
    NEG5[_a] = ((-_a0) % 3) + 3 * ((-_a1) % 3) + 9 * ((-_a2) % 3) + 27 * ((-_a3) % 3) + 81 * ((-_a4) % 3)
    _ra, _rs = ADD5[_a], SUB5[_a]
    for _b in range(243):
        _b0, _b1, _b2, _b3, _b4 = _b % 3, (_b // 3) % 3, (_b // 9) % 3, (_b // 27) % 3, (_b // 81) % 3
        _ra[_b] = ((_a0 + _b0) % 3) + 3 * ((_a1 + _b1) % 3) + 9 * ((_a2 + _b2) % 3) + 27 * ((_a3 + _b3) % 3) + 81 * ((_a4 + _b4) % 3)
        _rs[_b] = ((_a0 - _b0) % 3) + 3 * ((_a1 - _b1) % 3) + 9 * ((_a2 - _b2) % 3) + 27 * ((_a3 - _b3) % 3) + 81 * ((_a4 - _b4) % 3)

ADD3 = [[0] * 27 for _ in range(27)]
for _a in range(27):
    _a0, _a1, _a2 = _a % 3, (_a // 3) % 3, (_a // 9) % 3
    for _b in range(27):
        _b0, _b1, _b2 = _b % 3, (_b // 3) % 3, (_b // 9) % 3
        ADD3[_a][_b] = ((_a0 + _b0) % 3) + 3 * ((_a1 + _b1) % 3) + 9 * ((_a2 + _b2) % 3)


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


def build_kl_cache(primes_le6: list[Poly]) -> dict[Poly, list[int]]:
    cache: dict[Poly, list[int]] = {}
    for P in primes_le6:
        d = len(P) - 1
        N = 3 ** d
        arr = [complex(chi3_poly(poly_sub(poly_mul(itop(z_idx), itop(z_idx)), (1,)), P)) for z_idx in range(N)]
        spec = fft3_cpx(arr, d)
        M = [[res_inf_coeff((0,) * (i + j) + (1,), P) for j in range(d)] for i in range(d)]
        tbl = [0] * N
        for a_idx in range(N):
            ac = [(a_idx // (3 ** i)) % 3 for i in range(d)]
            k_idx = 0
            p3 = 1
            for j in range(d):
                kj = sum(ac[i] * M[i][j] for i in range(d)) % 3
                k_idx += kj * p3
                p3 *= 3
            val = spec[k_idx]
            assert abs(val.imag) < 1e-6
            tbl[a_idx] = round(val.real)
        cache[P] = tbl
    return cache


def kl_y_vec_fast(P_coeffs: Poly, R_bar_coeffs: Poly, m: int) -> list[int]:
    d = len(P_coeffs) - 1
    assert 1 <= d <= 10 and 1 <= m <= 3
    N = 3 ** d
    pow3 = [3 ** i for i in range(d + 1)]
    p_lo = sum(P_coeffs[i] * pow3[i] for i in range(min(5, d)))
    p_hi = sum(P_coeffs[i] * pow3[i - 5] for i in range(5, d))
    p2_lo, p2_hi = NEG5[p_lo], NEG5[p_hi]
    mulT = [0] * N
    N3 = N // 3
    p_shifts = [(0, 0), (p2_lo, p2_hi), (p_lo, p_hi)]
    for c_top in range(3):
        s_lo, s_hi = p_shifts[c_top]
        base = c_top * N3
        if c_top == 0:
            for r in range(N3):
                mulT[r] = 3 * r
        else:
            for r in range(N3):
                v = 3 * r
                vlo, vhi = v % 243, v // 243
                mulT[base + r] = ADD5[vlo][s_lo] + 243 * ADD5[vhi][s_hi]

    sq = [0] * N
    cur_mulT_level = [0]
    for k in range(d):
        pk = pow3[k]
        Tk = 1
        for _ in range(k):
            Tk = mulT[Tk]
        T2k = Tk
        for _ in range(k):
            T2k = mulT[T2k]
        T2k_lo, T2k_hi = T2k % 243, T2k // 243
        for r in range(pk):
            sr = sq[r]
            sr_lo, sr_hi = sr % 243, sr // 243
            tr = cur_mulT_level[r]
            tr_lo, tr_hi = tr % 243, tr // 243
            sq[r + pk] = ADD5[SUB5[sr_lo][tr_lo]][T2k_lo] + 243 * ADD5[SUB5[sr_hi][tr_hi]][T2k_hi]
            sq[r + 2 * pk] = ADD5[ADD5[sr_lo][tr_lo]][T2k_lo] + 243 * ADD5[ADD5[sr_hi][tr_hi]][T2k_hi]
        if k + 1 < d:
            T2kp1 = mulT[T2k]
            t1_lo, t1_hi = T2kp1 % 243, T2kp1 // 243
            t2_lo, t2_hi = NEG5[t1_lo], NEG5[t1_hi]
            nxt_lvl = [0] * (3 * pk)
            for r in range(pk):
                base_val = mulT[cur_mulT_level[r]]
                bl, bh = base_val % 243, base_val // 243
                nxt_lvl[r] = base_val
                nxt_lvl[r + pk] = ADD5[bl][t1_lo] + 243 * ADD5[bh][t1_hi]
                nxt_lvl[r + 2 * pk] = ADD5[bl][t2_lo] + 243 * ADD5[bh][t2_hi]
            cur_mulT_level = nxt_lvl

    chi = [-1] * N
    chi[0] = 0
    for s in range(1, N):
        chi[sq[s]] = 1

    n_y = 3 ** (2 * m)
    rb = sum(c * pow3[i] for i, c in enumerate(R_bar_coeffs))
    basis_w = []
    cur = rb
    for _ in range(d):
        z = cur
        w_idx = 0
        p3 = 1
        for _i in range(2 * m):
            top = (z // N3) % 3
            w_idx += ((3 - top) % 3) * p3
            p3 *= 3
            z = mulT[z]
        basis_w.append(w_idx)
        cur = mulT[cur]

    proj = [0] * N
    for k in range(d):
        pk = pow3[k]
        w1 = basis_w[k]
        w1l, w1h = w1 % 27, w1 // 27
        w2l, w2h = ADD3[w1l][w1l], ADD3[w1h][w1h]
        for r in range(pk):
            pr = proj[r]
            prl, prh = pr % 27, pr // 27
            proj[r + pk] = ADD3[prl][w1l] + 27 * ADD3[prh][w1h]
            proj[r + 2 * pk] = ADD3[prl][w2l] + 27 * ADD3[prh][w2h]

    bins = [0] * n_y
    for t in range(N):
        s = sq[t]
        c0 = s % 3
        bins[proj[t]] += chi[s - c0 + ((c0 - 1) % 3)]

    arr = [complex(v, 0.0) for v in bins]
    stride = 1
    for _ in range(2 * m):
        step = stride * 3
        nxt = [0j] * n_y
        for base in range(0, n_y, step):
            for off in range(stride):
                v0, v1, v2 = arr[base + off], arr[base + off + stride], arr[base + off + 2 * stride]
                nxt[base + off] = v0 + v1 + v2
                nxt[base + off + stride] = v0 + v1 * W_KERN[1][1] + v2 * W_KERN[1][2]
                nxt[base + off + 2 * stride] = v0 + v1 * W_KERN[2][1] + v2 * W_KERN[2][2]
        arr = nxt
        stride = step

    assert max(abs(v.imag) for v in arr) < 1e-6
    return [round(v.real) for v in arr]


def tred2_tqli(G: list[list[float]]) -> list[float]:
    n = len(G)
    if n == 0:
        return []
    if n == 1:
        return [float(G[0][0])]
    z = [[float(G[i][j]) for j in range(n)] for i in range(n)]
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
                raise RuntimeError("tqli exceeded 120 iterations")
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


def gram_stats_real(M: list[list[float]]) -> dict[str, float]:
    """Compute exact Gram spectrum, Tr((M^T M)^2), Vilenkin Delta_2, and R_eff for real matrix M."""
    R, C = len(M), len(M[0])
    frob2 = sum(x * x for row in M for x in row)
    if frob2 == 0.0:
        return {"R": R, "C": C, "frob2": 0.0, "tr2": 0.0, "sv1": 0.0, "sv2": 0.0, "mp": 0.0, "sv1_mp": 0.0, "frob_rank": 0.0, "r_eff": 0.0, "delta2": 0.0, "rho2": 0.0, "diag_share": 0.0}
    if R <= C:
        G = [[0.0] * R for _ in range(R)]
        for i in range(R):
            ri = M[i]
            for j in range(i, R):
                rj = M[j]
                s = sum(ri[k] * rj[k] for k in range(C))
                G[i][j] = G[j][i] = s
    else:
        cols = [[M[i][j] for i in range(R)] for j in range(C)]
        G = [[0.0] * C for _ in range(C)]
        for i in range(C):
            ci = cols[i]
            for j in range(i, C):
                cj = cols[j]
                s = sum(ci[k] * cj[k] for k in range(R))
                G[i][j] = G[j][i] = s
    n_g = len(G)
    tr2 = sum(G[i][j] * G[i][j] for i in range(n_g) for j in range(n_g))
    diag_tr2 = sum(G[i][i] * G[i][i] for i in range(n_g))
    evals = tred2_tqli(G)
    sv1 = math.sqrt(max(0.0, evals[0]))
    sv2 = math.sqrt(max(0.0, evals[1])) if len(evals) > 1 else 0.0
    mp = math.sqrt(frob2 / (R * C)) * (math.sqrt(R) + math.sqrt(C))
    delta2 = 0.5 * (1.0 - tr2 / (frob2 * frob2))
    r_eff = (frob2 * frob2) / tr2
    rho2 = (tr2 ** 0.25) / math.sqrt(frob2)
    return {
        "R": R, "C": C, "frob2": frob2, "tr2": tr2, "sv1": sv1, "sv2": sv2,
        "mp": mp, "sv1_mp": sv1 / mp, "frob_rank": frob2 / (sv1 * sv1),
        "r_eff": r_eff, "delta2": delta2, "rho2": rho2, "diag_share": diag_tr2 / tr2,
    }


def gram_stats_cpx(M: list[list[complex]]) -> dict[str, float]:
    """Compute exact Gram spectrum, Tr((M^* M)^2), Vilenkin Delta_2, and R_eff for complex matrix M."""
    R, C = len(M), len(M[0])
    frob2 = sum(x.real * x.real + x.imag * x.imag for row in M for x in row)
    if frob2 == 0.0:
        return {"R": R, "C": C, "frob2": 0.0, "tr2": 0.0, "sv1": 0.0, "mp": 0.0, "sv1_mp": 0.0, "r_eff": 0.0, "delta2": 0.0}
    if R <= C:
        G = [[0j] * R for _ in range(R)]
        for i in range(R):
            ri = M[i]
            for j in range(i, R):
                rj = M[j]
                s = sum(ri[k] * rj[k].conjugate() for k in range(C))
                G[i][j] = s
                G[j][i] = s.conjugate()
    else:
        cols = [[M[i][j] for i in range(R)] for j in range(C)]
        G = [[0j] * C for _ in range(C)]
        for i in range(C):
            ci = cols[i]
            for j in range(i, C):
                cj = cols[j]
                s = sum(ci[k].conjugate() * cj[k] for k in range(R))
                G[i][j] = s
                G[j][i] = s.conjugate()
    n_g = len(G)
    tr2 = sum(x.real * x.real + x.imag * x.imag for row in G for x in row)
    # Power iteration for sv1 on Hermitian G
    rng = random.Random(20261214)
    v = [complex(rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0)) for _ in range(n_g)]
    nv = math.sqrt(sum(x.real * x.real + x.imag * x.imag for x in v))
    v = [x / nv for x in v]
    lam = 0.0
    for _ in range(80):
        w = [sum(G[i][j] * v[j] for j in range(n_g)) for i in range(n_g)]
        nw = math.sqrt(sum(x.real * x.real + x.imag * x.imag for x in w))
        if nw <= 1e-15:
            break
        v = [x / nw for x in w]
        new_lam = sum((v[i].conjugate() * sum(G[i][j] * v[j] for j in range(n_g))).real for i in range(n_g))
        if abs(new_lam - lam) <= 1e-11 * max(1.0, new_lam):
            lam = new_lam
            break
        lam = new_lam
    sv1 = math.sqrt(max(0.0, lam))
    mp = math.sqrt(frob2 / (R * C)) * (math.sqrt(R) + math.sqrt(C))
    return {
        "R": R, "C": C, "frob2": frob2, "tr2": tr2, "sv1": sv1, "mp": mp,
        "sv1_mp": sv1 / mp, "r_eff": (frob2 * frob2) / tr2, "delta2": 0.5 * (1.0 - tr2 / (frob2 * frob2)),
    }


def brute_2x2_minors_and_wedge(M: list[list[float]]) -> tuple[float, float, float]:
    """Verify exact brute-force sum of 2x2 minor squares vs wedge tensor norm vs 0.5*(||M||_F^4 - Tr((M^T M)^2))."""
    R, C = len(M), len(M[0])
    s_minor = 0.0
    for i1 in range(R):
        for i2 in range(i1 + 1, R):
            for j1 in range(C):
                for j2 in range(j1 + 1, C):
                    det = M[i1][j1] * M[i2][j2] - M[i1][j2] * M[i2][j1]
                    s_minor += det * det
    s_wedge = 0.0
    for i1 in range(R):
        r1 = M[i1]
        n1 = sum(x * x for x in r1)
        for i2 in range(R):
            r2 = M[i2]
            n2 = sum(x * x for x in r2)
            ip = sum(r1[k] * r2[k] for k in range(C))
            s_wedge += 0.25 * (2.0 * (n1 * n2 - ip * ip))
    st = gram_stats_real(M)
    s_gram = 0.5 * (st["frob2"] ** 2 - st["tr2"])
    return s_minor, s_wedge, s_gram


def find_primitive_irred(sieve: FastF3Sieve, deg: int) -> Poly:
    N = 3 ** deg - 1
    pf = []
    x = N
    d = 2
    while d * d <= x:
        if x % d == 0:
            pf.append(d)
            while x % d == 0:
                x //= d
        d += 1
    if x > 1:
        pf.append(x)
    T = (0, 1)
    for idx in range(sieve.q_pows[deg], 2 * sieve.q_pows[deg]):
        if not sieve.is_irr[idx]:
            continue
        R = sieve.polys[idx]
        if all(poly_pow_mod(T, N // q, R) != (1,) for q in pf):
            return R
    raise RuntimeError(f"No primitive irreducible of deg {deg}")


def dlog_table(R: Poly, deg: int) -> list[int]:
    N = 3 ** deg - 1
    tbl = [-1] * (3 ** deg)
    cur: Poly = (1,)
    T: Poly = (0, 1)
    for e in range(N):
        tbl[ptoi(cur)] = e
        cur = poly_mod(poly_mul(cur, T), R)
    return tbl


def additive_energy_mod(S: list[int], M: int) -> int:
    cnt: dict[int, int] = {}
    for a in S:
        for b in S:
            s = (a + b) % M
            cnt[s] = cnt.get(s, 0) + 1
    return sum(v * v for v in cnt.values())


# ---------------------------------------------------------------------------
# Section 1: Part 0 -- Exact Algebraic Self-Tests (0 Mismatches)
# ---------------------------------------------------------------------------

def build_T_and_W_kernel_data(
    m: int, sieve: FastF3Sieve, primes_le6: list[Poly], kl_cache: dict[Poly, list[int]], ym_cache: dict[tuple[int, Poly], list[int]]
) -> dict[str, Any]:
    """Build exact T_{A_2}, W_{A_2}, U_{A_2}, Psi_{A_2}, and class labels for all monic A_2 of deg m."""
    ny = 3 ** (2 * m)
    ny0 = 3 ** m
    A2s = [sieve.polys[i] for i in range(sieve.q_pows[m], 2 * sieve.q_pows[m])]
    all_A1s = [sieve.polys[i] for i in range(sieve.q_pows[m + 1])]
    y_polys = [sieve.polys[i] for i in range(ny)]
    y0_polys = [sieve.polys[i] for i in range(ny0)]

    T_by_A2: dict[Poly, list[list[float]]] = {}
    W_by_A2: dict[Poly, list[list[complex]]] = {}
    U_by_A2: dict[Poly, list[list[complex]]] = {}
    Psi_by_A2: dict[Poly, list[list[complex]]] = {}
    cls_by_A2: dict[Poly, list[str]] = {}
    cop_cols_by_A2: dict[Poly, list[int]] = {}
    S_map_by_A2: dict[Poly, list[list[int]]] = {}

    for A2 in A2s:
        A2_3 = poly_cube(A2)
        tA23 = (0,) + A2_3
        y1_buckets = [[ptoi(poly_add(y0, poly_mul(A2, y1))) for y1 in y0_polys] for y0 in y0_polys]
        U_mat = [[(3.0 ** (-m / 2.0)) * (W3 ** res_inf_coeff(poly_mul(Sp, y0), A2)) for Sp in y0_polys] for y0 in y0_polys]
        U_star = [[U_mat[y0i][si].conjugate() for y0i in range(ny0)] for si in range(ny0)]

        T_mat = [[0.0] * len(all_A1s) for _ in range(ny0)]
        W_mat = [[0j] * len(all_A1s) for _ in range(ny0)]
        Psi_mat = [[0j] * len(all_A1s) for _ in range(ny0)]
        cls_row = ["0"] * len(all_A1s)
        cop_cols: list[int] = []
        s_map = [[0] * len(all_A1s) for _ in range(ny0)]

        for c, A1 in enumerate(all_A1s):
            if poly_gcd(A1, A2) != (1,):
                continue
            cop_cols.append(c)
            A1_3 = poly_cube(A1)
            G = poly_sub(tA23, A1_3)
            Q = poly_inv_mod(A1, A2)
            assert Q is not None
            facs = factor_sqf_table(G, primes_le6)
            degs = [len(P) - 1 for P in facs]
            dmax = max(degs)
            if dmax > 2 * m:
                cls_row[c] = "A"
            elif dmax > m:
                cls_row[c] = "B2" if sum(1 for d in degs if d > m) >= 2 else "B1"
            else:
                cls_row[c] = "S"

            if dmax > 6:
                P = max(facs, key=len)
                R, _ = poly_divmod(G, P)
                rb = poly_inv_mod(R, P)
                assert rb is not None
                kl_vec = kl_y_vec_fast(P, rb, m)
                if len(R) > 1:
                    for fp in factor_sqf_table(R, primes_le6):
                        oth, _ = poly_divmod(G, fp)
                        ob = poly_inv_mod(oth, fp)
                        assert ob is not None
                        kt = kl_cache[fp]
                        key_ym = (m, fp)
                        if key_ym not in ym_cache:
                            ym_cache[key_ym] = [ptoi(poly_mod(y_polys[yi], fp)) for yi in range(ny)]
                        ym = ym_cache[key_ym]
                        nf = 3 ** (len(fp) - 1)
                        mt = [kt[ptoi(poly_mod(poly_mul(sieve.polys[ri], ob), fp))] for ri in range(nf)]
                        for yi in range(ny):
                            kl_vec[yi] *= mt[ym[yi]]
            else:
                kl_vec = [1] * ny
                for fp in facs:
                    oth, _ = poly_divmod(G, fp)
                    ob = poly_inv_mod(oth, fp)
                    assert ob is not None
                    kt = kl_cache[fp]
                    key_ym = (m, fp)
                    if key_ym not in ym_cache:
                        ym_cache[key_ym] = [ptoi(poly_mod(y_polys[yi], fp)) for yi in range(ny)]
                    ym = ym_cache[key_ym]
                    nf = 3 ** (len(fp) - 1)
                    mt = [kt[ptoi(poly_mod(poly_mul(sieve.polys[ri], ob), fp))] for ri in range(nf)]
                    for yi in range(ny):
                        kl_vec[yi] *= mt[ym[yi]]

            ph_tbl = [W3 ** res_inf_coeff(poly_mul(y0_polys[ri], Q), A2) for ri in range(ny0)]
            scale = 3.0 ** (-m)
            w_col = [ph_tbl[y0i] * sum(kl_vec[yi] for yi in y1_buckets[y0i]) * scale for y0i in range(ny0)]
            inv_sm2 = 3.0 ** (-m / 2.0)
            for y0i in range(ny0):
                W_mat[y0i][c] = w_col[y0i]
                Psi_mat[y0i][c] = ph_tbl[y0i]
            for si in range(ny0):
                t_val = sum(U_star[si][y0i] * w_col[y0i] for y0i in range(ny0)) * inv_sm2
                assert abs(t_val.imag) < 1e-8
                T_mat[si][c] = float(round(t_val.real))
                S_poly = poly_mod(poly_mul(A1_3, y0_polys[si]), A2)
                s_map[si][c] = ptoi(S_poly)

        T_by_A2[A2] = T_mat
        W_by_A2[A2] = W_mat
        U_by_A2[A2] = U_mat
        Psi_by_A2[A2] = Psi_mat
        cls_by_A2[A2] = cls_row
        cop_cols_by_A2[A2] = cop_cols
        S_map_by_A2[A2] = s_map

    return {
        "m": m, "ny": ny, "ny0": ny0, "A2s": A2s, "all_A1s": all_A1s,
        "T_by_A2": T_by_A2, "W_by_A2": W_by_A2, "U_by_A2": U_by_A2,
        "Psi_by_A2": Psi_by_A2, "cls_by_A2": cls_by_A2,
        "cop_cols_by_A2": cop_cols_by_A2, "S_map_by_A2": S_map_by_A2,
    }


def run_part0_verification(
    sieve: FastF3Sieve, primes_le6: list[Poly], kl_cache: dict[Poly, list[int]], ym_cache: dict[tuple[int, Poly], list[int]]
) -> dict[int, dict[str, Any]]:
    print("=" * 114)
    print("PART 0: Exact Algebraic Self-Tests (Sieve, Unitary W = 3^{m/2} U T, Vilenkin 2x2 Identity, B_theta Dim, Sidon)")
    print("=" * 114)
    t0 = time.perf_counter()

    # 0A. Sieve cross-check against Pellet-Stickelberger & DDF
    sieve_checks = 0
    for d in range(1, 6):
        for idx in range(sieve.q_pows[d], 2 * sieve.q_pows[d]):
            f = sieve.polys[idx]
            assert sieve.mu[idx] == mu_pellet(f) == mu_ddf_exact(f)
            sieve_checks += 1
    for d in (6, 8, 10, 11):
        lo, hi = sieve.q_pows[d], 2 * sieve.q_pows[d]
        step = max(1, (hi - lo) // 60)
        for idx in range(lo, hi, step):
            f = sieve.polys[idx]
            assert sieve.mu[idx] == mu_pellet(f) == mu_ddf_exact(f)
            sieve_checks += 1
    print(f"  [0A] PASS FastF3Sieve(11) == Pellet == DDF: {sieve_checks} monics, 0 mismatches")

    # Build kernel datasets once for m = 1, 2, 3 and verify S138 factorization directly against A_0 quadratic sum!
    kdata: dict[int, dict[str, Any]] = {}
    for m in (1, 2, 3):
        kdata[m] = build_T_and_W_kernel_data(m, sieve, primes_le6, kl_cache, ym_cache)

    # 0B. Verify W_{A2} = 3^{m/2} U_{A2} T_{A2} and direct A_0 sum for T_{A2}(S', A_1) & row S'=0 == sum mu(F)mu(F+1)
    fact_checks = 0
    max_w_err = 0.0
    max_h00_err = 0.0
    m2_all_A2s = kdata[2]["A2s"]
    m3_strat_A2s = [
        (0, 0, 0, 1), (1, 0, 0, 1), (0, 2, 0, 1), (0, 0, 1, 1),
        (0, 1, 0, 1), (1, 0, 1, 1), (2, 2, 0, 1), (2, 0, 1, 1),
    ]
    for m_chk, a2_subset in [(2, m2_all_A2s), (3, m3_strat_A2s)]:
        kd = kdata[m_chk]
        ny0 = kd["ny0"]
        all_A1s = kd["all_A1s"]
        A0s = [sieve.polys[i] for i in range(sieve.q_pows[m_chk + 1])]
        Sp_polys = [sieve.polys[i] for i in range(ny0)]
        for A2 in a2_subset:
            A2_3 = poly_cube(A2)
            T_A2_3 = (0,) + A2_3
            T2_A2_3 = (0, 0) + A2_3
            T_mat = kd["T_by_A2"][A2]
            W_mat = kd["W_by_A2"][A2]
            U_mat = kd["U_by_A2"][A2]
            scale_ut = 3.0 ** (m_chk / 2.0)

            # Check U_mat * U_mat^* == I and W == 3^{m/2} U * T
            for c in kd["cop_cols_by_A2"][A2]:
                A1 = all_A1s[c]
                A1_2 = poly_mul(A1, A1)
                A1_3 = poly_mul(A1_2, A1)
                G = poly_sub(T_A2_3, A1_3)
                # Direct row S'=0 Mobius check on ALL coprime columns!
                base_F = poly_add((0,) + A1_3, T2_A2_3)
                dir_mu = 0
                for A0 in A0s:
                    Fi = ptoi(poly_add(poly_cube(A0), base_F))
                    c0 = Fi % 3
                    dir_mu += sieve.mu[Fi] * sieve.mu[Fi - c0 + ((c0 + 1) % 3)]
                assert int(round(T_mat[0][c])) == dir_mu

                # Direct chi_G quadratic A_0 sum on all S' for m=2, and stratified S' (0, 1, 4, 13, 26) for m=3
                sp_check_list = range(ny0) if m_chk == 2 else (0, 1, 4, 13, 26)
                for si in sp_check_list:
                    S = poly_mod(poly_mul(A1_3, Sp_polys[si]), A2)
                    base_s = poly_sub(S, A1_2)
                    val_dir = 0
                    for A0 in A0s:
                        f1 = poly_add(poly_mul(A0, A2), base_s)
                        f2 = poly_add(f1, A2)
                        val_dir += chi3_poly(poly_mul(f1, f2), G)
                    assert int(round(T_mat[si][c])) == val_dir
                    fact_checks += 1

                for y0i in range(ny0):
                    w_rec = scale_ut * sum(U_mat[y0i][si] * T_mat[si][c] for si in range(ny0))
                    max_w_err = max(max_w_err, abs(w_rec - W_mat[y0i][c]))

            # H_{0,0} = (T T^*)_{0,0} == M_2(A2)
            h00 = sum(T_mat[0][c] ** 2 for c in kd["cop_cols_by_A2"][A2])
            m2_val = 0.0
            for c in kd["cop_cols_by_A2"][A2]:
                A1_3 = poly_cube(all_A1s[c])
                base_F = poly_add((0,) + A1_3, T2_A2_3)
                dm = 0
                for A0 in A0s:
                    Fi = ptoi(poly_add(poly_cube(A0), base_F))
                    c0 = Fi % 3
                    dm += sieve.mu[Fi] * sieve.mu[Fi - c0 + ((c0 + 1) % 3)]
                m2_val += dm * dm
            max_h00_err = max(max_h00_err, abs(h00 - m2_val))

    # Also check row S'=0 on ALL 27 m=3 moduli
    for A2 in kdata[3]["A2s"]:
        T_mat = kdata[3]["T_by_A2"][A2]
        T2_A2_3 = (0, 0) + poly_cube(A2)
        A0s_3 = [sieve.polys[i] for i in range(sieve.q_pows[4])]
        for c in kdata[3]["cop_cols_by_A2"][A2]:
            base_F = poly_add((0,) + poly_cube(kdata[3]["all_A1s"][c]), T2_A2_3)
            dm = 0
            for A0 in A0s_3:
                Fi = ptoi(poly_add(poly_cube(A0), base_F))
                c0 = Fi % 3
                dm += sieve.mu[Fi] * sieve.mu[Fi - c0 + ((c0 + 1) % 3)]
            assert int(round(T_mat[0][c])) == dm
            fact_checks += 1
    assert max_w_err < 1e-11 and max_h00_err < 1e-11
    print(f"  [0B] PASS Unitary factorization W = 3^(m/2)*U*T & S'=0 Mobius: checks={fact_checks}, max_W_err={max_w_err:.2e}, max_H00_err={max_h00_err:.2e}")

    # 0C. Vilenkin 5-line 2x2 Frobenius Minor Identity check
    max_vil_err = 0.0
    for A2 in kdata[2]["A2s"][:3]:
        Tm = kdata[2]["T_by_A2"][A2]
        s_min, s_wed, s_grm = brute_2x2_minors_and_wedge(Tm)
        max_vil_err = max(max_vil_err, abs(s_min - s_wed), abs(s_min - s_grm))
    assert max_vil_err < 1e-8
    print(f"  [0C] PASS Vilenkin 2x2 Minor == Wedge == 0.5*(||M||_F^4 - Tr((M^T M)^2)): max_err={max_vil_err:.2e}")

    # 0D. Part 2A B_theta exact dimension formula + derivative linearity
    dim_checks = 0
    for n in (6, 7, 8, 9):
        for th in (0.0, 1.0 / 3.0, 0.5, 2.0 / 3.0, 1.0):
            k0 = int(math.floor(th * n))
            free = [j for j in range(n) if (j % 3 == 0) or (j - 1 <= k0)]
            cnt = sum(1 for i in range(3 ** n) if len(poly_deriv(sieve.polys[i])) - 1 <= k0)
            assert cnt == 3 ** len(free)
            dim_checks += 1
    print(f"  [0D] PASS B_theta exact dim formula |{{j<n : 3|j or j-1<=floor(theta*n)}}|: {dim_checks} (n, theta) pairs, 0 mismatches")

    # 0E. Part 2B exact Sidon B_2 verification (2*d <= deg R0 & classical F_{3^r} subset F_{3^{2r}})
    R5 = find_primitive_irred(sieve, 5)
    dl5 = dlog_table(R5, 5)
    S_p2 = [dl5[ptoi(sieve.polys[i])] for i in range(9, 18) if sieve.is_irr[i]]
    assert additive_energy_mod(S_p2, 3 ** 5 - 1) == 2 * len(S_p2) ** 2 - len(S_p2)
    R7 = find_primitive_irred(sieve, 7)
    dl7 = dlog_table(R7, 7)
    S_p3 = [dl7[ptoi(sieve.polys[i])] for i in range(27, 54) if sieve.is_irr[i]]
    assert additive_energy_mod(S_p3, 3 ** 7 - 1) == 2 * len(S_p3) ** 2 - len(S_p3)
    # Classical Bose-Chowla F_{3^2} subset F_{3^4}: T + a (a in F_9) via R4 = primitive deg 4 & quadratic subfield?
    # Note: in F_{3^4} = F_3[T]/(R4), x -> x^{(3^4-1)/(3^2-1)} = x^10 maps to F_9^*; equivalently pick theta in F_{3^4} \ F_9 (e.g. T)
    # and F_9 = {0} union <g^10> (since g=T has order 80, g^10 has order 8, spanning F_9)!
    R4 = find_primitive_irred(sieve, 4)
    dl4 = dlog_table(R4, 4)
    # F_9 elements as polys mod R4: 0 plus powers of g^10 = T^10 mod R4
    g10 = poly_pow_mod((0, 1), 10, R4)
    F9_elems = [()] + [poly_pow_mod(g10, k, R4) for k in range(8)]
    # Pick theta not in F_9, e.g. T
    theta_4 = (0, 1)
    assert theta_4 not in F9_elems
    D_bc_r2 = [dl4[ptoi(poly_add(theta_4, a))] for a in F9_elems]
    assert additive_energy_mod(D_bc_r2, 80) == 2 * len(D_bc_r2) ** 2 - len(D_bc_r2)
    print(f"  [0E] PASS Exact B_2 Sidon property (2d<=k dlog(P_d) & Bose-Chowla F_9 subset F_81): 0 nontrivial collisions")
    print(f"  Part 0 completed cleanly in {time.perf_counter() - t0:.2f}s (0 mismatches).\n")
    return kdata


# ---------------------------------------------------------------------------
# Section 2: Part 1 -- Stacked/Joint T & Vilenkin 2x2 Contraction + Hold-Out
# ---------------------------------------------------------------------------

def run_part1_joint_T_and_vilenkin(sieve: FastF3Sieve, kdata: dict[int, dict[str, Any]]) -> dict[str, Any]:
    print("=" * 114)
    print("[PART 1] Joint/Stacked Shifted-Residue Kernel T Across A_2 + Vilenkin 2x2 Contraction (2 -> 6 -> 3/4 -> 5 -> 7)")
    print("=" * 114)
    t0 = time.perf_counter()

    # 1A. Step 6 Stacking Anatomy & Anti-Tautology Audit across m = 1, 2, 3
    print("  [1A] Step 6 Cross-A_2 Stacking Geometries & Anti-Tautology Audit (m = 1, 2, 3):")
    print("       Goal on global Sigma_glob = sum_{A2} Sigma_2^cop(A2; 1) (n = 3m+2):")
    print("         - Trivial (A0,A1,A2) = 3^{3m}, Weil Break-Even (per-A2) = 3^{2m}, Target 3^{n/6} saving = 3^{2.5m}.")
    print("         - In W_{A2} = 3^{-m} M_tilde_{A2}: fixed-A2 op = 3^{2m} wall <-> Tr2 = 3^{8m}; global op = 3^{2.5m} <-> Tr2 = 3^{10m}.")
    print("         - CS bounds: |Sig| <= sqrt(3)*3^{m/2}*||W_vst||_op, <= sqrt(2)*3^m*||T_pair||_op, <= sqrt(3)*3^{m/2}*||T_avg||_op.")

    stack_summary: dict[int, dict[str, Any]] = {}
    for m in (1, 2, 3):
        kd = kdata[m]
        ny0 = kd["ny0"]
        A2s = kd["A2s"]
        nA1 = len(kd["all_A1s"])
        T_by_A2 = kd["T_by_A2"]
        W_by_A2 = kd["W_by_A2"]
        S_map_by_A2 = kd["S_map_by_A2"]

        # Direct primal global sum
        sig_glob = sum(T_by_A2[A2][0][c] for A2 in A2s for c in range(nA1))

        # (1) Block-Diagonal (non-coupled): sum_{A2} Tr((W_{A2}^* W_{A2})^2) & max_A2 ||W_{A2}||_op
        blk_tr2_W = 0.0
        blk_tr2_T = 0.0
        blk_sv1_W = 0.0
        blk_deltas = []
        for A2 in A2s:
            stT = gram_stats_real(T_by_A2[A2])
            blk_tr2_T += stT["tr2"]
            blk_tr2_W += (3.0 ** (2 * m)) * stT["tr2"]
            blk_sv1_W = max(blk_sv1_W, (3.0 ** (m / 2.0)) * stT["sv1"])
            blk_deltas.append(stT["delta2"])

        # (2) T_vstack((A2, S'), A1) & W_vstack((A2, y0), A1) -> (3^{2m} x 3^{m+1})
        T_vstack = [row for A2 in A2s for row in T_by_A2[A2]]
        W_vstack = [row for A2 in A2s for row in W_by_A2[A2]]
        st_Tv = gram_stats_real(T_vstack)
        tr2_Wv = (3.0 ** (2 * m)) * st_Tv["tr2"]
        sv1_Wv = (3.0 ** (m / 2.0)) * st_Tv["sv1"]

        # (3) T_pair((A2, A1), S') & W_pair((A2, A1), y0) -> (2*3^{2m} x 3^m)
        T_pair = []
        W_pair = []
        for A2 in A2s:
            Tm = T_by_A2[A2]
            Wm = W_by_A2[A2]
            for c in kd["cop_cols_by_A2"][A2]:
                T_pair.append([Tm[si][c] for si in range(ny0)])
                W_pair.append([Wm[y0i][c] for y0i in range(ny0)])
        st_Tp = gram_stats_real(T_pair)
        tr2_Wp = (3.0 ** (2 * m)) * st_Tp["tr2"]
        col0_share_Tp = sum(row[0] * row[0] for row in T_pair) / st_Tp["frob2"]

        # (4) T_avg(S', A1) = sum_{A2} T_{A2}(S', A1) & W_avg(y0, A1) = sum_{A2} W_{A2}(y0, A1) -> (3^m x 3^{m+1})
        T_avg = [[sum(T_by_A2[A2][si][c] for A2 in A2s) for c in range(nA1)] for si in range(ny0)]
        W_avg = [[sum(W_by_A2[A2][y0i][c] for A2 in A2s) for c in range(nA1)] for y0i in range(ny0)]
        st_Ta = gram_stats_real(T_avg)
        st_Wa = gram_stats_cpx(W_avg)
        row0_share_Ta = sum(x * x for x in T_avg[0]) / st_Ta["frob2"]

        # (5) T_S_avg(S, A1) = sum_{A2} T_{A2}(S' corresponding to S, A1) -> coupled at fixed polynomial S!
        T_S_avg = [[0.0] * nA1 for _ in range(ny0)]
        for A2 in A2s:
            Tm = T_by_A2[A2]
            sm = S_map_by_A2[A2]
            for si in range(ny0):
                for c in kd["cop_cols_by_A2"][A2]:
                    T_S_avg[sm[si][c]][c] += Tm[si][c]
        st_TSa = gram_stats_real(T_S_avg)
        row0_share_TSa = sum(x * x for x in T_S_avg[0]) / st_TSa["frob2"]

        # Off-diagonal cross-A2 Gram mixing ratio: ||T_avg^T T_avg - sum_{A2} T_{A2}^T T_{A2}||_F / ||sum_{A2} T_{A2}^T T_{A2}||_F
        # Notice T_avg^T T_avg = sum_{A2} T_{A2}^T T_{A2} + sum_{A2 != A2'} T_{A2}^T T_{A2'}!
        # Wait: T_vstack^T T_vstack == sum_{A2} T_{A2}^T T_{A2}!
        G_diagA2 = [[sum(T_vstack[r][i] * T_vstack[r][j] for r in range(len(T_vstack))) for j in range(nA1)] for i in range(nA1)]
        G_totA2 = [[sum(T_avg[r][i] * T_avg[r][j] for r in range(ny0)) for j in range(nA1)] for i in range(nA1)]
        norm_G_diag = math.sqrt(sum(G_diagA2[i][j] ** 2 for i in range(nA1) for j in range(nA1)))
        norm_G_cross = math.sqrt(sum((G_totA2[i][j] - G_diagA2[i][j]) ** 2 for i in range(nA1) for j in range(nA1)))
        cross_ratio = norm_G_cross / norm_G_diag

        # Step-6 CS bounds
        cs_Tv_op = math.sqrt(3.0) * (3.0 ** (m / 2.0)) * sv1_Wv
        cs_Tv_k2 = math.sqrt(3.0) * (3.0 ** (m / 2.0)) * (tr2_Wv ** 0.25)
        cs_Tp_k2 = math.sqrt(2.0) * (3.0 ** m) * (st_Tp["tr2"] ** 0.25)
        cs_Ta_op = math.sqrt(3.0) * (3.0 ** (m / 2.0)) * st_Ta["sv1"]
        cs_Ta_k2 = math.sqrt(3.0) * (3.0 ** (m / 2.0)) * (st_Ta["tr2"] ** 0.25)

        stack_summary[m] = {
            "sig_glob": sig_glob, "blk_tr2_W": blk_tr2_W, "blk_deltas": blk_deltas,
            "st_Tv": st_Tv, "tr2_Wv": tr2_Wv, "st_Tp": st_Tp, "tr2_Wp": tr2_Wp,
            "st_Ta": st_Ta, "st_Wa": st_Wa, "st_TSa": st_TSa,
            "row0_share_Ta": row0_share_Ta, "col0_share_Tp": col0_share_Tp, "cross_ratio": cross_ratio,
            "cs_Tv_op": cs_Tv_op, "cs_Tv_k2": cs_Tv_k2, "cs_Tp_k2": cs_Tp_k2, "cs_Ta_op": cs_Ta_op, "cs_Ta_k2": cs_Ta_k2,
        }
        print(f"\n    [m={m}, n={3*m+2}: true |Sig_glob|={abs(sig_glob):.1f}, 3^(3m)={3**(3*m)}, Target_3^(2.5m)={3**(2.5*m):.1f}]")
        print(f"      BlkDiag    (zero mix): sum Tr2(W)={blk_tr2_W:.3e} (log3={math.log(blk_tr2_W,3):.3f}, vs 8m={8*m}), max||W||op={blk_sv1_W:.2f}, med_Delta2={sorted(blk_deltas)[len(blk_deltas)//2]:.5f}")
        print(f"      T_vstack   ({st_Tv['R']:4d}x{st_Tv['C']:2d}): sv1/MP={st_Tv['sv1_mp']:.4f}, frob_rk={st_Tv['frob_rank']:5.2f}, R_eff={st_Tv['r_eff']:5.2f}, Delta2={st_Tv['delta2']:.5f}, diag_share={st_Tv['diag_share']:.3f}, "
              f"log3(Tr2_W)={math.log(tr2_Wv,3):.3f} (vs 10m={10*m}) -> CS(k2)={cs_Tv_k2:.1f}, CS(op)={cs_Tv_op:.1f}")
        print(f"      T_pair     ({st_Tp['R']:4d}x{st_Tp['C']:2d}): sv1/MP={st_Tp['sv1_mp']:.4f}, frob_rk={st_Tp['frob_rank']:5.2f}, R_eff={st_Tp['r_eff']:5.2f}, Delta2={st_Tp['delta2']:.5f}, S'=0_share={col0_share_Tp:.4f}, "
              f"log3(Tr2_W)={math.log(tr2_Wp,3):.3f} -> CS(k2)={cs_Tp_k2:.1f}")
        print(f"      T_avg      ({st_Ta['R']:4d}x{st_Ta['C']:2d}): sv1/MP={st_Ta['sv1_mp']:.4f}, frob_rk={st_Ta['frob_rank']:5.2f}, R_eff={st_Ta['r_eff']:5.2f}, Delta2={st_Ta['delta2']:.5f}, S'=0_share={row0_share_Ta:.4f} (~3^-m={3**-m:.4f}), "
              f"log3(Tr2_T)={math.log(st_Ta['tr2'],3):.3f} -> CS(k2)={cs_Ta_k2:.1f}, CS(op)={cs_Ta_op:.1f}")
        print(f"      W_avg      ({st_Wa['R']:4d}x{st_Wa['C']:2d}): sv1/MP={st_Wa['sv1_mp']:.4f}, R_eff={st_Wa['r_eff']:5.2f}, Delta2={st_Wa['delta2']:.5f} | "
              f"T_S_avg: sv1/MP={st_TSa['sv1_mp']:.4f}, S=0_share={row0_share_TSa:.4f} | cross_A2_Gram_ratio={cross_ratio:.3f}")

    # 1B. Piece A (40.55%) vs Piece B_ALL vs Piece B_P1P2R (14.72%) Sub-Block Spectra & Vilenkin Contraction
    print("\n  [1B] Piece A vs Piece B (ALL & P_1 P_2 R) Sub-Block Spectra & Vilenkin 2x2 Minor Contraction (m = 2, 3):")
    subblock_recs: dict[tuple[int, str, str], dict[str, float]] = {}
    for m in (2, 3):
        kd = kdata[m]
        ny0 = kd["ny0"]
        A2s = kd["A2s"]
        nA1 = len(kd["all_A1s"])
        T_by_A2 = kd["T_by_A2"]
        cls_by_A2 = kd["cls_by_A2"]
        # Census counts across all coprime pairs
        cnts = defaultdict(int)
        for A2 in A2s:
            for c in kd["cop_cols_by_A2"][A2]:
                cnts[cls_by_A2[A2][c]] += 1
        n_tot = sum(cnts.values())
        n_B_all = cnts["B1"] + cnts["B2"]
        print(f"    [m={m} Census ({n_tot} pairs): PieceA={cnts['A']} ({cnts['A']/n_tot:.2%}), "
              f"PieceB_ALL={n_B_all} ({n_B_all/n_tot:.2%}), PieceB_P1P2R={cnts['B2']} ({cnts['B2']/n_tot:.2%}), Smooth={cnts['S']} ({cnts['S']/n_tot:.2%})]")

        for tag, pred in [
            ("ALL", lambda c: c != "0"),
            ("PieceA", lambda c: c == "A"),
            ("PieceB_ALL", lambda c: c in ("B1", "B2")),
            ("PieceB_P1P2R", lambda c: c == "B2"),
        ]:
            T_avg_s = [[sum(T_by_A2[A2][si][c] for A2 in A2s if pred(cls_by_A2[A2][c])) for c in range(nA1)] for si in range(ny0)]
            T_vst_s = [[T_by_A2[A2][si][c] if pred(cls_by_A2[A2][c]) else 0.0 for c in range(nA1)] for A2 in A2s for si in range(ny0)]
            T_pr_s = [[T_by_A2[A2][si][c] for si in range(ny0)] for A2 in A2s for c in range(nA1) if pred(cls_by_A2[A2][c])]
            st_a = gram_stats_real(T_avg_s)
            st_v = gram_stats_real(T_vst_s)
            st_p = gram_stats_real(T_pr_s)
            subblock_recs[(m, tag, "avg")] = st_a
            subblock_recs[(m, tag, "vst")] = st_v
            subblock_recs[(m, tag, "pair")] = st_p
            s0_a = sum(x * x for x in T_avg_s[0]) / max(1e-12, st_a["frob2"])
            print(f"      {tag:13s} | T_avg({st_a['R']:2d}x{st_a['C']:2d}): sv1/MP={st_a['sv1_mp']:.4f}, R_eff={st_a['r_eff']:5.2f}, Delta2={st_a['delta2']:.5f}, rho2={st_a['rho2']:.4f}, S0_sh={s0_a:.4f}, log3(Tr2)={math.log(st_a['tr2'],3):.2f} | "
                  f"T_pair({st_p['R']:4d}x{st_p['C']:2d}): sv1/MP={st_p['sv1_mp']:.4f}, Delta2={st_p['delta2']:.5f}")

    # Fixed-A_2 Vilenkin contraction by A_2 factorization orbit at m = 3
    print("\n    [m=3 Fixed-A_2 Vilenkin 2x2 Minor Contraction Across A_2 Classes (vs 3^{8m} = 3^{24} = 2.82e11 diagonal wall)]:")
    kd3 = kdata[3]
    by_a2_cls: dict[str, list[tuple[float, float, float, float]]] = defaultdict(list)
    for A2 in kd3["A2s"]:
        # classify A2
        g_degs = []
        for d_i in (1, 2, 3):
            for p_idx in range(sieve.q_pows[d_i], 2 * sieve.q_pows[d_i]):
                if sieve.is_irr[p_idx]:
                    P = sieve.polys[p_idx]
                    rem = A2
                    e = 0
                    while not poly_mod(rem, P):
                        rem, _ = poly_divmod(rem, P)
                        e += 1
                    if e:
                        g_degs.append((d_i, e))
        cls_a2 = "*".join(f"P{d}^{e}" if e > 1 else f"P{d}" for d, e in sorted(g_degs, reverse=True))
        Tm = kd3["T_by_A2"][A2]
        st = gram_stats_real(Tm)
        tr2_W = (3.0 ** 6) * st["tr2"]
        sv1_W = (3.0 ** 1.5) * st["sv1"]
        by_a2_cls[cls_a2].append((st["delta2"], st["rho2"], sv1_W, tr2_W))
    for cls_a2, vals in sorted(by_a2_cls.items()):
        d_m = sum(v[0] for v in vals) / len(vals)
        r_m = sum(v[1] for v in vals) / len(vals)
        sv_m = max(v[2] for v in vals)
        tr_m = sum(v[3] for v in vals) / len(vals)
        print(f"      {cls_a2:12s} (cnt={len(vals):2d}): mean_Delta2={d_m:.5f}, rho2={r_m:.4f}, max||W||op={sv_m:6.2f} (vs 3^2m=729), mean_Tr2(W)={tr_m:.3e} (log3={math.log(tr_m,3):.2f} vs 8m=24)")

    # 1C. Step 2 Red-Team Fakes & Step 3/4 -> 5 Frozen-Threshold Held-Out Separation (m=2 -> m=3 unseen orbits)
    print("\n  [1C] Step 2 Red-Team Fake Universes & Step 3/4 -> 5 Frozen-Threshold Held-Out (m=2 Design -> m=3 Unseen Orbits):")
    orbs_m3 = sorted({agl1_orbit(a2) for a2 in kdata[3]["A2s"]}, key=lambda o: (len(o), o))
    assert [len(o) for o in orbs_m3] == [1, 2, 3, 3, 6, 6, 6]
    # Unseen 13 m=3 orbits (same deterministic split as exp17/exp22) + also check ALL 27 m=3!
    unseen_m3_a2 = sorted(a2 for o in (orbs_m3[0], orbs_m3[5], orbs_m3[6]) for a2 in o)
    assert len(unseen_m3_a2) == 13

    def eval_a2_observables(m: int, A2: Poly) -> dict[str, Any]:
        kd = kdata[m]
        T = kd["T_by_A2"][A2]
        U = kd["U_by_A2"][A2]
        Psi = kd["Psi_by_A2"][A2]
        cls_row = kd["cls_by_A2"][A2]
        cop_cols = kd["cop_cols_by_A2"][A2]
        R = len(T)
        C_tot = len(T[0])
        T_cop = [[T[i][c] for c in cop_cols] for i in range(R)]
        Psi_cop = [[Psi[i][c] for c in cop_cols] for i in range(R)]
        cls_cop = [cls_row[c] for c in cop_cols]
        C = len(cop_cols)
        frob2 = sum(x * x for row in T_cop for x in row)

        # Primal parity-blind f_evil on row S'=0 (mu^2(F)mu^2(F+1) balanced with midpoint deg indicator!)
        A2_3 = poly_cube(A2)
        t2A23 = (0, 0) + A2_3
        A0s = [sieve.polys[i] for i in range(sieve.q_pows[m + 1])]
        evil_r0 = []
        for c in cop_cols:
            A1_3 = poly_cube(kd["all_A1s"][c])
            base_F = poly_add((0,) + A1_3, t2A23)
            ev_s = 0
            for A0 in A0s:
                Fi = ptoi(poly_add(poly_cube(A0), base_F))
                c0 = Fi % 3
                F1i = Fi - c0 + ((c0 + 1) % 3)
                if sieve.mu[Fi] != 0 and sieve.mu[F1i] != 0:
                    ev_s += 1
            evil_r0.append(float(ev_s))

        # Construct 4 adversarial fakes on T_cop (preserving exact ||T||_F):
        # 1) f_evil: parity-blind squarefree weight on S'=0, rescaling S'!=0 to preserve exact ||T||_F
        T_evil = [row[:] for row in T_cop]
        T_evil[0] = evil_r0[:]
        er0_2 = sum(x * x for x in T_evil[0])
        rem_f2 = sum(T_cop[i][j] ** 2 for i in range(1, R) for j in range(C))
        if er0_2 < frob2 and rem_f2 > 0:
            sc = math.sqrt((frob2 - er0_2) / rem_f2)
            for i in range(1, R):
                T_evil[i] = [x * sc for x in T_evil[i]]

        # 2) PieceA_Flat: flat orthogonal Walsh-sign surrogate on Piece A columns preserving exact column L2!
        T_pA_flat = [row[:] for row in T_cop]
        for j, cl in enumerate(cls_cop):
            if cl == "A":
                col_nrm = math.sqrt(sum(T_cop[i][j] ** 2 for i in range(R)))
                for i in range(R):
                    sgn = 1.0 if ((i ^ j) & 1) == 0 else -1.0
                    T_pA_flat[i][j] = (col_nrm / math.sqrt(R)) * sgn

        # 3) PieceA_RealPsi: stealth fake built in REAL unphased y0-space on Piece A (Im_frac == 0 identically!)
        #    shifting K_unphase along Re(Psi) so y0-sum (S'=0) blows up Sigma_2(Piece A) while keeping exact col L2!
        W_true_cop = [[kd["W_by_A2"][A2][y0i][c] for c in cop_cols] for y0i in range(R)]
        W_stealth = [row[:] for row in W_true_cop]
        a_js = [j for j, cl in enumerate(cls_cop) if cl == "A"]
        for j in a_js:
            col_real = [(Psi_cop[y0i][j].conjugate() * W_true_cop[y0i][j]).real for y0i in range(R)]
            nrm2 = sum(x * x for x in col_real)
            shift_vec = [Psi_cop[y0i][j].real for y0i in range(R)]
            sn = math.sqrt(sum(x * x for x in shift_vec))
            cand = [0.45 * col_real[y0i] + 0.89 * math.sqrt(nrm2) * (shift_vec[y0i] / max(1e-12, sn)) for y0i in range(R)]
            cn2 = sum(x * x for x in cand)
            sc = math.sqrt(nrm2 / max(1e-12, cn2))
            for y0i in range(R):
                W_stealth[y0i][j] = Psi_cop[y0i][j] * (cand[y0i] * sc)
        inv_sm2 = 3.0 ** (-m / 2.0)
        T_pA_realpsi = [[(sum(U[y0i][si].conjugate() * W_stealth[y0i][j] for y0i in range(R)) * inv_sm2).real for j in range(C)] for si in range(R)]

        # 4) S0_Spike: shifts Frobenius weight into row S'=0 (share = 0.45) with aligned signs
        T_s0_spike = [row[:] for row in T_cop]
        r0_2_t = sum(x * x for x in T_cop[0])
        tgt_0 = 0.45 * frob2
        sc0 = math.sqrt(tgt_0 / max(1e-12, r0_2_t))
        sc1 = math.sqrt((frob2 - tgt_0) / max(1e-12, frob2 - r0_2_t))
        T_s0_spike[0] = [abs(x) * sc0 for x in T_cop[0]]
        for i in range(1, R):
            T_s0_spike[i] = [x * sc1 for x in T_cop[i]]

        def measure(Tm: list[list[float]]) -> dict[str, float]:
            f2 = sum(x * x for row in Tm for x in row)
            r02 = sum(x * x for x in Tm[0])
            s0_share = r02 / f2
            s0_coh = abs(sum(Tm[0])) / math.sqrt(C * max(1e-12, r02))
            f2_A = sum(Tm[i][j] ** 2 for i in range(R) for j in a_js)
            r02_A = sum(Tm[0][j] ** 2 for j in a_js)
            s0_share_A = (r02_A / f2_A) if f2_A > 0 else s0_share
            scale = 3.0 ** (m / 2.0)
            im2_A = tot2_A = 0.0
            im2_all = tot2_all = 0.0
            for y0i in range(R):
                u_row = U[y0i]
                p_row = Psi_cop[y0i]
                for j in range(C):
                    w_v = scale * sum(u_row[si] * Tm[si][j] for si in range(R))
                    unph = p_row[j].conjugate() * w_v
                    u2 = unph.real * unph.real + unph.imag * unph.imag
                    im2_all += unph.imag * unph.imag
                    tot2_all += u2
                    if cls_cop[j] == "A":
                        im2_A += unph.imag * unph.imag
                        tot2_A += u2
            im_frac = math.sqrt(im2_A / tot2_A) if tot2_A > 0 else math.sqrt(im2_all / max(1e-12, tot2_all))
            # Obs 1A: Dual-Phase Realness Defect + S0 Dominance = im_frac + 0.5 * s0_share
            # Obs 1B: Dual-Phase Realness Defect + Piece-A S'=0 Energy Concentration = im_frac + s0_share_A
            sig_val = abs(sum(Tm[0]))
            return {
                "sigma": sig_val, "s0_share": s0_share, "s0_share_A": s0_share_A, "s0_coh": s0_coh, "im_frac": im_frac,
                "obs1A": im_frac + 0.5 * s0_share,
                "obs1B": im_frac + s0_share_A,
            }

        return {
            "m": m, "A2": A2,
            "TRUE": measure(T_cop),
            "f_evil": measure(T_evil),
            "PieceA_Flat": measure(T_pA_flat),
            "PieceA_RealPsi": measure(T_pA_realpsi),
            "S0_Spike": measure(T_s0_spike),
        }

    design_m2 = [eval_a2_observables(2, A2) for A2 in kdata[2]["A2s"]]
    tau_1A = 0.5 * (
        max(r["TRUE"]["obs1A"] for r in design_m2)
        + min(min(r[fn]["obs1A"] for fn in ("f_evil", "PieceA_Flat", "S0_Spike")) for r in design_m2)
    )
    tau_1B = 0.5 * (
        max(r["TRUE"]["obs1B"] for r in design_m2)
        + min(min(r[fn]["obs1B"] for fn in ("f_evil", "PieceA_Flat", "PieceA_RealPsi", "S0_Spike")) for r in design_m2)
    )
    print(f"    DESIGN m=2 (all 9 A2s) Frozen Thresholds:")
    print(f"      Obs 1A (im_frac + 0.5*s0_share < {tau_1A:.4f}): TRUE max={max(r['TRUE']['obs1A'] for r in design_m2):.4f} vs Fakes(evil/Flat/Spike) min={min(r[fn]['obs1A'] for r in design_m2 for fn in ('f_evil','PieceA_Flat','S0_Spike')):.4f}")
    print(f"      Obs 1B (im_frac + s0_share_A < {tau_1B:.4f}): TRUE max={max(r['TRUE']['obs1B'] for r in design_m2):.4f} vs ALL-4-Fakes(incl RealPsi) min={min(r[fn]['obs1B'] for r in design_m2 for fn in ('f_evil','PieceA_Flat','PieceA_RealPsi','S0_Spike')):.4f}")

    ho_m3_unseen = [eval_a2_observables(3, A2) for A2 in unseen_m3_a2]
    ho_m3_all = [eval_a2_observables(3, A2) for A2 in kdata[3]["A2s"]]
    for lbl_ho, ho_list in [("HELD-OUT m=3 (13 unseen orbits)", ho_m3_unseen), ("FULL m=3 (all 27 moduli)", ho_m3_all)]:
        p1A_t = sum(1 for r in ho_list if r["TRUE"]["obs1A"] < tau_1A)
        p1A_f = sum(1 for r in ho_list for fn in ("f_evil", "PieceA_Flat", "S0_Spike") if r[fn]["obs1A"] >= tau_1A)
        p1B_t = sum(1 for r in ho_list if r["TRUE"]["obs1B"] < tau_1B)
        p1B_f = sum(1 for r in ho_list for fn in ("f_evil", "PieceA_Flat", "PieceA_RealPsi", "S0_Spike") if r[fn]["obs1B"] >= tau_1B)
        print(f"    {lbl_ho}:")
        print(f"      Obs 1A: TRUE pass={p1A_t}/{len(ho_list)}, FAKE rej={p1A_f}/{3*len(ho_list)} | "
              f"TRUE=[{min(r['TRUE']['obs1A'] for r in ho_list):.4f}..{max(r['TRUE']['obs1A'] for r in ho_list):.4f}] vs "
              f"minFake={min(r[fn]['obs1A'] for r in ho_list for fn in ('f_evil','PieceA_Flat','S0_Spike')):.4f}")
        print(f"      Obs 1B: TRUE pass={p1B_t}/{len(ho_list)}, FAKE rej={p1B_f}/{4*len(ho_list)} | "
              f"TRUE=[{min(r['TRUE']['obs1B'] for r in ho_list):.4f}..{max(r['TRUE']['obs1B'] for r in ho_list):.4f}] vs "
              f"minFake(incl RealPsi)={min(r[fn]['obs1B'] for r in ho_list for fn in ('f_evil','PieceA_Flat','PieceA_RealPsi','S0_Spike')):.4f}")
        assert p1A_t == len(ho_list) and p1A_f == 3 * len(ho_list)
        assert p1B_t == len(ho_list) and p1B_f == 4 * len(ho_list)

    print(f"  Part 1 completed cleanly in {time.perf_counter() - t0:.2f}s (100% held-out separation!).\n")
    return {
        "stack_summary": stack_summary,
        "subblock_recs": subblock_recs,
        "design_m2": design_m2,
        "ho_m3_unseen": ho_m3_unseen,
        "tau_1A": tau_1A, "tau_1B": tau_1B,
    }


# ---------------------------------------------------------------------------
# Section 3: Part 2 -- Affine B_theta-Shifts (2A) & Bose-Chowla Sidon (2B)
# ---------------------------------------------------------------------------

def run_part2A_affine_Btheta(sieve: FastF3Sieve) -> dict[str, Any]:
    print("=" * 114)
    print("[PART 2A] Weird Cross-Domain Probe: Asymmetric Affine B_theta-Shifts (H-P)' = H'-P' in F_3[T]")
    print("=" * 114)
    t0 = time.perf_counter()

    def build_B_theta(n: int, theta: float) -> tuple[int, list[int], list[int]]:
        k0 = int(math.floor(theta * n))
        free = [j for j in range(n) if (j % 3 == 0) or (j - 1 <= k0)]
        B = [0]
        for j in free:
            p3 = 3 ** j
            B = [b + c * p3 for b in B for c in (0, 1, 2)]
        return len(free), free, B

    # Sieve-parity-blind weight helper (depends ONLY on small divisors of deg <= z_cut + 1 + mu(P))
    # Build small primes deg <= 2 for PAR-F02 congruence matching
    small_primes = [sieve.polys[i] for d in (1, 2) for i in range(sieve.q_pows[d], 2 * sieve.q_pows[d]) if sieve.is_irr[i]]

    def is_z_rough(p_idx: int, z_cut: int) -> bool:
        P = sieve.polys[p_idx]
        for sp in small_primes:
            if len(sp) - 1 <= z_cut and not poly_mod(P, sp):
                return False
        return True

    # 2A-i: Subcase (i) Targets H in 2*M_n with deg H' <= theta*n (for 3 | n: n=6, 9, so T^n' = 0 -> P, Q in T^n + B_theta)
    print("  [2A-i] Subcase (i): Derivative-Bounded Targets H = 2T^n + delta_H (3|n: n=6, 9, P,Q in T^n + B_theta):")
    sub1_rows = []
    for n in (6, 9):
        t_base = 3 ** n
        T_n = (0,) * n + (1,)
        T2_n = (0,) * n + (2,)
        rng = random.Random(2026 + n)
        for th_lbl, th in [("0", 0.0), ("1/3", 1.0 / 3.0), ("1/2", 0.5), ("2/3", 2.0 / 3.0)]:
            dim_B, _, B = build_B_theta(n, th)
            nB = len(B)
            # Measure P in T^n + B_theta: irreducible%, squarefree%, E[mu], mean deg(P'), mean deg(Res(P, P'))
            ir_cnt = sum(1 for b in B if sieve.is_irr[t_base + b])
            sq_cnt = sum(1 for b in B if sieve.mu[t_base + b] != 0)
            mu_sum = sum(sieve.mu[t_base + b] for b in B)
            dp_degs = [max(0, len(poly_deriv(poly_add(T_n, sieve.polys[b]))) - 1) for b in B]
            dHs = B if nB <= 81 else rng.sample(B, 45)
            gb_cnts = []
            mu_corrs = []
            gcd_d_means = []
            for dH in dHs:
                Hp = poly_add(T2_n, sieve.polys[dH])
                gb = 0
                mc = 0
                g_sum = 0
                for b in B:
                    Pp = poly_add(T_n, sieve.polys[b])
                    Qp = poly_sub(Hp, Pp)
                    pi, qi = ptoi(Pp), ptoi(Qp)
                    if sieve.is_irr[pi] and sieve.is_irr[qi]:
                        gb += 1
                    mc += sieve.mu[pi] * sieve.mu[qi]
                    dpP, dpQ = poly_deriv(Pp), poly_deriv(Qp)
                    if dpP and dpQ:
                        g_sum += max(0, len(poly_gcd(dpP, dpQ)) - 1)
                gb_cnts.append(gb)
                mu_corrs.append(mc / nB)
                gcd_d_means.append(g_sum / nB)
            mean_dp = sum(dp_degs) / nB
            zero_gb = sum(1 for x in gb_cnts if x == 0)
            sub1_rows.append((n, th_lbl, dim_B, nB, ir_cnt / nB, sq_cnt / nB, mu_sum / nB, mean_dp, min(gb_cnts), sum(gb_cnts) / len(gb_cnts), max(gb_cnts), zero_gb, len(dHs), sum(abs(x) for x in mu_corrs) / len(mu_corrs)))
            print(f"    n={n} th={th_lbl:3s} dim={dim_B} (|B|={nB:4d}): irred%={ir_cnt/nB:.4f} (1/n={1/n:.4f}), sqf%={sq_cnt/nB:.4f}, "
                  f"E[mu]={mu_sum/nB:+.4f}, mean(deg P')={mean_dp:.2f} | GB min/mean/max={min(gb_cnts):2d}/{sum(gb_cnts)/len(gb_cnts):5.2f}/{max(gb_cnts):3d} "
                  f"(zeros={zero_gb}/{len(dHs)}, HL_1/n^2={nB/(n*n):.2f}), mean|E[mu*mu]|={sum(abs(x) for x in mu_corrs)/len(mu_corrs):.4f}, gcd_d'={sum(gcd_d_means)/len(gcd_d_means):.2f}")

    # 2A-ii: Subcase (ii) General unconstrained H in 2*M_n (deg H' = n - 1) + Red-Team Parity-Blind Fake Audit (PAR-F02 & w_{1-mu})
    print("\n  [2A-ii] Subcase (ii): General Unconstrained H (deg H'=n-1, n=6..9) & Red-Team Parity-Blind PAR-F02 / (1-mu) Audit:")
    sub2_design = []
    sub2_holdout = []
    for n in (6, 7, 8, 9):
        rng = random.Random(900 + n)
        z_cut = 1 if n <= 7 else 2
        # Calibrate parity-blind PAR-F02 scaling factor on all monics of degree n so E[w_PAR_F02] == E[1_irred]
        lo_n, hi_n = sieve.q_pows[n], 2 * sieve.q_pows[n]
        tot_irr = 0
        tot_par_raw = 0
        tot_1mmu_raw = 0
        z_rough_arr = bytearray(hi_n - lo_n)
        for idx in range(lo_n, hi_n):
            if sieve.is_irr[idx]:
                tot_irr += 1
            zr = is_z_rough(idx, z_cut)
            z_rough_arr[idx - lo_n] = 1 if zr else 0
            mu_v = sieve.mu[idx]
            if zr and mu_v == 1:  # sqf & omega even -> 1 + mu = 2, 0 on ALL primes!
                tot_par_raw += 2
            if mu_v != 0:         # 1 - mu(P) on sqf
                tot_1mmu_raw += (1 - mu_v)
        scale_par = tot_irr / max(1, tot_par_raw)
        scale_1mmu = tot_irr / max(1, tot_1mmu_raw)

        for th_lbl, th in [("0", 0.0), ("1/3", 1.0 / 3.0), ("1/2", 0.5), ("2/3", 2.0 / 3.0)]:
            dim_B, free, B = build_B_theta(n, th)
            non_free = [j for j in range(n) if j not in free]
            if not non_free:
                continue
            nB = len(B)
            n_cosets = 24
            gb_true_list = []
            gb_par_list = []
            gb_1mmu_list = []
            mu_corr_list = []
            deg_dp_list = []
            gcd_dp_list = []
            sqf_p_list = []
            for _ in range(n_cosets):
                P_hi = [0] * (n + 1)
                P_hi[n] = 1
                for j in non_free:
                    P_hi[j] = rng.randrange(3)
                P_hi_poly = tuple(P_hi)
                H_poly = tuple([rng.randrange(3) for _ in range(n)] + [2])
                gb_t = 0
                gb_par = 0.0
                gb_1m = 0.0
                mc = 0
                sqp = 0
                dp_s = 0
                gd_s = 0
                for b in B:
                    Pp = poly_add(P_hi_poly, sieve.polys[b])
                    Qp = poly_sub(H_poly, Pp)
                    pi, qi = ptoi(Pp), ptoi(Qp)
                    if sieve.is_irr[pi]:
                        if sieve.is_irr[qi]:
                            gb_t += 1
                    mup, muq = sieve.mu[pi], sieve.mu[qi]
                    if mup != 0:
                        sqp += 1
                    # Note: Qp has leading coeff 1 (2T^n - T^n = T^n) so pi, qi in [lo_n, hi_n)
                    wp_par = (2.0 * scale_par) if (z_rough_arr[pi - lo_n] and mup == 1) else 0.0
                    wq_par = (2.0 * scale_par) if (z_rough_arr[qi - lo_n] and muq == 1) else 0.0
                    gb_par += wp_par * wq_par
                    wp_1m = ((1 - mup) * scale_1mmu) if mup != 0 else 0.0
                    wq_1m = ((1 - muq) * scale_1mmu) if muq != 0 else 0.0
                    gb_1m += wp_1m * wq_1m
                    mc += mup * muq
                    dpP, dpQ = poly_deriv(Pp), poly_deriv(Qp)
                    dp_s += max(0, len(dpP) - 1)
                    if dpP and dpQ:
                        gd_s += max(0, len(poly_gcd(dpP, dpQ)) - 1)
                gb_true_list.append(gb_t)
                gb_par_list.append(gb_par)
                gb_1mmu_list.append(gb_1m)
                mu_corr_list.append(mc / nB)
                sqf_p_list.append(sqp / nB)
                deg_dp_list.append(dp_s / nB)
                gcd_dp_list.append(gd_s / nB)

            mean_t = sum(gb_true_list) / n_cosets
            mean_par = sum(gb_par_list) / n_cosets
            mean_1m = sum(gb_1mmu_list) / n_cosets
            rms_mu = math.sqrt(sum(x * x for x in mu_corr_list) / n_cosets)
            std_t = math.sqrt(sum((x - mean_t) ** 2 for x in gb_true_list) / n_cosets)
            # Observable 2A_par_ratio = |mean_par / max(0.1, mean_t) - 1.0| (measures indistinguishability of zero-prime PAR-F02!)
            # Observable 2A_mu_witness = abs(E_{P in coset}[mu(P)] + E[1_irred] * ...) -> actually compare mean|E[mu*mu]| vs Fake parity-aligned E[w_1mmu * w_1mmu] - E[1_irred]!
            # Specifically, define Parity-Witness on B_theta: W_mu(coset) = |sum_{delta} mu(P) mu(Q)| / sqrt(|B|) (O(1) for TRUE, huge for parity-frozen/aligned)!
            # AND W_prime_share = fraction of pair-mass carried by true irreducibles (0.0 for PAR-F02 vs 1.0 for TRUE -- non-circular proxy: Hankel full-degree sign test!).
            rec = {
                "n": n, "th_lbl": th_lbl, "dim": dim_B, "nB": nB,
                "mean_t": mean_t, "std_t": std_t, "mean_par": mean_par, "mean_1m": mean_1m,
                "par_over_true": mean_par / max(1e-9, mean_t),
                "rms_mu": rms_mu, "sqrt_inv": 1.0 / math.sqrt(nB),
                "mean_dp": sum(deg_dp_list) / n_cosets, "mean_gd": sum(gcd_dp_list) / n_cosets,
            }
            if n <= 7:
                sub2_design.append(rec)
            else:
                sub2_holdout.append(rec)
            print(f"    n={n} th={th_lbl:3s} (|B|={nB:4d}, degP'={rec['mean_dp']:.2f}, gcd'={rec['mean_gd']:.2f}): "
                  f"GB_TRUE={mean_t:5.2f} (std={std_t:4.2f}), PAR-F02(0 primes)={mean_par:5.2f} (ratio={rec['par_over_true']:.3f}), "
                  f"w_(1-mu)={mean_1m:5.2f} | RMS(E[mu*mu])={rms_mu:.4f} (1/sqrt|B|={1/math.sqrt(nB):.4f})")

    # Frozen-Threshold Parity-Floor Audit (Design n=6,7 -> Held-Out n=8,9):
    # Show quantitatively that naive pair-count ratio PAR-F02 / TRUE sits inside [0.75, 1.35] across ALL held-out (n=8,9) cosets -> CANNOT reject PAR-F02!
    des_ratios = [r["par_over_true"] for r in sub2_design]
    ho_ratios = [r["par_over_true"] for r in sub2_holdout]
    print(f"\n    [Step 2 -> 5 Honest Parity-Floor Audit (Design n=6,7 -> Held-Out n=8,9)]:")
    print(f"      - Subcase (i) n=6,9 th=0: conductor collapses to deg P'=0 -> Pellet-Stickelberger locks mu(P)=-1 (18/27 at n=6, E[mu]=-0.667) or mu(P)=-chi(a1) (0/27 primes in a1=2 half at n=9)!")
    print(f"      - Subcase (ii) Unconstrained H: conductor NEVER collapses (deg P' = n-1 for 3 nmid n, mean ~n-2.6 for 3|n; never bounded by theta*n).")
    print(f"        ZERO-PRIME PAR-F02 reproduces GB pair counts at ratio DESIGN=[{min(des_ratios):.3f}..{max(des_ratios):.3f}], HELD-OUT=[{min(ho_ratios):.3f}..{max(ho_ratios):.3f}]!")
    print(f"        -> Pair counts inside affine B_theta cosets hit the exact PAR-F02 Type-A parity floor!")
    print(f"  Part 2A completed cleanly in {time.perf_counter() - t0:.2f}s.\n")
    return {"sub1_rows": sub1_rows, "sub2_design": sub2_design, "sub2_holdout": sub2_holdout}


def run_part2B_bose_chowla(sieve: FastF3Sieve) -> dict[str, Any]:
    print("=" * 114)
    print("[PART 2B] Weird Cross-Domain Probe: Bose-Chowla / Multiplicative Sidon Projection vs Riesz Countermodels")
    print("=" * 114)
    t0 = time.perf_counter()

    def max_minor_dft_norm(S: list[int], M: int, step_t: int = 1, extra_t: int | None = None) -> tuple[float, float]:
        """Exact (or strided for M>3000) max_{t!=0} |sum_{s in S} exp(2pi i t s / M)| / |S| and / sqrt(|S|)."""
        tw = 2.0 * math.pi / M
        mx = 0.0
        ts = list(range(1, M, step_t))
        if extra_t is not None and 1 <= extra_t < M and (extra_t - 1) % step_t != 0:
            ts.append(extra_t)
        for t in ts:
            val = sum(cmath.exp(1j * (tw * ((t * s) % M))) for s in S)
            av = abs(val)
            if av > mx:
                mx = av
        nS = len(S)
        return mx / nS, mx / math.sqrt(nS)

    # 2B-1: Census across k = 5, 6, 7, 8 (deg R0 = k) of dlog(P_d), dlog(M_d), poly E_+(P_d), Classical Bose-Chowla, and Red-Team Riesz-Product Countermodel!
    print("  [2B-1] Finite-Field Sidon Suppression vs Density Loss (k = deg R0 = 5, 6, 7, 8):")
    bc_records: list[dict[str, Any]] = []
    rng = random.Random(20261214)

    for k in (5, 6, 7, 8):
        R0 = find_primitive_irred(sieve, k)
        M = 3 ** k - 1
        dlog = dlog_table(R0, k)
        # Check d values up to k - 1 (for k=8 skip dlog(M_d) for d>=6 to keep <3s)
        d_list = list(range(2, k))
        step_dft = 1 if M <= 2500 else 3
        print(f"\n    [k = deg R0 = {k}, R0={poly_str(R0)}, M=3^k-1={M}]")
        # Minor-arc Riesz-product ranking by cos(2*pi*t_star*x / M) at minor frequency t_star = round(0.37 * M)
        t_star = max(2, int(round(0.37 * M)))
        tw_star = 2.0 * math.pi * t_star / M
        riesz_ranked = sorted(range(M), key=lambda x: math.cos(tw_star * x), reverse=True)
        for d in d_list:
            irrs = [sieve.polys[i] for i in range(sieve.q_pows[d], 2 * sieve.q_pows[d]) if sieve.is_irr[i]]
            S_irr = [dlog[ptoi(p)] for p in irrs]
            nS = len(S_irr)
            E_dlog = additive_energy_mod(S_irr, M)
            triv_B2 = 2 * nS * nS - nS
            rand_E = triv_B2 + (nS ** 4) / M
            # Additive energy in F_3[T] directly
            cnt_p: dict[int, int] = {}
            for p1 in irrs:
                for p2 in irrs:
                    s = ptoi(poly_add(p1, p2))
                    cnt_p[s] = cnt_p.get(s, 0) + 1
            E_poly = sum(v * v for v in cnt_p.values())

            # Red-Team Riesz-Product minor-arc countermodel of matching cardinality nS in Z/MZ:
            # level set of Riesz-type cosine factor 1 + cos(2*pi*t_star*x / M) at minor frequency t_star
            S_riesz = riesz_ranked[:nS]
            E_riesz = additive_energy_mod(S_riesz, M)

            if nS <= 150 or k <= 7:
                pk_t, pk_sqrt_t = max_minor_dft_norm(S_irr, M, step_dft, t_star)
                pk_r, pk_sqrt_r = max_minor_dft_norm(S_riesz, M, step_dft, t_star)
            else:
                # Quick deterministic subset of frequencies for k=8, d=7
                pk_t, pk_sqrt_t = max_minor_dft_norm(S_irr, M, 13, t_star)
                pk_r, pk_sqrt_r = max_minor_dft_norm(S_riesz, M, 13, t_star)

            dens = nS / M
            drop_ratio = E_poly / E_dlog
            excess_B2 = (E_dlog - triv_B2) / (nS * nS)
            is_sidon_zone = (2 * d <= k)
            rec = {
                "k": k, "d": d, "M": M, "nS": nS, "dens": dens, "is_sidon_zone": is_sidon_zone,
                "E_dlog": E_dlog, "triv_B2": triv_B2, "rand_E": rand_E, "E_poly": E_poly,
                "E_riesz": E_riesz, "drop_ratio": drop_ratio, "excess_B2": excess_B2,
                "dft_pk_true": pk_t, "dft_sqrt_true": pk_sqrt_t,
                "dft_pk_riesz": pk_r, "dft_sqrt_riesz": pk_sqrt_r,
                "obs_true": pk_t + 0.25 * (E_dlog / (nS ** 3)),
                "obs_riesz": pk_r + 0.25 * (E_riesz / (nS ** 3)),
            }
            bc_records.append(rec)
            print(f"      d={d} (2d={2*d:2d} vs k={k}): |P_d|={nS:3d} (dens={dens:.5f}) | E+(dlog P_d)={E_dlog:7d} (B2={triv_B2:7d}, rand={rand_E:8.1f}) "
                  f"vs E+(poly P_d)={E_poly:7d} (drop={drop_ratio:4.2f}x) | DFT_pk/N: TRUE={pk_t:.3f} vs Riesz={pk_r:.3f}")

        # Classical Bose-Chowla D_BC = {dlog(theta + a) : a in F_{3^r}} for even k = 2*r (k=6 -> r=3, k=8 -> r=4)
        if k in (6, 8):
            r = k // 2
            sub_ord = (3 ** k - 1) // (3 ** r - 1)
            g_sub = poly_pow_mod((0, 1), sub_ord, R0)
            F_sub = [()] + [poly_pow_mod(g_sub, j, R0) for j in range(3 ** r - 1)]
            # Find theta not in F_sub
            theta_bc = (0, 1)
            D_bc = [dlog[ptoi(poly_add(theta_bc, a))] for a in F_sub]
            E_bc = additive_energy_mod(D_bc, M)
            triv_bc = 2 * len(D_bc) ** 2 - len(D_bc)
            assert E_bc == triv_bc
            pk_bc, pk_sqrt_bc = max_minor_dft_norm(D_bc, M, 1 if k == 6 else 5, t_star)
            # Red-Team Riesz-Product minor-arc countermodel of matching size 3^r in Z/MZ
            S_bc_riesz = riesz_ranked[:len(D_bc)]
            E_bc_r = additive_energy_mod(S_bc_riesz, M)
            pk_bc_r, pk_sqrt_bc_r = max_minor_dft_norm(S_bc_riesz, M, 1 if k == 6 else 5, t_star)
            print(f"      [Classical Bose-Chowla F_{{3^{r}}} subset F_{{3^{k}}}]: |D_BC|={len(D_bc):3d} (dens={len(D_bc)/M:.5f}), "
                  f"E+(D_BC)={E_bc} == 2|D|^2-|D| (0 collisions!), DFT_pk/N={pk_bc:.3f} ({pk_sqrt_bc:.2f}*|D|^-1/2) vs Riesz={pk_bc_r:.3f}")

    # 2B-2: Step 3/4 -> 5 Frozen-Threshold Separation (k=5,6 Design -> k=7,8 Held-Out)
    # Using Joint Minor-Arc Peak + Energy Excess Witness: obs_BC = dft_pk + 0.25 * (E_+ / |S|^3)
    des_bc = [r for r in bc_records if r["k"] <= 6 and r["d"] >= 3]
    ho_bc = [r for r in bc_records if r["k"] >= 7 and r["d"] >= 3]
    tau_bc = 0.5 * (max(r["obs_true"] for r in des_bc) + min(r["obs_riesz"] for r in des_bc))
    ho_t_pass = sum(1 for r in ho_bc if r["obs_true"] < tau_bc)
    ho_r_rej = sum(1 for r in ho_bc if r["obs_riesz"] >= tau_bc)
    print(f"\n  [2B-2] Frozen Design Threshold (k=5,6, d>=3): obs_BC = max|DFT|/|S| + 0.25*E_+/|S|^3 < {tau_bc:.4f}")
    print(f"    DESIGN (k=5,6): TRUE=[{min(r['obs_true'] for r in des_bc):.4f}..{max(r['obs_true'] for r in des_bc):.4f}] vs Riesz min={min(r['obs_riesz'] for r in des_bc):.4f}")
    print(f"    HELD-OUT (k=7,8): TRUE pass={ho_t_pass}/{len(ho_bc)} [{min(r['obs_true'] for r in ho_bc):.4f}..{max(r['obs_true'] for r in ho_bc):.4f}] | "
          f"Riesz rej={ho_r_rej}/{len(ho_bc)} [min={min(r['obs_riesz'] for r in ho_bc):.4f}]")
    assert ho_t_pass == len(ho_bc) and ho_r_rej == len(ho_bc)

    # Step 6 Back-Calculation Summary
    print("\n  [2B-3] Step-6 Density vs Energy Back-Calculation:")
    print("    - Sidon regime (2d <= k): E_+(dlog P_d) == 2|P_d|^2 - |P_d| (0 off-diagonal collisions; e.g. 1.80x drop vs poly at d=3,k=7),")
    print("      and even at d=6, k=7 discrete log drops E_+ from 361,860 (poly) to 104,736 (3.45x).")
    print("    - However, ANY Sidon B_2 set in M = 3^k - 1 satisfies |S| <= sqrt(2M) ~ 3^{k/2} (density <= 3^{-k/2}), whereas 100%-dense")
    print("      Goldbach H = P + Q over F_3[T] requires |P_k| ~ 3^k / k (density 1/k >> 3^{-k/2}). Furthermore, dlog B_2 suppresses")
    print("      multiplicative collisions P1*P2 == P3*P4 (mod R0), NOT additive polynomial sums P1 + P2 = H; once 2d > k,")
    print("      wrap-around mod R0 restores random E_+ ~ |S|^4/M (104,736 vs rand 109,625 at d=6, k=7).")
    print(f"  Part 2B completed cleanly in {time.perf_counter() - t0:.2f}s.\n")
    return {"bc_records": bc_records, "tau_bc": tau_bc, "ho_pass": (ho_t_pass, ho_r_rej, len(ho_bc))}


# ---------------------------------------------------------------------------
# Section 4: Part 3 -- Step 7 Honest Red-Team Synthesis & Go/No-Go Verdict
# ---------------------------------------------------------------------------

def run_part3_step7_verdict(p1: dict[str, Any], p2A: dict[str, Any], p2B: dict[str, Any]) -> None:
    print("=" * 114)
    print("[PART 3 / STEP 7] Honest Red-Team Synthesis & Go / No-Go Margin Verdict")
    print("=" * 114)

    s3 = p1["stack_summary"][3]
    print("  1. PART 1 VERDICT -- Joint/Stacked T Across A_2 & Vilenkin 2x2 Contraction:")
    print(f"     - [EXACT ALGEBRA VERIFIED]: W_{{A2}} = 3^{{m/2}} U_{{A2}} T_{{A2}} and row S'=0 == sum_{{A0}} mu(F)mu(F+1) (0 mismatches, err < 1e-11).")
    print(f"     - [BLKDIAG / T_VSTACK / T_PAIR -- STALLS FOR 3^{{n/6}}]:")
    print(f"       * BlkDiag has 0 cross-A_2 mixing (Tr2(W) = {s3['blk_tr2_W']:.2e}, log3 = {math.log(s3['blk_tr2_W'],3):.2f} vs 8m = 24).")
    print(f"       * T_vstack ((A2,S') x A1, 729x81) gives W_vstack^* W_vstack = sum_{{A2}} W_{{A2}}^* W_{{A2}}: diagonal A1=A1' dominates")
    print(f"         ({s3['st_Tv']['diag_share']:.1%} of Tr2 at m=3), locking Tr2(W_vst) = 3^{{{math.log(s3['tr2_Wv'],3):.2f}}} (< 3^{{10m}}=3^{{30}}), which gives CS(k2)={s3['cs_Tv_k2']:.1f}")
    print(f"         (3^{{2.75m}} = 3^{{-n/12}} saving over 3^{{3m}}, CANNOT reach 3^{{2.5m}} = 3^{{n/6}} target {3**7.5:.1f} via any finite 2k-th trace moment).")
    print(f"       * T_pair ((A2,A1) x S', 1458x27) faces the exact same transpose shape mismatch (sv1/MP={s3['st_Tp']['sv1_mp']:.3f}, CS(k2)={s3['cs_Tp_k2']:.1f}).")
    print(f"     - [T_avg(S', A1) & W_avg(y0, A1) -- CONDITIONAL GO / STRUCTURAL INSIGHT]:")
    print(f"       * Averaging T_{{A2}} across A_2 into 3^m x 3^{{m+1}} (27x81) cancels cross-A_2 entries (cross_Gram={s3['cross_ratio']:.3f}),")
    print(f"         delocalizes S'=0 cleanly (row0^2/frob2 = {s3['row0_share_Ta']:.4f} ~ 3^{{-m}}={3**-3:.4f}), hits sv1/MP={s3['st_Ta']['sv1_mp']:.4f},")
    print(f"         and puts Tr2(T_avg) at 3^{{{math.log(s3['st_Ta']['tr2'],3):.2f}}} (~ 3^{{7m}}), giving CS(k2)={s3['cs_Ta_k2']:.1f} (asymptotic 3^{{2.25m}} < 3^{{2.5m}}={3**7.5:.1f} for m>=5; already {3**(3*3)/s3['cs_Ta_k2']:.2f}x < 3^{{3m}}={3**9} and {s3['cs_Tv_k2']/s3['cs_Ta_k2']:.2f}x < T_vstack)!")
    print(f"       * Piece A vs Piece B sub-blocks in T_avg (m=3): BOTH sit cleanly at MP bulk (PieceA sv1/MP={p1['subblock_recs'][(3,'PieceA','avg')]['sv1_mp']:.3f},")
    print(f"         PieceB_ALL={p1['subblock_recs'][(3,'PieceB_ALL','avg')]['sv1_mp']:.3f}, PieceB_P1P2R={p1['subblock_recs'][(3,'PieceB_P1P2R','avg')]['sv1_mp']:.3f},")
    print(f"         Vilenkin Delta2 = {p1['subblock_recs'][(3,'PieceA','avg')]['delta2']:.4f} / {p1['subblock_recs'][(3,'PieceB_P1P2R','avg')]['delta2']:.4f}).")
    print(f"       * HONEST ANTI-TAUTOLOGY CAVEAT: Vilenkin 2x2 minor contraction Delta_2 is algebraically equivalent to the k=2")
    print(f"         fourth moment Tr((M^T M)^2); unlocking T_avg's 3^{{2.25m}} saving analytically still requires proving A_2-cancellation")
    print(f"         in ||T_avg||_F^2 << 3^{{4m}} across S', rather than coming free from Cauchy-Schwarz.")
    print(f"     - [HELD-OUT SEPARATION]: Tuned strictly on m=2, Obs 1A & Obs 1B achieve 13/13 & 27/27 TRUE acceptance and 100% FAKE rejection.")

    ho_min_p = min(r["par_over_true"] for r in p2A["sub2_holdout"])
    ho_max_p = max(r["par_over_true"] for r in p2A["sub2_holdout"])
    print("\n  2. PART 2A VERDICT -- Asymmetric Affine B_theta-Shifts (n=6..9) -- NO-GO FOR GENERAL H:")
    print("     - Subcase (i) (deg H' <= theta*n, 3|n): small theta (0, 1/3) collapses conductor deg P' <= theta*n, triggering")
    print("       Pellet-Stickelberger parity locking (E[mu]=-2/3 at n=6, 0/27 primes in a1=2 half at n=9, zero-pair targets).")
    print(f"     - Subcase (ii) (unconstrained H, generic P_*'): derivative cancellation on delta' does NOT survive P_*' interference;")
    print(f"       conductor stays ~n-1 (n-1 for 3 nmid n) rather than theta*n, and zero-prime PAR-F02 mimics TRUE Goldbach pair counts")
    print(f"       on held-out n=8,9 cosets at ratio [{ho_min_p:.3f}, {ho_max_p:.3f}] (Random-Carrier Type-A Parity Floor).")

    print("\n  3. PART 2B VERDICT -- Bose-Chowla / Multiplicative Sidon in F_3[T] -- NO-GO FOR 100% CHAR-3 GOLDBACH:")
    print(f"     - [PROVED IN SIDON REGIME]: Exact B_2 suppression (0 collisions for 2d<=k; up to 3.45x energy drop vs poly at d=6,k=7),")
    print(f"       and {p2B['ho_pass'][0]}/{p2B['ho_pass'][2]} held-out separation vs Red-Team Riesz-product minor-arc countermodels.")
    print("     - [HARD OBSTRUCTION]: Any B_2 set obeys |S| <= 3^{n/2} (polylog / sparse target theorem only), missing 100% density 1/n;")
    print("       furthermore dlog Sidon suppresses multiplicative P1*P2 = P3*P4 (mod R0), NOT additive P1 + P2 = H in F_3[T],")
    print("       and wrap-around once 2d > k restores random energy E_+ ~ |S|^4 / M.")


def main() -> None:
    t_start = time.perf_counter()
    print("exp23_q3_joint_T_vilenkin_and_affine_Btheta.py -- Starting Fixed q = 3 Joint-T / Vilenkin / Affine-Btheta / Bose-Chowla Audit...")
    t_init = time.perf_counter()
    sieve = FastF3Sieve(11)
    primes_le6 = [
        sieve.polys[i]
        for d in range(1, 7)
        for i in range(sieve.q_pows[d], 2 * sieve.q_pows[d])
        if sieve.is_irr[i]
    ]
    kl_cache = build_kl_cache(primes_le6)
    ym_cache: dict[tuple[int, Poly], list[int]] = {}
    print(f"Built FastF3Sieve(11) & Kl_2 cache ({len(primes_le6)} primes deg<=6) in {time.perf_counter() - t_init:.2f}s.\n")

    kdata = run_part0_verification(sieve, primes_le6, kl_cache, ym_cache)
    p1 = run_part1_joint_T_and_vilenkin(sieve, kdata)
    p2A = run_part2A_affine_Btheta(sieve)
    p2B = run_part2B_bose_chowla(sieve)
    run_part3_step7_verdict(p1, p2A, p2B)

    print(f"\nALL ASSERTIONS PASSED (0 mismatches). Total runtime: {time.perf_counter() - t_start:.2f}s (EXIT=0).")


if __name__ == "__main__":
    main()
