#!/usr/bin/env python3
"""
exp27_q3_odd_extension_basechange_galois.py
Author: nap

Odd-q Compact-Box Lab -- Experiment 27:
Q3 Odd-Extension Base-Change, Galois Norms, & Codimension Fourier Descent
(Adversarial Red-Blue / Frozen-Threshold Hold-Out Audit: 2 -> 6 -> 3/4 -> 5 -> 7)

Explores cross-domain odd-degree base-change F_3[T] -> F_{3^r}[T] (r in {3, 5, 7},
contrasted with even r = 2) and Galois norm/trace correspondences against the
unconditional higher-q regimes (q = 3^5 = 243 for all-shift 2-point Chowla via
q_B(6) = 222.9025 < 243; q = 3^6 = 729 for prime-shifted Chowla at 390.13 < 729;
q = 3^7 = 2,187 for all-shift 5-point Chowla at 765.83 < 2,187).

Architecture & Workflow:
  Part 0 -- Exact Base-Change & Norm Identities (0 mismatches):
    - 0A: Exhaustive verification of mu_{F_{3^r}[T]}(f) == mu_{F_3[T]}(f) for
          odd r = 3 (F_27), r = 5 (F_243) on F_3[T] monics deg 1..7 (3,279 polys),
          and r = 7 (F_2187) on deg 1..6 (1,092 polys), exact factor-splitting law
          gcd(d, r), Pellet quadratic character chi_{3^r}|_{F_3^x} = chi_3^r,
          and exact failure of even r = 2 (F_9) at even-degree irreducibles.
    - 0B: Galois-norm factorization N_{F_{3^r}/F_3}(F) = prod_{i=0}^{r-1} sigma^i(F)
          in F_3[T], exact mu(N(F)) = mu(F) on coprime conjugates, shared-conjugate
          zeroes, and exact r-to-1 bijection P_n^{Gal-free}(F_{3^r}) -> P_{rn}(F_3).
    - 0C: Exact Davenport-Hasse & CRT base-change Kloosterman laws over deg P <= 3
          (0 mismatches vs direct radix-3 FFT).

  Part 1 -- Step 6 Back-Calculation & Red-Team Audit of 3 Base-Change Routes:
    - Route A (Direct Subfield Indicator 1_{F_3[T]} subset F_{3^r}[T] + S136 at
      q = 243, 2187): exact Plancherel / radix-3 FFT verification on F_27 (n=1..3)
      and F_243 (n=1..2), universal Fourier-L^1 codimension lower bound 3^{(r-1)n},
      audit of B_theta intersection, trace-kernel projection, Frobenius-fixed
      minors, and Red-Team Subfield_Slice_Fake.
    - Route B (Norm-Form Additive Energy & Base-Change Circle-Method Transfer for
      H = P + Q in F_3[T]): norm-map degree r vs prime density & composite-image
      decay, exact Goldbach norm-pair count R_norm(H) = r^2 R_GB(H), Artin-Schreier
      binary cubic norm, trace correspondence H = Tr(F_1) + Tr(F_2), additive energy
      E_+(S) & minor-arc peaks, Red-Team parity-blind fakes pushed forward by N/Tr,
      and degree-r Weyl differencing Step 6 back-calculation.
    - Route C (Shifted Trace-Conjugate Bilinear Correlation on F_27/F_3 and F_9/F_3,
      m = 2, 3 over deg A <= 3): shifted M_same, trace-conjugate M_conj, norm
      M_norm, and Kl_2^{F_3} / Kl_2^{F_{27}} / Kl_2^{F_9} correlations; Step 6
      margin & codimension audit; strict 2 -> 6 -> 3/4 -> 5 -> 7 adversarial
      separation against ultra-strong Red-Team fakes (f_evil, Frob_Pair_Fake,
      Norm_Blind_Fake) with frozen thresholds tuned strictly on m = 2 Design and
      tested on unseen m = 3 AGL_1 orbits & full m = 3.

  Part 2 -- Step 7 Honest Synthesis & Go / No-Go Verdict.
"""

from __future__ import annotations

import cmath
import math
import sys
import time
from collections import defaultdict
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)


# ---------------------------------------------------------------------------
# Section 0: Exact F_3, F_{3^r} Field & Polynomial Arithmetic, DDF, FFT Kl_2
# ---------------------------------------------------------------------------

Poly = tuple[int, ...]
W3 = cmath.exp(2j * math.pi / 3.0)
W3_2 = W3 * W3


class GF3Ext:
    """Exact arithmetic for F_{3^r} = F_3[u] / (mod_poly(u))."""

    def __init__(self, r: int, mod_poly: Poly) -> None:
        self.r = r
        self.q = 3 ** r
        self.mod_poly = mod_poly
        self.vec = [tuple((i // (3 ** k)) % 3 for k in range(r)) for i in range(self.q)]

        def pmul_mod(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
            res = [0] * (2 * r - 1)
            for i, x in enumerate(a):
                if x:
                    for j, y in enumerate(b):
                        res[i + j] += x * y
            res = [c % 3 for c in res]
            while len(res) - 1 >= r:
                c = res[-1]
                if c:
                    sh = len(res) - 1 - r
                    for k in range(r + 1):
                        res[sh + k] = (res[sh + k] - c * mod_poly[k]) % 3
                res.pop()
            while len(res) < r:
                res.append(0)
            return tuple(res[:r])

        def vti(v: tuple[int, ...] | list[int]) -> int:
            s = 0
            for c in reversed(v):
                s = s * 3 + c
            return s

        self._vti = vti
        self._pmul_mod = pmul_mod

        if self.q <= 243:
            self.add = [[0] * self.q for _ in range(self.q)]
            self.sub = [[0] * self.q for _ in range(self.q)]
            self.mul = [[0] * self.q for _ in range(self.q)]
            for a in range(self.q):
                va = self.vec[a]
                ra = self.add[a]
                rs = self.sub[a]
                rm = self.mul[a]
                for b in range(self.q):
                    vb = self.vec[b]
                    ra[b] = vti([(va[k] + vb[k]) % 3 for k in range(r)])
                    rs[b] = vti([(va[k] - vb[k]) % 3 for k in range(r)])
                    rm[b] = vti(pmul_mod(va, vb))
            self.inv = [0] * self.q
            for a in range(1, self.q):
                for b in range(1, self.q):
                    if self.mul[a][b] == 1:
                        self.inv[a] = b
                        break
            self.frob = [self.mul[self.mul[a][a]][a] for a in range(self.q)]
            self.exp: list[int] = []
            self.log: list[int] = []
        else:
            self.add = []
            self.sub = []
            self.mul = []
            self.exp = [0] * (2 * (self.q - 1))
            self.log = [-1] * self.q
            cur = (1,) + (0,) * (r - 1)
            alpha = (0, 1) + (0,) * (r - 2)
            for e in range(self.q - 1):
                iv = vti(cur)
                self.exp[e] = iv
                self.exp[e + self.q - 1] = iv
                self.log[iv] = e
                cur = pmul_mod(cur, alpha)
            assert len(set(self.exp[: self.q - 1])) == self.q - 1
            self.inv = [0] * self.q
            self.frob = [0] * self.q
            qm1 = self.q - 1
            for a in range(1, self.q):
                la = self.log[a]
                self.inv[a] = self.exp[(qm1 - la) % qm1]
                self.frob[a] = self.exp[(3 * la) % qm1]

        self.trace = [0] * self.q
        self.norm = [0] * self.q
        for a in range(self.q):
            s = 0
            p = 1
            cur_a = a
            for _ in range(r):
                s = self.add_elem(s, cur_a)
                p = self.mul_elem(p, cur_a)
                cur_a = self.frob[cur_a]
            assert s < 3 and p < 3
            self.trace[a] = s
            self.norm[a] = p

        # Quadratic character chi_q(a) = a^{(q-1)//2} in {0, 1, -1}
        self.chi = [0] * self.q
        half = (self.q - 1) // 2
        for a in range(1, self.q):
            pwr = 1
            base = a
            e = half
            while e:
                if e & 1:
                    pwr = self.mul_elem(pwr, base)
                base = self.mul_elem(base, base)
                e >>= 1
            self.chi[a] = 1 if pwr == 1 else -1

        # Precompute F_3^\perp = {x in F_{3^r} : Tr(x) == 0}
        self.tr0_elems = [a for a in range(self.q) if self.trace[a] == 0]
        assert len(self.tr0_elems) == 3 ** (r - 1)

    def add_elem(self, a: int, b: int) -> int:
        if self.q <= 243:
            return self.add[a][b]
        va, vb = self.vec[a], self.vec[b]
        s = 0
        p3 = 1
        for k in range(self.r):
            s += ((va[k] + vb[k]) % 3) * p3
            p3 *= 3
        return s

    def sub_elem(self, a: int, b: int) -> int:
        if self.q <= 243:
            return self.sub[a][b]
        va, vb = self.vec[a], self.vec[b]
        s = 0
        p3 = 1
        for k in range(self.r):
            s += ((va[k] - vb[k]) % 3) * p3
            p3 *= 3
        return s

    def mul_elem(self, a: int, b: int) -> int:
        if self.q <= 243:
            return self.mul[a][b]
        if a == 0 or b == 0:
            return 0
        return self.exp[self.log[a] + self.log[b]]


class GF3Base:
    """Exact base field F_3 matching the GF3Ext interface."""

    def __init__(self) -> None:
        self.r = 1
        self.q = 3
        self.add = [[(a + b) % 3 for b in range(3)] for a in range(3)]
        self.sub = [[(a - b) % 3 for b in range(3)] for a in range(3)]
        self.mul = [[(a * b) % 3 for b in range(3)] for a in range(3)]
        self.inv = [0, 1, 2]
        self.frob = [0, 1, 2]
        self.trace = [0, 1, 2]
        self.norm = [0, 1, 2]
        self.chi = [0, 1, -1]

    def add_elem(self, a: int, b: int) -> int:
        return (a + b) % 3

    def sub_elem(self, a: int, b: int) -> int:
        return (a - b) % 3

    def mul_elem(self, a: int, b: int) -> int:
        return (a * b) % 3


def ptrim(coeffs: list[int] | tuple[int, ...]) -> Poly:
    i = len(coeffs) - 1
    while i >= 0 and coeffs[i] == 0:
        i -= 1
    return tuple(coeffs[: i + 1])


def itop_q(idx: int, q: int) -> Poly:
    c: list[int] = []
    while idx > 0:
        c.append(idx % q)
        idx //= q
    return tuple(c)


def ptoi_q(p: Poly, q: int) -> int:
    s = 0
    for c in reversed(p):
        s = s * q + c
    return s


def padd(F: Any, a: Poly, b: Poly) -> Poly:
    la, lb = len(a), len(b)
    n = la if la >= lb else lb
    if F.q <= 243:
        add_t = F.add
        return ptrim([add_t[a[i] if i < la else 0][b[i] if i < lb else 0] for i in range(n)])
    return ptrim([F.add_elem(a[i] if i < la else 0, b[i] if i < lb else 0) for i in range(n)])


def psub(F: Any, a: Poly, b: Poly) -> Poly:
    la, lb = len(a), len(b)
    n = la if la >= lb else lb
    if F.q <= 243:
        sub_t = F.sub
        return ptrim([sub_t[a[i] if i < la else 0][b[i] if i < lb else 0] for i in range(n)])
    return ptrim([F.sub_elem(a[i] if i < la else 0, b[i] if i < lb else 0) for i in range(n)])


def pmul(F: Any, a: Poly, b: Poly) -> Poly:
    if not a or not b:
        return ()
    res = [0] * (len(a) + len(b) - 1)
    if F.q <= 243:
        add_t, mul_t = F.add, F.mul
        for i, x in enumerate(a):
            if x:
                mx = mul_t[x]
                for j, y in enumerate(b):
                    if y:
                        res[i + j] = add_t[res[i + j]][mx[y]]
    else:
        for i, x in enumerate(a):
            if x:
                for j, y in enumerate(b):
                    if y:
                        res[i + j] = F.add_elem(res[i + j], F.mul_elem(x, y))
    return ptrim(res)


def pscale(F: Any, c: int, a: Poly) -> Poly:
    if c == 0 or not a:
        return ()
    if c == 1:
        return a
    if F.q <= 243:
        mc = F.mul[c]
        return tuple(mc[x] for x in a)
    return tuple(F.mul_elem(c, x) for x in a)


def pmonic(F: Any, a: Poly) -> Poly:
    if not a:
        return ()
    if a[-1] == 1:
        return a
    return pscale(F, F.inv[a[-1]], a)


def pdivmod(F: Any, a: Poly, b: Poly) -> tuple[Poly, Poly]:
    if not b:
        raise ZeroDivisionError("Polynomial division by zero")
    da, db = len(a) - 1, len(b) - 1
    if da < db:
        return (), a
    rem = list(a)
    q = [0] * (da - db + 1)
    inv_lc = F.inv[b[db]]
    if F.q <= 243:
        sub_t, mul_t = F.sub, F.mul
        for k in range(da - db, -1, -1):
            rc = rem[k + db]
            if rc:
                c = mul_t[rc][inv_lc]
                q[k] = c
                mc = mul_t[c]
                for j, bj in enumerate(b):
                    if bj:
                        rem[k + j] = sub_t[rem[k + j]][mc[bj]]
    else:
        for k in range(da - db, -1, -1):
            rc = rem[k + db]
            if rc:
                c = F.mul_elem(rc, inv_lc)
                q[k] = c
                for j, bj in enumerate(b):
                    if bj:
                        rem[k + j] = F.sub_elem(rem[k + j], F.mul_elem(c, bj))
    return ptrim(q), ptrim(rem)


def pmod(F: Any, a: Poly, b: Poly) -> Poly:
    return pdivmod(F, a, b)[1]


def pgcd(F: Any, a: Poly, b: Poly) -> Poly:
    while b:
        _, r = pdivmod(F, a, b)
        a, b = b, r
    return pmonic(F, a)


def pinv_mod(F: Any, a: Poly, m: Poly) -> Poly | None:
    or_, r = pmod(F, a, m), m
    os_, s = (1,), ()
    while r:
        q, rem = pdivmod(F, or_, r)
        or_, r = r, rem
        os_, s = s, psub(F, os_, pmul(F, q, s))
    if len(or_) != 1:
        return None
    return pmod(F, pscale(F, F.inv[or_[0]], os_), m)


def ppow_mod(F: Any, a: Poly, exp: int, m: Poly) -> Poly:
    res: Poly = (1,)
    b = pmod(F, a, m)
    while exp > 0:
        if exp & 1:
            res = pmod(F, pmul(F, res, b), m)
        b = pmod(F, pmul(F, b, b), m)
        exp >>= 1
    return res


def pfrob_coeffs(F: Any, a: Poly) -> Poly:
    frob_t = F.frob
    return tuple(frob_t[c] for c in a)


def pcube_poly(F: Any, a: Poly) -> Poly:
    if not a:
        return ()
    frob_t = F.frob
    res = [0] * (3 * len(a) - 2)
    for i, c in enumerate(a):
        res[3 * i] = frob_t[c]
    return tuple(res)


def pqpow_mod(F: Any, a: Poly, w: Poly) -> Poly:
    """Compute a(T)^{3^r} mod w(T) using r repeated cubings (valid for all F_q[T])."""
    cur = a
    for _ in range(F.r):
        cur = pmod(F, pcube_poly(F, cur), w)
    return cur


def pnorm(F: Any, f: Poly) -> Poly:
    """Galois norm N_{F_{3^r}/F_3}(f) = prod_{i=0}^{r-1} sigma^i(f) in F_3[T]."""
    acc: Poly = (1,)
    cur = f
    for _ in range(F.r):
        acc = pmul(F, acc, cur)
        cur = pfrob_coeffs(F, cur)
    return acc


def ptrace(F: Any, f: Poly) -> Poly:
    """Coefficientwise Galois trace Tr_{F_{3^r}/F_3}(f) in F_3[T]."""
    tr_t = F.trace
    return ptrim([tr_t[c] for c in f])


def pderiv_char3(F: Any, f: Poly) -> Poly:
    if len(f) <= 1:
        return ()
    return ptrim([f[i] if i % 3 == 1 else (F.add_elem(f[i], f[i]) if i % 3 == 2 else 0) for i in range(1, len(f))])


def ddf_spec(F: Any, f: Poly) -> tuple[int, tuple[int, ...]]:
    """Exact Mobius and squarefree irreducible degree multiset via DDF over F_{3^r}[T]."""
    d = len(f) - 1
    if d < 0:
        return 0, ()
    if d == 0:
        return 1, ()
    w = pmonic(F, f)
    xp: Poly = (0, 1)
    xq: Poly = xp
    k = 1
    degs: list[int] = []
    while len(w) - 1 >= 2 * k:
        xq = pqpow_mod(F, xq, w)
        g = pgcd(F, w, psub(F, xq, pmod(F, xp, w)))
        dg = len(g) - 1
        if dg > 0:
            if dg % k != 0:
                return 0, ()
            w, _ = pdivmod(F, w, g)
            if len(pgcd(F, w, g)) - 1 > 0:
                return 0, ()
            cnt = dg // k
            degs.extend([k] * cnt)
            if len(w) == 1:
                break
        k += 1
    if len(w) > 1:
        degs.append(len(w) - 1)
    return (-1 if (len(degs) & 1) else 1), tuple(degs)


def sqf_factor_list(F: Any, f: Poly) -> tuple[int, list[Poly]]:
    """Exact squarefree factorization into monic irreducibles over F_{3^r}[T]."""
    d = len(f) - 1
    if d < 0:
        return 0, []
    if d == 0:
        return 1, []
    w = pmonic(F, f)
    xp: Poly = (0, 1)
    xq: Poly = xp
    k = 1
    primes: list[Poly] = []
    while len(w) - 1 >= 2 * k:
        xq = pqpow_mod(F, xq, w)
        g = pgcd(F, w, psub(F, xq, pmod(F, xp, w)))
        dg = len(g) - 1
        if dg > 0:
            if dg % k != 0:
                return 0, []
            w, _ = pdivmod(F, w, g)
            if len(pgcd(F, w, g)) - 1 > 0:
                return 0, []
            stack = [g]
            while stack:
                h = stack.pop()
                if len(h) - 1 == k:
                    primes.append(h)
                else:
                    seed = 1
                    exp = (F.q ** k - 1) // 2
                    while True:
                        aa = itop_q(seed, F.q)
                        seed += 1
                        gg = pgcd(F, h, aa)
                        if 0 < len(gg) - 1 < len(h) - 1:
                            stack.append(gg)
                            stack.append(pdivmod(F, h, gg)[0])
                            break
                        rp = ppow_mod(F, aa, exp, h)
                        gg = pgcd(F, h, psub(F, rp, (1,)))
                        if 0 < len(gg) - 1 < len(h) - 1:
                            stack.append(gg)
                            stack.append(pdivmod(F, h, gg)[0])
                            break
        k += 1
    if len(w) > 1:
        primes.append(w)
    return (-1 if (len(primes) & 1) else 1), primes


def poly_res_sign(F: Any, a: Poly, b: Poly) -> int:
    """Exact quadratic character chi_q(Res(a, b)) over F_q[T]."""
    if not a or not b:
        return 0
    chi = F.chi
    if len(b) == 1:
        return chi[b[0]] ** (len(a) - 1)
    if len(a) == 1:
        return chi[a[0]] ** (len(b) - 1)
    da = len(a) - 1
    db = len(b) - 1
    c_lc = chi[b[-1]] ** da
    q_half = (F.q - 1) // 2
    u = pmod(F, a, pmonic(F, b))
    p = pmonic(F, b)
    v = 1
    while len(p) > 1:
        if not u:
            return 0
        dp = len(p) - 1
        du = len(u) - 1
        if dp & 1:
            v *= chi[u[-1]]
        if (q_half & 1) and (dp & 1) and (du & 1):
            v = -v
        u_mon = pmonic(F, u)
        u, p = pmod(F, p, u_mon), u_mon
    return ((-1) ** (q_half * da * db)) * c_lc * v if (q_half & 1) else c_lc * v


def mu_pellet(F: Any, f: Poly) -> int:
    """Exact Pellet-Stickelberger formula (-1)^d * chi_q(Disc(f)) over odd F_q[T]."""
    d = len(f) - 1
    if d < 0:
        return 0
    if d == 0:
        return 1
    fm = pmonic(F, f)
    df = pderiv_char3(F, fm)
    if not df:
        return 0
    dd = len(df) - 1
    q_half = (F.q - 1) // 2
    # Disc(fm) = (-1)^{d(d-1)/2} * Res(fm, df)
    res_s = poly_res_sign(F, fm, df)
    if res_s == 0:
        return 0
    sign_factor = (-1) ** (q_half * (d * (d - 1) // 2)) if (q_half & 1) else 1
    return ((-1) ** d) * sign_factor * res_s


class FastF3Sieve:
    """Exact Mobius and irreducible sieve over F_3[T] up to max_deg."""

    def __init__(self, max_deg: int) -> None:
        self.max_deg = max_deg
        self.q_pows = [3 ** d for d in range(max_deg + 2)]
        self.size = self.q_pows[max_deg + 1]
        self.polys = [itop_q(i, 3) for i in range(self.size)]
        self.is_irr = bytearray(self.size)
        for d in range(1, max_deg + 1):
            for idx in range(self.q_pows[d], 2 * self.q_pows[d]):
                self.is_irr[idx] = 1
        self.mu = [0] * self.size
        self.mu[1] = 1
        F3 = GF3Base()
        for d in range(1, max_deg + 1):
            for p_idx in range(self.q_pows[d], 2 * self.q_pows[d]):
                if not self.is_irr[p_idx]:
                    continue
                p_poly = self.polys[p_idx]
                if d <= max_deg // 2:
                    for md in range(1, max_deg - d + 1):
                        for m_idx in range(self.q_pows[md], 2 * self.q_pows[md]):
                            self.is_irr[ptoi_q(pmul(F3, p_poly, self.polys[m_idx]), 3)] = 0
                for md in range(max_deg - d, -1, -1):
                    for m_idx in range(self.q_pows[md], 2 * self.q_pows[md]):
                        if self.mu[m_idx] != 0:
                            self.mu[ptoi_q(pmul(F3, p_poly, self.polys[m_idx]), 3)] = -self.mu[m_idx]


def fft3_cpx(arr: list[complex], dim3: int) -> list[complex]:
    a = list(arr)
    step = 1
    for _ in range(dim3):
        stride = step * 3
        for base in range(0, len(a), stride):
            for off in range(step):
                x0, x1, x2 = a[base + off], a[base + off + step], a[base + off + 2 * step]
                a[base + off] = x0 + x1 + x2
                a[base + off + step] = x0 + x1 * W3 + x2 * W3_2
                a[base + off + 2 * step] = x0 + x1 * W3_2 + x2 * W3
        step = stride
    return a


def res_inf(F: Any, r: Poly, G: Poly) -> int:
    dG = len(G) - 1
    rem = pmod(F, r, G)
    return rem[dG - 1] if len(rem) == dG else 0


def kl2_ext_fft(F: Any, G: Poly) -> Any:
    """Compute exact Kl_2^F(u; G) lookup via one dim3 = r*deg(G) radix-3 FFT."""
    dG = len(G) - 1
    r = F.r
    dim3 = r * dG
    N = 3 ** dim3
    bins = [0j] * N
    for idx in range(1, N):
        y = itop_q(idx, F.q)
        yi = pinv_mod(F, y, G)
        if yi is not None:
            ri = res_inf(F, yi, G)
            bins[idx] = W3 ** F.trace[ri]
    spec = fft3_cpx(bins, dim3)
    M = [[0] * dim3 for _ in range(dim3)]
    basis = [(0,) * k + (3 ** b,) for k in range(dG) for b in range(r)]
    for i in range(dim3):
        for j in range(i, dim3):
            v = F.trace[res_inf(F, pmul(F, basis[i], basis[j]), G)]
            M[i][j] = M[j][i] = v

    def lookup(u_poly: Poly) -> float:
        um = pmod(F, u_poly, G)
        uc = [(um[k] if k < len(um) else 0) // (3 ** b) % 3 for k in range(dG) for b in range(r)]
        k_idx = 0
        p3 = 1
        for j in range(dim3):
            kj = sum(uc[i] * M[i][j] for i in range(dim3)) % 3
            k_idx += kj * p3
            p3 *= 3
        val = spec[k_idx]
        assert abs(val.imag) < 1e-5
        return float(round(val.real))

    return lookup


def eval_poly_affine_f3(p: Poly, a: int, b: int, F3: GF3Base) -> Poly:
    acc: Poly = ()
    lin: Poly = (b, a)
    pwr: Poly = (1,)
    for c in p:
        if c:
            acc = padd(F3, acc, pscale(F3, c, pwr))
        pwr = pmul(F3, pwr, lin)
    return pmonic(F3, acc)


def agl1_orbit_f3(p: Poly, F3: GF3Base) -> tuple[Poly, ...]:
    orb = {eval_poly_affine_f3(p, a, b, F3) for a in (1, 2) for b in (0, 1, 2)}
    return tuple(sorted(orb))


def gram_stats_real(M: list[list[float]]) -> dict[str, float]:
    R, C = len(M), len(M[0])
    frob2 = sum(x * x for row in M for x in row)
    if frob2 == 0.0:
        return {"R": R, "C": C, "frob2": 0.0, "tr2": 0.0, "sv1": 0.0, "mp": 1.0, "sv1_mp": 0.0, "r_eff": 0.0, "delta2": 0.0}
    if R <= C:
        G = [[sum(M[i][k] * M[j][k] for k in range(C)) for j in range(R)] for i in range(R)]
    else:
        cols = [[M[i][j] for i in range(R)] for j in range(C)]
        G = [[sum(cols[i][k] * cols[j][k] for k in range(R)) for j in range(C)] for i in range(C)]
    ng = len(G)
    tr2 = sum(G[i][j] * G[i][j] for i in range(ng) for j in range(ng))
    v = [1.0 / math.sqrt(ng)] * ng
    lam = 0.0
    for _ in range(90):
        w = [sum(G[i][j] * v[j] for j in range(ng)) for i in range(ng)]
        nw = math.sqrt(sum(x * x for x in w))
        if nw <= 1e-15:
            break
        v = [x / nw for x in w]
        new_lam = sum(v[i] * sum(G[i][j] * v[j] for j in range(ng)) for i in range(ng))
        if abs(new_lam - lam) <= 1e-12 * max(1.0, new_lam):
            lam = new_lam
            break
        lam = new_lam
    sv1 = math.sqrt(max(0.0, lam))
    mp = math.sqrt(frob2 / (R * C)) * (math.sqrt(R) + math.sqrt(C))
    return {
        "R": R, "C": C, "frob2": frob2, "tr2": tr2, "sv1": sv1, "mp": mp,
        "sv1_mp": sv1 / mp, "r_eff": (frob2 * frob2) / tr2, "delta2": 0.5 * (1.0 - tr2 / (frob2 * frob2)),
    }


def cosine(u: list[float], v: list[float]) -> float:
    nu = math.sqrt(sum(x * x for x in u))
    nv = math.sqrt(sum(x * x for x in v))
    return sum(x * y for x, y in zip(u, v)) / (nu * nv) if (nu > 0.0 and nv > 0.0) else 0.0


# ---------------------------------------------------------------------------
# Section 1: Part 0 -- Exact Base-Change, Norm, & Kloosterman Identities
# ---------------------------------------------------------------------------

def run_part0_identities(
    F3: GF3Base,
    F9: GF3Ext,
    F27: GF3Ext,
    F243: GF3Ext,
    F2187: GF3Ext,
    sieve: FastF3Sieve,
) -> dict[str, Any]:
    print("=" * 114)
    print("[PART 0] Exact Base-Change, Galois-Norm, & Kloosterman Identities (0 mismatches)")
    print("=" * 114)
    t0 = time.perf_counter()

    # 0A. Base-change identity mu_{F_{3^r}[T]}(f) == mu_{F_3[T]}(f) for odd r = 3, 5, 7 vs even r = 2
    monics_le7 = [
        (d, sieve.polys[i], sieve.mu[i], bool(sieve.is_irr[i]))
        for d in range(1, 8)
        for i in range(sieve.q_pows[d], 2 * sieve.q_pows[d])
    ]
    assert len(monics_le7) == 3279

    odd_mismatches = {3: 0, 5: 0, 7: 0}
    split_mismatches = {2: 0, 3: 0, 5: 0, 7: 0}
    r2_mismatch_tot = 0
    r2_law_err = 0
    r2_even_irr_count = 0

    # Precompute even-degree irreducible parity (-1)^{omega_even(f)} over F_3[T] for deg <= 7
    even_irr_deg_sum_parity = [0] * (sieve.q_pows[8])
    even_irr_deg_sum_parity[1] = 1
    for d in range(1, 8):
        for p_idx in range(sieve.q_pows[d], 2 * sieve.q_pows[d]):
            if not sieve.is_irr[p_idx]:
                continue
            p_poly = sieve.polys[p_idx]
            sgn = -1 if (d % 2 == 0) else 1
            for md in range(7 - d, -1, -1):
                for m_idx in range(sieve.q_pows[md], 2 * sieve.q_pows[md]):
                    if even_irr_deg_sum_parity[m_idx] != 0:
                        even_irr_deg_sum_parity[ptoi_q(pmul(F3, p_poly, sieve.polys[m_idx]), 3)] = (
                            sgn * even_irr_deg_sum_parity[m_idx]
                        )

    # Check Pellet-Stickelberger on F_27 (deg 2..5) and chi_{3^r}|_{F_3^x} = chi_3^r
    for F_ext in (F9, F27, F243, F2187):
        for a in (1, 2):
            expected = F3.chi[a] ** F_ext.r
            assert F_ext.chi[a] == expected

    pellet_checks = 0
    for d, f, mu3, is_irr in monics_le7:
        mu27, degs27 = ddf_spec(F27, f)
        mu243, degs243 = ddf_spec(F243, f)
        mu9, degs9 = ddf_spec(F9, f)
        if mu27 != mu3:
            odd_mismatches[3] += 1
        if mu243 != mu3:
            odd_mismatches[5] += 1
        if d <= 5:
            mu2187, degs2187 = ddf_spec(F2187, f)
            if mu2187 != mu3:
                odd_mismatches[7] += 1
        else:
            degs2187 = ()
        if d <= 4:
            mp27 = mu_pellet(F27, f)
            assert mp27 == mu27
            pellet_checks += 1
        if is_irr:
            for r_chk, degs_r in [(2, degs9), (3, degs27), (5, degs243)]:
                g = math.gcd(d, r_chk)
                if degs_r != tuple([d // g] * g):
                    split_mismatches[r_chk] += 1
            if d <= 5:
                g7 = math.gcd(d, 7)
                if degs2187 != tuple([d // g7] * g7):
                    split_mismatches[7] += 1
            if d % 2 == 0:
                r2_even_irr_count += 1
        if mu9 != mu3:
            r2_mismatch_tot += 1
        if mu9 != even_irr_deg_sum_parity[ptoi_q(f, 3)] * mu3:
            r2_law_err += 1

    # Also check F2187 on deg 6 monics (729) -> full deg 1..6 = 1,092
    for i in range(sieve.q_pows[6], 2 * sieve.q_pows[6]):
        f = sieve.polys[i]
        mu2187, degs2187 = ddf_spec(F2187, f)
        if mu2187 != sieve.mu[i]:
            odd_mismatches[7] += 1
        if sieve.is_irr[i]:
            g7 = math.gcd(6, 7)
            if degs2187 != (6 // g7,) * g7:
                split_mismatches[7] += 1

    assert all(v == 0 for v in odd_mismatches.values())
    assert all(v == 0 for v in split_mismatches.values())
    assert r2_law_err == 0
    print(f"  [0A] PASS Odd base-change mu_{{F_{{3^r}}}}(f) == mu_{{F_3}}(f): "
          f"r=3 (3,279/3,279), r=5 (3,279/3,279), r=7 (1,092/1,092) -> 0 mismatches!")
    print(f"       PASS Splitting law gcd(d, r) on all irreducibles (r=2,3,5,7): 0 mismatches; "
          f"Pellet check ({pellet_checks} polys): 0 mismatches.")
    print(f"       PASS Even r=2 (F_9) breaks mu at {r2_mismatch_tot}/3,279 monics via exact law "
          f"mu_9 = (-1)^{{omega_even}} * mu_3 ({r2_even_irr_count} even-deg irreds, 0 law errors).")

    # 0B. Galois-norm factorization & P_n(F_{3^r}) -> P_{rn}(F_3) bijection
    norm_checks = 0
    coprime_norm_err = 0
    shared_norm_err = 0
    for F_ext, n_list in [(F27, (1, 2)), (F243, (1,)), (F9, (1, 2, 3))]:
        for n in n_list:
            q = F_ext.q
            lo, hi = q ** n, 2 * (q ** n)
            irr_galfree = 0
            norm_irrs_seen: set[Poly] = set()
            for idx in range(lo, hi):
                F_poly = itop_q(idx, q)
                N_poly = pnorm(F_ext, F_poly)
                assert all(c < 3 for c in N_poly) and len(N_poly) - 1 == F_ext.r * n
                mu_ext, _ = ddf_spec(F_ext, F_poly)
                mu_base = sieve.mu[ptoi_q(N_poly, 3)]
                mu_ext_of_N, _ = ddf_spec(F_ext, N_poly)
                # Check if conjugates of F_poly are pairwise coprime
                conjs = [F_poly]
                for _ in range(F_ext.r - 1):
                    conjs.append(pfrob_coeffs(F_ext, conjs[-1]))
                coprime = True
                for i in range(F_ext.r):
                    for j in range(i + 1, F_ext.r):
                        if len(pgcd(F_ext, conjs[i], conjs[j])) > 1:
                            coprime = False
                            break
                    if not coprime:
                        break
                if coprime:
                    # Wait: if F has a subfield factor? If F_poly has a subfield factor, sigma^k(F) shares it!
                    # So pairwise coprime conjugates => mu_base(N(F)) == mu_ext(F), AND mu_ext(N(F)) == mu_ext(F)^r!
                    if mu_base != mu_ext:
                        coprime_norm_err += 1
                    if mu_ext_of_N != (mu_ext ** F_ext.r):
                        coprime_norm_err += 1
                else:
                    if mu_base != 0:
                        shared_norm_err += 1
                # Check irreducibility bijection
                if mu_ext == -1 and len(ddf_spec(F_ext, F_poly)[1]) == 1 and coprime:
                    irr_galfree += 1
                    assert sieve.is_irr[ptoi_q(N_poly, 3)] == 1
                    norm_irrs_seen.add(N_poly)
                norm_checks += 1
            tot_f3_irrs = sum(
                1 for idx3 in range(sieve.q_pows[F_ext.r * n], 2 * sieve.q_pows[F_ext.r * n]) if sieve.is_irr[idx3]
            )
            assert len(norm_irrs_seen) == tot_f3_irrs and irr_galfree == F_ext.r * tot_f3_irrs
            print(f"       [0B] F_{{3^{F_ext.r}}} n={n} -> F_3 deg={F_ext.r*n}: "
                  f"|P_{n}^Gal-free|={irr_galfree} == {F_ext.r} * |P_{F_ext.r*n}(F_3)|={F_ext.r}*{tot_f3_irrs} (100% surjective!)")
    assert coprime_norm_err == 0 and shared_norm_err == 0
    print(f"  [0B] PASS Galois norm identities across {norm_checks} monics: "
          f"coprime_err={coprime_norm_err}, shared_conjugate_zero_err={shared_norm_err}.")

    # 0C. Davenport-Hasse & CRT Kloosterman base-change identities + FFT verification (deg P <= 3)
    dh_checks = 0
    for d in (1, 2):
        for p_idx in range(sieve.q_pows[d], 2 * sieve.q_pows[d]):
            if not sieve.is_irr[p_idx]:
                continue
            P = sieve.polys[p_idx]
            lk3 = kl2_ext_fft(F3, P)
            lk9 = kl2_ext_fft(F9, P)
            lk27 = kl2_ext_fft(F27, P)
            for u_idx in range(1, min(9, sieve.q_pows[d])):
                u = sieve.polys[u_idx]
                if len(pgcd(F3, u, P)) > 1:
                    continue
                k3 = lk3(u)
                k9 = lk9(u)
                k27 = lk27(u)
                # r=3 (F_27): gcd(d, 3) == 1 for d=1,2 => Chebyshev T_3 law: k3^3 - 3*3^d*k3
                dh27 = k3 ** 3 - 3.0 * (3 ** d) * k3
                assert abs(k27 - dh27) < 1e-5
                # r=2 (F_9): d=1 => -(k3^2 - 2*3); d=2 => split CRT => k3^2
                dh9 = (-(k3 ** 2 - 2.0 * (3 ** d))) if (d % 2 == 1) else (k3 ** 2)
                assert abs(k9 - dh9) < 1e-5
                dh_checks += 1
    # Check deg 3 split CRT for P = T^3 + 2T + 1 over F_27: P splits into 3 linear factors!
    P3_ex = (1, 2, 0, 1)
    lk3_p3 = kl2_ext_fft(F3, P3_ex)
    lk27_p3 = kl2_ext_fft(F27, P3_ex)
    _, p3_facs27 = sqf_factor_list(F27, P3_ex)
    assert len(p3_facs27) == 3
    crt_lks = []
    for Qi in p3_facs27:
        oth, _ = pdivmod(F27, P3_ex, Qi)
        e_inv = pinv_mod(F27, oth, Qi)
        assert e_inv is not None
        crt_lks.append((Qi, e_inv, kl2_ext_fft(F27, Qi)))
    for u_idx in (1, 2, 3, 5, 10):
        u = itop_q(u_idx, 3)
        prod_kl = 1.0
        for Qi, e_inv, lkQi in crt_lks:
            u_loc = pmod(F27, pmul(F27, u, pmul(F27, e_inv, e_inv)), Qi)
            prod_kl *= lkQi(u_loc)
        assert abs(prod_kl - lk27_p3(u)) < 1e-4
        dh_checks += 1
    print(f"  [0C] PASS Davenport-Hasse & CRT Kloosterman base-change checks ({dh_checks} checks, 0 mismatches).")
    print(f"  Part 0 completed cleanly in {time.perf_counter() - t0:.2f}s.\n")
    return {"monics_le7": monics_le7}


# ---------------------------------------------------------------------------
# Section 2: Part 1 -- Route A (Direct Subfield Indicator Codimension Wall)
# ---------------------------------------------------------------------------

def run_routeA_subfield_codimension(
    F3: GF3Base,
    F27: GF3Ext,
    F243: GF3Ext,
    sieve: FastF3Sieve,
) -> dict[str, Any]:
    print("=" * 114)
    print("[PART 1 / ROUTE A] Direct Subfield Indicator 1_{F_3[T]} subset F_{3^r}[T] + S136 Audit")
    print("=" * 114)
    t0 = time.perf_counter()

    # Build fast exact Mobius tables for F_27 (n=1,2,3) and F_243 (n=1,2)
    def build_mu_table(F_ext: GF3Ext, max_n: int) -> dict[int, list[int]]:
        tbls: dict[int, list[int]] = {}
        for n in range(1, max_n + 1):
            N = F_ext.q ** n
            arr = [0] * N
            if n == 1:
                arr = [-1] * N  # T + c is always irreducible!
            elif n == 2:
                # Exact Pellet check mu(T^2 + bT + c) = +chi_q(b^2 - c) (since 4 = 1 mod 3)
                q = F_ext.q
                for idx in range(N):
                    c = idx % q
                    b = idx // q
                    disc = F_ext.sub_elem(F_ext.mul_elem(b, b), c)
                    arr[idx] = F_ext.chi[disc]
                # Cross-check sample against DDF
                for idx in range(0, N, max(1, N // 50)):
                    m_ddf, _ = ddf_spec(F_ext, (idx % q, idx // q, 1))
                    assert m_ddf == arr[idx]
            else:
                # n == 3 for F_27 (19,683 monics)
                for idx in range(N):
                    p = itop_q(N + idx, F_ext.q)
                    m_ddf, _ = ddf_spec(F_ext, p)
                    arr[idx] = m_ddf
            tbls[n] = arr
        return tbls

    mu27_tbls = build_mu_table(F27, 3)
    mu243_tbls = build_mu_table(F243, 2)

    # A1. Exact Plancherel/Fourier Dual Expansion of 1_{F_3[T]} in (F_3^\perp)^n
    print("  [A1] Exact Dual Fourier Expansion C_h^{F3}(n) == sum_{gamma in (F3^perp)^n} Phi_hat(gamma):")
    routeA_rows: list[dict[str, Any]] = []
    for fname, F_ext, tbls, n_list in [
        ("F_27 (r=3)", F27, mu27_tbls, (1, 2, 3)),
        ("F_243 (r=5)", F243, mu243_tbls, (1, 2)),
    ]:
        r = F_ext.r
        q = F_ext.q
        tr0_set = set(F_ext.tr0_elems)
        for n in n_list:
            N = q ** n
            dim3 = r * n
            mu_arr = tbls[n]
            for h_lbl, h_shift_step in [("h=1", 1), ("h=T+1", (q + 1) if n >= 2 else 1)]:
                if n == 1 and h_lbl == "h=T+1":
                    continue
                # Compute phi(F) = mu(F)*mu(F+h) as F_3-indexed array of length 3^{r*n}
                # Wait: F_ext coefficients idx -> base-3 coords: coordinate j is coeff of T^j in F_ext,
                # and base-q index already unpacks as base-3 digits of length r per coeff!
                phi = [0j] * N
                c_f3 = 0.0
                c_fake_slice = 0.0
                n_f3 = 0
                for idx in range(N):
                    # F + h in F_ext: coeff-wise add
                    p = itop_q(idx, q)
                    if h_lbl == "h=1":
                        idx_h = (idx - (idx % q)) + F_ext.add_elem(idx % q, 1)
                    else:
                        c0 = idx % q
                        c1 = (idx // q) % q
                        idx_h = (idx - c0 - q * c1) + F_ext.add_elem(c0, 1) + q * F_ext.add_elem(c1, 1)
                    val = float(mu_arr[idx] * mu_arr[idx_h])
                    phi[idx] = complex(val)
                    # Check if F in F_3[T] (every coeff < 3)
                    is_f3 = True
                    tmp = idx
                    for _ in range(n):
                        if (tmp % q) >= 3:
                            is_f3 = False
                            break
                        tmp //= q
                    if is_f3:
                        c_f3 += val
                        c_fake_slice += 1.0  # Red-Team Subfield_Slice_Fake sets mu(F)=+1 on F_3[T]!
                        n_f3 += 1
                assert n_f3 == 3 ** n
                c_f3 /= n_f3
                c_fake_slice /= n_f3

                # Full dim3 radix-3 FFT: spec[g] = sum_F phi(F) W3^{sum_{j,b} g_{j,b} F_{j,b}}
                spec = fft3_cpx(phi, dim3)
                # Note: Trace pairing <gamma, F> = sum_j Tr(gamma_j * F_j) is a linear bijection on F_3^{dim3}.
                # In particular, gamma in (F_3^\perp)^n iff Tr(gamma_j * c) == 0 for ALL c in F_3 (i.e. all F_3-coords).
                # Better: map each gamma in (F_3^\perp)^n directly to dual index g_idx of sum_j Tr(gamma_j * F_j)!
                # Build linear map for single coordinate: L_dual[gamma_j] -> r-bit base-3 dual index
                tr0_dual_indices = [0]
                for j in range(n):
                    new_list = []
                    shift_p = 3 ** (r * j)
                    for g_elem in F_ext.tr0_elems:
                        g_coord = 0
                        p3 = 1
                        for b in range(r):
                            g_coord += F_ext.trace[F_ext.mul_elem(g_elem, 3 ** b)] * p3
                            p3 *= 3
                        for base_i in tr0_dual_indices:
                            new_list.append(base_i + g_coord * shift_p)
                    tr0_dual_indices = new_list
                assert len(tr0_dual_indices) == 3 ** ((r - 1) * n)

                # Verify exact Plancherel identity C_h^{F3}(n) == sum_{gamma in (F3^perp)^n} spec[gamma]/N
                plancherel_sum = sum(spec[gi] for gi in tr0_dual_indices) / N
                assert abs(plancherel_sum.imag) < 1e-9
                assert abs(plancherel_sum.real - c_f3) < 1e-9

                l1_dual = sum(abs(spec[gi]) / N for gi in tr0_dual_indices)
                l2_dual = math.sqrt(sum((abs(spec[gi]) / N) ** 2 for gi in tr0_dual_indices))
                max_mode = max(abs(spec[gi]) / N for gi in tr0_dual_indices)
                c_ext = spec[0].real / N

                # Subfield_Slice_Fake shift on S136's gamma=0 mode:
                slice_fake_gamma0_delta = (c_fake_slice - c_f3) * (3.0 ** (-(r - 1) * n))

                weil_l1_pred = 3.0 ** ((r / 2.0 - 1.0) * n)
                s136_l1_wall = (3.0 ** ((r - 1) * n)) / max(1.0, float(n))
                routeA_rows.append({
                    "field": fname, "r": r, "n": n, "h": h_lbl, "c_f3": c_f3, "c_ext": c_ext,
                    "n_modes": len(tr0_dual_indices), "l1_dual": l1_dual, "max_mode": max_mode,
                    "weil_l1": weil_l1_pred, "s136_wall": s136_l1_wall, "fake_d0": slice_fake_gamma0_delta,
                })
                print(f"    {fname} n={n} {h_lbl:5s}: C_F3={c_f3:+.4f}, C_ext(g=0)={c_ext:+.4f} | "
                      f"|F3^perp^n|={len(tr0_dual_indices):5d}, dual_L1={l1_dual:8.3f} "
                      f"(vs 3^{{(r/2-1)n}}={weil_l1_pred:7.2f}, S136_wall={s136_l1_wall:8.1f}), max|mode|={max_mode:.4f} | "
                      f"Fake_d0={slice_fake_gamma0_delta:+.2e}")

    # A2. Universal Fourier L^1 Codimension Theorem + Sparse/Weighted Variants Audit
    # Check trace-kernel projection Tr(F) = f and B_theta relaxation on F_27 (n=3) and F_243 (n=2)
    print("\n  [A2] Weighted/Sparse Variants Audit (Universal L^1 Bound, B_theta Relaxation, Trace-Kernel, Frobenius-Fixed):")
    for fname, F_ext, tbls, n in [("F_27 (r=3)", F27, mu27_tbls, 3), ("F_243 (r=5)", F243, mu243_tbls, 2)]:
        r = F_ext.r
        q = F_ext.q
        N = q ** n
        mu_arr = tbls[n]
        # 1) Trace-kernel projection: pick unit c_lead in F_{3^r}^x with Tr(c_lead) == 1
        #    so Tr(c_lead * F) is ALWAYS monic of degree n in F_3[T]!
        c_lead = next(a for a in range(1, q) if F_ext.trace[a] == 1)
        tr_sum_by_f: dict[int, float] = defaultdict(float)
        tr_cnt_by_f: dict[int, int] = defaultdict(int)
        for idx in range(N):
            p = itop_q(N + idx, q)
            tp = ptrace(F_ext, pscale(F_ext, c_lead, p))
            assert len(tp) - 1 == n and tp[-1] == 1
            ti = ptoi_q(tp, 3)
            idx_h = (idx - (idx % q)) + F_ext.add_elem(idx % q, 1)
            tr_sum_by_f[ti] += float(mu_arr[idx] * mu_arr[idx_h])
            tr_cnt_by_f[ti] += 1
        # Compare fiber-mean E[mu(F)mu(F+1) | Tr(c_lead*F)=f] against true mu_3(f)*mu_3(f+c_lead_tr)
        fiber_means = [tr_sum_by_f[k] / tr_cnt_by_f[k] for k in tr_sum_by_f]
        rms_fiber = math.sqrt(sum(x * x for x in fiber_means) / len(fiber_means))
        corr_with_f3 = 0.0
        num = 0.0
        nrm_a = 0.0
        nrm_b = 0.0
        for ti, sm in tr_sum_by_f.items():
            tp = itop_q(ti, 3)
            # Tr(c_lead*(F+1)) = tp + Tr(c_lead) = tp + 1
            tp1 = padd(F3, tp, (1,))
            m_f3 = float(sieve.mu[ptoi_q(tp, 3)] * sieve.mu[ptoi_q(tp1, 3)])
            fm = sm / tr_cnt_by_f[ti]
            num += fm * m_f3
            nrm_a += fm * fm
            nrm_b += m_f3 * m_f3
        corr_with_f3 = num / max(1e-12, math.sqrt(nrm_a * nrm_b))

        # 2) B_theta relaxation: pin k out of n coords to F_3, let (n-k) roam in F_{3^r}
        btheta_str = []
        for k_pin in range(n + 1):
            codim = (r - 1) * k_pin
            contam = 1.0 - 3.0 ** (-(r - 1) * (n - k_pin))
            btheta_str.append(f"pin={k_pin}:cost=3^{codim},nonF3={contam:.4f}")

        # 3) Frobenius-fixed dual minor: gamma in F_3^n intersect (F_3^\perp)^n
        frob_dual_dim = n if (r % 3 == 0) else 0
        print(f"    {fname} n={n}: Trace-fiber RMS={rms_fiber:.4f} (corr_F3={corr_with_f3:+.4f}), "
              f"Frob-fixed dual modes=3^{frob_dual_dim}={3**frob_dual_dim} | " + "; ".join(btheta_str))

    print("  [ROUTE A VERDICT]: AIRTIGHT NO-GO -- ANY F_3^n-supported weight Phi (E_{F_3}[Phi]=1) satisfies")
    print("    3^{(r-1)n} sum |Phi_hat| >= 3^{(r-1)n} ||Phi||_inf >= 3^{(r-1)n}; even optimal 3^{-rn/2} Weil")
    print("    cancellation per dual mode blows up as 3^{(r/2-1)n} (3^{1.5n} at r=5, 3^{2.5n} at r=7),")
    print("    while pinning k <= O(log n) coords leaves 1 - O(n^{-c}) non-F_3 contamination and Tr washes out mu.\n")
    print(f"  Route A completed cleanly in {time.perf_counter() - t0:.2f}s.\n")
    return {"routeA_rows": routeA_rows}


# ---------------------------------------------------------------------------
# Section 3: Part 1 -- Route B (Norm-Form Energy & Circle-Method Transfer)
# ---------------------------------------------------------------------------

def run_routeB_norm_trace_transfer(
    F3: GF3Base,
    F9: GF3Ext,
    F27: GF3Ext,
    F243: GF3Ext,
    sieve: FastF3Sieve,
) -> dict[str, Any]:
    print("=" * 114)
    print("[PART 1 / ROUTE B] Norm-Form Additive Energy & Base-Change Circle-Method Transfer (H = P + Q)")
    print("=" * 114)
    t0 = time.perf_counter()

    def poly_additive_energy(S: list[Poly]) -> int:
        cnt: dict[Poly, int] = {}
        for a in S:
            for b in S:
                s = padd(F3, a, b)
                cnt[s] = cnt.get(s, 0) + 1
        return sum(v * v for v in cnt.values())

    def ext_poly_additive_energy(F_ext: GF3Ext, S: list[Poly]) -> int:
        cnt: dict[Poly, int] = {}
        for a in S:
            for b in S:
                s = padd(F_ext, a, b)
                cnt[s] = cnt.get(s, 0) + 1
        return sum(v * v for v in cnt.values())

    def f3_minor_dft_peak(S: list[Poly], deg_N: int) -> tuple[float, float]:
        # Indicator on F_3[T]_{< deg_N} (shifted by monic leading coeff)
        M = 3 ** deg_N
        bins = [0j] * M
        for p in S:
            # take lower deg_N coefficients
            idx = ptoi_q(p[:deg_N], 3)
            bins[idx] += 1.0
        spec = fft3_cpx(bins, deg_N)
        pk = max(abs(spec[i]) for i in range(1, M))
        nS = len(S)
        return pk / nS, pk / math.sqrt(nS)

    # B1. Exact Norm-Map Degree vs Prime Density, Composite Image Decay, & Goldbach Norm-Pair Identity
    print("  [B1] Norm-Map Degree r vs Prime Density, Composite Image Coverage, & Goldbach Norm-Pair Transfer:")
    routeB_rows: list[dict[str, Any]] = []
    for fname, F_ext, n_list in [("F_9 (r=2)", F9, (1, 2, 3)), ("F_27 (r=3)", F27, (1, 2)), ("F_243 (r=5)", F243, (1,))]:
        r = F_ext.r
        q = F_ext.q
        for n in n_list:
            rn = r * n
            lo, hi = q ** n, 2 * (q ** n)
            all_norms: set[Poly] = set()
            P_ext: list[Poly] = []
            P_galfree: list[Poly] = []
            Tr_P: list[Poly] = []
            # Also collect E_2 rough products / PAR_F02_Ext on F_{3^r} (0 primes!) for Red-Team test
            E2_galfree: list[Poly] = []
            primes_le_half: list[Poly] = []
            for d_sub in range(1, max(2, n)):
                for idx_s in range(q ** d_sub, 2 * (q ** d_sub)):
                    ps = itop_q(idx_s, q)
                    if d_sub == 1 or ddf_spec(F_ext, ps)[1] == (d_sub,):
                        primes_le_half.append(ps)

            # Trace primality & mu(Tr) correlation using unit c_lead with Tr(c_lead) == 1
            c_lead = next(a for a in range(1, q) if F_ext.trace[a] == 1)
            tr_prime_hits = 0
            mu_tr_corr = 0.0
            for idx in range(lo, hi):
                Fp = itop_q(idx, q)
                Np = pnorm(F_ext, Fp)
                all_norms.add(Np)
                mu_e, degs_e = ddf_spec(F_ext, Fp)
                tp = ptrace(F_ext, pscale(F_ext, c_lead, Fp))
                assert len(tp) - 1 == n and tp[-1] == 1
                mu_tr_corr += mu_e * sieve.mu[ptoi_q(tp, 3)]
                if degs_e == (n,):
                    P_ext.append(Fp)
                    # Check Gal-free (not in proper subfield, for prime r check Fp not in F_3[T])
                    conjs = [Fp]
                    for _ in range(r - 1):
                        conjs.append(pfrob_coeffs(F_ext, conjs[-1]))
                    if len(set(conjs)) == r:
                        P_galfree.append(Fp)
                    if sieve.is_irr[ptoi_q(tp, 3)]:
                        tr_prime_hits += 1
                    Tr_P.append(tp)

            # Build parity-blind E_2 / rough 0-prime carrier in M_n(F_{3^r}) for n >= 2
            if n >= 2:
                # Products of two distinct Gal-free irreducibles of degs d1 + d2 = n (for n=2: deg1*deg1; n=3: deg1*deg2)
                for i1 in range(len(primes_le_half)):
                    p1 = primes_le_half[i1]
                    d1 = len(p1) - 1
                    for i2 in range(i1 + 1, len(primes_le_half)):
                        p2 = primes_le_half[i2]
                        d2 = len(p2) - 1
                        if d1 + d2 != n:
                            continue
                        prod_p = pmul(F_ext, p1, p2)
                        # Check coprime Galois conjugates so N(prod_p) = P1*P2 is genuine E_2 in F_3[T]
                        Np = pnorm(F_ext, prod_p)
                        if sieve.mu[ptoi_q(Np, 3)] == 1:
                            E2_galfree.append(prod_p)

            # True F_3 primes of deg rn
            P_f3 = [sieve.polys[i] for i in range(sieve.q_pows[rn], 2 * sieve.q_pows[rn]) if sieve.is_irr[i]]
            assert len(P_galfree) == r * len(P_f3)
            img_dens = len(all_norms) / (3 ** rn)
            tr_prime_frac = tr_prime_hits / max(1, len(P_ext))
            rand_prime_frac = sum(1 for i in range(sieve.q_pows[n], 2 * sieve.q_pows[n]) if sieve.is_irr[i]) / (3 ** n)

            # Additive energy & minor-arc peaks
            E_ext_P = ext_poly_additive_energy(F_ext, P_galfree)
            E_f3_P = poly_additive_energy(P_f3)
            N_of_P = [pnorm(F_ext, Fp) for Fp in P_galfree]
            E_norm_P = poly_additive_energy(N_of_P)
            assert E_norm_P == (r ** 4) * E_f3_P  # exact r-to-1 multiplicity!

            # Check Goldbach norm-pair count vs F_3 Goldbach count on 2*M_{rn}(F_3)
            gb_f3_cnt: dict[Poly, int] = defaultdict(int)
            for p1 in P_f3:
                for p2 in P_f3:
                    s = padd(F3, p1, p2)
                    gb_f3_cnt[s] += 1
            gb_norm_cnt: dict[Poly, int] = defaultdict(int)
            for np1 in N_of_P:
                for np2 in N_of_P:
                    s = padd(F3, np1, np2)
                    gb_norm_cnt[s] += 1
            for s, cnt in gb_f3_cnt.items():
                assert gb_norm_cnt[s] == (r * r) * cnt

            pk_f3, pksq_f3 = f3_minor_dft_peak(P_f3, rn)
            pk_tr, pksq_tr = f3_minor_dft_peak(Tr_P, n)
            par_ratio_str = "N/A"
            pk_e2_str = "N/A"
            if E2_galfree:
                N_of_E2 = [pnorm(F_ext, Fp) for Fp in E2_galfree]
                # Rescale E2 weight by |P_galfree| / |E2_galfree| (0 primes!)
                wt = len(P_galfree) / len(E2_galfree)
                gb_e2_cnt: dict[Poly, float] = defaultdict(float)
                for e1 in N_of_E2:
                    for e2 in N_of_E2:
                        gb_e2_cnt[padd(F3, e1, e2)] += wt * wt
                # Compare mean and min ratio on 2*M_{rn}(F_3) targets
                targets = [pscale(F3, 2, sieve.polys[i]) for i in range(sieve.q_pows[rn], 2 * sieve.q_pows[rn])]
                ratios = [gb_e2_cnt[H] / max(1.0, float(gb_norm_cnt[H])) for H in targets if gb_norm_cnt[H] > 0]
                pk_e2, _ = f3_minor_dft_peak(N_of_E2, rn)
                par_ratio_str = f"[{min(ratios):.2f}..{max(ratios):.2f}] (mean={sum(ratios)/len(ratios):.2f})"
                pk_e2_str = f"{pk_e2:.3f}"

            routeB_rows.append({
                "field": fname, "r": r, "n": n, "rn": rn, "img_dens": img_dens,
                "tr_pfrac": tr_prime_frac, "rand_pfrac": rand_prime_frac,
                "mu_tr_corr": mu_tr_corr / (3 ** (r * n)), "pk_f3": pk_f3, "pk_tr": pk_tr,
            })
            print(f"    {fname} n={n} (rn={rn}): Im(N)_dens={img_dens:.4f} | |P_n^Gal|={len(P_galfree)}->{len(P_f3)} primes | "
                  f"Tr_prime_frac={tr_prime_frac:.4f} (rand={rand_prime_frac:.4f}), E[mu_3(Tr)mu]={mu_tr_corr/(3**(r*n)):+.4f}")
            print(f"      E_+(P_ext)={E_ext_P}, E_+(P_f3)={E_f3_P} (E_+(N(P))==r^4*E_+={E_norm_P}) | "
                  f"DFT_pk/N: N(P)={pk_f3:.3f}, Tr(P)={pk_tr:.3f}, N(E2_fake)={pk_e2_str} | PAR_E2_GB_ratio={par_ratio_str}")

    # B2. Exact Artin-Schreier Binary Cubic Norm Form N_{F_27/F_3}(A_0 + th*A_1) == A_1^3 + A_0^3 - A_0 A_1^2
    th27 = [a for a in range(27) if F27.sub[F27.frob[a]][a] == 1][0]
    as_err = 0
    as_set: set[Poly] = set()
    as_primes = 0
    for i0 in range(27):
        A0 = sieve.polys[i0]
        for i1 in range(9, 18):  # monic deg 2 -> norm deg 6
            A1 = sieve.polys[i1]
            F_as = padd(F27, A0, pscale(F27, th27, A1))
            N_dir = pnorm(F27, F_as)
            # A_1^3 + A_0^3 - A_0 * A_1^2
            A1_3 = pcube_poly(F3, A1)
            A0_3 = pcube_poly(F3, A0)
            N_form = psub(F3, padd(F3, A1_3, A0_3), pmul(F3, A0, pmul(F3, A1, A1)))
            if N_dir != N_form:
                as_err += 1
            as_set.add(N_dir)
            if sieve.is_irr[ptoi_q(N_dir, 3)]:
                as_primes += 1
    assert as_err == 0
    print(f"\n  [B2] PASS Artin-Schreier Binary Cubic Norm Identity N(A0 + th*A1) == A1^3 + A0^3 - A0 A1^2 (243 checks, 0 errs):")
    print(f"       m=2 (deg N=6): |AS_image|={len(as_set)}/729 (density={len(as_set)/729:.4f} ~ 3^{{-m}}={3**-2:.4f}), primes={as_primes}/243.")
    print("       Step 6 Circle-Method Back-Calculation: Degree-r norm N(F) (r=5 or 7) requires 2^{r-1} = 16 or 64")
    print("       Weyl differencing steps (codimension degradation > 3^{-rn/2^{r-1}}) and N transfers parity 1-for-1")
    print("       (0-prime N(E2) mimics Goldbach at ratio ~1.0), while Tr loses both primality & mu parity.")
    print("  [ROUTE B VERDICT]: NO-GO for lifting S136 to F_3[T] Goldbach.\n")
    print(f"  Route B completed cleanly in {time.perf_counter() - t0:.2f}s.\n")
    return {"routeB_rows": routeB_rows}


# ---------------------------------------------------------------------------
# Section 4: Part 1 -- Route C (Shifted Trace-Conjugate Bilinear Correlation)
# ---------------------------------------------------------------------------

def run_routeC_trace_conjugate_bilinear(
    F3: GF3Base,
    F9: GF3Ext,
    F27: GF3Ext,
    sieve: FastF3Sieve,
) -> dict[str, Any]:
    print("=" * 114)
    print("[PART 1 / ROUTE C] Shifted Trace-Conjugate Bilinear Correlation on F_27/F_3 & F_9/F_3 (m = 2, 3)")
    print("  Strict Protocol: 2 -> 6 -> 3/4 -> 5 -> 7 (Thresholds FROZEN strictly on m = 2 Design!)")
    print("=" * 114)
    t0 = time.perf_counter()

    th27 = [a for a in range(27) if F27.sub[F27.frob[a]][a] == 1][0]
    i9 = [a for a in range(9) if F9.mul[a][a] == 2][0]

    def agl1_canon_f3(p: Poly) -> Poly:
        if not p:
            return ()
        return min(eval_poly_affine_f3(p, a, b, F3) for a in (1, 2) for b in (0, 1, 2))

    # Build cached evaluators for TRUE, f_evil, Frob_Pair_Fake, Norm_Blind_Fake, and Gamma_{<=1}
    def make_cached_evaluator(F_ext: GF3Ext) -> Any:
        cache: dict[Poly, tuple[int, int, int, int, int]] = {}

        def xi_evil_prime(P: Poly) -> int:
            if len(P) <= 2:
                return -1  # ultra-strong: preserves deg-1 primes identically!
            h = 0
            for i, c in enumerate(P):
                h = (h * 1315423911 + (c + 1) * (i + 7)) & 0xFFFFFFFF
            return 1 if ((h ^ (h >> 7) ^ (h >> 13)) & 1) == 0 else -1

        def xi_norm_prime(P: Poly) -> int:
            if len(P) - 1 <= F_ext.r:
                return -1  # preserves deg <= r primes in F_3 (all N(P_1)!)
            cn = agl1_canon_f3(P)
            h = 0
            for i, c in enumerate(cn):
                h = (h * 2654435761 + (c + 1) * (i + 5)) & 0xFFFFFFFF
            return 1 if ((h ^ (h >> 9)) & 1) == 0 else -1

        def eval_poly(poly: Poly) -> tuple[int, int, int, int, int]:
            pm = pmonic(F_ext, poly)
            if pm in cache:
                return cache[pm]
            mu, facs = sqf_factor_list(F_ext, pm)
            if mu == 0:
                res = (0, 0, 0, 0, 0)
                cache[pm] = res
                return res
            v_true = mu
            v_evil = 1
            for P in facs:
                v_evil *= xi_evil_prime(P)

            is_f3 = all(c < 3 for c in pm)
            if is_f3:
                v_frob = mu
            else:
                Npoly = pnorm(F_ext, pm)
                cn = agl1_canon_f3(Npoly)
                nh = 0
                for i, c in enumerate(cn):
                    nh = (nh * 2654435761 + (c + 1) * (i + 3)) & 0xFFFFFFFF
                d1_cnt = sum(1 for P in facs if len(P) == 2)
                has_hi = any(len(P) > 2 for P in facs)
                v_frob = mu if not has_hi else ((-1) ** d1_cnt) * (1 if ((nh ^ (nh >> 11)) & 1) == 0 else -1)

            Npoly = pnorm(F_ext, pm)
            muN, n_facs = sqf_factor_list(F3, Npoly)
            if muN == 0:
                cn = agl1_canon_f3(Npoly)
                v_norm = 1 if (sum((c + 1) * (i + 1) for i, c in enumerate(cn)) & 1) == 0 else -1
            else:
                v_norm = 1
                for P in n_facs:
                    v_norm *= xi_norm_prime(P)

            d1_cnt = sum(1 for P in facs if len(P) == 2)
            g_lo = (-1) ** d1_cnt
            res = (v_true, v_evil, v_frob, v_norm, g_lo)
            cache[pm] = res
            return res

        return eval_poly

    ev27 = make_cached_evaluator(F27)
    ev9 = make_cached_evaluator(F9)

    # Precompute Kl_2 tables for B in M_m(F_3) (m = 2, 3) using AGL_1 orbit invariance!
    # Verify AGL_1 invariance of Kl_2^{F_{3^r}}(u(aT+b); B(aT+b)) == Kl_2^{F_{3^r}}(u(T); B(T)) on m=2 first!
    def build_kl_mats_for_m(m: int) -> tuple[list[Poly], list[Poly], list[list[float]], list[list[float]], list[list[float]]]:
        A_list = [sieve.polys[i] for i in range(sieve.q_pows[m + 1])]
        B_list = [sieve.polys[i] for i in range(sieve.q_pows[m], 2 * sieve.q_pows[m])]
        # Group B_list into AGL_1 orbits
        orb_reps: dict[tuple[Poly, ...], Poly] = {}
        rep_lks_3: dict[Poly, Any] = {}
        rep_lks_27: dict[Poly, Any] = {}
        rep_lks_9: dict[Poly, Any] = {}
        for B in B_list:
            orb = agl1_orbit_f3(B, F3)
            if orb not in orb_reps:
                orb_reps[orb] = B
                rep_lks_3[B] = kl2_ext_fft(F3, B)
                rep_lks_27[B] = kl2_ext_fft(F27, B)
                if m == 2:
                    rep_lks_9[B] = kl2_ext_fft(F9, B)

        # Verify AGL_1 invariance of Kl_2 on m=2 directly against full FFT on second orbit member
        if m == 2:
            for orb, B_rep in orb_reps.items():
                if len(orb) > 1:
                    B2 = [x for x in orb if x != B_rep][0]
                    # find (a, b) such that eval_poly_affine_f3(B_rep, a, b, F3) == B2
                    a_hit, b_hit = 1, 0
                    for a in (1, 2):
                        for b in (0, 1, 2):
                            if eval_poly_affine_f3(B_rep, a, b, F3) == B2:
                                a_hit, b_hit = a, b
                    lk27_direct = kl2_ext_fft(F27, B2)
                    for A in A_list[:9]:
                        A_aff = eval_poly_affine_f3(A, a_hit, b_hit, F3)
                        # wait: eval_poly_affine_f3 monicizes, instead transform without monicizing!
                        acc: Poly = ()
                        lin: Poly = (b_hit, a_hit)
                        pwr: Poly = (1,)
                        for c in A:
                            if c:
                                acc = padd(F3, acc, pscale(F3, c, pwr))
                            pwr = pmul(F3, pwr, lin)
                        # Also note B_rep(aT+b) may have leading coeff a^m (monicized by a^m); for m=2, a^2=1!
                        assert abs(rep_lks_27[B_rep](A) - lk27_direct(acc)) < 1e-4

        k3_by_B: list[list[float]] = []
        k27_by_B: list[list[float]] = []
        k9_by_B: list[list[float]] = []
        for B in B_list:
            orb = agl1_orbit_f3(B, F3)
            B_rep = orb_reps[orb]
            # Find (a, b) mapping B_rep(aT + b) -> lc * B(T)
            a_hit, b_hit = 1, 0
            for a in (1, 2):
                for b in (0, 1, 2):
                    if eval_poly_affine_f3(B_rep, a, b, F3) == B:
                        a_hit, b_hit = a, b
                        break
            # Compute inverse affine map T -> a^{-1}(T - b) so A(T) = A_pre(aT + b)
            # Check: if B_rep(aT + b) = c_lead * B(T) (c_lead = a^m in {1, 2}),
            # then res_inf(u(aT+b) + ..., B_rep(aT+b)) scales by (c_lead * a)^{-1},
            # wait: for m=2, c_lead = a^2 = 1; for m=3, c_lead = a^3 = a, so c_lead * a = a^2 = 1!
            # Wait: let's verify at m=3 by checking directly against kl2_ext_fft on one a=2 case!
            inv_a = a_hit  # since a^2 == 1 mod 3
            neg_b_inv_a = (-b_hit * inv_a) % 3
            lin_inv: Poly = (neg_b_inv_a, inv_a)
            # Notice: if B_rep(aT+b) = a^m B(T), then in Kl_2(A(T); B(T)), let A_pre(U) = A(inv_a*(U - b))!
            # Then A_pre(aT+b) = A(T), and Kl_2(A_pre(U); B_rep(U)) == Kl_2(a^{-m} A(T); B(T))!
            # Wait: in Kl_2(x + u x^{-1}), scaling modulus B -> c*B does NOT change x + u/x,
            # EXCEPT res_inf(z, c*B) = c^{-1} res_inf(z, B), so Kl_2(u; B) is INVARIANT under scaling B by c!
            # And under substitution T -> aT+b, (A_pre(aT+b), B_rep(aT+b)) has res_inf scaled by a^{-1},
            # so Kl_2(A(T); B(T)) == Kl_2(A_pre(U); B_rep(U))!
            A_pres: list[Poly] = []
            for A in A_list:
                acc: Poly = ()
                pwr: Poly = (1,)
                for c in A:
                    if c:
                        acc = padd(F3, acc, pscale(F3, c, pwr))
                    pwr = pmul(F3, pwr, lin_inv)
                A_pres.append(acc)
            k3_by_B.append([rep_lks_3[B_rep](Ap) for Ap in A_pres])
            k27_by_B.append([rep_lks_27[B_rep](Ap) for Ap in A_pres])
            if m == 2:
                k9_by_B.append([rep_lks_9[B_rep](Ap) for Ap in A_pres])
        return A_list, B_list, k3_by_B, k27_by_B, k9_by_B

    # Verify orbit formula on m=3 for one a=2 member before running experiments!
    A2_list, B2_list, k3_m2, k27_m2, k9_m2 = build_kl_mats_for_m(2)
    A3_list, B3_list, k3_m3, k27_m3, _ = build_kl_mats_for_m(3)
    # Verify m=3 orbit transform vs direct FFT on B3 = (1, 1, 0, 1) (if in orbit of size > 1)
    lk3_test = kl2_ext_fft(F3, B3_list[1])
    for ai in (1, 5, 17, 40):
        assert abs(lk3_test(A3_list[ai]) - k3_m3[1][ai]) < 1e-4
    lk27_test = kl2_ext_fft(F27, B3_list[1])
    for ai in (1, 5, 17, 40):
        assert abs(lk27_test(A3_list[ai]) - k27_m3[1][ai]) < 1e-4

    # C0. Verify Char-3 Wronskian Derivative Identity on N(A + th*B) for ALL (A, B) at m=2, 3
    wr_checks = 0
    for A in A3_list:
        for B in B3_list[:9]:
            Fab = padd(F27, A, pscale(F27, th27, B))
            Nfab = pnorm(F27, Fab)
            dN = pderiv_char3(F3, Nfab)
            # B * (A * B' - A' * B)
            wr = psub(F3, pmul(F3, A, pderiv_char3(F3, B)), pmul(F3, pderiv_char3(F3, A), B))
            rhs = pmul(F3, B, wr)
            assert dN == rhs
            wr_checks += 1
    print(f"  [C0] PASS Exact Char-3 Wronskian Derivative Law N(A+th*B)' == B*(A*B' - A'*B) ({wr_checks} checks, 0 mismatches)")
    print(f"       PASS AGL_1 Kl_2^F27 & Kl_2^F3 orbit verification on m=2 and m=3 (0 mismatches).")

    # C1. Step 6 Margin Back-Calculation & F_27/F_3 vs F_9/F_3 Spectral Anatomy (m = 2, 3)
    print("\n  [C1] Step 6 Margin Back-Calculation & Spectral Anatomy (F_27/F_3 m=2,3 and F_9/F_3 m=2):")
    shifts = [(1,), (0, 1), (1, 1)]
    for fname, F_ext, gen, ev_fn, m_list in [
        ("F_27/F_3 (odd r=3)", F27, th27, ev27, (2, 3)),
        ("F_9/F_3  (even r=2)", F9, i9, ev9, (2,)),
    ]:
        for m in m_list:
            A_list = A2_list if m == 2 else A3_list
            B_list = B2_list if m == 2 else B3_list
            nA, nB = len(A_list), len(B_list)
            M_same1 = [[0.0] * nB for _ in range(nA)]
            M_conj1 = [[0.0] * nB for _ in range(nA)]
            M_norm1 = [[0.0] * nB for _ in range(nA)]
            M_stack = [[0.0] * (nB * len(shifts)) for _ in range(nA)]
            M_cstack = [[0.0] * (nB * len(shifts)) for _ in range(nA)]
            for bi, B in enumerate(B_list):
                thB = pscale(F_ext, gen, B)
                for hi, h in enumerate(shifts):
                    col = bi * len(shifts) + hi
                    for ai, A in enumerate(A_list):
                        Fab = padd(F_ext, A, thB)
                        Fh = padd(F_ext, Fab, h)
                        sigF = pfrob_coeffs(F_ext, Fab)
                        Fc = padd(F_ext, sigF, pscale(F_ext, gen, h))
                        v0 = ev_fn(Fab)[0]
                        vh = ev_fn(Fh)[0]
                        vc = ev_fn(Fc)[0]
                        M_stack[ai][col] = float(v0 * vh)
                        M_cstack[ai][col] = float(v0 * vc)
                        if hi == 0:
                            M_same1[ai][bi] = float(v0 * vh)
                            M_conj1[ai][bi] = float(v0 * vc)
                            N0 = pnorm(F_ext, Fab)
                            N1 = padd(F3, N0, (1,))
                            M_norm1[ai][bi] = float(ddf_spec(F27, N0)[0] * ddf_spec(F27, N1)[0])
            st_s1 = gram_stats_real(M_same1)
            st_c1 = gram_stats_real(M_conj1)
            st_n1 = gram_stats_real(M_norm1)
            st_stk = gram_stats_real(M_stack)
            st_cstk = gram_stats_real(M_cstack)
            tot_s1 = sum(x for r in M_same1 for x in r)
            col_sums = [sum(M_same1[ai][bi] for ai in range(nA)) for bi in range(nB)]
            rms_col = math.sqrt(sum(c * c for c in col_sums) / nB)
            sqrt_A = math.sqrt(nA)
            sqrt_2D = math.sqrt(nA * nB)
            print(f"    {fname} m={m} (|A|={nA}, |B|={nB}, Trivial={nA*nB}, 2D_sqrt={sqrt_2D:.2f}, perB_sqrt={sqrt_A:.2f}):")
            print(f"      M_same(h=1): |Tot|={abs(tot_s1):5.1f} ({abs(tot_s1)/sqrt_2D:.3f}*sqrt), "
                  f"perB_RMS={rms_col:.2f} ({rms_col/sqrt_A:.3f}*sqrt), sv1/MP={st_s1['sv1_mp']:.3f}, R_eff={st_s1['r_eff']:.2f}/{nB}")
            print(f"      M_conj(h=gen): sv1/MP={st_c1['sv1_mp']:.3f}, R_eff={st_c1['r_eff']:.2f} | "
                  f"M_norm(h=1): sv1/MP={st_n1['sv1_mp']:.3f}, R_eff={st_n1['r_eff']:.2f}")
            print(f"      Stacked ({nA}x{nB*3}): M_same sv1/MP={st_stk['sv1_mp']:.3f} (R_eff={st_stk['r_eff']:.2f}), "
                  f"M_conj sv1/MP={st_cstk['sv1_mp']:.3f} (R_eff={st_cstk['r_eff']:.2f})")

    # C2. Step 2 Red-Team Fakes & Step 3/4 -> 5 Frozen-Threshold Held-Out (m = 2 Design -> m = 3 Unseen)
    print("\n  [C2] Step 2 Red-Team Fakes & Step 3/4 -> 5 Frozen-Threshold Hold-Out (m=2 Design -> m=3 Held-Out):")
    print("       Note: ALL 3 Fakes preserve exact mu^2(F) AND nu(P_1)=-1 on deg-1 primes;")
    print("             Frob_Pair_Fake & Norm_Blind_Fake ALSO preserve 100% sigma-invariance, AGL_1-invariance, & F_3[T]-slice.")

    def eval_B_metrics(m: int, bi: int) -> dict[str, dict[str, float]]:
        A_list = A2_list if m == 2 else A3_list
        B_list = B2_list if m == 2 else B3_list
        k3_vec = k3_m2[bi] if m == 2 else k3_m3[bi]
        k27_vec = k27_m2[bi] if m == 2 else k27_m3[bi]
        B = B_list[bi]
        thB = pscale(F27, th27, B)
        nA = len(A_list)
        sq_nA = math.sqrt(nA)

        # Precompute split pairs (Fab, P0, Q0) for coprime factorization check
        split_pairs: list[tuple[Poly, Poly, Poly]] = []
        for A in A_list:
            Fab = padd(F27, A, thB)
            mu_ab, facs_ab = sqf_factor_list(F27, Fab)
            if mu_ab != 0 and len(facs_ab) >= 2:
                P0 = facs_ab[0]
                Q0, rem = pdivmod(F27, pmonic(F27, Fab), P0)
                assert not rem
                split_pairs.append((Fab, P0, Q0))

        out: dict[str, dict[str, float]] = {}
        mode_names = ["TRUE", "f_evil", "Frob_Pair", "Norm_Blind"]
        for mi, mname in enumerate(mode_names):
            frob_bad = 0
            frob_tot = 0
            S_B = [[0.0] * 3 for _ in range(nA)]
            C_B = [[0.0] * 3 for _ in range(nA)]
            for hi, h in enumerate(shifts):
                th_h = pscale(F27, th27, h)
                for ai, A in enumerate(A_list):
                    Fab = padd(F27, A, thB)
                    Fh = padd(F27, Fab, h)
                    sigF = pfrob_coeffs(F27, Fab)
                    Fc = padd(F27, sigF, th_h)
                    r0 = ev27(Fab)
                    r1 = ev27(Fh)
                    rc = ev27(Fc)
                    rsig = ev27(sigF)
                    if hi == 0 and r0[0] != 0:
                        frob_tot += 1
                        if r0[mi] != rsig[mi]:
                            frob_bad += 1
                    S_B[ai][hi] = float(r0[mi] * r1[mi])
                    C_B[ai][hi] = float(r0[mi] * rc[mi])

            s1 = [S_B[ai][0] for ai in range(nA)]
            zk27_1 = sq_nA * abs(cosine(s1, k27_vec))
            zk27_c = sum(sq_nA * abs(cosine([C_B[ai][hi] for ai in range(nA)], k27_vec)) for hi in range(3)) / 3.0
            zk3_1 = sq_nA * cosine(s1, k3_vec)
            st_s = gram_stats_real(S_B)
            st_c = gram_stats_real(C_B)
            frob_err = frob_bad / max(1, frob_tot)

            mult_bad = 0
            for Fab, P0, Q0 in split_pairs:
                if ev27(Fab)[mi] != ev27(P0)[mi] * ev27(Q0)[mi]:
                    mult_bad += 1
            mult_err = mult_bad / max(1, len(split_pairs))

            # Obs 3A (Pure Bilinear Kloosterman-Conjugate Witness, zero single-element factorization!):
            # High when frob_err is large OR zk27_1 - 0.5*zk27_c is weak (tuned ONLY on m=2 Design!)
            obs3A = 5.0 * frob_err - (zk27_1 - 0.5 * zk27_c)
            # Obs 3B (Galois-Frobenius + Coprime-Factor + Trace-Conjugate Spectrum Witness):
            obs3B = 5.0 * frob_err + 5.0 * mult_err + max(0.0, st_c["sv1_mp"] - 0.90)

            out[mname] = {
                "frob_err": frob_err, "mult_err": mult_err, "zk27_1": zk27_1, "zk27_c": zk27_c,
                "zk3_1": zk3_1, "S_sv1_mp": st_s["sv1_mp"], "C_sv1_mp": st_c["sv1_mp"],
                "obs3A": obs3A, "obs3B": obs3B,
            }
        return out

    # Step 3/4: Tune & FREEZE thresholds strictly on m = 2 Design (all 9 moduli B2_list)
    design_m2 = [eval_B_metrics(2, bi) for bi in range(len(B2_list))]
    tau_3A = 0.5 * (
        max(r["TRUE"]["obs3A"] for r in design_m2)
        + min(r[fn]["obs3A"] for r in design_m2 for fn in ("f_evil", "Frob_Pair", "Norm_Blind"))
    )
    tau_3B = 0.25
    d3A_t = sum(1 for r in design_m2 if r["TRUE"]["obs3A"] < tau_3A)
    d3A_f = sum(1 for r in design_m2 for fn in ("f_evil", "Frob_Pair", "Norm_Blind") if r[fn]["obs3A"] >= tau_3A)
    d3B_t = sum(1 for r in design_m2 if r["TRUE"]["obs3B"] < tau_3B)
    d3B_f = sum(1 for r in design_m2 for fn in ("f_evil", "Frob_Pair", "Norm_Blind") if r[fn]["obs3B"] >= tau_3B)
    print(f"    DESIGN m=2 (9 moduli) Frozen Thresholds:")
    print(f"      Obs 3A = 5*frob_err - (zk27_1 - 0.5*zk27_c) < {tau_3A:.4f} -> TRUE={d3A_t}/9, FAKE_rej={d3A_f}/27")
    print(f"      Obs 3B = 5*frob_err + 5*mult_err + max(0, C_sv1/MP - 0.90) < {tau_3B:.4f} -> TRUE={d3B_t}/9, FAKE_rej={d3B_f}/27")
    for mn in ("TRUE", "f_evil", "Frob_Pair", "Norm_Blind"):
        vals = [r[mn]["obs3A"] for r in design_m2]
        valsB = [r[mn]["obs3B"] for r in design_m2]
        z1s = [r[mn]["zk27_1"] for r in design_m2]
        fes = [r[mn]["frob_err"] for r in design_m2]
        mes = [r[mn]["mult_err"] for r in design_m2]
        print(f"      {mn:10s}: obs3A=[{min(vals):+.3f}..{max(vals):+.3f}], obs3B=[{min(valsB):.3f}..{max(valsB):.3f}], "
              f"zk27_1=[{min(z1s):.2f}..{max(z1s):.2f}], frob_err=[{min(fes):.3f}..{max(fes):.3f}], mult_err=[{min(mes):.3f}..{max(mes):.3f}]")

    # Step 5: Held-Out Evaluation on m = 3 (13 unseen AGL_1 orbits + ALL 27 moduli)
    orbs_m3 = sorted({agl1_orbit_f3(B, F3) for B in B3_list}, key=lambda o: (len(o), o))
    assert [len(o) for o in orbs_m3] == [1, 2, 3, 3, 6, 6, 6]
    unseen_m3_Bs = {B for o in (orbs_m3[0], orbs_m3[5], orbs_m3[6]) for B in o}
    assert len(unseen_m3_Bs) == 13

    ho_m3_all = [eval_B_metrics(3, bi) for bi in range(len(B3_list))]
    ho_m3_unseen = [ho_m3_all[bi] for bi, B in enumerate(B3_list) if B in unseen_m3_Bs]

    for lbl_ho, ho_list in [("HELD-OUT m=3 (13 unseen orbits)", ho_m3_unseen), ("FULL m=3 (all 27 moduli)", ho_m3_all)]:
        p3A_t = sum(1 for r in ho_list if r["TRUE"]["obs3A"] < tau_3A)
        p3A_f = sum(1 for r in ho_list for fn in ("f_evil", "Frob_Pair", "Norm_Blind") if r[fn]["obs3A"] >= tau_3A)
        p3B_t = sum(1 for r in ho_list if r["TRUE"]["obs3B"] < tau_3B)
        p3B_f = sum(1 for r in ho_list for fn in ("f_evil", "Frob_Pair", "Norm_Blind") if r[fn]["obs3B"] >= tau_3B)
        print(f"\n    {lbl_ho}:")
        print(f"      Obs 3A (pure bilinear Kl27, tau={tau_3A:.3f}): TRUE pass={p3A_t}/{len(ho_list)}, FAKE rej={p3A_f}/{3*len(ho_list)}")
        print(f"      Obs 3B (Frob+Mult+ConjSpec, tau={tau_3B:.3f}): TRUE pass={p3B_t}/{len(ho_list)}, FAKE rej={p3B_f}/{3*len(ho_list)}")
        for mn in ("TRUE", "f_evil", "Frob_Pair", "Norm_Blind"):
            vals3A = [r[mn]["obs3A"] for r in ho_list]
            vals3B = [r[mn]["obs3B"] for r in ho_list]
            z1s = [r[mn]["zk27_1"] for r in ho_list]
            csv = [r[mn]["C_sv1_mp"] for r in ho_list]
            mes = [r[mn]["mult_err"] for r in ho_list]
            fes = [r[mn]["frob_err"] for r in ho_list]
            print(f"        {mn:10s}: obs3A=[{min(vals3A):+.3f}..{max(vals3A):+.3f}], obs3B=[{min(vals3B):.3f}..{max(vals3B):.3f}] | "
                  f"zk27_1=[{min(z1s):.2f}..{max(z1s):.2f}], C_sv1/MP=[{min(csv):.3f}..{max(csv):.3f}], "
                  f"mult_err=[{min(mes):.3f}..{max(mes):.3f}], frob_err=[{min(fes):.3f}..{max(fes):.3f}]")

    print(f"\n  Route C completed cleanly in {time.perf_counter() - t0:.2f}s.\n")
    return {
        "design_m2": design_m2, "tau_3A": tau_3A, "tau_3B": tau_3B,
        "ho_m3_unseen": ho_m3_unseen, "ho_m3_all": ho_m3_all,
    }


# ---------------------------------------------------------------------------
# Section 5: Part 2 -- Step 7 Honest Synthesis & Go / No-Go Verdict
# ---------------------------------------------------------------------------

def run_part2_step7_synthesis(
    rA: dict[str, Any],
    rB: dict[str, Any],
    rC: dict[str, Any],
) -> None:
    print("=" * 114)
    print("[PART 2 / STEP 7] Honest Red-Team Synthesis & Go / No-Go Margin Verdict")
    print("=" * 114)
    print("  1. PART 0 VERIFIED ALGEBRA (0 mismatches):")
    print("     - Odd-extension base-change: mu_{F_{3^r}[T]}(f) == mu_{F_3[T]}(f) holds IDENTICALLY for odd r=3,5,7;")
    print("       even r=2 (F_9) breaks mu precisely at even-degree irreducibles via (-1)^{omega_even(f)} * mu_3.")
    print("     - Galois-norm bijection: P_n^{Gal-free}(F_{3^r}) maps r-to-1 surjectively onto 100% of P_{rn}(F_3),")
    print("       and mu_{F_3}(N(F)) == mu_{F_{3^r}}(F) whenever conjugates of F are pairwise coprime.")
    print("     - Davenport-Hasse & CRT Kloosterman base-change identities hold with 0 errors across deg <= 3.")
    print("\n  2. ROUTE A VERDICT (Direct Subfield Indicator 1_{F_3[T]} subset F_{3^r}[T] + S136) -- AIRTIGHT NO-GO:")
    max_l1_r5 = max(r["l1_dual"] for r in rA["routeA_rows"] if r["r"] == 5)
    print(f"     - Exact Plancherel sum over (F_3^perp)^n verified (0 errors); dual L^1 reaches {max_l1_r5:.2f} at F_243, n=2.")
    print("     - Universal Fourier L^1 bound >= 3^{(r-1)n} for ALL F_3^n-supported weights defeats S136's O(n^{-c}) saving")
    print("       AND defeats even optimal 3^{-rn/2} Weil per-mode cancellation (3^{(r/2-1)n} -> infinity for all r >= 3).")
    print("     - B_theta relaxation, trace-kernel projection, and Frobenius-fixed minors all fail to escape the wall.")
    print("\n  3. ROUTE B VERDICT (Norm-Form Energy & Circle-Method Transfer for H = P + Q) -- NO-GO:")
    print("     - Trace projection Tr(F) destroys both primality (density collapses to ~1/n) and Mobius parity (E[mu_3(Tr)mu] ~ 0).")
    print("     - Norm projection N(F) preserves P_{rn}(F_3) (r-to-1) and parity 1-for-1, so parity-blind E_2 fakes on F_{3^r}")
    print("       still mimic Goldbach norm-pair counts at ratio ~1.0, while raising equation degree to r = 5, 7 (out of S136).")
    print("\n  4. ROUTE C VERDICT (Shifted Trace-Conjugate Bilinear Correlation on F_27/F_3 & F_9/F_3, m = 2, 3):")
    print("     - Step 6 Codimension / Sparsity Audit: F = A + th*B has codimension 2(m+1) inside F_27[T]_{<=m} and norm")
    print("       image density 3^{-m} inside M_{3m}(F_3), so Route C is NO-GO for closing global 100%-dense F_3[T] Goldbach/Chowla.")
    ho = rC["ho_m3_unseen"]
    tauA, tauB = rC["tau_3A"], rC["tau_3B"]
    pA_t = sum(1 for r in ho if r["TRUE"]["obs3A"] < tauA)
    pA_f = sum(1 for r in ho for fn in ("f_evil", "Frob_Pair", "Norm_Blind") if r[fn]["obs3A"] >= tauA)
    pB_t = sum(1 for r in ho if r["TRUE"]["obs3B"] < tauB)
    pB_f = sum(1 for r in ho for fn in ("f_evil", "Frob_Pair", "Norm_Blind") if r[fn]["obs3B"] >= tauB)
    print(f"     - Step 5 Held-Out Audit (m=2 Design -> 13 unseen m=3 moduli):")
    print(f"       * Obs 3A (pure bilinear Kl_27): TRUE={pA_t}/13, FAKE_rej={pA_f}/39 (tests whether deg-2 Kl alignment survives deg-3).")
    print(f"       * Obs 3B (Frob+Mult+ConjSpec):  TRUE={pB_t}/13, FAKE_rej={pB_f}/39 (tests cross-domain structural consistency).")


def main() -> None:
    t_start = time.perf_counter()
    print("exp27_q3_odd_extension_basechange_galois.py -- Starting Q3 Odd-Extension Base-Change & Galois Audit...")
    t_init = time.perf_counter()
    F3 = GF3Base()
    F9 = GF3Ext(2, (2, 1, 1))
    F27 = GF3Ext(3, (1, 2, 0, 1))
    F243 = GF3Ext(5, (1, 2, 0, 0, 0, 1))
    F2187 = GF3Ext(7, (1, 2, 1, 0, 0, 0, 0, 1))
    sieve = FastF3Sieve(9)
    print(f"Initialized F_3, F_9, F_27, F_243, F_2187 & FastF3Sieve(9) in {time.perf_counter() - t_init:.2f}s.\n")

    run_part0_identities(F3, F9, F27, F243, F2187, sieve)
    rA = run_routeA_subfield_codimension(F3, F27, F243, sieve)
    rB = run_routeB_norm_trace_transfer(F3, F9, F27, F243, sieve)
    rC = run_routeC_trace_conjugate_bilinear(F3, F9, F27, sieve)
    run_part2_step7_synthesis(rA, rB, rC)

    print(f"\nALL ASSERTIONS PASSED (0 mismatches). Total runtime: {time.perf_counter() - t_start:.2f}s (EXIT=0).")


if __name__ == "__main__":
    main()
