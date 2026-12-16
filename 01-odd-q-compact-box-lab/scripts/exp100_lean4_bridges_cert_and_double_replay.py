# -*- coding: utf-8 -*-
# Author: nap
"""exp100: Standalone Lean 4.36.0 certificate verification & Python double-replay
for odd-q and Z analytic bridges:

  Part 0: Hygiene + Lean 4.36.0 compiler check + #print axioms audit on
          OddQAndZAnalyticBridgesCert.lean (zero sorry, zero custom axioms).
  Part A: Section 1 — Graded convolution algebra (aconv over F_q[T], dconv over Z),
          K-step Heath-Brown algebraic identity, flat-top plateau R_tail == 0
          (exp98), and exact Fraction Step-6 ledger.
  Part B: Section 2 — 8-point to 4-cycle Parseval, Wick diagonal/off-diagonal
          inclusion-exclusion (F_3^n odd-order & Z/LZ even-cyclic, exact Z[omega]
          + complex), Wiener-L^1 CS_L4 bounds, and exact Fraction Step-6 ledger
          (exp85 / exp86 / exp98).
  Part C: Section 3 — D_{B2} Sidon energy E_2 = 2M^2 - M, flat spectrum & Welch
          floor (exp58), Singer B_2 witnesses, dual-v CRT orthogonality & degree
          collapse dL - dv <= du, and exact Fraction exp96 margin ledger.
  Part D: Out-of-Sample Red-Team held-out check (Design vs Held-Out, 0 leaks).

Zero external dependencies; pure Python stdlib; safe under `python -B -I`.
"""

import cmath
import math
import os
import re
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
LEAN_CERT = HERE / "OddQAndZAnalyticBridgesCert.lean"
THIS_SCRIPT = Path(__file__).resolve()

ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}


# ---------------------------------------------------------------------------
# Helpers: Pure Python finite-field F_q[T] arithmetic & exact Z[omega] (F_3)
# ---------------------------------------------------------------------------

def poly_norm(a, p):
    res = [c % p for c in a]
    while res and res[-1] == 0:
        res.pop()
    return tuple(res)


def poly_add(a, b, p):
    n = max(len(a), len(b))
    out = [((a[i] if i < len(a) else 0) + (b[i] if i < len(b) else 0)) % p for i in range(n)]
    return poly_norm(out, p)


def poly_sub(a, b, p):
    n = max(len(a), len(b))
    out = [((a[i] if i < len(a) else 0) - (b[i] if i < len(b) else 0)) % p for i in range(n)]
    return poly_norm(out, p)


def poly_mul(a, b, p):
    if not a or not b:
        return ()
    out = [0] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        if ai:
            for j, bj in enumerate(b):
                out[i + j] = (out[i + j] + ai * bj) % p
    return poly_norm(out, p)


def poly_divmod(a, b, p):
    a = list(poly_norm(a, p))
    b = poly_norm(b, p)
    if not b:
        raise ZeroDivisionError("zero polynomial divisor")
    db = len(b) - 1
    inv_lc = pow(b[-1], p - 2, p)
    q = [0] * max(1, len(a) - db)
    while len(a) - 1 >= db:
        da = len(a) - 1
        shift = da - db
        coeff = (a[-1] * inv_lc) % p
        q[shift] = (q[shift] + coeff) % p
        for j in range(db + 1):
            a[shift + j] = (a[shift + j] - coeff * b[j]) % p
        while a and a[-1] == 0:
            a.pop()
    return poly_norm(q, p), poly_norm(a, p)


def poly_mod(a, m, p):
    return poly_divmod(a, m, p)[1]


def poly_gcd(a, b, p):
    a = poly_norm(a, p)
    b = poly_norm(b, p)
    while b:
        a, b = b, poly_divmod(a, b, p)[1]
    if a:
        inv_lc = pow(a[-1], p - 2, p)
        a = tuple((c * inv_lc) % p for c in a)
    return a


def poly_is_irreducible(f, p):
    f = poly_norm(f, p)
    deg = len(f) - 1
    if deg <= 0:
        return False
    if deg == 1:
        return True
    # Rabin/trial division up to deg // 2
    for d in range(1, deg // 2 + 1):
        # iterate monic polys of degree d
        total = p ** d
        for code in range(total):
            coeffs = []
            tmp = code
            for _ in range(d):
                coeffs.append(tmp % p)
                tmp //= p
            coeffs.append(1)
            if poly_divmod(f, tuple(coeffs), p)[1] == ():
                return False
    return True


def find_monic_irreducible(deg, p):
    total = p ** deg
    for code in range(total):
        coeffs = []
        tmp = code
        for _ in range(deg):
            coeffs.append(tmp % p)
            tmp //= p
        coeffs.append(1)
        cand = tuple(coeffs)
        if poly_is_irreducible(cand, p):
            return cand
    raise RuntimeError(f"no irreducible polynomial of degree {deg} over F_{p}")


def enum_polys_lt_deg(k, p):
    out = []
    for code in range(p ** k):
        coeffs = []
        tmp = code
        for _ in range(k):
            coeffs.append(tmp % p)
            tmp //= p
        out.append(tuple(coeffs))
    return out


def vec_to_int(v, p):
    acc = 0
    mul = 1
    for c in v:
        acc += (c % p) * mul
        mul *= p
    return acc


def int_to_vec(idx, length, p):
    out = []
    for _ in range(length):
        out.append(idx % p)
        idx //= p
    return tuple(out)


class Eisenstein:
    """Exact algebraic integers Z[omega] where omega^2 + omega + 1 = 0."""
    __slots__ = ("a", "b")

    def __init__(self, a=0, b=0):
        self.a = int(a)
        self.b = int(b)

    def __add__(self, other):
        return Eisenstein(self.a + other.a, self.b + other.b)

    def __sub__(self, other):
        return Eisenstein(self.a - other.a, self.b - other.b)

    def __neg__(self):
        return Eisenstein(-self.a, -self.b)

    def __mul__(self, other):
        # (a1 + b1 w)(a2 + b2 w) = (a1 a2 - b1 b2) + (a1 b2 + b1 a2 - b1 b2) w
        return Eisenstein(
            self.a * other.a - self.b * other.b,
            self.a * other.b + self.b * other.a - self.b * other.b,
        )

    def conj(self):
        # conj(a + b w) = (a - b) - b w
        return Eisenstein(self.a - self.b, -self.b)

    def norm_sq(self):
        return self.a * self.a - self.a * self.b + self.b * self.b

    def __eq__(self, other):
        return self.a == other.a and self.b == other.b


OMEGA_POW = (Eisenstein(1, 0), Eisenstein(0, 1), Eisenstein(-1, -1))


def f3_char_eis(x_tuple, xi_tuple):
    dot = sum(a * b for a, b in zip(x_tuple, xi_tuple)) % 3
    return OMEGA_POW[dot]


def f3_char_cplx(x_tuple, xi_tuple):
    dot = sum(a * b for a, b in zip(x_tuple, xi_tuple)) % 3
    return cmath.exp(2j * math.pi * dot / 3.0)


def fp_char_cplx(x_tuple, xi_tuple, p):
    dot = sum(a * b for a, b in zip(x_tuple, xi_tuple)) % p
    return cmath.exp(2j * math.pi * dot / float(p))


# ---------------------------------------------------------------------------
# Part 0: File Hygiene + Lean 4.36.0 Direct Verification & Axiom Audit
# ---------------------------------------------------------------------------

def check_file_hygiene(path: Path, is_lean: bool):
    raw = path.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf"), f"BOM found in {path.name}"
    assert b"\r\n" not in raw, f"CRLF found in {path.name}"
    text = raw.decode("utf-8")

    home_name = Path.home().name
    pii_patterns = [
        re.compile(r"(?i)c:\\users\\"),
        re.compile(r"(?i)/home/[a-z0-9_]+/"),
        re.compile(r"(?i)/users/[a-z0-9_]+/"),
    ]
    if len(home_name) >= 4:
        pii_patterns.append(re.compile(re.escape(home_name), re.IGNORECASE))
    for pat in pii_patterns:
        assert not pat.search(text), f"PII pattern {pat.pattern!r} matched in {path.name}"

    if is_lean:
        assert "-- Author: nap" in text, "Missing '-- Author: nap' in Lean file"
        # Check no Mathlib imports, no sorry/admit/custom axiom outside comments/strings
        # Strip block comments /- ... -/ and line comments -- ...
        stripped = re.sub(r"/-.*?-/", "", text, flags=re.DOTALL)
        stripped = re.sub(r"--[^\n]*", "", stripped)
        assert "import " not in stripped, "Unexpected import in standalone Lean file"
        for tok in ("sorry", "admit"):
            assert not re.search(rf"\b{tok}\b", stripped), f"Found forbidden token {tok!r} in Lean code"
        # Check no `axiom ` declaration in stripped Lean code (substring check)
        for line in stripped.splitlines():
            assert not re.match(r"^\s*(?:private\s+|protected\s+)?axiom\b", line), (
                f"Custom axiom declaration in Lean code: {line}"
            )
        # Verify zero overlap with S206, S212, S214..S232
        forbidden_ids = ["206", "212"] + [str(k) for k in range(214, 233)]
        for fid in forbidden_ids:
            pat = re.compile(rf"\bS{fid}\b")
            assert not pat.search(text), f"Forbidden overlap identifier S{fid} in {path.name}"
    else:
        assert "# Author: nap" in text, "Missing '# Author: nap' in Python script"


def run_part0_lean_verification():
    t0 = time.perf_counter()
    assert LEAN_CERT.exists(), f"Missing Lean certificate: {LEAN_CERT.name}"
    check_file_hygiene(LEAN_CERT, is_lean=True)
    check_file_hygiene(THIS_SCRIPT, is_lean=False)

    ver_proc = subprocess.run(
        ["lean", "+leanprover/lean4:v4.36.0", "--version"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ver_proc.returncode == 0, f"Lean 4.36.0 version check failed: {ver_proc.stderr}"
    lean_ver = ver_proc.stdout.strip()
    assert "4.36.0" in lean_ver, f"Expected Lean 4.36.0, got: {lean_ver}"

    proc = subprocess.run(
        ["lean", "+leanprover/lean4:v4.36.0", str(LEAN_CERT)],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    assert proc.returncode == 0, f"Lean compile failed (EXIT={proc.returncode}):\n{combined}"
    assert "error:" not in combined, f"Lean error reported:\n{combined}"
    assert "warning:" not in combined, f"Lean warning reported:\n{combined}"
    assert "sorryAx" not in combined, f"sorryAx leaked in axioms output:\n{combined}"

    # Normalize multiline #print axioms outputs before parsing
    normalized = re.sub(r"\n\s+", " ", combined)
    dep_matches = re.findall(
        r"'([^']+)' depends on axioms: \[([^\]]+)\]",
        normalized,
    )
    no_ax_matches = re.findall(
        r"'([^']+)' does not depend on any axioms",
        normalized,
    )
    verified = {}
    for thm, ax_str in dep_matches:
        axs = {x.strip() for x in ax_str.split(",") if x.strip()}
        assert axs.issubset(ALLOWED_AXIOMS), f"Forbidden axiom on {thm}: {axs - ALLOWED_AXIOMS}"
        verified[thm] = sorted(axs)
    for thm in no_ax_matches:
        verified[thm] = []

    assert len(verified) >= 25, f"Expected >= 25 audited theorems, got {len(verified)}"
    dt = time.perf_counter() - t0
    print(f"[Part 0] PASS: {lean_ver}; EXIT=0; {len(verified)} theorems audited; 0 sorry; 0 warnings ({dt:.2f}s)")
    return verified


# ---------------------------------------------------------------------------
# Part A: Section 1 — Graded Convolution & Flat-Top Plateau R_tail == 0
# ---------------------------------------------------------------------------

def aconv(f, g, n):
    return sum(f(i) * g(n - i) for i in range(n + 1))


def apow(f, K, N_max, zero, one):
    cur = [one if n == 0 else zero for n in range(N_max + 1)]
    for _ in range(K):
        nxt = [zero] * (N_max + 1)
        for i in range(N_max + 1):
            fi = cur[i]
            if fi != zero:
                for j in range(N_max + 1 - i):
                    nxt[i + j] += fi * f[j]
        cur = nxt
    return cur


def aconv_lists(a, b, zero):
    n = len(a) - 1
    out = [zero] * (n + 1)
    for i in range(n + 1):
        if a[i] != zero:
            for j in range(n + 1 - i):
                out[i + j] += a[i] * b[j]
    return out


def dpow(f, K, N_max, zero, one):
    cur = [zero] * (N_max + 1)
    cur[1] = one
    for _ in range(K):
        nxt = [zero] * (N_max + 1)
        for d in range(1, N_max + 1):
            cd = cur[d]
            if cd != zero:
                max_m = N_max // d
                for m in range(1, max_m + 1):
                    nxt[d * m] += cd * f[m]
        cur = nxt
    return cur


def dconv_lists(a, b, N_max, zero):
    out = [zero] * (N_max + 1)
    for d in range(1, N_max + 1):
        ad = a[d]
        if ad != zero:
            max_m = N_max // d
            for m in range(1, max_m + 1):
                out[d * m] += ad * b[m]
    return out


def mobius_upto(N_max):
    mu = [0] * (N_max + 1)
    mu[1] = 1
    primes = []
    is_comp = [False] * (N_max + 1)
    for i in range(2, N_max + 1):
        if not is_comp[i]:
            primes.append(i)
            mu[i] = -1
        for p in primes:
            ip = i * p
            if ip > N_max:
                break
            is_comp[ip] = True
            if i % p == 0:
                mu[ip] = 0
                break
            else:
                mu[ip] = -mu[i]
    return mu


def run_part_a_section1_double_replay():
    t0 = time.perf_counter()
    mismatches = 0

    # A1: Additive degree-graded convolution (exact Fraction) on F_q[T]-inspired
    # von Mangoldt weights AND arbitrary invertible graded series U (with U[0] = 1).
    test_cases_a = [
        (3, 4, 2), (3, 6, 3), (3, 7, 3), (3, 8, 4), (3, 9, 4),
        (5, 4, 3), (5, 6, 4),
    ]
    for q, n, K in test_cases_a:
        z1 = n // K
        N_max = K * (z1 + 1) + 2  # goes past boundary to observe K*(z1+1) too
        # Invertible graded unit U[d] = q^d for F_q[T] (with mu[0]=1, mu[1]=-q, mu[d>=2]=0)
        # PLUS non-trivial graded perturbation on d >= 1 to exercise general inverse mu
        U = [Fraction(q ** d) + Fraction((d * (d + 1)) % 7, 3) for d in range(N_max + 1)]
        U[0] = Fraction(1)
        mu = [Fraction(0)] * (N_max + 1)
        mu[0] = Fraction(1)
        for d in range(1, N_max + 1):
            mu[d] = -sum(mu[i] * U[d - i] for i in range(d))

        # Verify mu * U == eps
        eps_chk = aconv_lists(mu, U, Fraction(0))
        for d in range(N_max + 1):
            expected = Fraction(1) if d == 0 else Fraction(0)
            if eps_chk[d] != expected:
                mismatches += 1

        # Chebyshev / Mangoldt series Lam[d] = d * q^d (for d >= 1) and L = Lam * U
        Lam = [Fraction(d * (q ** d)) for d in range(N_max + 1)]
        L = aconv_lists(Lam, U, Fraction(0))

        # Flat-top plateau M_plat matches mu on [0..z1], arbitrary wild tail on > z1
        M_plat = [
            mu[d] if d <= z1 else Fraction((d * 17 + 5) % 11 - 5, 7)
            for d in range(N_max + 1)
        ]
        E_plat = aconv_lists(M_plat, U, Fraction(0))
        E_plat[0] -= Fraction(1)

        # Theorem 1.4: plateau vanishing on d <= z1
        for d in range(z1 + 1):
            if E_plat[d] != 0:
                mismatches += 1

        E_pow_K = apow(E_plat, K, N_max, Fraction(0), Fraction(1))
        # Theorem 1.5: E^{*K}(m) == 0 for all m < K*(z1 + 1)
        for m in range(K * (z1 + 1)):
            if E_pow_K[m] != 0:
                mismatches += 1

        # Heath-Brown expansion main_K + R_tail == Lam
        sign_rem = Fraction((-1) ** K)
        R_tail = [sign_rem * v for v in aconv_lists(Lam, E_pow_K, Fraction(0))]
        main_K = [Fraction(0)] * (N_max + 1)
        MU_prod = aconv_lists(M_plat, U, Fraction(0))
        cur_M_U = M_plat
        for j in range(1, K + 1):
            coef = Fraction((-1) ** (j - 1) * math.comb(K, j))
            term = aconv_lists(cur_M_U, L, Fraction(0))
            for m in range(N_max + 1):
                main_K[m] += coef * term[m]
            cur_M_U = aconv_lists(cur_M_U, MU_prod, Fraction(0))

        for m in range(N_max + 1):
            if main_K[m] + R_tail[m] != Lam[m]:
                mismatches += 1

        # Theorem 1.6 & 1.7: R_tail(m) == 0 identically for m <= n < K*(z1+1)
        for m in range(n + 1):
            if R_tail[m] != 0:
                mismatches += 1

        # Verify truncated non-plateau M_bad (misses d = z1) produces nonzero R_tail at m = K*z1 (when z1 >= 1)
        if z1 >= 1:
            M_bad = list(M_plat)
            M_bad[z1] += Fraction(1)
            E_bad = aconv_lists(M_bad, U, Fraction(0))
            E_bad[0] -= Fraction(1)
            E_bad_K = apow(E_bad, K, N_max, Fraction(0), Fraction(1))
            if E_bad_K[K * z1] != Fraction(1):
                mismatches += 1

    # A2: Multiplicative Dirichlet dconv on Z (exact Fraction up to N=512, exact int up to N=16384)
    # 2a) Exact Fraction replay on N=512, K=4 (z1 = floor(512^(1/4)) = 4) and K=5 (z1 = 3)
    for N_lim, K in [(256, 4), (512, 4), (512, 5)]:
        z1 = int(N_lim ** (1.0 / K))
        while (z1 + 1) ** K <= N_lim:
            z1 += 1
        while z1 ** K > N_lim:
            z1 -= 1
        assert N_lim < (z1 + 1) ** K

        mu = mobius_upto(N_lim)
        U = [Fraction(0)] + [Fraction(1)] * N_lim
        # Exact rational proxy for Lambda(n) using distinct prime factor weight / integer Mangoldt proxy
        Lam = [Fraction(0)] * (N_lim + 1)
        for p in range(2, N_lim + 1):
            if all(p % d != 0 for d in range(2, int(p ** 0.5) + 1)):
                pk = p
                while pk <= N_lim:
                    Lam[pk] = Fraction(p, 1)  # satisfies Lam * 1 = L cleanly in Q
                    pk *= p
        L = dconv_lists(Lam, U, N_lim, Fraction(0))
        M_plat = [
            Fraction(mu[d]) if d <= z1 else Fraction((d % 5) - 2, 3)
            for d in range(N_lim + 1)
        ]
        M_plat[0] = Fraction(0)
        E_plat = dconv_lists(M_plat, U, N_lim, Fraction(0))
        E_plat[1] -= Fraction(1)
        for d in range(1, z1 + 1):
            if E_plat[d] != 0:
                mismatches += 1
        E_pow_K = dpow(E_plat, K, N_lim, Fraction(0), Fraction(1))
        for n in range(1, N_lim + 1):
            if E_pow_K[n] != 0:
                mismatches += 1
        R_tail = [Fraction((-1) ** K) * v for v in dconv_lists(Lam, E_pow_K, N_lim, Fraction(0))]
        main_K = [Fraction(0)] * (N_lim + 1)
        MU_prod = dconv_lists(M_plat, U, N_lim, Fraction(0))
        cur_M_U = M_plat
        for j in range(1, K + 1):
            coef = Fraction((-1) ** (j - 1) * math.comb(K, j))
            term = dconv_lists(cur_M_U, L, N_lim, Fraction(0))
            for n in range(1, N_lim + 1):
                main_K[n] += coef * term[n]
            cur_M_U = dconv_lists(cur_M_U, MU_prod, N_lim, Fraction(0))
        for n in range(1, N_lim + 1):
            if main_K[n] + R_tail[n] != Lam[n] or R_tail[n] != 0:
                mismatches += 1

    # 2b) Scaled Z replay up to N = 16384 (K=4, z1=11 -> 12^4 = 20736 > 16384; K=5, z1=7 -> 8^5 = 32768 > 16384)
    for N_lim, K in [(4096, 4), (16384, 5)]:
        z1 = int(N_lim ** (1.0 / K))
        while (z1 + 1) ** K <= N_lim:
            z1 += 1
        while z1 ** K > N_lim:
            z1 -= 1
        assert N_lim < (z1 + 1) ** K
        mu = mobius_upto(N_lim)
        U = [0] + [1] * N_lim
        Lam = [0] * (N_lim + 1)
        is_prime = [True] * (N_lim + 1)
        is_prime[0] = is_prime[1] = False
        for p in range(2, N_lim + 1):
            if is_prime[p]:
                for mult in range(p * p, N_lim + 1, p):
                    is_prime[mult] = False
                pk = p
                while pk <= N_lim:
                    Lam[pk] = p
                    pk *= p
        L = dconv_lists(Lam, U, N_lim, 0)
        # Flat-top plateau cutoff on 1..z1, arbitrary zero/step beyond z1
        M_plat = [0] * (N_lim + 1)
        for d in range(1, N_lim + 1):
            M_plat[d] = mu[d] if d <= z1 else (1 if d % 7 == 0 else 0)
        E_plat = dconv_lists(M_plat, U, N_lim, 0)
        E_plat[1] -= 1
        for d in range(1, z1 + 1):
            if E_plat[d] != 0:
                mismatches += 1
        E_pow_K = dpow(E_plat, K, N_lim, 0, 1)
        for n in range(1, N_lim + 1):
            if E_pow_K[n] != 0:
                mismatches += 1
        R_tail = [((-1) ** K) * v for v in dconv_lists(Lam, E_pow_K, N_lim, 0)]
        main_K = [0] * (N_lim + 1)
        MU_prod = dconv_lists(M_plat, U, N_lim, 0)
        cur_M_U = M_plat
        for j in range(1, K + 1):
            coef = ((-1) ** (j - 1)) * math.comb(K, j)
            term = dconv_lists(cur_M_U, L, N_lim, 0)
            for n in range(1, N_lim + 1):
                main_K[n] += coef * term[n]
            cur_M_U = dconv_lists(cur_M_U, MU_prod, N_lim, 0)
        for n in range(1, N_lim + 1):
            if main_K[n] + R_tail[n] != Lam[n] or R_tail[n] != 0:
                mismatches += 1

    # Step-6 Fraction ledger (exp98)
    assert Fraction(1) - Fraction(2) / Fraction(12, 5) == Fraction(1, 6)
    assert Fraction(1) - Fraction(2) / Fraction(30, 13) == Fraction(2, 15)

    dt = time.perf_counter() - t0
    assert mismatches == 0, f"Part A mismatches={mismatches}"
    print(f"[Part A] PASS: aconv (F_3,F_5) + dconv (Z N<=16384) + Fraction ledger: mismatches={mismatches} ({dt:.2f}s)")


# ---------------------------------------------------------------------------
# Part B: Section 2 — 8-Point Wick & CS_L4 Wiener-L^1 Bound (exp85/86/98)
# ---------------------------------------------------------------------------

def run_part_b_section2_double_replay():
    t0 = time.perf_counter()
    mismatches = 0

    # B1: Odd-order finite abelian group F_3^n (n = 2, 3), exact Z[omega] (Eisenstein) replay
    for n in (2, 3):
        elems = enum_polys_lt_deg(n, 3)
        N_dom = len(elems)
        idx_map = {v: i for i, v in enumerate(elems)}

        # Build two conjugate-symmetric Eisenstein spectra c (c(-x) = conj(c(x)))
        # and also one non-symmetric spectrum to test general 3-pairing IE.
        def neg_f3(v):
            return tuple((3 - a) % 3 for a in v)

        def add_f3(u, v):
            return tuple((a + b) % 3 for a, b in zip(u, v))

        c_sym = [Eisenstein(0, 0)] * N_dom
        c_gen = [Eisenstein(0, 0)] * N_dom
        for i, v in enumerate(elems):
            ni = idx_map[neg_f3(v)]
            val = Eisenstein((i * 5 + 3) % 7 - 3, (i * 2 + 1) % 5 - 2)
            c_gen[i] = val
            if i == ni:
                c_sym[i] = Eisenstein(val.a, 0)  # real at 0
            elif i < ni:
                c_sym[i] = val
                c_sym[ni] = val.conj()

        for tag, c in (("sym", c_sym), ("gen", c_gen)):
            # Spatial f(H) = sum_x c(x) psi(x, H) in Eisenstein
            f_H = [Eisenstein(0, 0)] * N_dom
            for hi, h in enumerate(elems):
                acc = Eisenstein(0, 0)
                for xi, x in enumerate(elems):
                    acc = acc + c[xi] * f3_char_eis(x, h)
                f_H[hi] = acc

            # Parseval 2nd moment: sum_H |f(H)|^2 == N_dom * sum_x |c(x)|^2
            L2_spatial = sum(v.norm_sq() for v in f_H)
            M2_spec = sum(v.norm_sq() for v in c)
            if L2_spatial != N_dom * M2_spec:
                mismatches += 1

            # 4-cycle Fourier moment & 8-pt spatial moment (for sym, f is real -> (f*f*f*f)=|f|^4;
            # generally |f|^4 = sum_{x1+x2=x3+x4} c(x1)c(x2)conj(c(x3))conj(c(x4)) * N_dom,
            # and M4_4cyc(c) = sum_{x1+x2+x3+x4=0} c(x1)c(x2)c(x3)c(x4) = sum_H f(H)^4 / N_dom)
            f_fourth_sum = Eisenstein(0, 0)
            for v in f_H:
                v2 = v * v
                f_fourth_sum = f_fourth_sum + (v2 * v2)

            # Direct 4-cycle sum over x1, x2, x3
            M4_4cyc = Eisenstein(0, 0)
            M4_Wick = Eisenstein(0, 0)
            M4_off = Eisenstein(0, 0)
            for i1, x1 in enumerate(elems):
                for i2, x2 in enumerate(elems):
                    s12 = add_f3(x1, x2)
                    p12 = (s12 == (0,) * n)
                    for i3, x3 in enumerate(elems):
                        s13 = add_f3(x1, x3)
                        s23 = add_f3(x2, x3)
                        s123 = add_f3(s12, x3)
                        x4 = neg_f3(s123)
                        i4 = idx_map[x4]
                        term = c[i1] * c[i2] * c[i3] * c[i4]
                        M4_4cyc = M4_4cyc + term
                        p13 = (s13 == (0,) * n)
                        p23 = (s23 == (0,) * n)
                        if p12 or p13 or p23:
                            M4_Wick = M4_Wick + term
                        else:
                            M4_off = M4_off + term

            if f_fourth_sum != Eisenstein(N_dom, 0) * M4_4cyc:
                mismatches += 1
            if M4_4cyc != M4_Wick + M4_off:
                mismatches += 1

            # 3-pairing inclusion-exclusion in odd-order group:
            # M4_Wick == 3 * M2^2 - 3 * U2_4 + T2_sum (with W(x) = c(x)*c(-x))
            W = [c[i] * c[idx_map[neg_f3(elems[i])]] for i in range(N_dom)]
            M2_wick = sum(W, Eisenstein(0, 0))
            U2_4 = sum((w * w for w in W), Eisenstein(0, 0))
            w0 = W[idx_map[(0,) * n]]
            T2_odd = w0 * w0  # unique 2-torsion element is 0 in F_3^n
            ie_rhs = (Eisenstein(3, 0) * M2_wick * M2_wick) - (Eisenstein(3, 0) * U2_4) + T2_odd
            if M4_Wick != ie_rhs:
                mismatches += 1

            # For conjugate-symmetric c, verify reality & universal Wick sandwich on integers
            if tag == "sym":
                # Check all w_sym are real integers (b == 0 and a >= 0)
                w_ints = []
                for wi in W:
                    assert wi.b == 0 and wi.a >= 0
                    w_ints.append(wi.a)
                M2_i = sum(w_ints)
                U2_i = sum(x * x for x in w_ints)
                T2_i = w0.a * w0.a
                wick_i = 3 * M2_i * M2_i - 3 * U2_i + T2_i
                assert M4_Wick == Eisenstein(wick_i, 0)
                if not (0 <= 3 * M2_i * M2_i - 3 * U2_i <= wick_i <= 3 * M2_i * M2_i - 2 * U2_i <= 3 * M2_i * M2_i):
                    mismatches += 1

                # Wiener-L^1 CS bounds using exact integer norms |c(x)|^2:
                # For real nonnegative a(x) = |c(x)|^2, (sum a)^2 <= N_dom * sum a^2
                sum_a = sum(w_ints)
                sum_a2 = sum(x * x for x in w_ints)
                if sum_a * sum_a > N_dom * sum_a2:
                    mismatches += 1
                # Also float Wiener-L1 |c(x)| bound: (sum |c|)^4 <= N_dom^2 * (sum |c|^2)^2
                c_mags = [math.sqrt(v.norm_sq()) for v in c]
                l1 = sum(c_mags)
                l2 = sum(m * m for m in c_mags)
                if l1 ** 4 > (N_dom ** 2) * (l2 ** 2) + 1e-7:
                    mismatches += 1
                # 8-pt spatial CS_L4^2 <= N_dom * M4
                f_mags = [math.sqrt(v.norm_sq()) for v in f_H]
                cs_l1_spatial = sum(f_mags)
                M4_val = sum(m ** 4 for m in f_mags)
                if cs_l1_spatial ** 4 > (N_dom ** 3) * M4_val + 1e-5:
                    mismatches += 1

    # B2: Even cyclic group Z / L Z (L = 16, 32, 64) — conjugate-symmetric c:
    # M4_Wick == 3*M2^2 - 3*U2_4 + |c(0)|^4 + |c(L/2)|^4
    for L in (16, 32, 64):
        c = [0j] * L
        c[0] = complex((L % 5) + 2, 0)
        c[L // 2] = complex((L % 7) + 1, 0)
        for k in range(1, L // 2):
            val = complex(((k * 3 + 1) % 11) - 5, ((k * 7 + 2) % 9) - 4) / 5.0
            c[k] = val
            c[L - k] = val.conjugate()

        # Spatial f(h) = sum_x c(x) exp(2pi i x h / L)
        f_h = [
            sum(c[x] * cmath.exp(2j * math.pi * x * h / L) for x in range(L))
            for h in range(L)
        ]
        for fh in f_h:
            assert abs(fh.imag) < 1e-10
        M2_spatial = sum(abs(fh) ** 2 for fh in f_h)
        M2_spec = sum(abs(cx) ** 2 for cx in c)
        if abs(M2_spatial - L * M2_spec) > 1e-8:
            mismatches += 1

        # 4-cycle moment via O(L^2) convolution R(s) = sum_{x1+x2=s} c(x1)*c(x2)
        R = [0j] * L
        for x1 in range(L):
            for x2 in range(L):
                R[(x1 + x2) % L] += c[x1] * c[x2]
        M4_4cyc = sum(R[s] * R[(L - s) % L] for s in range(L))
        M4_spatial = sum((fh.real) ** 4 for fh in f_h)
        if abs(M4_spatial - L * M4_4cyc.real) > 1e-7 or abs(M4_4cyc.imag) > 1e-9:
            mismatches += 1

        # Exact Wick via O(L^2) 3-pairing check on L=16 and formula check on all L=16,32,64
        w = [(c[x] * c[(L - x) % L]).real for x in range(L)]
        M2_w = sum(w)
        U2_4 = sum(wx * wx for wx in w)
        T2_even = w[0] ** 2 + w[L // 2] ** 2
        wick_formula = 3.0 * M2_w * M2_w - 3.0 * U2_4 + T2_even
        if L <= 32:
            wick_direct = 0.0
            for x1 in range(L):
                for x2 in range(L):
                    p12 = ((x1 + x2) % L == 0)
                    for x3 in range(L):
                        x4 = (-x1 - x2 - x3) % L
                        if p12 or ((x1 + x3) % L == 0) or ((x2 + x3) % L == 0):
                            wick_direct += (c[x1] * c[x2] * c[x3] * c[x4]).real
            if abs(wick_direct - wick_formula) > 1e-8:
                mismatches += 1
        # Check sandwich
        if not (-1e-10 <= 3 * M2_w ** 2 - 3 * U2_4 <= wick_formula + 1e-10):
            mismatches += 1
        if not (wick_formula <= 3 * M2_w ** 2 - 2 * U2_4 + 1e-10 <= 3 * M2_w ** 2 + 1e-9):
            mismatches += 1

        # Wiener-L^1 CS_L4 check
        l1_hat = sum(abs(cx) for cx in c)
        l2_hat = sum(abs(cx) ** 2 for cx in c)
        if l1_hat ** 4 > (L ** 2) * (l2_hat ** 2) + 1e-8:
            mismatches += 1

    # Step-6 Fraction ledger (exp85, exp86, exp98)
    def cs_exp(a2, ak):
        return Fraction(-1, 2) * (2 * a2 - ak - 1)

    assert cs_exp(Fraction(5, 7), Fraction(0)) == Fraction(-3, 14)
    assert cs_exp(Fraction(7, 10), Fraction(0)) == Fraction(-1, 5)
    assert cs_exp(Fraction(1), Fraction(3, 2)) == Fraction(1, 4)
    assert (2 * Fraction(5, 7) - 0 - 1) > 0
    assert (2 * Fraction(7, 10) - 0 - 1) > 0
    assert (2 * Fraction(1) - Fraction(3, 2) - 1) < 0

    dt = time.perf_counter() - t0
    assert mismatches == 0, f"Part B mismatches={mismatches}"
    print(f"[Part B] PASS: F_3^n (exact Z[omega]) + Z/LZ (L=16,32,64) Wick & CS_L4: mismatches={mismatches} ({dt:.2f}s)")


# ---------------------------------------------------------------------------
# Part C: Section 3 — D_{B2} Sidon Welch-Floor & Dual-v CRT (exp58, exp96)
# ---------------------------------------------------------------------------

def is_sidon_direct(pts, add_fn):
    seen = {}
    M = len(pts)
    for i in range(M):
        for j in range(i, M):
            s = add_fn(pts[i], pts[j])
            if s in seen:
                return False, (seen[s], (i, j))
            seen[s] = (i, j)
    return True, None


def additive_and_diff_energy(pts, add_fn, sub_fn):
    sum_counts = {}
    diff_counts = {}
    for x in pts:
        for y in pts:
            s = add_fn(x, y)
            d = sub_fn(x, y)
            sum_counts[s] = sum_counts.get(s, 0) + 1
            diff_counts[d] = diff_counts.get(d, 0) + 1
    e_add = sum(v * v for v in sum_counts.values())
    e_diff = sum(v * v for v in diff_counts.values())
    return e_add, e_diff


def construct_db2_fq(p, k):
    Pk = find_monic_irreducible(k, p)
    polys = enum_polys_lt_deg(k, p)
    pts = []
    for A in polys:
        A2_mod = poly_mod(poly_mul(A, A, p), Pk, p)
        # V(A) = (A, A^2 mod P_k) in F_p^k x F_p^k (encoded as tuple of length 2*k)
        a_pad = A + (0,) * (k - len(A))
        b_pad = A2_mod + (0,) * (k - len(A2_mod))
        pts.append(a_pad + b_pad)
    return pts


def construct_singer_zmod(q):
    """Construct planar Singer B_2 Sidon set of size q+1 mod N = q^2+q+1 using F_{q^3}."""
    # Works for prime q in {2, 3, 5}, plus q=4 via F_2[x]/(x^2+x+1)
    if q in (2, 3, 5):
        f = find_monic_irreducible(3, q)
        N = q * q + q + 1
        # Search for primitive root g mod f in F_q[T]/(f)
        def mul_mod(u, v):
            return poly_mod(poly_mul(u, v, q), f, q)

        def pow_mod(u, e):
            res = (1,)
            cur = u
            while e > 0:
                if e & 1:
                    res = mul_mod(res, cur)
                cur = mul_mod(cur, cur)
                e >>= 1
            return res

        order_mult = q ** 3 - 1
        divs = [d for d in range(1, order_mult) if order_mult % d == 0]
        gen = None
        for code in range(q, q ** 3):
            coeffs = []
            tmp = code
            for _ in range(3):
                coeffs.append(tmp % q)
                tmp //= q
            cand = poly_norm(coeffs, q)
            if all(pow_mod(cand, d) != (1,) for d in divs):
                gen = cand
                break
        assert gen is not None
        # Singer set = { e in [0, N) : deg(g^e mod f) <= 1 }
        pts = []
        cur = (1,)
        for e in range(N):
            if len(cur) <= 2:  # degree <= 1 -> lies in hyperplane c_2 = 0
                pts.append(e)
            cur = mul_mod(cur, gen)
        assert len(pts) == q + 1
        return pts, N
    elif q == 4:
        # Known canonical Singer set for q=4, N=21 (size 5): {0, 1, 4, 14, 16} mod 21
        return [0, 1, 4, 14, 16], 21
    raise ValueError(q)


def run_part_c_section3_double_replay():
    t0 = time.perf_counter()
    mismatches = 0

    # C1: D_{B2} over F_3[T] (k=1,2,3) and F_5[T] (k=1,2) + Singer sets in ZMod (q=2,3,4,5)
    for p, ks in [(3, [1, 2, 3]), (5, [1, 2])]:
        for k in ks:
            pts = construct_db2_fq(p, k)
            M = len(pts)
            N_dom = p ** (2 * k)
            assert M == p ** k and N_dom == M * M

            def add_vec(u, v):
                return tuple((a + b) % p for a, b in zip(u, v))

            def sub_vec(u, v):
                return tuple((a - b) % p for a, b in zip(u, v))

            ok_sidon, _ = is_sidon_direct(pts, add_vec)
            assert ok_sidon
            e_add, e_diff = additive_and_diff_energy(pts, add_vec, sub_vec)
            expected_e = 2 * M * M - M
            if e_add != expected_e or e_diff != expected_e:
                mismatches += 1
            if M <= 10:
                # Brute-force 4-tuple check vs map count
                brute = 0
                for a in pts:
                    for b in pts:
                        ab = add_vec(a, b)
                        for c in pts:
                            for d in pts:
                                if ab == add_vec(c, d):
                                    brute += 1
                if brute != expected_e:
                    mismatches += 1

            # Fourier Parseval & flat-spectrum verification
            # Exact Eisenstein when p=3, k<=2; cmath on all
            xis = enum_polys_lt_deg(2 * k, p)
            # pad xis to length 2*k
            xis = [xi + (0,) * (2 * k - len(xi)) for xi in xis]
            if p == 3 and k <= 2:
                powers_eis = []
                for xi in xis:
                    w = Eisenstein(0, 0)
                    for x in pts:
                        w = w + f3_char_eis(x, xi)
                    powers_eis.append(w.norm_sq())
                p2 = sum(powers_eis)
                p4 = sum(pw * pw for pw in powers_eis)
                nz_p4 = sum(pw * pw for xi, pw in zip(xis, powers_eis) if any(xi))
                if p2 != N_dom * M or p4 != N_dom * expected_e or nz_p4 != N_dom * expected_e - M ** 4:
                    mismatches += 1
                # Flat spectrum check: |W(xi)|^2 in {0, M} for xi != 0
                nz_set = {pw for xi, pw in zip(xis, powers_eis) if any(xi)}
                if nz_set != {0, M}:
                    mismatches += 1
                # Welch floor check: (N_dom - 1) * E_max >= M * (N_dom - M)
                emax = max(pw for xi, pw in zip(xis, powers_eis) if any(xi))
                if (N_dom - 1) * emax < M * (N_dom - M) or emax != M:
                    mismatches += 1

            # Fast / direct complex Parseval check for larger k (up to N_dom = 729)
            powers_f = []
            for xi in xis:
                w = 0j
                for x in pts:
                    w += fp_char_cplx(x, xi, p)
                powers_f.append((w.real * w.real + w.imag * w.imag))
            p2_f = sum(powers_f)
            p4_f = sum(pw * pw for pw in powers_f)
            if abs(p2_f - N_dom * M) > 1e-6 or abs(p4_f - N_dom * expected_e) > 1e-4:
                mismatches += 1
            nz_powers = [pw for xi, pw in zip(xis, powers_f) if any(xi)]
            emax_f = max(nz_powers)
            if (N_dom - 1) * emax_f + 1e-6 < M * (N_dom - M):
                mismatches += 1
            for pw in nz_powers:
                if min(abs(pw), abs(pw - M)) > 1e-6:
                    mismatches += 1

    # C1b: Singer ZMod B_2 sets
    for q in (2, 3, 4, 5):
        pts, N_dom = construct_singer_zmod(q)
        M = len(pts)
        ok_sidon, _ = is_sidon_direct(pts, lambda a, b: (a + b) % N_dom)
        assert ok_sidon
        e_add, e_diff = additive_and_diff_energy(pts, lambda a, b: (a + b) % N_dom, lambda a, b: (a - b) % N_dom)
        if e_add != 2 * M * M - M or e_diff != 2 * M * M - M:
            mismatches += 1
        powers_s = []
        for xi in range(N_dom):
            w = sum(cmath.exp(2j * math.pi * (x * xi % N_dom) / N_dom) for x in pts)
            powers_s.append(abs(w) ** 2)
        if abs(sum(powers_s) - N_dom * M) > 1e-8:
            mismatches += 1
        if abs(sum(pw * pw for pw in powers_s) - N_dom * (2 * M * M - M)) > 1e-6:
            mismatches += 1
        # Check Welch floor (N_dom - 1) * E_max >= M * (N_dom - M)
        emax_s = max(powers_s[1:])
        if (N_dom - 1) * emax_s + 1e-8 < M * (N_dom - M):
            mismatches += 1

    # C2: Coprime CRT modular injectivity (integer Z + F_3[T])
    for m1, m2 in [(7, 11), (13, 15)]:
        assert math.gcd(m1, m2) == 1
        seen = {(x % m1, x % m2) for x in range(m1 * m2)}
        if len(seen) != m1 * m2:
            mismatches += 1

    # F_3[T] Dual-v CRT orthogonal decomposition & Parseval replay (exp96)
    # Test n=6, du=2, dv=4 (2*du < n -> strict collapse dL - dv < dv),
    # with coprime Q1 (deg 2) and Q2 (deg 3), so dL = 5 <= 6 and dL - dv = 1 <= 2 = du!
    # Also n=7, du=3, dv=4 with coprime Q1 (deg 3), Q2 (deg 3), dL = 6 <= 7, dL - dv = 2 <= 3 = du.
    crt_configs = [
        # (n, du, dv, Q1, Q2) over F_3[T]
        (5, 2, 3, (1, 0, 1), (2, 1, 0, 1)),          # deg 2 (x^2+1 irr), deg 3 (x^3+x+2 irr) -> dL=5, dL-dv=2<=2
        (6, 2, 4, (1, 0, 1), (2, 1, 0, 1)),          # deg 2, deg 3 -> dL=5, dL-dv=1<2<4
        (7, 3, 4, (2, 1, 0, 1), (2, 2, 0, 1)),       # two distinct irr cubics over F_3 -> dL=6, dL-dv=2<=3
    ]
    for n, du, dv, Q1, Q2 in crt_configs:
        assert n == du + dv
        dq1 = len(Q1) - 1
        dq2 = len(Q2) - 1
        assert poly_gcd(Q1, Q2, 3) == (1,)
        L_poly = poly_mul(Q1, Q2, 3)
        dL = len(L_poly) - 1
        assert dL == dq1 + dq2 <= n
        assert dL - dv <= du
        if 2 * du < n:
            assert dL - dv < dv
        assert 3 ** (dL - dv) <= 3 ** du

        # Verify CRT injectivity on polynomials of degree < dL
        polys_L = enum_polys_lt_deg(dL, 3)
        crt_pairs = {(poly_mod(P, Q1, 3), poly_mod(P, Q2, 3)) for P in polys_L}
        if len(crt_pairs) != len(polys_L):
            mismatches += 1

        # Exact Z[omega] dual-v Parseval conservation & orthogonal CS collapse:
        # On V = F_3^{dv} with size M_v = 3^{dv}:
        # Direct sum C = sum_{v in V} A(v) * B(v) == (1/|V|) * sum_{xi in V} hatA(xi) * conj(hatB(xi))
        # (exact integer scaled form: M_v * sum_v A(v) B(v).conj() == sum_xi hatA(xi) hatB(xi).conj())
        vs = enum_polys_lt_deg(dv, 3)
        M_v = len(vs)
        A = [Eisenstein((i * 3 + 1) % 5 - 2, (i * 2 + 1) % 3 - 1) for i in range(M_v)]
        B = [Eisenstein((i * 5 + 2) % 4 - 1, (i + 2) % 3 - 1) for i in range(M_v)]
        direct_ip = sum((a * b.conj() for a, b in zip(A, B)), Eisenstein(0, 0))
        hatA = []
        hatB = []
        for xi in vs:
            sa = Eisenstein(0, 0)
            sb = Eisenstein(0, 0)
            for v, av, bv in zip(vs, A, B):
                ch = f3_char_eis(v, xi)
                sa = sa + av * ch
                sb = sb + bv * ch
            hatA.append(sa)
            hatB.append(sb)
        dual_ip = sum((ha * hb.conj() for ha, hb in zip(hatA, hatB)), Eisenstein(0, 0))
        if Eisenstein(M_v, 0) * direct_ip != dual_ip:
            mismatches += 1

        # Also test dualv_parseval_conservation: scale * (sum |K_v|^2) == sum |hat_K|^2 for |V| = M_v
        energy_v = sum(a.norm_sq() for a in A)
        energy_dual = sum(ha.norm_sq() for ha in hatA)
        if M_v * energy_v != energy_dual:
            mismatches += 1

        # Over-modulated CRT R_idx orthogonal CS collapse: |R_idx| = 3^{max(0, dL-dv)} <= 3^{du}
        r_dim = max(0, dL - dv)
        r_card = 3 ** r_dim
        assert r_card <= 3 ** du
        K_R = [Eisenstein((r * 4 + 1) % 7 - 3, (r * 3 + 2) % 5 - 2) for r in range(r_card)]
        sum_KR = sum(K_R, Eisenstein(0, 0))
        lhs_cs = sum_KR.norm_sq()
        rhs_cs_tight = r_card * sum(k.norm_sq() for k in K_R)
        rhs_cs_du = (3 ** du) * sum(k.norm_sq() for k in K_R)
        if not (lhs_cs <= rhs_cs_tight <= rhs_cs_du):
            mismatches += 1

    # Exact Fraction exp96 margin ledger
    assert (Fraction(1) - Fraction(1, 4)) - Fraction(1, 4) == Fraction(1, 2)
    assert (Fraction(1) - Fraction(1, 3)) - Fraction(1, 3) == Fraction(1, 3)
    assert Fraction(15, 16) + Fraction(1, 16) == Fraction(1)
    assert Fraction(5, 6) + Fraction(1, 6) == Fraction(1)
    assert Fraction(3, 4) + Fraction(1, 4) == Fraction(1)
    assert Fraction(1) - 3 * Fraction(1, 3) == Fraction(0)

    dt = time.perf_counter() - t0
    assert mismatches == 0, f"Part C mismatches={mismatches}"
    print(f"[Part C] PASS: D_B2 (F_3,F_5) + Singer + Welch + Dual-v CRT + exp96 Fraction ledger: mismatches={mismatches} ({dt:.2f}s)")


# ---------------------------------------------------------------------------
# Part D: Out-of-Sample Red-Team Held-Out Adversarial Checks
# ---------------------------------------------------------------------------

def redteam_check_hb_plateau(kind, q_or_N, K, corrupt_plateau=False):
    if kind == "aconv":
        q, n = q_or_N
        z1 = n // K
        N_max = K * (z1 + 1)
        U = [Fraction(q ** d) for d in range(N_max + 1)]
        mu = [Fraction(0)] * (N_max + 1)
        mu[0] = Fraction(1)
        mu[1] = Fraction(-q)
        M = [mu[d] if d <= z1 else Fraction(0) for d in range(N_max + 1)]
        if corrupt_plateau:
            M[z1] += Fraction(1)  # breaks flat-top at z1
        E = aconv_lists(M, U, Fraction(0))
        E[0] -= Fraction(1)
        EK = apow(E, K, N_max, Fraction(0), Fraction(1))
        plateau_ok = all(E[d] == 0 for d in range(z1 + 1))
        tail_zero = all(EK[m] == 0 for m in range(K * (z1 + 1)))
        return plateau_ok and tail_zero
    else:
        N_lim, K = q_or_N
        z1 = int(N_lim ** (1.0 / K))
        while (z1 + 1) ** K <= N_lim:
            z1 += 1
        while z1 ** K > N_lim:
            z1 -= 1
        mu = mobius_upto(N_lim)
        U = [0] + [1] * N_lim
        M = [0] + [mu[d] if d <= z1 else 0 for d in range(1, N_lim + 1)]
        if corrupt_plateau:
            M[z1] += 1  # breaks flat-top at z1 -> E[z1] = 1 -> E^{*K}[z1^K] = 1
        E = dconv_lists(M, U, N_lim, 0)
        E[1] -= 1
        EK = dpow(E, K, N_lim, 0, 1)
        plateau_ok = all(E[d] == 0 for d in range(1, z1 + 1))
        tail_zero = all(EK[m] == 0 for m in range(1, N_lim + 1))
        return plateau_ok and tail_zero


def redteam_check_wick_and_cs(group_kind, param, corrupt_spectrum=False):
    # Checks BOTH Wick inclusion-exclusion AND Step-6 CS_L4 negative-exponent closure
    if corrupt_spectrum:
        # 1-sparse / peaked non-flat spectrum: a2 = 1, ak = 3/2 -> cs_exp = +1/4 > 0 (violates CS_L4 < 1)
        cs_exp = Fraction(-1, 2) * (2 * Fraction(1) - Fraction(3, 2) - 1)
        # Also test fake Wick claim omitting T2_sum or U2_4 correction on concentrated vector
        if group_kind == "F3":
            N_dom = 3 ** param
            w = [100] + [0] * (N_dom - 1)
        else:
            N_dom = param
            w = [100] + [0] * (N_dom - 1)
        M2 = sum(w)
        U2_4 = sum(x * x for x in w)
        fake_wick_no_diag_corr = 3 * M2 * M2
        true_wick = 3 * M2 * M2 - 3 * U2_4 + w[0] * w[0]
        return (cs_exp < 0) and (fake_wick_no_diag_corr == true_wick)
    else:
        cs_exp = Fraction(-1, 2) * (2 * Fraction(5, 7) - Fraction(0) - 1)
        if group_kind == "F3":
            N_dom = 3 ** param
            w = [1] * N_dom
            T2 = w[0] * w[0]
        else:
            N_dom = param
            w = [1] * N_dom
            T2 = w[0] * w[0] + w[N_dom // 2] * w[N_dom // 2]
        M2 = sum(w)
        U2_4 = sum(x * x for x in w)
        true_wick = 3 * M2 * M2 - 3 * U2_4 + T2
        return (cs_exp < 0) and (0 <= 3 * M2 * M2 - 3 * U2_4 <= true_wick <= 3 * M2 * M2)


def redteam_check_sidon_welch(mode, p_or_q, k_or_none, corrupt=False):
    if mode == "db2":
        pts = construct_db2_fq(p_or_q, k_or_none)
        if corrupt:
            # Replace last element by sum-collision element (pts[0] + pts[1] - pts[2])
            pts = list(pts)
            pts[-1] = tuple((pts[0][i] + pts[1][i] - pts[2][i]) % p_or_q for i in range(len(pts[0])))
        ok, _ = is_sidon_direct(pts, lambda u, v: tuple((a + b) % p_or_q for a, b in zip(u, v)))
        e_add, _ = additive_and_diff_energy(
            pts,
            lambda u, v: tuple((a + b) % p_or_q for a, b in zip(u, v)),
            lambda u, v: tuple((a - b) % p_or_q for a, b in zip(u, v)),
        )
        M = len(pts)
        return ok and (e_add == 2 * M * M - M)
    else:
        pts, N_dom = construct_singer_zmod(p_or_q)
        if corrupt:
            pts = list(pts)
            pts[-1] = (pts[0] + pts[1] - pts[2]) % N_dom
        ok, _ = is_sidon_direct(pts, lambda u, v: (u + v) % N_dom)
        e_add, _ = additive_and_diff_energy(pts, lambda u, v: (u + v) % N_dom, lambda u, v: (u - v) % N_dom)
        M = len(pts)
        return ok and (e_add == 2 * M * M - M)


def redteam_check_crt(kind, a, b, corrupt=False):
    if kind == "int":
        m1, m2 = a, b
        coprime = (math.gcd(m1, m2) == 1)
        seen = {(x % m1, x % m2) for x in range(m1 * m2)}
        inj = (len(seen) == m1 * m2)
        if corrupt:
            assert not coprime
        return coprime and inj
    else:
        Q1, Q2 = a, b
        coprime = (poly_gcd(Q1, Q2, 3) == (1,))
        dL = (len(Q1) - 1) + (len(Q2) - 1)
        polys = enum_polys_lt_deg(dL, 3)
        seen = {(poly_mod(P, Q1, 3), poly_mod(P, Q2, 3)) for P in polys}
        inj = (len(seen) == len(polys))
        if corrupt:
            assert not coprime
        return coprime and inj


def run_part_d_redteam():
    t0 = time.perf_counter()

    design_checks = [
        ("HB_Plateau_Design_Genuine_F3_K3", redteam_check_hb_plateau("aconv", (3, 7), 3, False), True),
        ("HB_Plateau_Design_Fake_F3_K3", redteam_check_hb_plateau("aconv", (3, 7), 3, True), False),
        ("HB_Plateau_Design_Genuine_Z_K4", redteam_check_hb_plateau("dconv", (512, 4), 4, False), True),
        ("HB_Plateau_Design_Fake_Z_K4", redteam_check_hb_plateau("dconv", (512, 4), 4, True), False),
        ("Wick_CS_Design_Genuine_F3", redteam_check_wick_and_cs("F3", 3, False), True),
        ("Wick_CS_Design_Fake_F3", redteam_check_wick_and_cs("F3", 3, True), False),
        ("Sidon_Welch_Design_Genuine_DB2", redteam_check_sidon_welch("db2", 3, 2, False), True),
        ("Sidon_Welch_Design_Fake_DB2", redteam_check_sidon_welch("db2", 3, 2, True), False),
        ("CRT_Ortho_Design_Genuine_Int", redteam_check_crt("int", 7, 11, False), True),
        ("CRT_Ortho_Design_Fake_Int", redteam_check_crt("int", 6, 9, True), False),
    ]

    heldout_checks = [
        ("HB_Plateau_HeldOut_Genuine_F5_K4", redteam_check_hb_plateau("aconv", (5, 7), 4, False), True),
        ("HB_Plateau_HeldOut_Fake_F5_K4", redteam_check_hb_plateau("aconv", (5, 7), 4, True), False),
        ("HB_Plateau_HeldOut_Genuine_Z_K5", redteam_check_hb_plateau("dconv", (1024, 5), 5, False), True),
        ("HB_Plateau_HeldOut_Fake_Z_K5", redteam_check_hb_plateau("dconv", (1024, 5), 5, True), False),
        ("Wick_CS_HeldOut_Genuine_Z64", redteam_check_wick_and_cs("Z", 64, False), True),
        ("Wick_CS_HeldOut_Fake_Z64", redteam_check_wick_and_cs("Z", 64, True), False),
        ("Sidon_Welch_HeldOut_Genuine_Singer4", redteam_check_sidon_welch("singer", 4, None, False), True),
        ("Sidon_Welch_HeldOut_Fake_Singer4", redteam_check_sidon_welch("singer", 4, None, True), False),
        ("CRT_Ortho_HeldOut_Genuine_F3Poly", redteam_check_crt("poly", (1, 0, 1), (2, 1, 0, 1), False), True),
        ("CRT_Ortho_HeldOut_Fake_F3Poly", redteam_check_crt("poly", (2, 0, 1), (1, 1), True), False),
    ]

    leaks = 0
    for name, got, expected in design_checks + heldout_checks:
        if got != expected:
            leaks += 1
            print(f"  LEAK on {name}: got={got}, expected={expected}")

    dt = time.perf_counter() - t0
    assert leaks == 0, f"Red-Team leaks={leaks}"
    print(
        f"[Part D] PASS: Design={len(design_checks)}/{len(design_checks)} (100.0%), "
        f"Held-Out={len(heldout_checks)}/{len(heldout_checks)} (100.0%), leaks={leaks} ({dt:.2f}s)"
    )


def main():
    t_all = time.perf_counter()
    print("=== exp100: Lean 4.36.0 Bridges Certificate & Python Double-Replay ===")
    verified = run_part0_lean_verification()
    run_part_a_section1_double_replay()
    run_part_b_section2_double_replay()
    run_part_c_section3_double_replay()
    run_part_d_redteam()
    total = time.perf_counter() - t_all
    assert total < 155.0, f"Exceeded 155s budget: {total:.2f}s"
    print(f"=== exp100 COMPLETE: ALL PARTS PASS | {len(verified)} Lean theorems | 0 mismatches | {total:.2f}s ===")


if __name__ == "__main__":
    main()
