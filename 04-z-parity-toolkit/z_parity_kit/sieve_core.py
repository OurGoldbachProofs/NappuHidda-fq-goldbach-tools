"""Core arithmetic sieve and exact integer-power cutoff utilities.

Author: nap
Pure Python stdlib. All cutoff comparisons q^b >= N^a use exact integer math
to eliminate floating-point boundary artifacts.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

PUBLIC_SAMPLES: tuple[int, ...] = (
    10008, 10010, 10012,
    100008, 100010, 100012,
    500004, 500006, 500008,
    999990, 999992, 999994,
)

# High-precision twin-prime constant C_2 = prod_{p>2} (1 - 1/(p-1)^2).
TWIN_PRIME_C2 = 0.6601618158468696


@dataclass(frozen=True)
class CutoffCounts:
    """Exact reflected counts for an even integer N at cutoff z = N^(a/b)."""

    n: int
    t: int
    b: int
    g: int
    d_alpha: int
    e_alpha: int
    r_alpha: int
    alpha_num: int
    alpha_den: int


class SpfSieve:
    """Compact smallest-prime-factor sieve with lazy prime/Omega/mu queries."""

    def __init__(self, limit: int) -> None:
        if limit < 2:
            raise ValueError("limit must be >= 2")
        self.limit = limit
        spf = list(range(limit + 1))
        spf[0] = 0
        spf[1] = 1
        r = math.isqrt(limit)
        for i in range(2, r + 1):
            if spf[i] == i:
                step = i
                start = i * i
                for j in range(start, limit + 1, step):
                    if spf[j] == j:
                        spf[j] = i
        self.spf = spf
        self.primes: list[int] = [i for i in range(2, limit + 1) if spf[i] == i]

    def is_prime(self, n: int) -> bool:
        return n >= 2 and self.spf[n] == n

    def omega_big(self, n: int) -> int:
        """Number of prime factors of n counted with multiplicity (Omega(n))."""
        if n <= 1:
            return 0
        spf = self.spf
        cnt = 0
        while n > 1:
            n //= spf[n]
            cnt += 1
        return cnt

    def mu(self, n: int) -> int:
        """Mobius function mu(n)."""
        if n <= 0:
            return 0
        if n == 1:
            return 1
        spf = self.spf
        sign = 1
        while n > 1:
            p = spf[n]
            n //= p
            if n % p == 0:
                return 0
            sign = -sign
        return sign

    def liouville(self, n: int) -> int:
        """Liouville function lambda(n) = (-1)^Omega(n)."""
        return 1 if (self.omega_big(n) % 2 == 0) else -1

    def is_prime_power(self, n: int) -> tuple[bool, int]:
        """Return (is_prime_power, base_prime) for n >= 1."""
        if n < 2:
            return False, 0
        p = self.spf[n]
        x = n
        while x % p == 0:
            x //= p
        return (x == 1), (p if x == 1 else 0)

    def is_semiprime(self, n: int) -> bool:
        """True iff Omega(n) == 2 (including p^2)."""
        if n < 4:
            return False
        p = self.spf[n]
        if p == n:
            return False
        q = n // p
        return self.spf[q] == q

    def singular_series(self, n: int) -> float:
        """Hardy-Littlewood C(N) = C_2 * prod_{p|N, p>2} (p-1)/(p-2) (no factor 2)."""
        if n <= 0 or n % 2 != 0:
            raise ValueError("singular_series requires positive even n")
        val = TWIN_PRIME_C2
        x = n
        while x % 2 == 0:
            x //= 2
        spf = self.spf
        while x > 1:
            p = spf[x]
            val *= (p - 1) / (p - 2)
            while x % p == 0:
                x //= p
        return val

    def reflected_cutoff_counts(self, n: int, alpha: Fraction) -> CutoffCounts:
        """Exact (T, B, G, D_alpha, E_alpha, R_alpha) with cutoff q^b >= N^a."""
        if n < 4 or n % 2 != 0:
            raise ValueError("n must be an even integer >= 4")
        a, b = alpha.numerator, alpha.denominator
        if not (0 < a < b):
            raise ValueError("alpha must lie in (0, 1)")
        n_pow_a = n ** a
        spf = self.spf
        g = 0
        b_cnt = 0
        e_cnt = 0
        r_cnt = 0
        for p in self.primes:
            if p > n - 2:
                break
            m = n - p
            q = spf[m]
            is_rough = (q ** b) >= n_pow_a
            if q == m:
                g += 1
                if is_rough:
                    r_cnt += 1
            else:
                rem = m // q
                if spf[rem] == rem:
                    b_cnt += 1
                    if is_rough:
                        e_cnt += 1
                        r_cnt += 1
                elif is_rough:
                    # Only include Omega(m) >= 3 rough terms if alpha <= 1/3.
                    r_cnt += 1
        return CutoffCounts(
            n=n,
            t=g + b_cnt,
            b=b_cnt,
            g=g,
            d_alpha=b_cnt - e_cnt,
            e_alpha=e_cnt,
            r_alpha=r_cnt,
            alpha_num=a,
            alpha_den=b,
        )


def is_prime_trial(n: int) -> bool:
    """Independent trial-division primality test for self-tests and small checks."""
    if n < 2:
        return False
    if n == 2:
        return True
    if n % 2 == 0:
        return False
    d = 3
    while d * d <= n:
        if n % d == 0:
            return False
        d += 2
    return True


def omega_trial(n: int) -> int:
    """Independent trial-division Omega(n) for self-tests."""
    if n <= 1:
        return 0
    cnt = 0
    while n % 2 == 0:
        n //= 2
        cnt += 1
    d = 3
    while d * d <= n:
        while n % d == 0:
            n //= d
            cnt += 1
        d += 2
    if n > 1:
        cnt += 1
    return cnt


def least_prime_factor_trial(n: int) -> int:
    """Independent least prime factor for n >= 2."""
    if n < 2:
        raise ValueError("n must be >= 2")
    if n % 2 == 0:
        return 2
    d = 3
    while d * d <= n:
        if n % d == 0:
            return d
        d += 2
    return n
