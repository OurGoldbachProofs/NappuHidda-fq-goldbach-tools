"""Fast segmented sieve, arithmetic functions, singular series, r_4, and Gaussian primes.

Author: nap
Pure Python 3.10+ standard library; zero third-party dependencies.
"""

from __future__ import annotations

import array
import math

from .sieve_core import TWIN_PRIME_C2


def segmented_primes(limit: int, segment_size: int = 1 << 16) -> list[int]:
    """Return all primes <= limit using a memory-light segmented Sieve of Eratosthenes."""
    if limit < 2:
        return []
    if segment_size < 16:
        segment_size = 16
    root = math.isqrt(limit)
    small = bytearray(b"\x01") * (root + 1)
    small[0] = 0
    small[1] = 0
    for i in range(2, math.isqrt(root) + 1):
        if small[i]:
            small[i * i : root + 1 : i] = b"\x00" * (((root - i * i) // i) + 1)
    base_primes = [i for i in range(2, root + 1) if small[i]]
    primes = list(base_primes)

    low = root + 1
    while low <= limit:
        high = min(low + segment_size - 1, limit)
        size = high - low + 1
        mark = bytearray(b"\x01") * size
        for p in base_primes:
            p2 = p * p
            if p2 > high:
                break
            start = p2 if p2 >= low else ((low + p - 1) // p) * p
            idx = start - low
            count = ((size - 1 - idx) // p) + 1
            mark[idx:size:p] = b"\x00" * count
        primes.extend(low + i for i, flag in enumerate(mark) if flag)
        low = high + 1
    return primes


class FastArithTable:
    """Compact array('I') smallest-prime-factor table with standard multiplicative functions."""

    def __init__(self, limit: int) -> None:
        if limit < 2:
            raise ValueError("limit must be >= 2")
        self.limit = limit
        spf = array.array("I", range(limit + 1))
        spf[0] = 0
        spf[1] = 1
        root = math.isqrt(limit)
        for i in range(2, root + 1):
            if spf[i] == i:
                for j in range(i * i, limit + 1, i):
                    if spf[j] == j:
                        spf[j] = i
        self.spf = spf
        self._primes: list[int] | None = None

    @property
    def primes(self) -> list[int]:
        if self._primes is None:
            spf = self.spf
            self._primes = [i for i in range(2, self.limit + 1) if spf[i] == i]
        return self._primes

    def _check(self, n: int) -> None:
        if n < 1 or n > self.limit:
            raise ValueError(f"n={n} out of range [1, {self.limit}]")

    def is_prime(self, n: int) -> bool:
        if n < 2 or n > self.limit:
            return False
        return self.spf[n] == n

    def factorize(self, n: int) -> list[tuple[int, int]]:
        """Return sorted prime factorization [(p, e), ...] for 1 <= n <= limit."""
        self._check(n)
        spf = self.spf
        out: list[tuple[int, int]] = []
        x = n
        while x > 1:
            p = spf[x]
            e = 0
            while x % p == 0:
                x //= p
                e += 1
            out.append((p, e))
        return out

    def mu(self, n: int) -> int:
        """Mobius function mu(n)."""
        self._check(n)
        if n == 1:
            return 1
        spf = self.spf
        sign = 1
        x = n
        while x > 1:
            p = spf[x]
            x //= p
            if x % p == 0:
                return 0
            sign = -sign
        return sign

    def omega(self, n: int) -> int:
        """Number of distinct prime factors omega(n)."""
        self._check(n)
        spf = self.spf
        cnt = 0
        x = n
        while x > 1:
            p = spf[x]
            cnt += 1
            while x % p == 0:
                x //= p
        return cnt

    def omega_big(self, n: int) -> int:
        """Number of prime factors counted with multiplicity Omega(n)."""
        self._check(n)
        spf = self.spf
        cnt = 0
        x = n
        while x > 1:
            x //= spf[x]
            cnt += 1
        return cnt

    def liouville(self, n: int) -> int:
        """Liouville function lambda(n) = (-1)^Omega(n)."""
        return 1 if (self.omega_big(n) & 1) == 0 else -1

    def von_mangoldt(self, n: int) -> float:
        """von Mangoldt function Lambda(n): log(p) if n = p^k (k >= 1), else 0.0."""
        self._check(n)
        if n < 2:
            return 0.0
        p = self.spf[n]
        x = n
        while x % p == 0:
            x //= p
        return math.log(p) if x == 1 else 0.0

    def phi(self, n: int) -> int:
        """Euler totient function phi(n)."""
        self._check(n)
        spf = self.spf
        res = n
        x = n
        while x > 1:
            p = spf[x]
            res -= res // p
            while x % p == 0:
                x //= p
        return res

    def tau(self, n: int) -> int:
        """Divisor count function tau(n) = d(n)."""
        self._check(n)
        spf = self.spf
        res = 1
        x = n
        while x > 1:
            p = spf[x]
            e = 0
            while x % p == 0:
                x //= p
                e += 1
            res *= e + 1
        return res

    def singular_series(self, n: int, include_factor_two: bool = False) -> float:
        """Hardy-Littlewood singular series for even n.

        If include_factor_two is False (matching sieve_core.SpfSieve.singular_series),
        returns C(n) = C_2 * prod_{p|n, p>2} (p-1)/(p-2).
        If True, returns S(n) = 2 * C(n) (the coefficient of N / log^2 N in Goldbach).
        """
        if n <= 0 or (n & 1) != 0:
            raise ValueError("singular_series requires positive even n")
        val = TWIN_PRIME_C2
        x = n
        while (x & 1) == 0:
            x //= 2
        if x <= self.limit:
            spf = self.spf
            while x > 1:
                p = spf[x]
                val *= (p - 1) / (p - 2)
                while x % p == 0:
                    x //= p
        else:
            d = 3
            while d * d <= x:
                if x % d == 0:
                    val *= (d - 1) / (d - 2)
                    while x % d == 0:
                        x //= d
                d += 2
            if x > 1:
                val *= (x - 1) / (x - 2)
        return (2.0 * val) if include_factor_two else val

    def r4(self, n: int) -> int:
        """Exact number of representations of n >= 1 as a^2 + b^2 + c^2 + d^2 (Jacobi)."""
        if n < 0:
            return 0
        if n == 0:
            return 1
        return r4_exact(n, self)


def is_prime_fast(n: int) -> bool:
    """Deterministic trial-division primality check for standalone helpers."""
    if n < 2:
        return False
    if n in (2, 3):
        return True
    if n % 2 == 0 or n % 3 == 0:
        return False
    d = 5
    while d * d <= n:
        if n % d == 0 or n % (d + 2) == 0:
            return False
        d += 6
    return True


def r4_exact(n: int, table: FastArithTable | None = None) -> int:
    """Jacobi's four-square theorem: r_4(n) = 8 * sum_{d | n, 4 nmid d} d for n >= 1."""
    if n < 0:
        return 0
    if n == 0:
        return 1
    if table is not None and n <= table.limit:
        factors = table.factorize(n)
    else:
        factors = []
        x = n
        d = 2
        while d * d <= x:
            if x % d == 0:
                e = 0
                while x % d == 0:
                    x //= d
                    e += 1
                factors.append((d, e))
            d = 3 if d == 2 else d + 2
        if x > 1:
            factors.append((x, 1))
    # Sum of divisors of n not divisible by 4 is multiplicative:
    # for p=2, e>=1 => 1 + 2 = 3; for odd p => (p^(e+1) - 1) / (p - 1).
    sigma_not4 = 1
    for p, e in factors:
        if p == 2:
            sigma_not4 *= 3
        else:
            sigma_not4 *= (pow(p, e + 1) - 1) // (p - 1)
    return 8 * sigma_not4


def gaussian_norm(a: int, b: int) -> int:
    """Norm N(a + b i) = a^2 + b^2 in Z[i]."""
    return a * a + b * b


def is_gaussian_prime(a: int, b: int) -> bool:
    """True iff a + b i is a Gaussian prime in Z[i]."""
    if a == 0 and b == 0:
        return False
    if a == 0:
        v = abs(b)
        return (v % 4 == 3) and is_prime_fast(v)
    if b == 0:
        v = abs(a)
        return (v % 4 == 3) and is_prime_fast(v)
    return is_prime_fast(a * a + b * b)


def gaussian_primes_in_box(radius: int, first_quadrant_only: bool = True) -> list[tuple[int, int]]:
    """Enumerate Gaussian primes (a, b) with |a|, |b| <= radius.

    If first_quadrant_only is True, returns canonical representatives with a > 0, b >= 0.
    """
    if radius < 1:
        return []
    out: list[tuple[int, int]] = []
    if first_quadrant_only:
        for a in range(1, radius + 1):
            for b in range(0, radius + 1):
                if is_gaussian_prime(a, b):
                    out.append((a, b))
    else:
        for a in range(-radius, radius + 1):
            for b in range(-radius, radius + 1):
                if is_gaussian_prime(a, b):
                    out.append((a, b))
    return out
