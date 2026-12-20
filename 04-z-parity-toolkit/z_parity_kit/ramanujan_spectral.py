"""Exact Ramanujan sums, truncated maj_Q, bilinear orthogonalization, and Schatten-S4 / spectral tools.

Author: nap
Pure Python 3.10+ standard library; zero third-party dependencies.
"""

from __future__ import annotations

import math
from typing import Callable

from .fast_arith import FastArithTable


def _phi_small(n: int) -> int:
    res = n
    x = n
    d = 2
    while d * d <= x:
        if x % d == 0:
            res -= res // d
            while x % d == 0:
                x //= d
        d = 3 if d == 2 else d + 2
    if x > 1:
        res -= res // x
    return res


def _mu_small(n: int) -> int:
    if n == 1:
        return 1
    sign = 1
    x = n
    d = 2
    while d * d <= x:
        if x % d == 0:
            x //= d
            if x % d == 0:
                return 0
            sign = -sign
        d = 3 if d == 2 else d + 2
    if x > 1:
        sign = -sign
    return sign


def ramanujan_sum(q: int, n: int, table: FastArithTable | None = None) -> int:
    """Exact integer Ramanujan sum c_q(n) = mu(q/g) * phi(q) / phi(q/g), g = gcd(q, n)."""
    if q < 1:
        raise ValueError("q must be >= 1")
    g = math.gcd(q, n)
    h = q // g
    if table is not None and q <= table.limit:
        mu_h = table.mu(h)
        if mu_h == 0:
            return 0
        return mu_h * (table.phi(q) // table.phi(h))
    mu_h = _mu_small(h)
    if mu_h == 0:
        return 0
    return mu_h * (_phi_small(q) // _phi_small(h))


def maj_q(
    n: int,
    q_max: int,
    table: FastArithTable | None = None,
    coprime_to: int = 6,
) -> float:
    """Truncated Ramanujan major-arc approximation:

        maj_Q(n) = sum_{1 <= q <= Q, gcd(q, coprime_to) = 1} (mu(q) / phi(q)) * c_q(n).

    Note: with coprime_to=6, maj_Q(n) takes negative values on ~15%-16% of (n, 6)=1
    for Q in {30, 100}; never impose zero-tolerance A w = A maj_Q!
    """
    if q_max < 1:
        raise ValueError("q_max must be >= 1")
    total = 0.0
    for q in range(1, q_max + 1):
        if coprime_to > 1 and math.gcd(q, coprime_to) != 1:
            continue
        if table is not None and q <= table.limit:
            mu_q = table.mu(q)
            if mu_q == 0:
                continue
            phi_q = table.phi(q)
        else:
            mu_q = _mu_small(q)
            if mu_q == 0:
                continue
            phi_q = _phi_small(q)
        cq = ramanujan_sum(q, n, table=table)
        total += (mu_q / phi_q) * cq
    return total


def orthogonalize_matrix(
    matrix: list[list[float]],
    center_rows: bool = True,
    center_cols: bool = True,
) -> list[list[float]]:
    """Double-center (or row/col center) a real matrix to remove rank-1 DC components."""
    m = len(matrix)
    if m == 0:
        return []
    n = len(matrix[0])
    if n == 0:
        return [[] for _ in range(m)]
    out = [list(map(float, row)) for row in matrix]
    if center_rows:
        for i in range(m):
            mean_i = sum(out[i]) / n
            out[i] = [v - mean_i for v in out[i]]
    if center_cols:
        for j in range(n):
            mean_j = sum(out[i][j] for i in range(m)) / m
            for i in range(m):
                out[i][j] -= mean_j
    return out


def build_bilinear_matrix(
    rows_u: list[int],
    cols_v: list[int],
    target_n: int,
    weight_fn: Callable[[int, int, int], float],
    q0: int = 0,
    scale: float = 1.0,
    table: FastArithTable | None = None,
    coprime_to: int = 6,
    center_rows: bool = False,
    center_cols: bool = False,
) -> list[list[float]]:
    """Build bilinear matrix K[i][j] = weight_fn(u_i, v_j, N - u_i*v_j) - scale*maj_{Q0}(N - u_i*v_j).

    If q0 <= 0, no Ramanujan major-arc subtraction is applied.
    Entries where N - u_i*v_j < 1 default to 0.0 (unless weight_fn handles them).
    """
    maj_cache: dict[int, float] = {}
    mat: list[list[float]] = []
    for u in rows_u:
        row: list[float] = []
        for v in cols_v:
            rem = target_n - u * v
            if rem < 1:
                row.append(0.0)
                continue
            val = float(weight_fn(u, v, rem))
            if q0 > 0:
                mv = maj_cache.get(rem)
                if mv is None:
                    mv = maj_q(rem, q0, table=table, coprime_to=coprime_to)
                    maj_cache[rem] = mv
                val -= scale * mv
            row.append(val)
        mat.append(row)
    if center_rows or center_cols:
        return orthogonalize_matrix(mat, center_rows=center_rows, center_cols=center_cols)
    return mat


def schatten_s4_gram(matrix: list[list[float]]) -> float:
    """Exact Schatten-4 power S_4 = Tr((K^T K)^2) = ||K^T K||_F^2 = ||K K^T||_F^2.

    Always forms the Gram matrix on the smaller side min(m, n) for efficiency.
    """
    m = len(matrix)
    if m == 0:
        return 0.0
    n = len(matrix[0])
    if n == 0:
        return 0.0
    if m <= n:
        # G = K K^T (m x m), symmetric
        total = 0.0
        for i in range(m):
            ri = matrix[i]
            diag = sum(x * x for x in ri)
            total += diag * diag
            for j in range(i + 1, m):
                rj = matrix[j]
                dot = sum(a * b for a, b in zip(ri, rj))
                total += 2.0 * dot * dot
        return total
    # G = K^T K (n x n), symmetric
    cols = [[matrix[i][j] for i in range(m)] for j in range(n)]
    total = 0.0
    for j1 in range(n):
        c1 = cols[j1]
        diag = sum(x * x for x in c1)
        total += diag * diag
        for j2 in range(j1 + 1, n):
            c2 = cols[j2]
            dot = sum(a * b for a, b in zip(c1, c2))
            total += 2.0 * dot * dot
    return total


def schatten_s4_bruteforce(matrix: list[list[float]]) -> float:
    """Exact 4-loop reference sum_{i1,i2,j1,j2} K[i1,j1]*K[i1,j2]*K[i2,j1]*K[i2,j2]."""
    m = len(matrix)
    if m == 0:
        return 0.0
    n = len(matrix[0])
    total = 0.0
    for i1 in range(m):
        for i2 in range(m):
            for j1 in range(n):
                k11 = matrix[i1][j1]
                k21 = matrix[i2][j1]
                for j2 in range(n):
                    total += k11 * matrix[i1][j2] * k21 * matrix[i2][j2]
    return total


def power_iter_op_norm(
    matrix: list[list[float]],
    max_iter: int = 200,
    tol: float = 1e-10,
) -> float:
    """Deterministic power iteration for spectral operator norm ||K||_{2->2}."""
    m = len(matrix)
    if m == 0:
        return 0.0
    n = len(matrix[0])
    if n == 0:
        return 0.0
    # Deterministic non-degenerate initial vector (avoids exact orthogonality to sign spikes).
    v = [1.0 + 0.37 * math.sin(1.7 * (j + 1)) for j in range(n)]
    norm_v = math.sqrt(sum(x * x for x in v))
    if norm_v == 0.0:
        return 0.0
    v = [x / norm_v for x in v]

    prev = 0.0
    for _ in range(max_iter):
        u = [sum(matrix[i][j] * v[j] for j in range(n)) for i in range(m)]
        norm_u = math.sqrt(sum(x * x for x in u))
        if norm_u == 0.0:
            return 0.0
        u = [x / norm_u for x in u]
        w = [sum(matrix[i][j] * u[i] for i in range(m)) for j in range(n)]
        norm_w = math.sqrt(sum(x * x for x in w))
        if norm_w == 0.0:
            return 0.0
        v = [x / norm_w for x in w]
        if abs(norm_w - prev) <= tol * max(1.0, norm_w):
            return norm_w
        prev = norm_w
    return prev


def normalized_rayleigh_quotient(
    matrix: list[list[float]],
    left_vec: list[float],
    right_vec: list[float],
    absolute: bool = True,
) -> float:
    """Compute (|x^T K y| or x^T K y) / (||x||_2 * ||y||_2)."""
    m = len(matrix)
    if m == 0:
        return 0.0
    n = len(matrix[0])
    if len(left_vec) != m or len(right_vec) != n:
        raise ValueError("vector dimensions do not match matrix shape")
    nx = math.sqrt(sum(x * x for x in left_vec))
    ny = math.sqrt(sum(y * y for y in right_vec))
    if nx == 0.0 or ny == 0.0:
        return 0.0
    quad = 0.0
    for i in range(m):
        xi = left_vec[i]
        row = matrix[i]
        quad += xi * sum(row[j] * right_vec[j] for j in range(n))
    val = quad / (nx * ny)
    return abs(val) if absolute else val


def mp_bulk_edge(rows: int, cols: int, sigma: float = 1.0) -> float:
    """Marchenko-Pastur upper bulk edge sigma * (sqrt(rows) + sqrt(cols))."""
    if rows < 0 or cols < 0:
        raise ValueError("rows and cols must be >= 0")
    return sigma * (math.sqrt(rows) + math.sqrt(cols))
