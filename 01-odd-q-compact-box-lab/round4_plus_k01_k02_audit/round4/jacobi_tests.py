"""Exact F_3 tests for E_x lambda(x) mu(2-x) on principal units U_t.

U_t = 1 + u F_3[u]/(u^(t+1)). Characters take values in the M-th
roots of unity, M a power of 3.  No floating point, files or packages.
A list c denotes sum_j c[j] zeta_M^j, before averaging by |U_t|.
The diagonal is also sum_{r in u F_3[u]/(u^(t+1))} lambda(1-r^2).
"""
from itertools import product
from math import prod
import sys


def check(ok, *context):
    if not ok:
        raise AssertionError(context)


def cyclic_data(t):
    # (1+u^r)^(3^a)=1+u^(r*3^a). Each degree i is in exactly one chain.
    orders = []
    position = [None] * (t + 1)
    for r in range(1, t+1):
        if r % 3 == 0:
            continue
        power = 1
        while r * power <= t:
            position[r * power] = (len(orders), power)
            power *= 3
        orders.append(power)
    check(prod(orders) == 3**t, "orders", t)
    return tuple(orders), position


def encode(x, orders, position):
    # Factor 1+sum x_i u^i successively, working modulo u^(t+1).
    t = len(x)
    cur = [1] + [0]*t
    exponents = [0]*len(orders)
    for i in range(1, t+1):
        digit = (x[i-1] - cur[i]) % 3
        axis, power = position[i]
        exponents[axis] += digit * power
        for _ in range(digit):
            for j in range(t, i-1, -1):
                cur[j] = (cur[j] + cur[j-i]) % 3
    check(tuple(cur[1:]) == x, "factor", x)
    return tuple(exponents)


def frequency(k, orders, position, M):
    # k is the dual coordinate tuple. The last nontrivial digit gives
    # the conductor and restriction to 1+a*u^depth (a in F_3).
    f = tuple(z*(M//order) for z, order in zip(k, orders))
    for depth in range(len(position)-1, 0, -1):
        axis, power = position[depth]
        phase = f[axis]*power % M
        if phase:
            check(phase in (M//3, 2*M//3), "last digit", k, phase)
            return f, (depth, phase//(M//3))
    return f, (0, 0)


def vanishes(c):
    # Phi_M(T)=1+T^(M/3)+T^(2M/3), since M=3^a. This is an exact
    # zero test for a polynomial of degree <M evaluated at zeta_M.
    h = len(c)//3
    return all(c[i] == c[i+h] == c[i+2*h] for i in range(h))


def verify(c, N, expected, *context):
    # Norm squared equals sum_k sum_j c[j] c[j+k] zeta_M^k.
    check(sum(c) == N, "wrong mass", context)
    if not expected:
        check(vanishes(c), "expected zero", context, c)
        return
    M = len(c)
    nonzero = [(i, v) for i, v in enumerate(c) if v]
    corr = [0]*M
    for i, x in nonzero:
        for j, y in nonzero:
            corr[(i-j) % M] += x*y
    corr[0] -= expected
    check(vanishes(corr), "wrong squared magnitude", context, expected, c)


def diagonal(orders, M, products):
    # First count x*(2-x) in cyclic coordinates. Then take a separable
    # finite Fourier transform using rotations of integer histograms.
    N = prod(orders)
    counts = [0]*N
    for v in products:
        i = 0
        for coord, order in zip(v, orders):
            i = order*i + coord
        counts[i] += 1
    table = [[a] + [0]*(M-1) for a in counts]
    stride = N
    for order in orders:
        stride //= order
        shifts = [[(k*j % order)*(M//order) for j in range(order)]
                  for k in range(order)]
        for base in range(0, N, order*stride):
            for offset in range(stride):
                index = [base+offset+i*stride for i in range(order)]
                old = [table[i] for i in index]
                for row, i in enumerate(index):
                    c = [0]*M
                    for v, s in zip(old, shifts[row]):
                        for j, value in enumerate(v):
                            if value:
                                c[(j+s) % M] += value
                    table[i] = c
    return table


def run(t, full):
    orders, position = cyclic_data(t)
    M, N = max(orders), 3**t
    elements = {x: encode(x, orders, position)
                for x in product(range(3), repeat=t)}
    check(len(set(elements.values())) == N, "coordinates not injective", t)
    pairs = [(a, elements[tuple(-z % 3 for z in x)])
             for x, a in elements.items()]
    products = [tuple((u+v) % order for u, v, order in zip(a, b, orders))
                for a, b in pairs]
    # Independent polynomial multiplication check of x*(2-x)=1-r^2.
    for x, coords in zip(elements, products):
        square = tuple(-sum(x[i-1]*x[j-i-1] for i in range(1, j)) % 3
                       for j in range(1, t+1))
        check(elements[square] == coords, "reflection product", t, x)
    chars = [frequency(k, orders, position, M)
             for k in product(*(range(o) for o in orders))]
    diag = diagonal(orders, M, products)
    primitive = 0
    for i, (_, (depth, leading)) in enumerate(chars):
        # Averaged squared modulus: 1 (trivial), 3^(-(depth-1)) otherwise.
        expected = N*N // (3**max(0, depth-1))
        verify(diag[i], N, expected, "diagonal", t, i, depth, leading)
        primitive += int(depth == t)
    check(primitive == 2*3**(t-1), "primitive count", t, primitive)
    message = (f"t={t} M={M} factors={orders} diagonal={N} primitive={primitive} "
               f"primitive_avg_abs2=1/{3**(t-1)}")
    if full:
        def angles(f):
            return [sum(x*y for x, y in zip(f, a)) % M for a, _ in pairs]
        at = [angles(f) for f, _ in chars]
        reflection = [sum(z * 3**(t-1-i) for i, z in enumerate(
            tuple(-a % 3 for a in x))) for x in elements]
        reflected = [[v[i] for i in reflection] for v in at]
        supported = 0
        for i, (_, type1) in enumerate(chars):
            for j, (_, type2) in enumerate(chars):
                c = [0]*M
                for x, y in zip(at[i], reflected[j]):
                    c[(x+y) % M] += 1
                expected = 0
                if type1 == type2:
                    supported += 1
                    expected = N*N // 3**max(0, type1[0]-1)
                verify(c, N, expected, "full", t, i, j, type1, type2)
                if i == j:
                    check(c == diag[i], "diagonal transform mismatch", t, i)
        check(supported == 1+2*sum(9**i for i in range(t)), "support", t)
        message += f" all_pairs={N*N} nonzero={supported} zero={N*N-supported}"
    print(message)
    return N, (N*N if full else 0)


if __name__ == "__main__":
    print(sys.implementation.name, sys.version.split()[0], "q=3 exact cyclotomic tests")
    cases = [run(t, t <= 4) for t in range(1, 10)]
    print(f"PASS: all-pair entries={sum(n for _, n in cases)}, "
          f"diagonal entries={sum(n for n, _ in cases)}; finite tests only.")

