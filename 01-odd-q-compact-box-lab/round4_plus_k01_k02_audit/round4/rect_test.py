"""Regression over F_3, n=6, d=b=m=2, Y=4 and signed Vaughan U=V=1.

Finite identities only.  Use the constants and elementary polynomial routines
of the companion bands_test.py; neither its weights nor its transforms are
silently reused.  Run with python -I -B rect_test.py (without -O).
"""
from collections import Counter
from fractions import Fraction as Fr
from functools import lru_cache
from pathlib import Path
import runpy

if not __debug__:
    raise SystemExit("assertions required; do not use -O")

path = Path(__file__).resolve().with_name("bands_test.py")
if not path.is_file():
    path = Path(__file__).resolve().parents[2] / "outputs/round4/bands_test.py"
lib = runpy.run_path(str(path))
(q, n, d, b, m, Y, space, mon, irr, mul, div, rem, gcd, mob, units, trim,
 coeffs, dot, plus, zeta, pair, add, sq) = (lib[x] for x in
    "q n d b m Y space mon irr mul div rem gcd mob units trim "
    "coeffs dot plus zeta pair add sq".split())
assert (q, n, d, b, m, Y) == (3, 6, 2, 2, 2, 4)
r = 2
ONE = (1,)
Xlist = tuple(mon(Y))


@lru_cache(None)
def monic_gcd(X, E):
    g = gcd(X, E)
    c = pow(g[-1], -1, q)
    return tuple((v*c) % q for v in g)


def signed_weights():
    # Store w as W/Y, W=Lambda-Ia+Ib. Cross-check the signed convolution.
    lam = Counter()
    for e in range(1, Y+1):
        for ell in irr(e):
            f = ONE
            for a in range(1, Y//e+1):
                f = mul(f, ell)
                lam[f] = e
    assert sum(lam[x] for x in Xlist) == q**Y
    small = [ONE] + mon(1)
    W = {}
    for x in Xlist:
        Ia = sum((Y-len(D)+1)*mob(D) for D in small if not rem(x, D))
        Ib = sum(mob(D)*lam[C] for D in small for C in small
                 if not rem(x, mul(D, C)))
        W[x] = lam[x] - Ia + Ib
    # deg A>1 and deg C>1 leave only the (2,2) layer.
    direct = Counter()
    for A in mon(2):
        c = sum(mob(D) for D in small if not rem(A, D))
        for C in mon(2):
            direct[mul(A, C)] -= c*lam[C]
    assert all(direct[x] == W[x] for x in Xlist)
    assert sum(W.values()) == 0 and min(W.values()) < 0 < max(W.values())
    print("signed weight numerator Y*w:", sorted(Counter(W.values()).items()))
    return W


def rectangle():
    seen = set()
    buckets = Counter()
    for e in range(r+1):
        for E in mon(e):
            for a in units(E):
                for t in space(n-r-e):
                    j = len(trim(t))
                    ch = coeffs(E, a, t)
                    assert ch[:n] not in seen
                    seen.add(ch[:n])
                    buckets[e, j] += 1
                    yield E, j, ch
    assert seen == set(space(n))
    for e in range(r+1):
        primitive = 1 if not e else (q-1)*q**(2*e-1)
        for j in range(n-r-e+1):
            top = 1 if not j else (q-1)*q**(j-1)
            assert buckets[e, j] == primitive*top
    print("rectangle e<=2, e+j<=4: distinct =", len(seen),
          "counts (e,j) =", sorted(buckets.items()))


def local_model(E, W):
    # Each X in a given gcd orbit receives the same weight. CRT makes
    # this uniform also in the top j coordinates since e+j<=Y.
    count, mass = Counter(), Counter()
    for x in Xlist:
        R = monic_gcd(x, E)
        count[R] += 1
        mass[R] += W[x]
    principal = Fr(0)
    for R in count:
        L, remainder = div(E, R)
        assert not remainder
        assert count[R] == len(units(L))*q**(Y-len(E)+1)
        principal += Fr(mass[R], Y*q**Y)*Fr(mob(L), len(units(L)))
    flat = {R: Fr(mass[R], count[R]) for R in count}
    return principal, [flat[monic_gcd(x, E)] for x in Xlist]


def invert(S):
    # Unnormalized inverse transform in Z[zeta_3]. H=2*T^n+v.
    vec = {ch[:n]: pair(z, zeta(2*ch[n])) for ch, z in S}
    assert len(vec) == q**n
    for j in range(n):
        out = {}
        for a in space(n):
            t = (0, 0)
            for v in range(q):
                t = add(t, pair(vec[a[:j]+(v,)+a[j+1:]], zeta(v*a[j])))
            out[a] = t
        vec = out
    return vec


def main():
    W = signed_weights()
    rows = irr(d)
    pairs = [(P, B) for P in rows for B in rows if P != B]
    px = {P: [mul(P, x) for x in Xlist] for P in mon(d)}
    truth = {}
    for P, B in pairs:
        values = Counter()
        for x, X in zip(Xlist, px[P]):
            for z, Z in zip(Xlist, px[B]):
                values[plus(X, Z)] += W[x]*W[z]
        assert len(values) == q**n
        truth[P, B] = values
    chars = list(rectangle())
    orbit = {E: local_model(E, W) for e in range(r+1) for E in mon(e)}
    spectra = {pb: [] for pb in pairs}
    tested = Counter()
    changed = 0
    for E, j, ch in chars:
        raw = {}
        # Test the original irreducibles, and also all reducible P as
        # extra coverage for partial (rather than complete) cancellation.
        for P in px:
            R = monic_gcd(P, E)
            F, remainder = div(E, R)
            assert not remainder
            if P in rows:
                assert F == (div(E, P)[0] if not rem(E, P) else E)
                tested["irreducible: P|E" if not rem(E, P) else
                       "irreducible: unit"] += 1
            else:
                tested["extra: partial" if ONE != R != E else
                       "extra: other"] += 1
            # Directly average the *original E* orbit-flattened distribution
            # against the actual pullback. Compare with the *reduced F* formula.
            projected = [Fr(0), Fr(0)]
            a0 = a1 = 0
            for x, X, flat in zip(Xlist, px[P], orbit[E][1]):
                real, imag = zeta(-dot(ch, X))
                projected[0] += real*flat
                projected[1] += imag*flat
                a0 += real*W[x]
                a1 += imag*W[x]
            main_term = orbit[F][0] if not j else Fr(0)
            assert projected == [Y*q**Y*main_term, 0], (E, j, P, F)
            if P in rows:
                raw[P] = (a0, a1)
                if not j and main_term != orbit[E][0]:
                    changed += 1
        for P, B in pairs:
            spectra[P, B].append((ch, pair(raw[P], raw[B])))
    assert tested["extra: partial"] > 0 and changed > 0
    print("local orbit principal terms:", dict(tested),
          "irreducible reductions changing j=0 principal term:", changed)
    for pb, S in spectra.items():
        assert sum(sq(c) for _, c in S) == q**n*sum(x*x for x in truth[pb].values())
        for v, (real, imag) in invert(S).items():
            # Normalize both sides: M=q^(-m) sum w(X)w(Z), w=W/Y.
            assert imag == 0
            assert Fr(real, Y*Y*q**(2*Y)) == Fr(truth[pb][v+(2,)], Y*Y*q**m)
    print("direct signed M vs inverse: targets =", q**n, "ordered pairs =", len(pairs),
          "identities =", q**n*len(pairs))
    print("PASS: finite exact tests only.")


if __name__ == "__main__":
    main()

