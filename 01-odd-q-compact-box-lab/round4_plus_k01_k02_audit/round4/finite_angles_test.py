"""Exact check of the arithmetic used in (A2) over F3, including H nonunits.
No floating eigenvalues: compute averages on unit fibers in Z[zeta_3].
"""
from pathlib import Path
from collections import defaultdict
from fractions import Fraction
from functools import lru_cache
import runpy
if not __debug__:raise SystemExit("No -O")
m=runpy.run_path(str(Path(__file__).with_name('bands_test.py')))
q,mon,space,div,mul,rem,gcd,mob,units,trim,finite,zeta,sq=[
    m[k] for k in 'q mon space div mul rem gcd mob units trim finite zeta sq'.split()]
@lru_cache(None)
def divisors(E):
    return [A for i in range(len(E)) for A in mon(i) if not rem(E,A)]
def norm(P):
    t=pow(P[-1],-1,q)
    return tuple((i*t)%q for i in P)
def run():
    count=partial=mask=nonunit=0
    for e in range(1,4):
        for E in mon(e):
            for H in map(trim,space(e)):
                F=div(E,norm(gcd(E,H)))[0]
                if E!=F:nonunit+=1
                vals={u:zeta(finite(E,H,u)) for u in units(E)}
                avg={}
                for D in divisors(F):
                    by=defaultdict(list)
                    for u,x in vals.items():by[rem(u,D)].append(x)
                    fold={}
                    ratio=div(F,D)[0]
                    for r,vec in by.items():
                        p=tuple(Fraction(sum(x),len(vec)) for x in zip(*vec))
                        fold[r]=p
                        # exact CRT prediction for the squared magnitude
                        expected=(Fraction(mob(ratio),len(units(ratio)))**2
                                  if len(gcd(D,ratio))==1 else 0)
                        assert sq(p)==expected
                        count+=1
                        partial+=not expected
                    avg[D]={u:fold[rem(u,D)] for u in vals}
                for C in divisors(F):
                    for u in vals:
                        v=tuple(sum(mob(div(C,D)[0])*avg[D][u][i] for D in divisors(C)) for i in range(2))
                        lim=sum(Fraction(1,len(units(div(F,D)[0]))) for D in divisors(C))
                        assert sq(v)<=lim**2
                        mask+=1
                for u in vals:
                    assert avg[F][u]==vals[u]
    print('F3 CRT fibers:',count,'zero:',partial,'exact conductor mask bounds:',mask,
          'nonunit targets:',nonunit,'PASS')
if __name__=='__main__':run()
