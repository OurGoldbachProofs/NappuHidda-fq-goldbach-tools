"""Exact small check of (E1), including targets not coprime to P or D."""
from pathlib import Path
from fractions import Fraction as F
from functools import lru_cache
import runpy
if not __debug__:raise SystemExit("No -O")
m0=runpy.run_path(str(Path(__file__).with_name('bands_test.py')))
q,n,d,b,m,Y,mon,space,rem,div,mul,trim,mob,units,irr,weights,finite,zeta=[
    m0[k] for k in 'q n d b m Y mon space rem div mul trim mob units irr weights finite zeta'.split()]
W=weights()
def diff(x,y):
    return trim([(a-b)%q for a,b in zip(x,y)])
@lru_cache(None)
def c(E,X):
    s=t=0
    for a in units(E):
        i,j=zeta(finite(E,a,X))
        s+=i;t+=j
    assert t==0
    return s
@lru_cache(None)
def A(E):return F(mob(E),len(units(E)))
Dlist=mon(1)
@lru_cache(None)
def ff(X):return sum(A(D)*c(D,X) for D in Dlist)
def main():
    pairs=[(P,B) for P in irr(d) for B in irr(b) if P!=B]
    count=0;meet=0;phase=0
    for P,B in pairs:
        terms=[(D,mul(P,D)) for D in Dlist]
        for D,E in terms:assert A(D)-A(E)==F(q**d,q**d-1)*A(D)
        tab=[(mul(B,Z),v) for Z,v in W.items()]
        for r in space(n):
            H=r+(2,)
            match=col=raw=0
            for BZ,v in tab:
                T=diff(H,BZ);X,rm=div(T,P)
                if not rm:match+=v*ff(X)
                col+=v*ff(T)
                # Primitive sum at E itself, not via c_P*c_D factorization.
                raw+=v*sum((A(D)-A(E))*c(E,T) for D,E in terms)
            row=sum((A(D)-A(E))*A(E)*c(E,H) for D,E in terms)
            l=raw/q**Y-row
            r=F(q**d,q**d-1)*(F(match,q**m)-F(col,q**Y))-row
            assert l==r and isinstance(l,F)
            count+=1
            meet+=not rem(H,P)
            phase+=l!=0
    print('E1 exact n=6, d=b=m=2, deg D=1:',count,'pairs x targets;',
          meet,'with P|H;',phase,'nonzero. PASS')
if __name__=='__main__':main()
