"""Exact F3 check, n=6, d=b=m=2. Pure von Mangoldt weights.
Tests power-sum normalization, all target frequencies, actual value per target,
and the four-way split on off-diagonal cells. No package imports needed.
"""
from functools import lru_cache
from itertools import product
from fractions import Fraction as Fr
from collections import Counter
if not __debug__:raise SystemExit("do not use -O")
q=3; n=6; d=2; b=2; m=2; Y=4
# Tuples are low coefficient first.
def trim(x):
    k=len(x)
    while k and not x[k-1]:k-=1
    return tuple(x[:k])
@lru_cache(None)
def space(e):return tuple(product(range(q),repeat=e))
def mon(e):return [v+(1,) for v in space(e)]
@lru_cache(None)
def mul(a,b):
    v=[0]*(len(a)+len(b))
    for i,x in enumerate(a):
        for j,y in enumerate(b):v[i+j]+=x*y
    return trim([x%q for x in v])
@lru_cache(None)
def div(x,y):
    assert y
    u=[0]*max(0,len(x)+1-len(y));v=list(trim(x))
    while len(v)>=len(y):
        k=len(v)-len(y)
        a=v[-1]*pow(y[-1],-1,q)%q
        u[k]=a
        for j,z in enumerate(y):v[k+j]=(v[k+j]-a*z)%q
        while v and not v[-1]:v.pop()
    return trim(u),tuple(v)
def rem(x,y):return div(x,y)[1]
def gcd(x,y):
    while y:x,y=y,rem(x,y)
    return x
@lru_cache(None)
def irr(e):
    return tuple(f for f in mon(e) if all(rem(f,a) for r in range(1,e//2+1) for a in mon(r)))
@lru_cache(None)
def mob(x):
    mu=1
    for e in range(1,len(x)):
        for r in irr(e):
            if not rem(x,r):
                if not rem(x,mul(r,r)):return 0
                mu=-mu
    return mu
@lru_cache(None)
def units(E):return [a for v in space(len(E)-1) if len(gcd(a:=trim(v),E))==1]
def finite(E,a,X):
    e=len(E)-1
    if not e:return 0
    v=rem(mul(a,X),E)
    return v[-1] if len(v)==e else 0
def coeffs(E,a,t):
    return tuple((finite(E,a,(0,)*i+(1,))+(t[n-1-i] if 0<=n-1-i<len(t) else 0))%q
                  for i in range(n+1))
def freq():
    obs=set();L=Counter()
    for e in range(n//2+1):
        for E in mon(e):
            for a in units(E):
                for t in space(n//2-e):
                    j=len(trim(t)); ch=coeffs(E,a,t)
                    assert ch[:-1] not in obs
                    obs.add(ch[:-1]);L[e+j]+=1
                    yield E,j,ch
    assert len(obs)==q**n
    for t in range(n//2+1):assert sum(L[i] for i in range(t+1))==q**(2*t)
    print("F3 independent frequencies by depth:",sorted(L.items()))
def dot(a,x):return sum(i*j for i,j in zip(a,x))%q
def plus(x,y):return tuple((a+b)%q for a,b in zip(x,y))
def pair(x,y): # (a+b*zeta)(c+d*zeta), zeta^2=-1-zeta
    a,b=x;c,d=y
    return a*c-b*d,a*d+b*c-b*d
def add(x,y):return (x[0]+y[0],x[1]+y[1])
def minus(x,y):return (x[0]-y[0],x[1]-y[1])
def sq(x):
    a,b=x
    return a*a-a*b+b*b
def zeta(i):return ((1,0),(0,1),(-1,-1))[i%3]
def weights():
    W={}
    for e in range(1,Y+1):
        if Y%e:continue
        for p in irr(e):
            x=(1,)
            for _ in range(Y//e):x=mul(x,p)
            W[x]=e
    assert sum(W.values())==q**Y
    return W
def main():
    rows=irr(d);W=weights()
    wx={P:[(mul(P,X),v) for X,v in W.items()] for P in rows}
    ordered=[(P,B) for P in rows for B in rows if P!=B]
    # Ground truth: no parametric reconstruction, direct convolution.
    truth={f:Counter() for f in ordered}
    for P,B in ordered:
        for x,w in wx[P]:
            for y,v in wx[B]:truth[P,B][plus(x,y)]+=w*v
    L=list(freq());hist=Counter()
    spectrum={f:[] for f in ordered}
    corrections={f:(0,0) for f in ordered}
    for E,j,ch in L:
        pr,eps,delta,raw,exc={},{},{},{},{}
        A=Fr(mob(E),len(units(E))) if j==0 else Fr(0)
        for P in rows:
            exc[P]=not rem(E,P);F=div(E,P)[0] if exc[P] else E
            pr[P]=Fr(mob(F),len(units(F))) if j==0 else Fr(0)
            delta[P]=(pr[P]-A,0)
            a0=a1=0
            for x,w in wx[P]:
                r,s=zeta(-dot(ch,x));a0+=w*r;a1+=w*s
            raw[P]=(a0,a1)
            eps[P]=minus((Fr(a0,q**Y),Fr(a1,q**Y)),(pr[P],0))
        for P,B in ordered:
            assert not (exc[P] and exc[B])
            core=pair(eps[P],eps[B])
            cut=add(pair(delta[P],eps[B]),pair(delta[B],eps[P]))
            rowcol=add(pair((A,0),minus(add(eps[P],delta[P]),(0,0))),
                       pair((A,0),add(eps[B],delta[B])))
            rowcol=add(rowcol,(A*A,0))
            v=add(rowcol,add(core,cut))
            f=pair(raw[P],raw[B])
            assert v==(Fr(f[0],q**(2*Y)),Fr(f[1],q**(2*Y)))
            if exc[P] or exc[B]:hist["exceptional"]+=1
            else:hist["ordinary"]+=1
            # L2-by-target check uses the spectrum. Record all coefficients.
            spectrum[P,B].append((ch,f))
    for f,S in spectrum.items():
        lhs=sum(c*c for c in truth[f].values())*q**n
        rhs=sum(sq(c) for _,c in S)
        assert lhs==rhs
        # Every target recomputed with a finite radix-three Fourier butterfly.
        # Include the constant contributed by the leading coefficient 2.
        u={ch[:n]:pair(v,zeta(2*ch[n])) for ch,v in S}
        for j in range(n):
            w={}
            for a in space(n):
                z=(0,0)
                for k in range(q):
                    z=add(z,pair(u[a[:j]+(k,)+a[j+1:]],zeta(a[j]*k)))
                w[a]=z
            u=w
        for a,x in u.items():assert x==(q**n*truth[f][a+(2,)],0)
    print("direct vs inversion targets x pairs",q**n*len(ordered))
    print("ordinary and exceptional coefficient splits",dict(hist))
    print("PASS. Small-size identities only, not the analytic power saving.")
if __name__=="__main__":main()
