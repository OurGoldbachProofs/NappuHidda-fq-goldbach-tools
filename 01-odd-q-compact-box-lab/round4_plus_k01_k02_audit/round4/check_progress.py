"""Exact arithmetic and dependency audit; no q^n sweep, no floating arithmetic.
Only the listed sufficient bounds are checked. --gate is a negative test,
never a positive theorem certificate. Do not pass Python -O.
"""
from pathlib import Path
from argparse import ArgumentParser
import csv, sys
from collections import Counter
P=Path(__file__).resolve().parent
def rows():
    for i in range(32,43):
        for j in range(32,75-i):
            d,b=4*i,4*j
            m=400-d-b
            def reg(e,c):return 800-2*e-max(c,d)-max(c,b)
            def exc_main(c):return min(400-c-max(x,c) for x in (d,b))
            def ex2(e,c):return min(800+x-2*e-c-max(y,c) for x,y in [(d,b),(b,d)])
            def mix(s):return min(m-s-max(x+s-y,0) for x,y in [(d,b),(b,d)])
            fr=reg(154,154)-min(d,b,154)
            assert fr>=36 and exc_main(182)>=36 and mix(14)>=36 and ex2(182,218)>=128
            # Exact integer cross-sections at scale k=1; arbitrary k in Lean.
            assert min(reg(min(c,182,382-c),c) for c in range(219))>=36
            assert min(reg(min(c,382-c),c) for c in range(201))>=36
            a=2*min(d,b)
            assert 2**a < 299**36 and 2**a < 352**35
            need=min(x for x in range(1,37) if 2**a*1000**x < 359593**x)
            e,c,v,h,z,p,t=182,218,0,0,0,182,35
            shortfall=2*(e+c-382)
            credit=z+2*v+2*(e-h-p)+max(c-e-2*t,0)
            corner=reg(e,c)+credit
            assert e+c==400 and t<c-e and p<=e-h and credit<shortfall
            assert corner==0 and reg(200,200)==0
            yield dict(i=i,j=j,d=d,b=b,m=m,kind='BV' if min(d,b)<=m else 'Hybrid',
                twice_min=a,F_154_sq=fr,regular_191_sq=reg(191,191),
                exceptional_main_182_sq=exc_main(182),exceptional_error_rect_sq=ex2(182,218),
                mixed_s14_sq=mix(14),mixed_s50_raw_sq=mix(50),rect_corner_sq=reg(e,c),
                angle_corner_sq=corner,need_integer_sq_at_359593_over_1000=need)
def tsv(name):
    with (P/name).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f,delimiter='\t'))
def main():
    if not __debug__:raise SystemExit("Do not disable assertions")
    ap=ArgumentParser()
    ap.add_argument('--gate',action='store_true')
    ap.add_argument('--write-grid',action='store_true')
    opt=ap.parse_args()
    grid=list(rows())
    assert len(grid)==66 and Counter(x['kind'] for x in grid)=={'BV':12,'Hybrid':54}
    assert 298**36 < 2**296 < 299**36
    assert 351**35 < 2**296 < 352**35
    assert 359593**34 < 2**296 * 1000**34
    path=P/'partial_grid.csv'
    if opt.write_grid:
        with path.open('x',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(grid[0]));w.writeheader();w.writerows(grid)
    with path.open(encoding='utf-8',newline='') as f:
        assert list(csv.DictReader(f))==[{k:str(v) for k,v in x.items()} for x in grid]
    old=tsv('DAG19_review.tsv')
    assert [x['id'][:3] for x in old]==[f'N{i:02d}' for i in range(1,20)]
    prior=P.parent/'round3'/'DAG19_review.tsv'
    if prior.is_file():
        with prior.open(encoding='utf-8-sig',newline='') as f:
            assert list(csv.DictReader(f,delimiter='\t'))==[{k:v for k,v in x.items() if k!='round4'} for x in old]
        print("Original audit of all 19 exp301 IDs/deps and prior decisions retained.")
    print('Old audit:',dict(Counter(x['status'] for x in old)))
    new=tsv('DAG4.tsv')
    ready={}
    for x in new:
        deps=[] if x['deps']=='-' else x['deps'].split(',')
        assert x['id'] not in ready and set(deps)<=set(ready)
        assert x['mode'] in ('ANY','ALL')
        if x['mode']=='ANY':assert len(deps)>1
        good=(any if x['mode']=='ANY' else all)(ready[y] for y in deps)
        ready[x['id']]=good and x['status'] in ('MATH','LOCAL_LEAN')
    assert {'R06','H02','K01','K02','K03','L02'}<=ready.keys()
    failures=[r for r in grid if 359593**r['angle_corner_sq']<=
              2**r['twice_min']*1000**r['angle_corner_sq']]
    print("Grid: 66 ordered points, 12 BV, 54 Hybrid. Squared exponents in k units.")
    print('Exact local arithmetic: 298^36 < 2^296 < 299^36; 351^35 < 2^296 < 352^35.')
    print('Corner e=182 c=218 p=182 z=h=v=0 t=35: current bound insufficient in',
          len(failures),'cells. Not counterexamples to the actual kernel.')
    print('Largest sufficient integer exponent at benchmark:',
          max(x['need_integer_sq_at_359593_over_1000'] for x in grid))
    print('Open or blocked:',[x['id'] for x in new if x['status'] in ('OPEN','BLOCKED')])
    if opt.gate:
        if failures or not all(ready[x] for x in ['K01','K02','K03','L02']):
            print('NOT READY: no unconditional threshold or end-to-end Lean theorem.')
            return 2
        raise RuntimeError('Changes require re-audit. Labels cannot certify the theorem.')
    print('Local regression passed, not a proof of uniform cancellation.')
    return 0
if __name__=='__main__':sys.exit(main())
