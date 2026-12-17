"""Run from this folder, using Python 3.12 -I -B. No package installation.
Example: python -I -B replay.py --lean lean --packages path/to/.lake/packages
Tests apply to these files only. Hash checks optional. Not a theorem prover.
"""
from pathlib import Path
import subprocess, os, sys, argparse, hashlib, tempfile, re, json
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run(args,env=None,want=0):
    cmd=list(map(str,args))
    print("$",subprocess.list2cmdline(cmd),flush=True)
    r=subprocess.run(cmd,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                     encoding="utf-8",errors="replace")
    print(r.stdout,end="");print("[exit]",r.returncode,flush=True)
    if r.returncode!=want:raise RuntimeError(f"expected {want}, got {r.returncode}")
    return r.stdout
def main():
    if not __debug__:raise SystemExit("Do not use -O")
    ap=argparse.ArgumentParser()
    ap.add_argument('--lean',default='lean');ap.add_argument('--packages',type=Path)
    ap.add_argument('--archive',type=Path);ap.add_argument('--early',type=Path)
    ap.add_argument('--prior',type=Path)
    ap.add_argument('--mode',choices=['all','lean','python'],default='all')
    args=ap.parse_args()
    print("replay",sys.version,"at",ROOT,flush=True)
    for p,digest in [(args.archive,"097bc95d44007e938c1c55ae9639d59e5ffa74de49b6ab30d80f2df0185d5301"),
        (args.early,"8888cd8355ba4ef23ea9725832a4f694cda6b8bd3ddff7541b6b25f4ca9845da"),
        (args.prior,"c05801feec699577a4269bf92046f9a708d40c8b63d21aa81d037ab900c04956")]:
        if p:
            val=sha(p);print("INPUT",val,p);assert val==digest
    py=[sys.executable,'-I','-B','-X','utf8']
    if args.prior and args.archive and args.early:
        prior=ROOT.parent/"round3"/"check_progress.py"
        if prior.is_file():
            import zipfile
            with zipfile.ZipFile(args.prior) as z:
                name=next(x for x in z.namelist() if x.endswith('/check_progress.py') or x=='check_progress.py')
                assert z.read(name)==prior.read_bytes()
            run(py+[prior,'--release',args.archive,'--early',args.early,'--gate'],want=2)
    if args.mode in ['all','lean']:
        assert "version 4.36.0," in run([args.lean,"--version"])
        env=dict(os.environ)
        if args.packages:
            pkg=args.packages.resolve()
            dirs=[d/'.lake/build/lib/lean' for d in sorted(pkg.iterdir()) if d.is_dir()]
            env["LEAN_PATH"]=os.pathsep.join(map(str,dirs))
            manifest=pkg.parent.parent/'lake-manifest.json'
            if manifest.is_file():
                data=json.loads(manifest.read_text(encoding='utf-8-sig'))
                print("Mathlib pinned rev",next(p['rev'] for p in data['packages'] if p['name']=='mathlib'))
        total=0
        with tempfile.TemporaryDirectory() as td:
            for file in sorted(ROOT.glob("*.lean")):
                src=file.read_text(encoding="utf-8-sig")
                ns=re.search(r"(?m)^namespace (\w+)",src)[1]
                names=[ns+'.'+x for x in re.findall(r"(?m)^theorem (\w+)",src)]
                assert names and len(names)==len(set(names))
                print("FILE",sha(file),file.name,len(names),flush=True)
                f=Path(td)/file.name
                f.write_text(re.sub(r"(?m)^#print axioms .+$","",src)+"\n"+"\n".join(
                    '#print axioms '+x for x in names)+'\n',encoding='utf-8')
                out=run([args.lean,f],env=env)
                assert 'sorryAx' not in out and 'declaration uses' not in out
                for name in names:
                    m=re.search("'"+re.escape(name)+r"' (?:does not depend on any axioms|depends on axioms: \[([^\]]*)\])",out)
                    assert m is not None,name
                    if m[1]:assert set(re.split(r",\s*",m[1]))<={'Classical.choice','propext','Quot.sound'},m[1]
                total+=len(names)
        print("Lean declarations checked:",total,flush=True)
    if args.mode in ['all','python']:
        for s in ["bands_test.py","exceptional_test.py","rect_test.py","jacobi_tests.py","finite_angles_test.py"]:
            print("FILE",sha(ROOT/s),s,flush=True)
            run(py+[ROOT/s])
        run(py+[ROOT/"check_progress.py"])
        run(py+[ROOT/"check_progress.py",'--gate'],want=2)
    print("Replay completed. A blocked publication gate is expected; no full theorem certified.")
if __name__=='__main__':main()
