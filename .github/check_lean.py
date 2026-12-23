"""Compile every tracked Lean source, separating the five open statements."""
from pathlib import Path
import re
import subprocess
import sys

OPEN = "03-z-mobius-ap-anatomical-l2/Lean/Statements.lean"
CORE = "01-odd-q-compact-box-lab/lean/"
ALLOWED = {"propext", "Classical.choice", "Quot.sound"}


def group(path):
    if path.endswith("OddQP3WallHBSemiprimeAndGapSweepCert.lean"):
        return "sweep"
    return "core" if path.startswith(CORE) else "mathlib"


files = subprocess.check_output(["git", "ls-files", "-z", "*.lean"]).decode().split("\0")[:-1]
selected = [p for p in files if group(p) == sys.argv[1]]
if not selected or OPEN not in files:
    sys.exit("Missing Lean inputs")
failed = []
for path in selected:
    print(f"Checking {path}", flush=True)
    result = subprocess.run(["lean", path], stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, encoding="utf-8")
    log = result.stdout
    print(log, flush=True)
    audits = re.findall(r"depends on axioms:\s*\[([^\]]*)\]", log)
    unexpected = {a.strip() for row in audits for a in row.split(",")} - ALLOWED
    expected = len(re.findall(r"(?m)^#print axioms\b", Path(path).read_text(encoding="utf-8")))
    actual = len(audits) + log.count("does not depend on any axioms")
    if (result.returncode or unexpected or actual != expected
            or log.count("declaration uses `sorry`") != (5 if path == OPEN else 0)):
        print(f"exit={result.returncode}, audits={actual}/{expected}, unexpected={unexpected}")
        failed.append(path)
if failed:
    sys.exit("Failed: " + ", ".join(failed))
