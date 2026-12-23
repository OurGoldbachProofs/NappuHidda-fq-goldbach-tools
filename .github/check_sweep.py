"""Compare the six certificate tuples to exp141 Part A using exact fractions."""
from fractions import Fraction
from pathlib import Path
import re
import runpy

lab = Path("01-odd-q-compact-box-lab")
script, = (lab / "scripts").glob("exp141_*.py")
source, = (lab / "lean").glob("*GapSweepCert.lean")
rows = runpy.run_path(str(script))["run_partA"]()["rows_a"]
keys = ("n270_1s", "n270_2s", "n70_1s", "n70_2s", "n270_joint", "n70_joint")
expected = [(r["z_hb"], tuple(r[k] for k in keys)) for r in rows[:6]]
text = source.read_text(encoding="utf-8").split("theorem hb_270_cell_sweep_", 1)[1].split(":= by", 1)[0]
matches = re.findall(r"sweepHB270AtZ (\d+) (\d+) = \(([\d, ]+)\)", text)
actual = [(Fraction(int(n), int(d)), tuple(map(int, row.split(",")))) for n, d, row in matches]
if len(actual) != 6 or actual != expected:
    raise SystemExit(f"Lean {actual} differs from exp141 {expected}")
