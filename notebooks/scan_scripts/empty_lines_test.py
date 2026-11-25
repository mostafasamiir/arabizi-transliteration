import csv, sys
sys.stdout.reconfigure(encoding="utf-8")
csv.field_size_limit(10**9)
STEP = 20
rows = fr_empty = eg_empty = 0
eq_raw = eq_nonempty = 0
extra_lines = []  # (franco nonempty lines - arabic nonempty lines) when unequal
with open(sys.argv[1], encoding="utf-8-sig", newline="") as f:
    r = csv.reader(f); next(r)
    for k, row in enumerate(r):
        if k % STEP or len(row) != 3: continue
        _, fr, eg = row
        rows += 1
        fl, el = fr.split("\n"), eg.split("\n")
        fe = any(not x.strip() for x in fl)
        ee = any(not x.strip() for x in el)
        fr_empty += fe; eg_empty += ee
        eq_raw += len(fl) == len(el)
        fn = [x for x in fl if x.strip()]
        en = [x for x in el if x.strip()]
        if len(fn) == len(en): eq_nonempty += 1
        else: extra_lines.append(len(fn) - len(en))
n = rows
print("sampled rows:", n)
print("franco rows with empty lines %:", round(100 * fr_empty / n, 2), "| arabic rows with empty lines %:", round(100 * eg_empty / n, 2))
print("equal line count, raw %:", round(100 * eq_raw / n, 2), "| ignoring empty lines %:", round(100 * eq_nonempty / n, 2))
from collections import Counter
c = Counter(extra_lines)
print("when still unequal, franco minus arabic non-empty lines (top):", c.most_common(8))
