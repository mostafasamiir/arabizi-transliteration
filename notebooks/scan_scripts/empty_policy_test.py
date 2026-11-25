import csv, sys
sys.stdout.reconfigure(encoding="utf-8")
csv.field_size_limit(10**9)
STEP = 20
rows = 0
cost_keep = cost_drop = cost_collapse = 0  # approx newline edits per policy
ref_chars = 0
both = only_fr = only_eg = 0
with open(sys.argv[1], encoding="utf-8-sig", newline="") as f:
    r = csv.reader(f); next(r)
    for k, row in enumerate(r):
        if k % STEP or len(row) != 3: continue
        _, fr, eg = row
        rows += 1
        ref_chars += len(eg)
        fe = sum(1 for x in fr.split("\n") if not x.strip())
        ee = sum(1 for x in eg.split("\n") if not x.strip())
        both += fe > 0 and ee > 0
        only_fr += fe > 0 and ee == 0
        only_eg += fe == 0 and ee > 0
        cost_keep += abs(fe - ee)      # copy Franco's empty lines
        cost_drop += ee                # output no empty lines
print("sampled rows:", rows)
print("rows: empty lines on both sides:", both, "| only Franco:", only_fr, "| only Arabic:", only_eg)
print("approx extra CER from empty-line policy -> keep:", round(cost_keep / ref_chars, 5), "| drop:", round(cost_drop / ref_chars, 5))
