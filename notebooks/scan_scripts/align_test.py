import csv, sys, re
sys.stdout.reconfigure(encoding="utf-8")
csv.field_size_limit(10**9)
path = sys.argv[1]
STEP = 20
SENT = re.compile(r"(?<=[.!?؟])\s+")

def pct(v, ps=(10, 25, 50, 75, 90, 95, 99)):
    v = sorted(v); n = len(v)
    return {p: v[min(n - 1, int(p / 100 * n))] for p in ps} if v else {}

def pack(pairs, cap):
    """greedy pack aligned (fr, eg) pieces into chunks with franco <= cap"""
    out, cf, ce = [], [], []
    for f, e in pairs:
        if cf and len(" ".join(cf + [f])) > cap:
            out.append((" ".join(cf), " ".join(ce))); cf, ce = [], []
        cf.append(f); ce.append(e)
    if cf: out.append((" ".join(cf), " ".join(ce)))
    return out

rows = 0
tot_chars = 0
line_rows = 0
line_pairs = 0
sent_eq_lines = 0
caps = [128, 256, 384, 512]
kept = {c: 0 for c in caps}
chunks = {c: [] for c in caps}
ratio = []
line_len = []
sent_len = []
with open(path, encoding="utf-8-sig", newline="") as f:
    r = csv.reader(f); next(r)
    for k, row in enumerate(r):
        if k % STEP or len(row) != 3: continue
        _, fr, eg = row
        rows += 1
        tot_chars += len(fr)
        fl, el = fr.split("\n"), eg.split("\n")
        if len(fl) != len(el): continue
        line_rows += 1
        pieces = []
        for a, b in zip(fl, el):
            a, b = a.strip(), b.strip()
            if not a or not b: continue
            line_pairs += 1
            line_len.append(len(a))
            sa, sb = SENT.split(a), SENT.split(b)
            if len(sa) == len(sb):
                sent_eq_lines += 1
                pieces += list(zip(sa, sb))
                sent_len += [len(x) for x in sa]
            else:
                pieces.append((a, b))
        for c in caps:
            for cf, ce in pack(pieces, c):
                if len(cf) <= c:
                    kept[c] += len(cf); chunks[c].append(len(cf))
                    if c == 256 and len(cf) > 20: ratio.append(len(ce) / len(cf))

print("sampled rows:", rows, "| rows with equal line count %:", round(100 * line_rows / rows, 2))
print("aligned line pairs:", line_pairs, "| lines whose sentence counts also match %:", round(100 * sent_eq_lines / max(1, line_pairs), 2))
print("franco line length pct:", pct(line_len))
print("franco sentence length pct:", pct(sent_len))
for c in caps:
    print(f"cap {c}: chunks={len(chunks[c])} share of all franco chars usable={round(100 * kept[c] / tot_chars, 1)}% chunk len pct={pct(chunks[c])}")
print("arabic/franco length ratio (cap 256) pct:", {k: round(v, 2) for k, v in pct(ratio, (1, 5, 50, 95, 99)).items()})
