import csv, sys, re
from collections import Counter
sys.stdout.reconfigure(encoding="utf-8")
csv.field_size_limit(10**9)
STEP = 20
rows = 0
eg_chars = 0
ch = Counter()
words = Counter()
apos = Counter()
TANWEEN = "ًٌٍ"
OTHER_TASH = "َُِّْ"
with open(sys.argv[1], encoding="utf-8-sig", newline="") as f:
    r = csv.reader(f); next(r)
    for k, row in enumerate(r):
        if k % STEP or len(row) != 3: continue
        _, fr, eg = row
        rows += 1
        eg_chars += len(eg)
        for c in eg:
            if c in "أإآاىيةه" or c in TANWEEN or c in OTHER_TASH:
                ch[c] += 1
        for w in ("في", "فى", "اللي", "اللى", "علي", "على", "إن", "ان", "أن", "إيه", "ايه"):
            pass
        for w in re.findall(r"[ء-ي]+", eg):
            if w in ("في", "فى", "اللي", "اللى", "علي", "على", "إن", "ان", "أن", "إيه", "ايه", "أنا", "انا"):
                words[w] += 1
        for c in "'’‘`´":
            apos[c] += fr.count(c)

def share(c):
    return f"{ch[c]:>9} ({100 * ch[c] / eg_chars:.3f}% of target chars)"

print("sampled rows:", rows, "| target chars:", eg_chars)
for c, name in [("أ", "alef hamza above"), ("إ", "alef hamza below"), ("آ", "alef madda"), ("ا", "bare alef"), ("ى", "alef maqsura"), ("ي", "yaa"), ("ة", "taa marbuta")]:
    print(f"{name:18} {c}: {share(c)}")
norm_floor = (ch["أ"] + ch["إ"] + ch["آ"] + ch["ى"]) / eg_chars
print(f"CER floor if output is normalized (every أ إ آ ى in the reference becomes an error): {norm_floor:.4f}")
print("tanween:", sum(ch[c] for c in TANWEEN), "| other diacritics:", sum(ch[c] for c in OTHER_TASH))
print("word variants:", dict(words))
print("apostrophes in franco:", dict(apos))
