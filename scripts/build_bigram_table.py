"""Build phishoff/bigrams.json: letter-pair log-probabilities from an English word list (independent of any
training/test domains, so the 'naturalness' features cannot leak labels).

  python scripts/build_bigram_table.py PATH/TO/archive.zip [--member words.txt]   (or a plain .txt word list)
"""
import argparse, io, json, math, os, zipfile
from collections import Counter

ALPHA = "^$0abcdefghijklmnopqrstuvwxyz"     # ^ start, $ end, 0 = any digit

ap = argparse.ArgumentParser()
ap.add_argument("source"); ap.add_argument("--member", default="words.txt")
ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phishoff", "bigrams.json"))
a = ap.parse_args()

if a.source.endswith(".zip"):
    z = zipfile.ZipFile(a.source)
    name = next(n for n in z.namelist() if os.path.basename(n) == a.member)
    lines = io.TextIOWrapper(z.open(name), encoding="utf-8", errors="replace")
else:
    lines = open(a.source, encoding="utf-8", errors="replace")

pairs, n_words = Counter(), 0
for w in lines:
    w = "".join("0" if c.isdigit() else c for c in w.strip().lower() if c.isalnum() and c.isascii())
    if len(w) < 2:
        continue
    n_words += 1
    s = "^" + w + "$"
    pairs.update(s[i:i + 2] for i in range(len(s) - 1))

table = {}
for x in ALPHA:
    total = sum(pairs[x + y] for y in ALPHA) + len(ALPHA)          # add-one smoothing
    for y in ALPHA:
        table[x + y] = round(math.log2((pairs[x + y] + 1) / total), 4)
with open(a.out, "w") as f:
    json.dump({"source_words": n_words, "alphabet": ALPHA, "logp": table}, f)
print(f"wrote {a.out} from {n_words:,} words ({len(table)} pairs)")
