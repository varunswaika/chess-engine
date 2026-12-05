#!/usr/bin/env python3
"""SPRT status from fastchess PGNs of "new" v "base" with -repeat (one file
per batch; games pair by file and round).
Pentanomial, logistic Elo bounds (default 0 5), alpha = beta = 0.05.
Also counts faults (losses on time etc.) by the side that suffered them.
  sprtstat.py GAMES.pgn [GAMES.pgn ...] [ELO0 ELO1] [--decide]
With --decide the exit status is 10 when H1 is accepted, 20 for H0, else 0."""
import math, re, sys
from collections import defaultdict
files = [a for a in sys.argv[1:] if a.endswith(".pgn")]
nums = [a for a in sys.argv[1:] if not a.startswith("--") and not a.endswith(".pgn")]
elo0, elo1 = (float(nums[0]), float(nums[1])) if len(nums) > 1 else (0.0, 5.0)
rounds = defaultdict(list); faults = defaultdict(int)
blocks = [(f, b) for f in files
          for b in re.split(r"\n\n(?=\[Event)", open(f, encoding="utf-8", errors="replace").read())]
for f, block in blocks:
    t = dict(re.findall(r'^\[(\w+) "([^"]*)"\]', block, re.M))
    if t.get("Result", "*") == "*": continue
    s = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}[t["Result"]]
    if t["White"] != "new": s = 1 - s
    if t.get("Termination") in ("time forfeit", "illegal move", "abandoned", "stalled"):
        faults[(t["Termination"], "new" if s == 0 else "base")] += 1
    rounds[(f, t["Round"])].append(s)
pairs = [sum(v) for v in rounds.values() if len(v) == 2]
n = len(pairs); penta = [pairs.count(k / 2) for k in range(5)]
mean = sum(pairs) / n / 2
var = sum((x / 2 - mean) ** 2 for x in pairs) / n
sc = lambda e: 1 / (1 + 10 ** (-e / 400))
s0, s1 = sc(elo0), sc(elo1)
llr = (s1 - s0) * (2 * mean - s0 - s1) / (2 * var / n) if var > 0 else 0.0
bound = math.log((1 - 0.05) / 0.05)
e = -400 * math.log10(1 / mean - 1)
se = math.sqrt(var / n) * 400 / math.log(10) / (mean * (1 - mean))
print(f"games {2*n}  pentanomial {penta}  score {mean*100:.2f}%  Elo {e:+.1f} ± {1.96*se:.1f}  "
      f"LLR {llr:+.2f} ({-bound:.2f}, {bound:.2f})  faults {dict(faults)}")
if "--decide" in sys.argv:
    sys.exit(10 if llr >= bound else 20 if llr <= -bound else 0)
