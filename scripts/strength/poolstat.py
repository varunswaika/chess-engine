#!/usr/bin/env python3
"""Scores from paired games of "engine" against a pool of opponents.

Games come in pairs (same opening, colours swapped). For each opponent the
score and its standard error come from the pentanomial distribution of pair
scores; the Elo difference is Elo(score), with its error by the delta method.
Prints a table per opponent and the overall score, then the overall score
again with every pair that had a loss on time, an illegal move or a crash
left out.

  poolstat.py GAMES.pgn [GAMES.pgn ...] [ENGINE]     (ENGINE defaults to "engine")

Games pair by file and round, so a run split into one file per batch works.
"""
import math, re, sys
from collections import defaultdict

def elo(p): return -400 * math.log10(1 / p - 1)

def score_stats(pairs):
    n = len(pairs)
    if n == 0: return float("nan"), float("nan")
    p = sum(pairs) / n
    if n < 2: return p, float("nan")
    var = sum((x - p) ** 2 for x in pairs) / (n - 1) / n
    return p, math.sqrt(var)

def elo_stats(pairs):
    p, se_p = score_stats(pairs)
    if math.isnan(p): return p, float("nan"), float("nan")
    pc = min(max(p, 1e-3), 1 - 1e-3)
    d = elo(pc)
    if abs(d) < 0.05: d = 0.0
    se = se_p * 400 / math.log(10) / (pc * (1 - pc)) if not math.isnan(se_p) else float("nan")
    return p, d, se

def pm(se):
    return f"±{1.96*se:4.1f}" if not math.isnan(se) else "±  n/a"

files = [a for a in sys.argv[1:] if a.endswith(".pgn")]
names = [a for a in sys.argv[1:] if not a.endswith(".pgn")]
name = names[0] if names else "engine"
games = defaultdict(list)   # opponent -> [(round, engine score, fault)]
faults = defaultdict(int)
blocks = [(f, b) for f in files
          for b in re.split(r"\n\n(?=\[Event)", open(f, encoding="utf-8", errors="replace").read())]
for f, block in blocks:
    t = dict(re.findall(r'^\[(\w+) "([^"]*)"\]', block, re.M))
    if "Result" not in t or t["Result"] == "*": continue
    white, black, res = t["White"], t["Black"], t["Result"]
    if name not in (white, black): continue
    me_white = white == name
    opp = black if me_white else white
    s = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}[res]
    if not me_white: s = 1 - s
    term = t.get("Termination", "")
    fault = term in ("time forfeit", "illegal move", "abandoned", "stalled")
    if fault:
        faults[(opp, term, name if s == 0 else opp)] += 1
    games[opp].append(((f, t.get("Round", "0")), s, fault))

def estimate(drop_faults):
  rows, all_pairs = [], []
  for opp in sorted(games):
    by_round = defaultdict(list)
    for r, s, f in games[opp]: by_round[r].append((s, f))
    kept = [v for v in by_round.values() if len(v) == 2 and not (drop_faults and any(f for _, f in v))]
    g = [s for v in kept for s, _ in v]
    pairs = [sum(s for s, _ in v) / 2 for v in kept]
    n = len(pairs)
    if n == 0: continue
    total = sum(g); count = len(g)
    p, d, se_l = elo_stats(pairs)
    w = sum(1 for s in g if s == 1); l = sum(1 for s in g if s == 0)
    rows.append((opp, count, w, count - w - l, l, total / count, d, se_l, n))
    all_pairs.extend(pairs)
  p, d, se = elo_stats(all_pairs)
  return rows, p, d, se, sum(r[1] for r in rows)

rows, p, d, se, count = estimate(False)
print(f"{'opponent':<14} {'games':>5}  {'+W =D -L':<14} {'score':>6} {'Elo diff ±95%':>16}")
for opp, n, w, dr, l, sc, d_opp, se_l, pairs in rows:
    print(f"{opp:<14} {n:>5}  +{w} ={dr} -{l:<5} {sc*100:5.1f}% {d_opp:+7.1f} {pm(se_l)}")
if math.isnan(d): print(f"\nOverall: {count} games")
else: print(f"\nOverall: {p*100:.1f}% in {count} games, Elo diff {d:+.1f} {pm(se)} (95%)")
for k, v in sorted(faults.items()): print("fault:", k, v)
if faults:
    rows, p, d, se, count = estimate(True)
    if math.isnan(d): print(f"Without pairs that had a fault: {count} games")
    else: print(f"Without pairs that had a fault: {p*100:.1f}% in {count} games, Elo diff {d:+.1f} {pm(se)} (95%)")
