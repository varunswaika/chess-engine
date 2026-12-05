#!/usr/bin/env python3
"""Rating from a gauntlet PGN against Stockfish at fixed UCI_Elo levels.

Games come in pairs (same opening, colours swapped). For each level the score
and its standard error come from the pentanomial distribution of pair scores;
the implied rating is level + Elo(score), with its error by the delta method.
Levels are combined weighted by precision. Prints a table and the estimate,
then the estimate again with every pair that had a loss on time, an illegal
move or a crash left out.

  rate.py GAMES.pgn [GAMES.pgn ...] [NAME]     (NAME defaults to "engine")

Games pair by file and round, so a run split into one file per batch works.
"""
import math, re, sys
from collections import defaultdict

def elo(p): return -400 * math.log10(1 / p - 1)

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
    if not (black if white == name else white).startswith("sf"): continue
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
  rows, wsum, wtot = [], 0.0, 0.0
  for opp in sorted(games, key=lambda o: int(o[2:])):
    level = int(opp[2:])
    by_round = defaultdict(list)
    for r, s, f in games[opp]: by_round[r].append((s, f))
    kept = [v for v in by_round.values() if len(v) == 2 and not (drop_faults and any(f for _, f in v))]
    g = [(None, s) for v in kept for s, _ in v]
    pairs = [sum(s for s, _ in v) / 2 for v in kept]
    n = len(pairs)
    total = sum(s for _, s in g); count = len(g)
    p = sum(pairs) / n
    var = sum((x - p) ** 2 for x in pairs) / (n - 1) / n
    se_p = math.sqrt(var)
    pc = min(max(p, 1e-3), 1 - 1e-3)
    d = elo(pc)
    se_elo = se_p * 400 / math.log(10) / (pc * (1 - pc))
    w = sum(1 for _, s in g if s == 1); l = sum(1 for _, s in g if s == 0)
    rows.append((level, count, w, count - w - l, l, total / count, d, se_elo))
    wsum += (level + d) / se_elo ** 2; wtot += 1 / se_elo ** 2
  return rows, wsum / wtot, (1 / wtot) ** 0.5

rows, rating, se = estimate(False)
print(f"{'UCI_Elo':>7} {'games':>5}  {'+W =D -L':<14} {'score':>6} {'Elo diff ±95%':>16} {'implied':>7}")
for level, count, w, dr, l, sc, d, se_l in rows:
    print(f"{level:>7} {count:>5}  +{w} ={dr} -{l:<5} {sc*100:5.1f}% {d:+7.0f} ±{1.96*se_l:4.0f}   {level+d:7.0f}")
print(f"\nRating {rating:.0f} ± {1.96*se:.0f} (95%), {sum(r[1] for r in rows)} games")
for k, v in faults.items(): print("fault:", k, v)
if faults:
    rows, rating, se = estimate(True)
    print(f"Without pairs that had a fault: {rating:.0f} ± {1.96*se:.0f} (95%), {sum(r[1] for r in rows)} games")
