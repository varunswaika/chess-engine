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
Partial trailing games and unpaired or same-colour rounds are skipped with a
warning on stderr."""
import math, re, sys
from collections import defaultdict

FAULT_TERMS = {"time forfeit", "illegal move", "abandoned", "stalled",
               "disconnect", "disconnected", "crash", "crashed",
               "rules infraction", "emergency"}
RESULTS = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}
TAG_RE = re.compile(r'^\[(\w+) "((?:[^"\\]|\\.)*)"\]')


def parse_pgn(path):
    """Return (complete games as tag dicts, skipped partial/malformed count)."""
    games = []
    skipped = 0
    try:
        fh = open(path, encoding="utf-8", errors="replace")
    except OSError:
        return games, 1
    tags = None
    moves = []

    def finish():
        nonlocal skipped
        if tags is None:
            return
        res = tags.get("Result")
        body = " ".join(moves).strip()
        if (res in RESULTS and body.endswith(res)
                and all(k in tags for k in ("White", "Black", "Round"))):
            games.append(tags)
        else:
            skipped += 1

    with fh:
        for raw in fh:
            line = raw.strip()
            m = TAG_RE.match(line)
            if m:
                key, val = m.groups()
                if key == "Event" and tags is not None:
                    finish()
                    tags = {}
                    moves = []
                if tags is None:
                    tags = {}
                tags[key] = val
            elif line and not line.startswith("%") and tags is not None:
                moves.append(line)
        finish()
    return games, skipped


def elo(p):
    return -400 * math.log10(1 / p - 1)


def main(argv):
    files = [a for a in argv if a.endswith(".pgn")]
    names = [a for a in argv if not a.endswith(".pgn")]
    name = names[0] if names else "engine"
    games = defaultdict(list)   # opponent -> [(round key, me_white, score, fault)]
    faults = defaultdict(int)
    partial = other = 0
    for f in files:
        blocks, sk = parse_pgn(f)
        partial += sk
        for t in blocks:
            white, black, res = t["White"], t["Black"], t["Result"]
            if name not in (white, black):
                continue
            opp = black if white == name else white
            if not opp.startswith("sf"):
                other += 1
                continue
            me_white = white == name
            s = RESULTS[res]
            if not me_white:
                s = 1 - s
            term = t.get("Termination", "").strip()
            fault = term.lower() in FAULT_TERMS
            if fault:
                loser = name if s == 0 else opp if s == 1 else "draw"
                faults[(opp, term, loser)] += 1
            games[opp].append(((f, t["Round"]), me_white, s, fault))

    levels = []   # (level, list of (pair score sum, fault flag, [s1, s2]))
    bad = 0
    for opp, entries in games.items():
        suffix = opp[2:]
        if not suffix.isdigit():
            continue
        by_round = defaultdict(list)
        for r, me_white, s, fault in entries:
            by_round[r].append((me_white, s, fault))
        pairs = []
        for v in by_round.values():
            if len(v) != 2 or v[0][0] == v[1][0]:
                bad += 1
                continue
            pairs.append((v[0][1] + v[1][1], v[0][2] or v[1][2],
                          [v[0][1], v[1][1]]))
        levels.append((int(suffix), pairs))
    levels.sort()

    def estimate(drop_faults):
        rows, wsum, wtot = [], 0.0, 0.0
        for level, pairs in levels:
            kept = [p for p in pairs if not (drop_faults and p[1])]
            n = len(kept)
            if n < 2:
                continue
            xs = [total / 2 for total, _, _ in kept]
            p = sum(xs) / n
            var = sum((x - p) ** 2 for x in xs) / (n - 1) / n
            se_p = math.sqrt(var)
            pc = min(max(p, 1e-3), 1 - 1e-3)
            d = elo(pc)
            se_elo = se_p * 400 / math.log(10) / (pc * (1 - pc))
            if se_elo <= 0:
                se_elo = 1e-6
            count = 2 * n
            total_score = sum(g for _, _, gs in kept for g in gs)
            w = sum(1 for _, _, gs in kept for g in gs if g == 1)
            l = sum(1 for _, _, gs in kept for g in gs if g == 0)
            rows.append((level, count, w, count - w - l, l,
                         total_score / count, d, se_elo))
            wsum += (level + d) / se_elo ** 2
            wtot += 1 / se_elo ** 2
        if wtot == 0:
            return [], float("nan"), float("nan")
        return rows, wsum / wtot, (1 / wtot) ** 0.5

    rows, rating, se = estimate(False)
    print(f"{'UCI_Elo':>7} {'games':>5}  {'+W =D -L':<14} {'score':>6} {'Elo diff ±95%':>16} {'implied':>7}")
    for level, count, w, dr, l, sc, d, se_l in rows:
        print(f"{level:>7} {count:>5}  +{w} ={dr} -{l:<5} {sc*100:5.1f}% {d:+7.0f} ±{1.96*se_l:4.0f}   {level+d:7.0f}")
    if partial or bad or other:
        print(f"warning: skipped {bad} invalid pairs, {partial} partial/malformed games, "
              f"{other} non-Stockfish games", file=sys.stderr)
    if not rows:
        print("\nno paired games")
        return 1
    print(f"\nRating {rating:.0f} ± {1.96*se:.0f} (95%), {sum(r[1] for r in rows)} games")
    for k, v in sorted(faults.items(), key=lambda kv: str(kv[0])):
        print("fault:", k, v)
    if faults:
        rows2, rating2, se2 = estimate(True)
        if rows2:
            print(f"Without pairs that had a fault: {rating2:.0f} ± {1.96*se2:.0f} (95%), "
                  f"{sum(r[1] for r in rows2)} games")
        else:
            print("Without pairs that had a fault: no paired games")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
