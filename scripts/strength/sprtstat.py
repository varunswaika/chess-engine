#!/usr/bin/env python3
"""SPRT status from fastchess PGNs of "new" v "base" with -repeat (one file
per batch; games pair by file and round).
Pentanomial, logistic Elo bounds (default 0 5), alpha = beta = 0.05.
Also counts faults (losses on time etc.) by the side that suffered them.
  sprtstat.py GAMES.pgn [GAMES.pgn ...] [ELO0 ELO1] [--decide]
      [--alpha A] [--beta B] [--new-name NAME] [--base-name NAME]
With --decide the exit status is 10 when H1 is accepted, 20 for H0, else 0."""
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
        # A game is complete only if its movetext ends with the stated result.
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


def score_of(result):
    return RESULTS[result]


def elo_score(e):
    return 1 / (1 + 10 ** (-e / 400))


def bounds(alpha, beta):
    return math.log(beta / (1 - alpha)), math.log((1 - beta) / alpha)


def pentanomial_stats(pairs, elo0, elo1):
    n = len(pairs)
    penta = [sum(1 for x in pairs if abs(x - k / 2) < 1e-9) for k in range(5)]
    if n == 0:
        return penta, 0.0, 0.0, 0.0, 0.0
    mean = sum(pairs) / n / 2
    var = sum((x / 2 - mean) ** 2 for x in pairs) / n
    s0, s1 = elo_score(elo0), elo_score(elo1)
    if var > 0:
        llr = (s1 - s0) * (2 * mean - s0 - s1) / (2 * var / n)
    elif mean > 0.5:
        llr = float("inf")
    elif mean < 0.5:
        llr = -float("inf")
    else:
        llr = 0.0
    pc = min(max(mean, 1e-3), 1 - 1e-3)
    elo = -400 * math.log10(1 / pc - 1)
    se = (math.sqrt(var / n) * 400 / math.log(10) / (pc * (1 - pc))
          if var > 0 else 0.0)
    return penta, mean, elo, se, llr


def fmt_llr(x):
    if math.isinf(x):
        return "+inf" if x > 0 else "-inf"
    return f"{x:+.2f}"


def main(argv):
    files, nums = [], []
    decide = False
    alpha = beta = 0.05
    new_name, base_name = "new", "base"
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--decide":
            decide = True
        elif a in ("--alpha", "--beta", "--new-name", "--base-name"):
            if i + 1 >= len(argv):
                sys.exit(f"missing value for {a}")
            i += 1
            v = argv[i]
            if a == "--alpha": alpha = float(v)
            elif a == "--beta": beta = float(v)
            elif a == "--new-name": new_name = v
            else: base_name = v
        elif a.startswith(("--alpha=", "--beta=", "--new-name=", "--base-name=")):
            k, v = a.split("=", 1)
            if k == "--alpha": alpha = float(v)
            elif k == "--beta": beta = float(v)
            elif k == "--new-name": new_name = v
            else: base_name = v
        elif a.startswith("--"):
            sys.exit(f"unknown option: {a}")
        elif a.endswith(".pgn"):
            files.append(a)
        else:
            nums.append(a)
        i += 1
    if len(nums) >= 2:
        elo0, elo1 = float(nums[0]), float(nums[1])
    else:
        elo0, elo1 = 0.0, 5.0
    if not (0 < alpha < 1 and 0 < beta < 1):
        sys.exit("alpha and beta must be in (0, 1)")

    groups = defaultdict(list)
    faults = defaultdict(int)
    partial = bad = other = 0
    for f in files:
        games, sk = parse_pgn(f)
        partial += sk
        for t in games:
            white, black = t["White"], t["Black"]
            if white == new_name and black == base_name:
                new_white = True
            elif black == new_name and white == base_name:
                new_white = False
            else:
                other += 1
                continue
            s = score_of(t["Result"])
            if not new_white:
                s = 1 - s
            term = t.get("Termination", "").strip()
            if term.lower() in FAULT_TERMS:
                if s == 0: loser = new_name
                elif s == 1: loser = base_name
                else: loser = "draw"
                faults[(term, loser)] += 1
            groups[(f, t["Round"])].append((new_white, s))

    pairs = []
    for v in groups.values():
        if len(v) != 2 or v[0][0] == v[1][0]:
            bad += 1
            continue
        pairs.append(v[0][1] + v[1][1])

    penta, mean, elo, se, llr = pentanomial_stats(pairs, elo0, elo1)
    lo, hi = bounds(alpha, beta)
    status = "H1" if llr >= hi else "H0" if llr <= lo else "continue"
    faults_text = ", ".join(f"{term} {side}={n}" for (term, side), n in sorted(faults.items())) or "none"
    print(f"games {2 * len(pairs)}  pentanomial {penta}  score {mean * 100:.2f}%  "
          f"Elo {elo:+.1f} ± {1.96 * se:.1f}  LLR {fmt_llr(llr)} ({lo:.2f}, {hi:.2f})  "
          f"status {status}  faults: {faults_text}")
    if partial or bad or other:
        print(f"warning: skipped {bad} invalid pairs, {partial} partial/malformed games, "
              f"{other} games with other players", file=sys.stderr)
    if decide:
        return 10 if llr >= hi else 20 if llr <= lo else 0
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
