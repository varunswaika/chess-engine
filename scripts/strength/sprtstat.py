#!/usr/bin/env python3
"""SPRT status from fastchess PGNs of "new" v "base" with -repeat (one file
per batch; games pair by file and round).
Pentanomial, logistic Elo bounds (default 0 5), alpha = beta = 0.05.
Reports the exact pentanomial generalized SPRT LLR (Fishtest LLR_logistic)
and the normal-approximation cross-check. Also counts faults by side/type
and the sensitivity analysis without faulted pairs.
  sprtstat.py GAMES.pgn [GAMES.pgn ...] [ELO0 ELO1] [--decide] [--json]
      [--alpha A] [--beta B] [--new-name NAME] [--base-name NAME]
With --decide the exit status is 10 when H1 is accepted, 20 for H0, else 0."""
import json, math, re, sys
from collections import defaultdict

FAULT_TERMS = {"time forfeit", "time_forfeit", "illegal move", "illegal_move",
               "abandoned", "stalled", "stall", "disconnect", "disconnected",
               "crash", "crashed", "rules infraction", "emergency"}
RESULTS = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}
TAG_RE = re.compile(r'^\[(\w+) "((?:[^"\\]|\\.)*)"\]')
FAULT_CATEGORIES = ("time_forfeit", "illegal_move", "crash", "stalled", "other")


def fault_category(term):
    t = term.strip().lower().replace("_", " ")
    if "time" in t and "forfeit" in t:
        return "time_forfeit"
    if "illegal" in t:
        return "illegal_move"
    if "stall" in t or "disconnect" in t:
        return "stalled"
    if "crash" in t:
        return "crash"
    return "other"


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


def elo_score(e):
    return 1 / (1 + 10 ** (-e / 400))


def bounds(alpha, beta):
    return math.log(beta / (1 - alpha)), math.log((1 - beta) / alpha)


def _regularized(penta):
    # Fishtest regularize(): a zero cell is replaced by epsilon = 1e-3.
    return [float(c) if c else 1e-3 for c in penta]


def _secular_root(weights, d):
    """Solve sum_i w_i d_i / (1 + x d_i) = 0 for support straddling zero."""
    dmin, dmax = min(d), max(d)
    if not (dmin < 0 < dmax):
        return 0.0
    lo, hi = -1.0 / dmax, -1.0 / dmin
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        f = sum(w * di / (1.0 + mid * di) for w, di in zip(weights, d))
        if f > 0:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-15 * (1.0 + abs(mid)):
            break
    return 0.5 * (lo + hi)


def _mle_expected(penta, s):
    cnt = _regularized(penta)
    n = sum(cnt)
    probs = [c / n for c in cnt]
    a = [i / 4.0 for i in range(5)]
    d = [ai - s for ai in a]
    x = _secular_root(probs, d)
    return [pi / (1.0 + x * di) for pi, di in zip(probs, d)]


def llr_exact_logistic(penta, elo0, elo1):
    """Exact pentanomial generalized LR: Fishtest LLRcalc.LLR_logistic."""
    cnt = _regularized(penta)
    n = sum(cnt)
    probs = [c / n for c in cnt]
    s0, s1 = elo_score(elo0), elo_score(elo1)
    p0 = _mle_expected(penta, s0)
    p1 = _mle_expected(penta, s1)
    return n * sum(pi * math.log(q1 / q0) for pi, q0, q1 in zip(probs, p0, p1))


def _pair_stats(pair_games, elo0, elo1):
    n = len(pair_games)
    if n == 0:
        return {
            "games": 0, "pairs": 0,
            "wdl": {"win": 0, "draw": 0, "loss": 0},
            "pentanomial": [0, 0, 0, 0, 0], "score": None,
            "elo_diff": None, "elo_se": None,
            "elo_ci95_low": None, "elo_ci95_high": None,
            "llr": None, "llr_exact": None, "llr_approx": None,
        }
    totals = [sum(gs) for gs in pair_games]
    penta = [sum(1 for x in totals if abs(x - k / 2) < 1e-9) for k in range(5)]
    mean = sum(totals) / n / 2
    var_pop = sum((x / 2 - mean) ** 2 for x in totals) / n
    var_sample = (sum((x / 2 - mean) ** 2 for x in totals) / (n - 1)
                  if n > 1 else 0.0)
    s0, s1 = elo_score(elo0), elo_score(elo1)
    if var_pop > 0:
        approx = (s1 - s0) * (2 * mean - s0 - s1) / (2 * var_pop / n)
    else:
        approx = None
    exact = llr_exact_logistic(penta, elo0, elo1)
    pc = min(max(mean, 1e-3), 1 - 1e-3)
    elo = -400 * math.log10(1 / pc - 1)
    se = (math.sqrt(var_sample / n) * 400 / math.log(10) / (pc * (1 - pc))
          if n > 1 else 0.0)
    wins = sum(1 for gs in pair_games for g in gs if g == 1.0)
    draws = sum(1 for gs in pair_games for g in gs if g == 0.5)
    losses = sum(1 for gs in pair_games for g in gs if g == 0.0)
    return {
        "games": 2 * n, "pairs": n,
        "wdl": {"win": wins, "draw": draws, "loss": losses},
        "pentanomial": penta, "score": mean,
        "elo_diff": elo, "elo_se": se,
        "elo_ci95_low": elo - 1.96 * se, "elo_ci95_high": elo + 1.96 * se,
        "llr": exact, "llr_exact": exact, "llr_approx": approx,
    }


def analyze(files, elo0=0.0, elo1=5.0, alpha=0.05, beta=0.05,
            new_name="new", base_name="base"):
    groups = defaultdict(list)
    faults = {"new": {c: 0 for c in FAULT_CATEGORIES},
              "base": {c: 0 for c in FAULT_CATEGORIES}}
    faults_raw = defaultdict(int)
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
            s = RESULTS[t["Result"]]
            if not new_white:
                s = 1 - s
            term = t.get("Termination", "").strip()
            fault = term.lower() in FAULT_TERMS
            if fault:
                side = "new" if s == 0 else "base"
                faults[side][fault_category(term)] += 1
                faults_raw[(term, side)] += 1
            groups[(f, t["Round"])].append((new_white, s, fault))

    pair_entries = []
    for v in groups.values():
        if len(v) != 2 or v[0][0] == v[1][0]:
            bad += 1
            continue
        pair_entries.append(([v[0][1], v[1][1]], v[0][2] or v[1][2]))
    pair_games = [gs for gs, _ in pair_entries]
    kept_games = [gs for gs, fault in pair_entries if not fault]
    fault_pairs = sum(1 for _, fault in pair_entries if fault)
    stats = _pair_stats(pair_games, elo0, elo1)
    without = _pair_stats(kept_games, elo0, elo1) if kept_games else None
    lo, hi = bounds(alpha, beta)
    exact = stats["llr_exact"]
    if exact is None:
        status = "continue"
    elif exact >= hi:
        status = "H1"
    elif exact <= lo:
        status = "H0"
    else:
        status = "continue"
    games = stats["games"]
    side_faults = {side: sum(v.values()) for side, v in faults.items()}
    fault_rate_exceeded = None
    if games > 0:
        fault_rate_exceeded = (
            side_faults["new"] / games > 0.02
            or side_faults["base"] / games > 0.02
            or fault_pairs / stats["pairs"] > 0.05)
    data = dict(stats)
    data.update({
        "status": status,
        "bounds": {"lower": lo, "upper": hi},
        "faults": faults,
        "faults_raw": [{"termination": term, "side": side, "count": cnt}
                       for (term, side), cnt in sorted(faults_raw.items())],
        "fault_pairs": fault_pairs,
        "without_fault_pairs": without,
        "elo_without_fault_pairs": without["elo_diff"] if without else None,
        "elo_without_fault_pairs_ci95": (
            [without["elo_ci95_low"], without["elo_ci95_high"]] if without else None),
        "fault_rate_exceeded": fault_rate_exceeded,
        "skipped": {"invalid_pairs": bad, "partial_games": partial,
                    "other_games": other},
        "pgn_files": list(files),
    })
    return data


def fmt_llr(x):
    if x is None:
        return "n/a"
    if isinstance(x, float) and math.isinf(x):
        return "+inf" if x > 0 else "-inf"
    return f"{x:+.2f}"


def fmt_num(x, spec):
    return "n/a" if x is None else format(x, spec)


def main(argv):
    files, nums = [], []
    decide = json_mode = False
    alpha = beta = 0.05
    new_name, base_name = "new", "base"
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--decide":
            decide = True
        elif a == "--json":
            json_mode = True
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

    data = analyze(files, elo0, elo1, alpha, beta, new_name, base_name)
    if json_mode:
        print(json.dumps(data, separators=(",", ":")))
    else:
        faults_text = ", ".join(
            f"{term} {side}={n}" for (term, side), n in
            sorted(((r["termination"], r["side"]), r["count"])
                   for r in data["faults_raw"])) or "none"
        print(f"games {data['games']}  pentanomial {data['pentanomial']}  "
              f"score {fmt_num(None if data['score'] is None else data['score'] * 100, '.2f')}%  "
              f"Elo {fmt_num(data['elo_diff'], '+.1f')} ± {fmt_num(None if data['elo_se'] is None else 1.96 * data['elo_se'], '.1f')}  "
              f"LLR {fmt_llr(data['llr_exact'])} exact, {fmt_llr(data['llr_approx'])} approx "
              f"({data['bounds']['lower']:.2f}, {data['bounds']['upper']:.2f})  "
              f"status {data['status']}  faults: {faults_text}")
        w = data["without_fault_pairs"]
        if w is None:
            print("without fault pairs: no pairs")
        else:
            print(f"without fault pairs: Elo {fmt_num(w['elo_diff'], '+.1f')} ± "
                  f"{fmt_num(1.96 * w['elo_se'], '.1f')} (95%), {w['games']} games, "
                  f"{w['pairs']} pairs")
        if data["fault_rate_exceeded"]:
            print("warning: fault_rate_exceeded", file=sys.stderr)
    sk = data["skipped"]
    if sk["invalid_pairs"] or sk["partial_games"] or sk["other_games"]:
        print(f"warning: skipped {sk['invalid_pairs']} invalid pairs, "
              f"{sk['partial_games']} partial/malformed games, "
              f"{sk['other_games']} games with other players", file=sys.stderr)
    if decide:
        return 10 if data["status"] == "H1" else 20 if data["status"] == "H0" else 0
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
