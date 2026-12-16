#!/usr/bin/env python3
"""Rating from a gauntlet PGN against Stockfish at fixed UCI_Elo levels.

Games come in pairs (same opening, colours swapped). For each level the score
and its standard error come from the pentanomial distribution of pair scores;
the implied rating is level + Elo(score), with its error by the delta method.
Levels are combined weighted by precision. Prints a table and the estimate,
then the estimate again with every pair that had a loss on time, an illegal
move or a crash left out. Also reports a logistic slope diagnostic with
cluster-robust SE by opening pair and the slope-free 50% crossing.

  rate.py GAMES.pgn [GAMES.pgn ...] [NAME] [--json]   (NAME defaults to "engine")

Games pair by file and round, so a run split into one file per batch works.
Partial trailing games and unpaired or same-colour rounds are skipped with a
warning on stderr."""
import json, math, re, sys
from collections import defaultdict

FAULT_TERMS = {"time forfeit", "time_forfeit", "illegal move", "illegal_move",
               "abandoned", "stalled", "stall", "disconnect", "disconnected",
               "crash", "crashed", "rules infraction", "emergency"}
RESULTS = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}
TAG_RE = re.compile(r'^\[(\w+) "((?:[^"\\]|\\.)*)"\]')
FAULT_CATEGORIES = ("time_forfeit", "illegal_move", "crash", "stalled", "other")
K = math.log(10) / 400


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


def elo(p):
    return -400 * math.log10(1 / p - 1)


def _sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def _logistic_slope(obs):
    """Fractional logistic regression of pair score on labelled level.
    obs: [(level, pair_mean, opening_key)]. Cluster-robust SE by opening key.
    Returns (slope_dict, crossing_dict) or (None, None)."""
    if len(obs) < 4 or len({o[0] for o in obs}) < 2:
        return None, None
    center = sum(o[0] for o in obs) / len(obs)
    X = [(1.0, o[0] - center) for o in obs]
    y = [o[1] for o in obs]
    pbar = min(max(sum(y) / len(y), 1e-4), 1 - 1e-4)
    beta = [math.log(pbar / (1 - pbar)), 0.0]
    scale_x = max(1.0, max(abs(x1) for _, x1 in X))
    converged = False
    for _ in range(100):
        mu = [_sigmoid(beta[0] + beta[1] * x1) for _, x1 in X]
        ll = sum(yi * math.log(max(mi, 1e-300))
                 + (1 - yi) * math.log(max(1 - mi, 1e-300))
                 for yi, mi in zip(y, mu))
        g0 = sum(yi - mi for yi, mi in zip(y, mu))
        g1 = sum((yi - mi) * x1 for yi, (_, x1), mi in zip(y, X, mu))
        w = [max(mi * (1 - mi), 1e-9) for mi in mu]
        h00 = sum(w)
        h01 = sum(wi * x1 for wi, (_, x1) in zip(w, X))
        h11 = sum(wi * x1 * x1 for wi, (_, x1) in zip(w, X))
        det = h00 * h11 - h01 * h01
        if det <= 1e-18 or not math.isfinite(det):
            return None, None
        d0 = (h11 * g0 - h01 * g1) / det
        d1 = (-h01 * g0 + h00 * g1) / det
        step = 1.0
        accepted = False
        change = 0.0
        for _ in range(30):
            nb = [beta[0] + step * d0, beta[1] + step * d1]
            nmu = [_sigmoid(nb[0] + nb[1] * x1) for _, x1 in X]
            nll = sum(yi * math.log(max(mi, 1e-300))
                      + (1 - yi) * math.log(max(1 - mi, 1e-300))
                      for yi, mi in zip(y, nmu))
            if nll >= ll - 1e-12:
                change = max(abs(step * d0), abs(step * d1) * scale_x)
                beta = nb
                accepted = True
                break
            step *= 0.5
        if not accepted:
            break
        if change < 1e-10:
            converged = True
            break
    if not converged or not all(math.isfinite(b) for b in beta):
        return None, None
    mu = [_sigmoid(beta[0] + beta[1] * x1) for _, x1 in X]
    w = [max(mi * (1 - mi), 1e-9) for mi in mu]
    h00 = sum(w)
    h01 = sum(wi * x1 for wi, (_, x1) in zip(w, X))
    h11 = sum(wi * x1 * x1 for wi, (_, x1) in zip(w, X))
    det = h00 * h11 - h01 * h01
    if det <= 1e-18 or not math.isfinite(det):
        return None, None
    ia, ib, id_ = h11 / det, -h01 / det, h00 / det
    clusters = defaultdict(lambda: [0.0, 0.0])
    for (yi, mi), (_, x1), o in zip(zip(y, mu), X, obs):
        s = clusters[o[2]]
        s[0] += yi - mi
        s[1] += (yi - mi) * x1
    m00 = m01 = m11 = 0.0
    for s0, s1 in clusters.values():
        m00 += s0 * s0
        m01 += s0 * s1
        m11 += s1 * s1
    g = len(clusters)
    corr = g / (g - 1) if g > 1 else 1.0
    c00 = (ia * ia * m00 + 2 * ia * ib * m01 + ib * ib * m11) * corr
    c01 = (ia * ib * m00 + (ia * id_ + ib * ib) * m01 + ib * id_ * m11) * corr
    c11 = (ib * ib * m00 + 2 * ib * id_ * m01 + id_ * id_ * m11) * corr
    if c11 <= 0 or not all(math.isfinite(v) for v in (c00, c01, c11)):
        return None, None
    se_b = math.sqrt(c11)
    slope_elo = -beta[1] / K
    se_slope = se_b / K
    if se_slope <= 0 or not math.isfinite(se_slope):
        return None, None
    z = (slope_elo - 1.0) / se_slope
    pval = math.erfc(abs(z) / math.sqrt(2))
    slope = {
        "elo_per_level": slope_elo,
        "se": se_slope,
        "ci95_low": slope_elo - 1.96 * se_slope,
        "ci95_high": slope_elo + 1.96 * se_slope,
        "z_vs_1": z,
        "p_vs_1": pval,
        "pairs": len(obs),
        "clusters": g,
    }
    crossing = None
    if abs(beta[1]) > 1e-12:
        cross = center - beta[0] / beta[1]
        ga = -1.0 / beta[1]
        gb = beta[0] / (beta[1] * beta[1])
        var_cross = ga * ga * c00 + 2 * ga * gb * c01 + gb * gb * c11
        if var_cross >= 0 and math.isfinite(var_cross):
            se_cross = math.sqrt(var_cross)
            crossing = {
                "elo": cross,
                "se": se_cross,
                "ci95_low": cross - 1.96 * se_cross,
                "ci95_high": cross + 1.96 * se_cross,
            }
    return slope, crossing


def analyze(files, name="engine"):
    games = defaultdict(list)   # opponent -> [(round key, me_white, score, fault)]
    faults = {"new": {c: 0 for c in FAULT_CATEGORIES},
              "base": {c: 0 for c in FAULT_CATEGORIES}}
    faults_detail = defaultdict(int)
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
                side = "new" if s == 0 else "base"
                faults[side][fault_category(term)] += 1
                loser = name if s == 0 else opp
                faults_detail[(opp, term, loser)] += 1
            games[opp].append(((f, t["Round"]), me_white, s, fault))

    levels_map = {}
    bad = 0
    for opp, entries in games.items():
        suffix = opp[2:]
        if not suffix.isdigit():
            continue
        by_round = defaultdict(list)
        for r, me_white, s, fault in entries:
            by_round[r].append((me_white, s, fault))
        pairs = []
        for r, v in by_round.items():
            if len(v) != 2 or v[0][0] == v[1][0]:
                bad += 1
                continue
            pairs.append({"opening": r, "total": v[0][1] + v[1][1],
                          "games": [v[0][1], v[1][1]],
                          "fault": v[0][2] or v[1][2]})
        levels_map[int(suffix)] = (opp, pairs)
    levels = sorted(levels_map)

    def estimate(drop_faults):
        rows, wsum, wtot = [], 0.0, 0.0
        for level in levels:
            opp, pairs = levels_map[level]
            kept = [p for p in pairs if not (drop_faults and p["fault"])]
            n = len(kept)
            if n < 2:
                continue
            xs = [p["total"] / 2 for p in kept]
            p = sum(xs) / n
            var = sum((x - p) ** 2 for x in xs) / (n - 1) / n
            se_p = math.sqrt(var)
            pc = min(max(p, 1e-3), 1 - 1e-3)
            d = elo(pc)
            se_elo = se_p * 400 / math.log(10) / (pc * (1 - pc))
            if se_elo <= 0:
                se_elo = 1e-6
            count = 2 * n
            total_score = sum(g for p in kept for g in p["games"])
            wins = sum(1 for p in kept for g in p["games"] if g == 1.0)
            draws = sum(1 for p in kept for g in p["games"] if g == 0.5)
            losses = count - wins - draws
            totals = [p["total"] for p in kept]
            penta = [sum(1 for x in totals if abs(x - k / 2) < 1e-9)
                     for k in range(5)]
            row = {
                "uci_elo": level, "opponent": opp,
                "games": count, "pairs": n,
                "wdl": {"win": wins, "draw": draws, "loss": losses},
                "pentanomial": penta,
                "score": p, "elo_diff": d, "elo_se": se_elo,
                "elo_ci95_low": d - 1.96 * se_elo,
                "elo_ci95_high": d + 1.96 * se_elo,
                "implied_rating": level + d,
                "implied_rating_ci95_low": level + d - 1.96 * se_elo,
                "implied_rating_ci95_high": level + d + 1.96 * se_elo,
                "fault_pairs": sum(1 for p in kept if p["fault"]),
            }
            rows.append(row)
            wsum += row["implied_rating"] / se_elo ** 2
            wtot += 1 / se_elo ** 2
        if wtot == 0:
            return [], None, None
        rating = wsum / wtot
        se = (1 / wtot) ** 0.5
        return rows, rating, se

    rows, rating, se = estimate(False)
    rows2, rating2, se2 = estimate(True)

    # Aggregate primary results across levels.
    games_total = sum(r["games"] for r in rows)
    pairs_total = sum(r["pairs"] for r in rows)
    wdl_total = {
        k: sum(r["wdl"][k] for r in rows) for k in ("win", "draw", "loss")
    }
    penta_total = [
        sum(r["pentanomial"][i] for r in rows) for i in range(5)
    ]
    score_total = (
        sum(r["score"] * r["games"] for r in rows) / games_total
        if games_total else None
    )
    fault_pairs_total = sum(
        1 for _, pairs in levels_map.values() for p in pairs if p["fault"]
    )
    fault_rate_exceeded = None
    if games_total > 0:
        side_faults = {s: sum(v.values()) for s, v in faults.items()}
        fault_rate_exceeded = (
            side_faults["new"] / games_total > 0.02
            or side_faults["base"] / games_total > 0.02
            or fault_pairs_total / pairs_total > 0.05
            if pairs_total else False)
    obs = [(level, p["total"] / 2, p["opening"])
           for level in levels
           for p in levels_map[level][1]]
    slope, crossing = _logistic_slope(obs)
    without = None
    if rows2:
        g2 = sum(r["games"] for r in rows2)
        p2 = sum(r["pairs"] for r in rows2)
        wdl2 = {k: sum(r["wdl"][k] for r in rows2)
                for k in ("win", "draw", "loss")}
        penta2 = [sum(r["pentanomial"][i] for r in rows2) for i in range(5)]
        sc2 = sum(r["score"] * r["games"] for r in rows2) / g2 if g2 else None
        without = {
            "games": g2, "pairs": p2, "wdl": wdl2,
            "pentanomial": penta2, "score": sc2,
            "elo_diff": rating2, "elo_se": se2,
            "elo_ci95_low": rating2 - 1.96 * se2,
            "elo_ci95_high": rating2 + 1.96 * se2,
            "level_results": rows2,
        }
    data = {
        "games": games_total, "pairs": pairs_total,
        "wdl": wdl_total, "pentanomial": penta_total, "score": score_total,
        "elo_diff": rating, "elo_se": se,
        "elo_ci95_low": rating - 1.96 * se if rating is not None else None,
        "elo_ci95_high": rating + 1.96 * se if rating is not None else None,
        "rating": rating,
        "rating_ci95": ([rating - 1.96 * se, rating + 1.96 * se]
                        if rating is not None else None),
        "level_results": rows,
        "slope": slope,
        "crossing_50": crossing,
        "faults": faults,
        "faults_detail": [
            {"opponent": opp, "termination": term, "loser": loser, "count": cnt}
            for (opp, term, loser), cnt in sorted(faults_detail.items(),
                                                  key=lambda kv: str(kv[0]))
        ],
        "fault_pairs": fault_pairs_total,
        "without_fault_pairs": without,
        "elo_without_fault_pairs": rating2 if rows2 else None,
        "elo_without_fault_pairs_ci95": (
            [rating2 - 1.96 * se2, rating2 + 1.96 * se2] if rows2 else None),
        "fault_rate_exceeded": fault_rate_exceeded,
        "skipped": {"invalid_pairs": bad, "partial_games": partial,
                    "other_games": other},
        "pgn_files": list(files),
    }
    return data


def main(argv):
    json_mode = "--json" in argv
    args = [a for a in argv if not a.startswith("--")]
    files = [a for a in args if a.endswith(".pgn")]
    names = [a for a in args if not a.endswith(".pgn")]
    name = names[0] if names else "engine"
    data = analyze(files, name)
    if json_mode:
        print(json.dumps(data, separators=(",", ":")))
        sk = data["skipped"]
        if sk["invalid_pairs"] or sk["partial_games"] or sk["other_games"]:
            print(f"warning: skipped {sk['invalid_pairs']} invalid pairs, "
                  f"{sk['partial_games']} partial/malformed games, "
                  f"{sk['other_games']} non-Stockfish games", file=sys.stderr)
        return 0
    print(f"{'UCI_Elo':>7} {'games':>5}  {'+W =D -L':<14} {'score':>6} {'Elo diff ±95%':>16} {'implied':>7}")
    for r in data["level_results"]:
        w, dr, l = r["wdl"]["win"], r["wdl"]["draw"], r["wdl"]["loss"]
        print(f"{r['uci_elo']:>7} {r['games']:>5}  +{w} ={dr} -{l:<5} {r['score']*100:5.1f}% "
              f"{r['elo_diff']:+7.0f} ±{1.96*r['elo_se']:4.0f}   {r['implied_rating']:7.0f}")
    sk = data["skipped"]
    if sk["invalid_pairs"] or sk["partial_games"] or sk["other_games"]:
        print(f"warning: skipped {sk['invalid_pairs']} invalid pairs, "
              f"{sk['partial_games']} partial/malformed games, "
              f"{sk['other_games']} non-Stockfish games", file=sys.stderr)
    if not data["level_results"]:
        print("\nno paired games")
        return 1
    rating, se = data["rating"], data["elo_se"]
    print(f"\nRating {rating:.0f} ± {1.96*se:.0f} (95%), {data['games']} games")
    for d in data["faults_detail"]:
        print("fault:", (d["opponent"], d["termination"], d["loser"]), d["count"])
    if data["faults_detail"]:
        w = data["without_fault_pairs"]
        if w:
            print(f"Without pairs that had a fault: {w['elo_diff']:.0f} ± "
                  f"{1.96*w['elo_se']:.0f} (95%), {w['games']} games")
        else:
            print("Without pairs that had a fault: no paired games")
    if data["slope"]:
        s = data["slope"]
        print(f"slope diagnostic: {s['elo_per_level']:.2f} ± {s['se']:.2f} Elo/Elo "
              f"(z vs 1 = {s['z_vs_1']:+.2f}, p = {s['p_vs_1']:.3f})")
    else:
        print("slope diagnostic: n/a")
    if data["crossing_50"]:
        c = data["crossing_50"]
        print(f"50% crossing: {c['elo']:.0f} ± {1.96*c['se']:.0f} (95%)")
    else:
        print("50% crossing: n/a")
    if data["fault_rate_exceeded"]:
        print("warning: fault_rate_exceeded", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
