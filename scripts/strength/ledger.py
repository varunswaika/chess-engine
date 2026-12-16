#!/usr/bin/env python3
"""Append one experiment-ledger JSON record (chess-engine-ledger/v1) to a
JSONL file, computing results from fastchess PGNs with sprtstat.py/rate.py.

  ledger.py record --out paper/ledger.jsonl --protocol-kind sprt \
      --pgn out/games-0000.pgn [--pgn ...] [options]

All schema keys are always written; missing values are null or empty.
Without --out the JSON record is printed to stdout."""
import argparse, hashlib, importlib.util, json, math, os, platform, re
import subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(HERE))
SCHEMA_VERSION = "chess-engine-ledger/v1"
FAULT_CATEGORIES = ("time_forfeit", "illegal_move", "crash", "stalled", "other")

REQUIRED_KEYS = [
    "schema_version", "experiment_id", "date_start", "date_end", "stage",
    "family_id", "hypothesis_id", "git_commit", "git_dirty", "build_command",
    "rustc_version", "binary_sha256_new", "binary_sha256_base", "base_commit",
    "base_binary_sha256", "engine_name", "options_new", "options_base",
    "tc_base_s", "tc_increment_s", "adjudication", "protocol_kind", "sprt",
    "opening_book", "opening_book_sha256", "opening_seed_base", "batch_pairs",
    "concurrency", "nice", "min_mem_gb", "opponents", "games", "pairs", "wdl",
    "pentanomial", "score", "elo_diff", "elo_ci95_low", "elo_ci95_high",
    "llr", "stopped_reason", "faults", "fault_pairs",
    "elo_without_fault_pairs", "elo_without_fault_pairs_ci95",
    "level_results", "host", "tools", "load", "compute", "pgn_files",
    "pgn_sha256", "analysis_script", "analysis_script_sha256", "notes",
    "deviation",
]


def sha256_file(path):
    if not path:
        return None
    try:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def sha256_pgns(files):
    if not files:
        return None
    h = hashlib.sha256()
    for path in sorted(files):
        fh = sha256_file(path)
        h.update(os.path.basename(path).encode("utf-8", "replace"))
        h.update(b"\0")
        h.update((fh or "missing").encode("ascii"))
        h.update(b"\n")
    return h.hexdigest()


def load_module(modname, filename):
    spec = importlib.util.spec_from_file_location(modname,
                                                  os.path.join(HERE, filename))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def parse_tc(tc):
    if not tc:
        return None, None
    s = tc.split("/")[-1]
    if "+" in s:
        a, b = s.split("+", 1)
    else:
        a, b = s, "0"
    try:
        return float(a), float(b)
    except ValueError:
        return None, None


def parse_levels(text):
    if not text:
        return []
    out = []
    for tok in str(text).replace(",", " ").split():
        try:
            out.append(int(tok))
        except ValueError:
            pass
    return out


def parse_options(kv_list, json_text):
    opts = {}
    if json_text is not None and json_text != "":
        parsed = json.loads(json_text)
        if not isinstance(parsed, dict):
            raise ValueError("options JSON must be an object")
        opts.update(parsed)
    for item in kv_list or []:
        if "=" not in item:
            raise ValueError(f"option must be KEY=VALUE: {item}")
        k, v = item.split("=", 1)
        try:
            val = json.loads(v)
        except json.JSONDecodeError:
            val = v
        opts[k] = val
    if json_text is None and not kv_list:
        return None
    return opts


def host_info():
    cpu = None
    try:
        with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if line.lower().startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    ram_gb = None
    try:
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    ram_gb = round(int(line.split()[1]) / (1024 * 1024), 1)
                    break
    except (OSError, ValueError):
        pass
    return {
        "cpu_model": cpu,
        "nproc": os.cpu_count(),
        "ram_gb": ram_gb,
        "kernel": f"{platform.system()} {platform.release()}",
    }


def _run_text(cmd, timeout=10):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return p.stdout + p.stderr
    except (OSError, subprocess.SubprocessError):
        return ""


def fastchess_version(path):
    if not path:
        return None
    out = _run_text([path, "-version"], timeout=5).strip()
    if not out:
        return None
    m = re.search(r"(\d+\.\d+\.\d+(?:-[A-Za-z0-9]+)?)", out)
    ver = m.group(1) if m else out.splitlines()[0].strip()
    if "alpha" in out.lower() and not ver.endswith("-alpha"):
        ver += "-alpha"
    return ver


def stockfish_version(path):
    if not path:
        return None
    try:
        p = subprocess.run([path], input="uci\nquit\n", capture_output=True,
                           text=True, timeout=5)
        out = p.stdout
    except (OSError, subprocess.SubprocessError):
        return None
    for line in out.splitlines():
        if line.startswith("id name "):
            return line[len("id name "):].strip()
    return None


def git_info(repo, override_commit=None, override_dirty=None):
    commit = override_commit
    dirty = override_dirty
    if commit is None:
        out = _run_text(["git", "-C", repo, "rev-parse", "HEAD"], timeout=5).strip()
        commit = out if out and not out.startswith("fatal") else None
    if dirty is None:
        try:
            p = subprocess.run(["git", "-C", repo, "status", "--porcelain"],
                               capture_output=True, text=True, timeout=5)
            dirty = bool(p.stdout.strip()) if p.returncode == 0 else None
        except (OSError, subprocess.SubprocessError):
            dirty = None
    return commit, dirty


def sanitize(obj):
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize(v) for v in obj]
    return obj


def build_record(args):
    protocol_kind = args.protocol_kind
    brand = protocol_kind in ("rating", "pool")
    new_name = args.new_name or ("engine" if brand else "new")
    base_name = args.base_name or "base"
    engine_name = args.engine_name or new_name
    files = list(args.pgn or [])
    repo = args.repo or REPO_ROOT
    commit, dirty = git_info(repo, args.git_commit, args.git_dirty)
    fastchess_path = args.fastchess or os.path.join(
        os.environ.get("CHESS_TOOLS",
                       os.path.join(os.environ.get("XDG_CACHE_HOME",
                                                   os.path.join(os.path.expanduser("~"),
                                                                ".cache")),
                                    "chess-engine", "tools")),
        "fastchess")
    stockfish_path = args.stockfish
    fc_ver = fastchess_version(fastchess_path)
    fc_sha = sha256_file(fastchess_path)
    sf_ver = stockfish_version(stockfish_path) if stockfish_path else None
    sf_sha = sha256_file(stockfish_path)
    analysis = None
    analysis_rel = ("scripts/strength/rate.py" if brand
                    else "scripts/strength/sprtstat.py")
    if files:
        try:
            if brand:
                mod = load_module("strength_rate", "rate.py")
                analysis = mod.analyze(files, new_name)
            else:
                mod = load_module("strength_sprtstat", "sprtstat.py")
                analysis = mod.analyze(
                    files, args.elo0, args.elo1, args.alpha, args.beta,
                    new_name, base_name)
        except Exception as exc:  # keep record with null results on bad PGN
            analysis = None
            print(f"ledger: analysis failed: {exc}", file=sys.stderr)

    options_new = parse_options(args.option_new, args.options_new_json)
    options_base = parse_options(args.option_base, args.options_base_json)
    tc_base, tc_inc = parse_tc(args.tc)
    if args.tc_base_s is not None:
        tc_base = args.tc_base_s
    if args.tc_increment_s is not None:
        tc_inc = args.tc_increment_s
    adjudication = json.loads(args.adjudication_json) if args.adjudication_json else None
    sprt = None
    if protocol_kind in ("sprt", "fixed"):
        sprt = {
            "elo0": args.elo0, "elo1": args.elo1,
            "alpha": args.alpha, "beta": args.beta,
            "elo_model": "logistic",
            "llr_impl": "LLRcalc.LLR_logistic",
            "llr_approx_impl": "normal_approximation",
            "cap_pairs": args.cap_pairs,
        }
    book = args.opening_book
    book_name = args.opening_book_name or (os.path.basename(book) if book else None)
    book_sha = args.opening_book_sha256 or sha256_file(book)
    levels = parse_levels(args.levels)
    if args.opponents_json is not None:
        opponents = json.loads(args.opponents_json)
    elif brand and levels:
        opponents = [{"name": f"sf{lv}", "version": sf_ver,
                      "binary_sha256": sf_sha} for lv in levels]
    else:
        opponents = []

    new_hash = args.binary_sha256_new or sha256_file(args.binary_new)
    base_hash = (args.binary_sha256_base or args.base_binary_sha256
                 or sha256_file(args.binary_base))
    if analysis is not None:
        games = analysis.get("games")
        pairs = analysis.get("pairs")
        wdl = analysis.get("wdl")
        pentanomial = analysis.get("pentanomial")
        score = analysis.get("score")
        elo_diff = analysis.get("elo_diff")
        elo_low = analysis.get("elo_ci95_low")
        elo_high = analysis.get("elo_ci95_high")
        llr = analysis.get("llr_exact", analysis.get("llr"))
        llr_approx = analysis.get("llr_approx")
        faults = analysis.get("faults")
        fault_pairs = analysis.get("fault_pairs")
        elo_wf = analysis.get("elo_without_fault_pairs")
        elo_wf_ci = analysis.get("elo_without_fault_pairs_ci95")
        level_results = analysis.get("level_results", [])
        fault_rate_exceeded = analysis.get("fault_rate_exceeded")
        slope = analysis.get("slope")
        crossing = analysis.get("crossing_50")
    else:
        games = pairs = wdl = pentanomial = score = None
        elo_diff = elo_low = elo_high = llr = llr_approx = None
        faults = fault_pairs = elo_wf = elo_wf_ci = None
        level_results = []
        fault_rate_exceeded = slope = crossing = None

    stopped = args.stopped_reason
    if stopped is None and analysis is not None:
        if brand:
            stopped = "fixed_complete" if games else None
        else:
            status = analysis.get("status")
            if status == "H1":
                stopped = "h1"
            elif status == "H0":
                stopped = "h0"
            elif args.cap_pairs and pairs is not None and pairs >= args.cap_pairs:
                stopped = "cap"

    load = {
        "loadavg_start_max": args.load_start,
        "loadavg_end_max": args.load_end,
        "mem_available_min_gb": args.mem_min_gb,
        "bench_nps_before": args.bench_nps_before,
        "bench_nps_after": args.bench_nps_after,
    }
    cpu_u, cpu_s = args.cpu_user_seconds, args.cpu_sys_seconds
    core_hours = None
    if cpu_u is not None and cpu_s is not None:
        core_hours = round((cpu_u + cpu_s) / 3600.0, 4)
    pgn_bytes = sum(os.path.getsize(p) for p in files if os.path.isfile(p))
    compute = {
        "wall_seconds": args.wall_seconds,
        "cpu_user_seconds": cpu_u,
        "cpu_sys_seconds": cpu_s,
        "core_hours": core_hours,
        "gpu_hours": args.gpu_hours if args.gpu_hours is not None else 0.0,
        "peak_mem_mb": args.peak_mem_mb,
        "storage_gb": round(pgn_bytes / (1024 ** 3), 6) if files else None,
    }
    analysis_script = args.analysis_script or analysis_rel
    script_path = (analysis_script if os.path.isabs(analysis_script)
                   else os.path.join(repo, analysis_script))
    record = {
        "schema_version": SCHEMA_VERSION,
        "experiment_id": args.experiment_id or None,
        "date_start": args.date_start or None,
        "date_end": args.date_end or None,
        "stage": args.stage,
        "family_id": args.family_id or None,
        "hypothesis_id": args.hypothesis_id or None,
        "git_commit": commit,
        "git_dirty": dirty,
        "build_command": args.build_command or None,
        "rustc_version": args.rustc_version or None,
        "binary_sha256_new": new_hash,
        "binary_sha256_base": base_hash,
        "base_commit": args.base_commit or None,
        "base_binary_sha256": base_hash,
        "engine_name": engine_name,
        "options_new": options_new,
        "options_base": options_base,
        "tc_base_s": tc_base,
        "tc_increment_s": tc_inc,
        "adjudication": adjudication,
        "protocol_kind": protocol_kind,
        "sprt": sprt,
        "opening_book": book_name,
        "opening_book_sha256": book_sha,
        "opening_seed_base": args.seed,
        "batch_pairs": args.batch_pairs,
        "concurrency": args.concurrency,
        "nice": args.nice,
        "min_mem_gb": args.min_mem_gb,
        "opponents": opponents,
        "games": games,
        "pairs": pairs,
        "wdl": wdl,
        "pentanomial": pentanomial,
        "score": score,
        "elo_diff": elo_diff,
        "elo_ci95_low": elo_low,
        "elo_ci95_high": elo_high,
        "llr": llr,
        "stopped_reason": stopped,
        "faults": faults,
        "fault_pairs": fault_pairs,
        "elo_without_fault_pairs": elo_wf,
        "elo_without_fault_pairs_ci95": elo_wf_ci,
        "level_results": level_results,
        "host": host_info(),
        "tools": {
            "fastchess_version": fc_ver,
            "fastchess_sha256": fc_sha,
            "stockfish_version": sf_ver,
            "stockfish_sha256": sf_sha,
            "python_version": platform.python_version(),
        },
        "load": load,
        "compute": compute,
        "pgn_files": files,
        "pgn_sha256": sha256_pgns(files),
        "analysis_script": analysis_script,
        "analysis_script_sha256": sha256_file(script_path),
        "notes": args.notes or "",
        "deviation": args.deviation or "",
        # Extra fields from the current protocol analysis.
        "llr_exact": analysis.get("llr_exact") if analysis else None,
        "llr_approx": llr_approx,
        "fault_rate_exceeded": fault_rate_exceeded,
        "slope": slope,
        "crossing_50": crossing,
    }
    return sanitize(record)


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", help="JSONL file to append; stdout if omitted")
    p.add_argument("--pgn", action="append", default=[])
    p.add_argument("--protocol-kind", default="sprt",
                   choices=["sprt", "fixed", "rating", "pool", "datagen",
                            "train", "bench"])
    p.add_argument("--experiment-id")
    p.add_argument("--date-start")
    p.add_argument("--date-end")
    p.add_argument("--stage", choices=["pilot", "exploratory", "confirmatory"])
    p.add_argument("--family-id")
    p.add_argument("--hypothesis-id")
    p.add_argument("--repo", default=REPO_ROOT)
    p.add_argument("--git-commit")
    p.add_argument("--git-dirty", choices=["true", "false"])
    p.add_argument("--build-command")
    p.add_argument("--rustc-version")
    p.add_argument("--binary-new")
    p.add_argument("--binary-base")
    p.add_argument("--binary-sha256-new")
    p.add_argument("--binary-sha256-base")
    p.add_argument("--base-binary-sha256")
    p.add_argument("--base-commit")
    p.add_argument("--new-name")
    p.add_argument("--base-name")
    p.add_argument("--engine-name")
    p.add_argument("--option-new", action="append", default=[])
    p.add_argument("--option-base", action="append", default=[])
    p.add_argument("--options-new-json")
    p.add_argument("--options-base-json")
    p.add_argument("--tc")
    p.add_argument("--tc-base-s", type=float)
    p.add_argument("--tc-increment-s", type=float)
    p.add_argument("--adjudication-json")
    p.add_argument("--elo0", type=float, default=0.0)
    p.add_argument("--elo1", type=float, default=5.0)
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--beta", type=float, default=0.05)
    p.add_argument("--cap-pairs", type=int, default=2500)
    p.add_argument("--opening-book")
    p.add_argument("--opening-book-name")
    p.add_argument("--opening-book-sha256")
    p.add_argument("--seed", type=int)
    p.add_argument("--batch-pairs", type=int)
    p.add_argument("--concurrency", type=int)
    p.add_argument("--nice", type=int)
    p.add_argument("--min-mem-gb", type=float)
    p.add_argument("--levels")
    p.add_argument("--stockfish")
    p.add_argument("--fastchess")
    p.add_argument("--opponents-json")
    p.add_argument("--load-start", type=float)
    p.add_argument("--load-end", type=float)
    p.add_argument("--mem-min-gb", type=float)
    p.add_argument("--bench-nps-before", type=float)
    p.add_argument("--bench-nps-after", type=float)
    p.add_argument("--wall-seconds", type=float)
    p.add_argument("--cpu-user-seconds", type=float)
    p.add_argument("--cpu-sys-seconds", type=float)
    p.add_argument("--gpu-hours", type=float)
    p.add_argument("--peak-mem-mb", type=float)
    p.add_argument("--stopped-reason",
                   choices=["h1", "h0", "cap", "fixed_complete", "fault_abort"])
    p.add_argument("--analysis-script")
    p.add_argument("--notes", default="")
    p.add_argument("--deviation", default="")
    return p


def main(argv):
    if argv and argv[0] == "record":
        argv = argv[1:]
    args = build_parser().parse_args(argv)
    if args.git_dirty is not None:
        args.git_dirty = args.git_dirty == "true"
    record = build_record(args)
    missing = [k for k in REQUIRED_KEYS if k not in record]
    if missing:
        sys.exit(f"ledger: missing keys: {missing}")
    line = json.dumps(record, separators=(",", ":"), allow_nan=False)
    if args.out:
        parent = os.path.dirname(os.path.abspath(args.out))
        os.makedirs(parent, exist_ok=True)
        with open(args.out, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    else:
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
