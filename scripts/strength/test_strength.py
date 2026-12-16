#!/usr/bin/env python3
"""Self-checks for sprtstat.py, rate.py and ledger.py on synthetic PGNs."""
import importlib.util
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
SPRTSTAT = os.path.join(HERE, "sprtstat.py")
RATE = os.path.join(HERE, "rate.py")
LEDGER = os.path.join(HERE, "ledger.py")


def load_ledger_module():
    spec = importlib.util.spec_from_file_location("ledger_under_test", LEDGER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def white_result(score):
    return {1.0: "1-0", 0.5: "1/2-1/2", 0.0: "0-1"}[score]


def game_block(white, black, result, rnd, term="normal", body=None):
    if body is None:
        body = f"1. e4 e5 {result}"
    return (f'[Event "Test"]\n[Round "{rnd}"]\n[White "{white}"]\n'
            f'[Black "{black}"]\n[Result "{result}"]\n'
            f'[Termination "{term}"]\n\n{body}')


def add_pair(blocks, rnd, pair_sum, new="new", base="base",
             term1="normal", term2="normal"):
    """Add a colour-swapped pair whose two new-side scores sum to pair_sum."""
    if pair_sum == 0:
        s1, s2 = 0.0, 0.0
    elif pair_sum == 0.5:
        s1, s2 = 0.0, 0.5
    elif pair_sum == 1:
        s1, s2 = 0.5, 0.5
    elif pair_sum == 1.5:
        s1, s2 = 0.5, 1.0
    elif pair_sum == 2:
        s1, s2 = 1.0, 1.0
    else:
        raise ValueError(pair_sum)
    blocks.append(game_block(new, base, white_result(s1), rnd, term1))
    blocks.append(game_block(base, new, white_result(1 - s2), rnd, term2))


def build_penta(blocks, counts, new="new", base="base"):
    rnd = 0
    for k, c in enumerate(counts):
        for _ in range(c):
            rnd += 1
            add_pair(blocks, rnd, k / 2, new=new, base=base)


def run(script, args):
    return subprocess.run([sys.executable, "-I", script, *args],
                          text=True, capture_output=True)


def write_pgn(tmp, name, blocks):
    path = os.path.join(tmp, name)
    with open(path, "w") as fh:
        fh.write("\n\n".join(blocks) + "\n")
    return path


class SprtstatTests(unittest.TestCase):
    def test_pentanomial_exact_and_approx_llr(self):
        # Fixture values computed with Fishtest LLRcalc.py (LLR_logistic,
        # LLR_alt2) for penta [5,10,40,30,15], elo bounds [0,5].
        counts = [5, 10, 40, 30, 15]
        blocks = []
        build_penta(blocks, counts)
        with tempfile.TemporaryDirectory() as tmp:
            p = write_pgn(tmp, "sprt.pgn", blocks)
            out = run(SPRTSTAT, [p, "--json"])
            out_text = run(SPRTSTAT, [p])
        self.assertEqual(out.returncode, 0, out.stderr)
        d = json.loads(out.stdout)
        self.assertEqual(d["games"], 200)
        self.assertEqual(d["pairs"], 100)
        self.assertEqual(d["pentanomial"], counts)
        self.assertEqual(d["wdl"], {"win": 60, "draw": 120, "loss": 20})
        self.assertAlmostEqual(d["llr_exact"], 0.8762380446136041, places=10)
        self.assertAlmostEqual(d["llr_approx"], 1.0671131853925746, places=10)
        self.assertAlmostEqual(d["llr"], d["llr_exact"])
        self.assertEqual(d["status"], "continue")
        self.assertEqual(d["fault_pairs"], 0)
        self.assertEqual(d["elo_without_fault_pairs"], d["elo_diff"])
        self.assertEqual(out_text.returncode, 0)
        self.assertIn("pentanomial [5, 10, 40, 30, 15]", out_text.stdout)
        self.assertIn("LLR +0.88 exact, +1.07 approx", out_text.stdout)
        self.assertIn("without fault pairs:", out_text.stdout)

    def test_exact_llr_regularized_zero_cells(self):
        # LLRcalc.py fixture: penta [0,0,10,0,0], bounds [0,5].
        blocks = []
        build_penta(blocks, [0, 0, 10, 0, 0])
        with tempfile.TemporaryDirectory() as tmp:
            p = write_pgn(tmp, "draws.pgn", blocks)
            out = run(SPRTSTAT, [p, "--json"])
        self.assertEqual(out.returncode, 0, out.stderr)
        d = json.loads(out.stdout)
        self.assertAlmostEqual(d["llr_exact"], -0.139427638815399, places=9)
        self.assertIsNone(d["llr_approx"])

    def test_decide_thresholds(self):
        # Exact LLR with Fishtest zero-cell regularization is about
        # +0.0143 per pair for a clean sweep, so 300 pairs cross +2.944.
        blocks = []
        build_penta(blocks, [0, 0, 0, 0, 300])
        with tempfile.TemporaryDirectory() as tmp:
            p = write_pgn(tmp, "win.pgn", blocks)
            out = run(SPRTSTAT, [p, "0", "5", "--decide", "--json"])
        self.assertEqual(out.returncode, 10, out.stderr)
        d = json.loads(out.stdout)
        self.assertEqual(d["status"], "H1")
        self.assertGreater(d["llr_exact"], 2.944)

        blocks = []
        build_penta(blocks, [300, 0, 0, 0, 0])
        with tempfile.TemporaryDirectory() as tmp:
            p = write_pgn(tmp, "lose.pgn", blocks)
            out = run(SPRTSTAT, [p, "0", "5", "--decide"])
        self.assertEqual(out.returncode, 20, out.stderr)
        self.assertIn("status H0", out.stdout)

    def test_faults_and_sensitivity(self):
        blocks = []
        rnd = 0
        for i in range(12):
            rnd += 1
            add_pair(blocks, rnd, 0,
                     term1="time forfeit" if i == 0 else "normal")
        with tempfile.TemporaryDirectory() as tmp:
            p = write_pgn(tmp, "faults.pgn", blocks)
            out = run(SPRTSTAT, [p, "--json"])
            text = run(SPRTSTAT, [p])
        d = json.loads(out.stdout)
        self.assertEqual(d["faults"]["new"]["time_forfeit"], 1)
        self.assertEqual(d["faults"]["base"]["time_forfeit"], 0)
        self.assertEqual(d["fault_pairs"], 1)
        self.assertEqual(d["without_fault_pairs"]["pairs"], 11)
        self.assertIsNotNone(d["elo_without_fault_pairs"])
        self.assertEqual(len(d["elo_without_fault_pairs_ci95"]), 2)
        self.assertIn("time forfeit new=1", text.stdout)
        self.assertIn("without fault pairs:", text.stdout)

    def test_pairing_and_partial(self):
        blocks = []
        rnd = 0
        for _ in range(3):
            rnd += 1
            add_pair(blocks, rnd, 1)
        # Round 4: same colour twice, not a swapped pair.
        blocks.append(game_block("new", "base", "1-0", 4))
        blocks.append(game_block("new", "base", "1-0", 4))
        # Round 5: three games in one round (duplicate/append).
        for _ in range(3):
            add_pair(blocks, 5, 1)
            blocks.pop()
        # Truncated game with Result tag but no movetext marker: skipped.
        blocks.append(game_block("new", "base", "1-0", 6, body="1. e4 e5"))
        # In-progress game with Result "*": skipped.
        blocks.append(game_block("new", "base", "*", 7))
        with tempfile.TemporaryDirectory() as tmp:
            p = write_pgn(tmp, "bad.pgn", blocks)
            out = run(SPRTSTAT, [p, "--json"])
        self.assertEqual(out.returncode, 0, out.stderr)
        d = json.loads(out.stdout)
        self.assertEqual(d["games"], 6)
        self.assertEqual(d["skipped"], {"invalid_pairs": 2, "partial_games": 2,
                                        "other_games": 0})
        self.assertIn("2 invalid pairs", out.stderr)
        self.assertIn("2 partial/malformed games", out.stderr)

    def test_custom_names(self):
        blocks = []
        build_penta(blocks, [0, 0, 0, 0, 300], new="cand", base="old")
        with tempfile.TemporaryDirectory() as tmp:
            p = write_pgn(tmp, "names.pgn", blocks)
            out = run(SPRTSTAT, [p, "--json", "--new-name", "cand",
                                 "--base-name", "old"])
        self.assertEqual(out.returncode, 0, out.stderr)
        d = json.loads(out.stdout)
        self.assertEqual(d["games"], 600)
        self.assertEqual(d["status"], "H1")


class RateTests(unittest.TestCase):
    def make_gauntlet(self, path, fault=False):
        blocks = []
        rnd = 0
        # 30 white-white pairs and 20 split-point pairs at 2700:
        # score 80/100 = 0.8.
        for _ in range(30):
            rnd += 1
            blocks.append(game_block("engine", "sf2700", "1-0", rnd))
            blocks.append(game_block("sf2700", "engine", "0-1", rnd))
        for _ in range(20):
            rnd += 1
            blocks.append(game_block("engine", "sf2700", "1/2-1/2", rnd))
            blocks.append(game_block("sf2700", "engine", "1/2-1/2", rnd))
        if fault:
            rnd += 1
            blocks.append(game_block("engine", "sf2700", "0-1", rnd,
                                     term="time forfeit"))
            blocks.append(game_block("sf2700", "engine", "1-0", rnd))
        # Invalid pair: two games with engine as white in one round.
        rnd += 1
        blocks.append(game_block("engine", "sf2700", "1-0", rnd))
        blocks.append(game_block("engine", "sf2700", "1-0", rnd))
        # Partial trailing game.
        blocks.append(game_block("engine", "sf2700", "1-0", rnd + 1,
                                 body="1. e4 e5"))
        with open(path, "w") as fh:
            fh.write("\n\n".join(blocks) + "\n")

    def test_rating_and_fault_pair(self):
        p = -400 * math.log10(1 / 0.8 - 1)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "g.pgn")
            self.make_gauntlet(path, fault=False)
            out = run(RATE, [path])
            self.assertEqual(out.returncode, 0, out.stderr)
            self.assertIn("100  +60 =40 -0", out.stdout)
            self.assertIn("100 games", out.stdout)
            self.assertIn("warning: skipped 1 invalid pairs", out.stderr)
            self.assertIn("1 partial/malformed games", out.stderr)
            m = re.search(r"Rating (-?\d+) ± (\d+)", out.stdout)
            self.assertIsNotNone(m, out.stdout)
            self.assertEqual(int(m.group(1)), round(2700 + p))
            xs = [1.0] * 30 + [0.5] * 20
            mean = sum(xs) / 50
            var = sum((x - mean) ** 2 for x in xs) / 49 / 50
            se = math.sqrt(var) * 400 / math.log(10) / (0.8 * 0.2)
            self.assertEqual(int(m.group(2)), round(1.96 * se))
            j = run(RATE, [path, "--json"])
            d = json.loads(j.stdout)
            self.assertEqual(d["games"], 100)
            self.assertEqual(d["pairs"], 50)
            self.assertEqual(d["wdl"], {"win": 60, "draw": 40, "loss": 0})
            self.assertEqual(len(d["level_results"]), 1)
            self.assertIsNone(d["slope"])
            self.assertIsNone(d["crossing_50"])
            self.assertEqual(d["skipped"]["invalid_pairs"], 1)

            self.make_gauntlet(path, fault=True)
            out2 = run(RATE, [path])
            self.assertEqual(out2.returncode, 0, out2.stderr)
            self.assertIn("('sf2700', 'time forfeit', 'engine') 1", out2.stdout)
            m2 = re.search(r"Without pairs that had a fault: (\d+) ± (\d+) .*?(\d+) games",
                           out2.stdout)
            self.assertIsNotNone(m2, out2.stdout)
            self.assertEqual(int(m2.group(1)), round(2700 + p))
            self.assertEqual(int(m2.group(3)), 100)
            j2 = run(RATE, [path, "--json"])
            d2 = json.loads(j2.stdout)
            self.assertEqual(d2["faults"]["new"]["time_forfeit"], 1)
            self.assertEqual(d2["fault_pairs"], 1)
            self.assertEqual(d2["without_fault_pairs"]["games"], 100)
            self.assertEqual(d2["elo_without_fault_pairs"],
                             d2["without_fault_pairs"]["elo_diff"])

    def test_slope_and_crossing(self):
        # Three levels with scores 0.70, 0.5667, 0.4333: slope near 1 and
        # 50% crossing near 2850 on the labelled scale.
        blocks = []
        rnd = 0
        for level, wins, total in ((2700, 49, 70), (2800, 34, 60),
                                   (2900, 26, 60)):
            for i in range(total):
                rnd += 1
                if i < wins:
                    blocks.append(game_block("engine", f"sf{level}", "1-0", rnd))
                    blocks.append(game_block(f"sf{level}", "engine", "0-1", rnd))
                else:
                    blocks.append(game_block("engine", f"sf{level}", "0-1", rnd))
                    blocks.append(game_block(f"sf{level}", "engine", "1-0", rnd))
        with tempfile.TemporaryDirectory() as tmp:
            path = write_pgn(tmp, "slope.pgn", blocks)
            out = run(RATE, [path, "--json"])
            text = run(RATE, [path])
        self.assertEqual(out.returncode, 0, out.stderr)
        d = json.loads(out.stdout)
        self.assertEqual(len(d["level_results"]), 3)
        self.assertIsNotNone(d["slope"])
        self.assertIsNotNone(d["crossing_50"])
        s = d["slope"]
        self.assertGreater(s["se"], 0)
        self.assertAlmostEqual(s["elo_per_level"], 1.0, delta=0.35)
        c = d["crossing_50"]
        self.assertAlmostEqual(c["elo"], 2850, delta=80)
        self.assertGreater(c["se"], 0)
        self.assertIn("slope diagnostic:", text.stdout)
        self.assertIn("50% crossing:", text.stdout)


class LedgerTests(unittest.TestCase):
    def test_sprt_ledger_schema_and_values(self):
        ledger = load_ledger_module()
        blocks = []
        build_penta(blocks, [5, 10, 40, 30, 15])
        # Turn one game into a time forfeit (the pair remains valid).
        blocks[0] = game_block("new", "base", "0-1", 1, term="time forfeit")
        with tempfile.TemporaryDirectory() as tmp:
            pgn = write_pgn(tmp, "sprt.pgn", blocks)
            book = os.path.join(tmp, "book.epd")
            with open(book, "w") as fh:
                fh.write("8/8/8/8/8/8/8/K6k w - - 0 1\n")
            out_path = os.path.join(tmp, "ledger.jsonl")
            args = [
                "record", "--out", out_path, "--protocol-kind", "sprt",
                "--experiment-id", "sprt-test-001", "--stage", "confirmatory",
                "--family-id", "fam-1", "--hypothesis-id", "H-test",
                "--date-start", "2026-12-16T00:00:00Z",
                "--date-end", "2026-12-16T01:00:00Z",
                "--git-commit", "a" * 40, "--git-dirty", "false",
                "--build-command", "cargo build --release",
                "--rustc-version", "rustc 1.90.0",
                "--binary-new", "/bin/true", "--binary-base", "/bin/false",
                "--base-commit", "b" * 40,
                "--new-name", "new", "--base-name", "base",
                "--engine-name", "new",
                "--options-new-json", '{"Hash":16,"Threads":1}',
                "--options-base-json", '{"Hash":16,"Threads":1}',
                "--tc", "5+0.05",
                "--adjudication-json",
                '{"resign_movecount":3,"resign_score":1000,"twosided":true,'
                '"draw_movenumber":40,"draw_movecount":8,"draw_score":10}',
                "--elo0", "0", "--elo1", "5", "--alpha", "0.05",
                "--beta", "0.05", "--cap-pairs", "2500",
                "--opening-book", book, "--seed", "20261205",
                "--batch-pairs", "48", "--concurrency", "12", "--nice", "19",
                "--min-mem-gb", "6", "--fastchess", "/bin/true",
                "--load-start", "21.5", "--load-end", "18.2",
                "--mem-min-gb", "7.25", "--wall-seconds", "3600",
                "--cpu-user-seconds", "1800", "--cpu-sys-seconds", "60",
                "--pgn", pgn, "--notes", "note", "--deviation", "",
                "--stopped-reason", "cap",
            ]
            res = run(LEDGER, args)
            self.assertEqual(res.returncode, 0, res.stderr)
            with open(out_path) as fh:
                lines = fh.read().splitlines()
            self.assertEqual(len(lines), 1)
            r = json.loads(lines[0])
        for key in ledger.REQUIRED_KEYS:
            self.assertIn(key, r)
        self.assertEqual(r["schema_version"], "chess-engine-ledger/v1")
        self.assertEqual(r["experiment_id"], "sprt-test-001")
        self.assertEqual(r["stage"], "confirmatory")
        self.assertEqual(r["family_id"], "fam-1")
        self.assertEqual(r["hypothesis_id"], "H-test")
        self.assertEqual(r["git_commit"], "a" * 40)
        self.assertIs(r["git_dirty"], False)
        self.assertEqual(r["base_commit"], "b" * 40)
        self.assertEqual(len(r["binary_sha256_new"]), 64)
        self.assertEqual(r["binary_sha256_base"], r["base_binary_sha256"])
        self.assertEqual(r["options_new"], {"Hash": 16, "Threads": 1})
        self.assertEqual(r["options_base"], {"Hash": 16, "Threads": 1})
        self.assertEqual(r["tc_base_s"], 5.0)
        self.assertEqual(r["tc_increment_s"], 0.05)
        self.assertEqual(r["protocol_kind"], "sprt")
        self.assertEqual(r["sprt"]["llr_impl"], "LLRcalc.LLR_logistic")
        self.assertEqual(r["sprt"]["cap_pairs"], 2500)
        self.assertEqual(r["opening_book"], "book.epd")
        self.assertEqual(len(r["opening_book_sha256"]), 64)
        self.assertEqual(r["opening_seed_base"], 20261205)
        self.assertEqual(r["batch_pairs"], 48)
        self.assertEqual(r["concurrency"], 12)
        self.assertEqual(r["nice"], 19)
        self.assertEqual(r["min_mem_gb"], 6.0)
        self.assertEqual(r["opponents"], [])
        self.assertEqual(r["games"], 200)
        self.assertEqual(r["pairs"], 100)
        self.assertEqual(r["pentanomial"], [5, 10, 40, 30, 15])
        self.assertAlmostEqual(r["llr"], 0.8762380446136041, places=10)
        self.assertAlmostEqual(r["llr_exact"], 0.8762380446136041, places=10)
        self.assertAlmostEqual(r["llr_approx"], 1.0671131853925746, places=10)
        self.assertEqual(r["stopped_reason"], "cap")
        self.assertEqual(r["fault_pairs"], 1)
        self.assertEqual(r["faults"]["new"]["time_forfeit"], 1)
        self.assertEqual(r["faults"]["base"]["time_forfeit"], 0)
        self.assertEqual(set(r["faults"]), {"new", "base"})
        self.assertIsNotNone(r["elo_without_fault_pairs"])
        self.assertEqual(len(r["elo_without_fault_pairs_ci95"]), 2)
        self.assertEqual(r["level_results"], [])
        self.assertEqual(r["load"]["loadavg_start_max"], 21.5)
        self.assertEqual(r["load"]["mem_available_min_gb"], 7.25)
        self.assertEqual(r["compute"]["wall_seconds"], 3600.0)
        self.assertAlmostEqual(r["compute"]["core_hours"], 1860 / 3600, places=3)
        self.assertEqual(r["pgn_files"], [pgn])
        self.assertEqual(len(r["pgn_sha256"]), 64)
        self.assertEqual(r["analysis_script"], "scripts/strength/sprtstat.py")
        self.assertEqual(len(r["analysis_script_sha256"]), 64)
        self.assertEqual(r["notes"], "note")
        self.assertEqual(r["deviation"], "")
        self.assertEqual(set(r["host"]), {"cpu_model", "nproc", "ram_gb", "kernel"})
        self.assertEqual(set(r["tools"]),
                         {"fastchess_version", "fastchess_sha256",
                          "stockfish_version", "stockfish_sha256",
                          "python_version"})
        self.assertIsNotNone(r["fault_rate_exceeded"])

    def test_rating_ledger_and_minimal_nulls(self):
        ledger = load_ledger_module()
        blocks = []
        rnd = 0
        for level, wins, total in ((2700, 49, 70), (2800, 34, 60)):
            for i in range(total):
                rnd += 1
                if i < wins:
                    blocks.append(game_block("engine", f"sf{level}", "1-0", rnd))
                    blocks.append(game_block(f"sf{level}", "engine", "0-1", rnd))
                else:
                    blocks.append(game_block("engine", f"sf{level}", "0-1", rnd))
                    blocks.append(game_block(f"sf{level}", "engine", "1-0", rnd))
        with tempfile.TemporaryDirectory() as tmp:
            pgn = write_pgn(tmp, "gauntlet.pgn", blocks)
            out_path = os.path.join(tmp, "ledger.jsonl")
            base_args = [
                "record", "--out", out_path, "--protocol-kind", "rating",
                "--experiment-id", "rating-test-001",
                "--git-commit", "c" * 40, "--git-dirty", "false",
                "--binary-new", "/bin/true", "--new-name", "engine",
                "--engine-name", "engine", "--stockfish", "/bin/true",
                "--fastchess", "/bin/true", "--levels", "2700 2800",
                "--tc", "10+0.1",
                "--adjudication-json",
                '{"resign_movecount":3,"resign_score":1000,"twosided":true,'
                '"draw_movenumber":40,"draw_movecount":8,"draw_score":10}',
                "--pgn", pgn,
            ]
            res = run(LEDGER, base_args)
            self.assertEqual(res.returncode, 0, res.stderr)
            with open(out_path) as fh:
                r = json.loads(fh.read().splitlines()[0])
        for key in ledger.REQUIRED_KEYS:
            self.assertIn(key, r)
        self.assertEqual(r["protocol_kind"], "rating")
        self.assertIsNone(r["sprt"])
        self.assertEqual(r["stopped_reason"], "fixed_complete")
        self.assertEqual(len(r["level_results"]), 2)
        self.assertEqual({row["uci_elo"] for row in r["level_results"]},
                         {2700, 2800})
        self.assertEqual([o["name"] for o in r["opponents"]],
                         ["sf2700", "sf2800"])
        self.assertEqual(len(r["opponents"][0]["binary_sha256"]), 64)
        self.assertIsNotNone(r["slope"])
        self.assertIsNotNone(r["crossing_50"])
        self.assertEqual(set(r["faults"]), {"new", "base"})

        # Missing fields are explicit null/empty, not absent keys.
        res2 = run(LEDGER, ["record", "--protocol-kind", "sprt"])
        self.assertEqual(res2.returncode, 0, res2.stderr)
        minimal = json.loads(res2.stdout)
        for key in ledger.REQUIRED_KEYS:
            self.assertIn(key, minimal)
        self.assertIsNone(minimal["experiment_id"])
        self.assertIsNone(minimal["games"])
        self.assertIsNone(minimal["llr"])
        self.assertEqual(minimal["level_results"], [])
        self.assertEqual(minimal["pgn_files"], [])
        self.assertEqual(minimal["notes"], "")
        self.assertEqual(minimal["deviation"], "")
        self.assertEqual(minimal["schema_version"], "chess-engine-ledger/v1")


if __name__ == "__main__":
    unittest.main()
