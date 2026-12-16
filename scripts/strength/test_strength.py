#!/usr/bin/env python3
"""Self-checks for sprtstat.py and rate.py on synthetic fastchess-style PGNs."""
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


def run(script, args):
    return subprocess.run([sys.executable, "-I", script, *args],
                          text=True, capture_output=True)


class SprtstatTests(unittest.TestCase):
    def write(self, tmp, name, blocks):
        path = os.path.join(tmp, name)
        with open(path, "w") as fh:
            fh.write("\n\n".join(blocks) + "\n")
        return path

    def test_pentanomial_llr(self):
        counts = [5, 10, 40, 30, 15]
        blocks = []
        rnd = 0
        for k, c in enumerate(counts):
            for _ in range(c):
                rnd += 1
                add_pair(blocks, rnd, k / 2)
        with tempfile.TemporaryDirectory() as tmp:
            p = self.write(tmp, "sprt.pgn", blocks)
            out = run(SPRTSTAT, [p])
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn(f"pentanomial {counts}", out.stdout)
        self.assertIn("games 200", out.stdout)
        n = sum(counts)
        pairs = [k / 2 for k, c in enumerate(counts) for _ in range(c)]
        mean = sum(pairs) / n / 2
        var = sum((x / 2 - mean) ** 2 for x in pairs) / n
        s0 = 1 / (1 + 10 ** (0 / 400))
        s1 = 1 / (1 + 10 ** (-5 / 400))
        llr = (s1 - s0) * (2 * mean - s0 - s1) / (2 * var / n)
        m = re.search(r"LLR ([+-][0-9.]+)", out.stdout)
        self.assertIsNotNone(m)
        self.assertAlmostEqual(float(m.group(1)), llr, places=2)
        self.assertIn("status continue", out.stdout)

    def test_decide_and_faults(self):
        blocks, rnd = [], 0
        for _ in range(12):
            rnd += 1
            add_pair(blocks, rnd, 2)
        with tempfile.TemporaryDirectory() as tmp:
            p = self.write(tmp, "win.pgn", blocks)
            out = run(SPRTSTAT, [p, "0", "5", "--decide"])
        self.assertEqual(out.returncode, 10, out.stderr)
        self.assertIn("status H1", out.stdout)

        blocks, rnd = [], 0
        for i in range(12):
            rnd += 1
            add_pair(blocks, rnd, 0, term1="time forfeit" if i == 0 else "normal")
        with tempfile.TemporaryDirectory() as tmp:
            p = self.write(tmp, "lose.pgn", blocks)
            out = run(SPRTSTAT, [p, "0", "5", "--decide"])
        self.assertEqual(out.returncode, 20, out.stderr)
        self.assertIn("status H0", out.stdout)
        self.assertIn("time forfeit new=1", out.stdout)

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
            p = self.write(tmp, "bad.pgn", blocks)
            out = run(SPRTSTAT, [p])
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("games 6", out.stdout)
        self.assertIn("2 invalid pairs", out.stderr)
        self.assertIn("2 partial/malformed games", out.stderr)

    def test_custom_names(self):
        blocks, rnd = [], 0
        for _ in range(50):
            rnd += 1
            add_pair(blocks, rnd, 2, new="cand", base="old")
        with tempfile.TemporaryDirectory() as tmp:
            p = self.write(tmp, "names.pgn", blocks)
            out = run(SPRTSTAT, [p, "--new-name", "cand", "--base-name", "old"])
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("games 100", out.stdout)
        self.assertIn("status H1", out.stdout)


class RateTests(unittest.TestCase):
    def make_gauntlet(self, path, fault=False):
        blocks = []
        rnd = 0
        # 30 white-white pairs and 20 split-point (two draws) pairs at 2700:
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
            # Standard error from the sample variance of pair scores.
            xs = [1.0] * 30 + [0.5] * 20
            mean = sum(xs) / 50
            var = sum((x - mean) ** 2 for x in xs) / 49 / 50
            se = math.sqrt(var) * 400 / math.log(10) / (0.8 * 0.2)
            self.assertEqual(int(m.group(2)), round(1.96 * se))

            self.make_gauntlet(path, fault=True)
            out2 = run(RATE, [path])
            self.assertEqual(out2.returncode, 0, out2.stderr)
            self.assertIn("('sf2700', 'time forfeit', 'engine') 1", out2.stdout)
            m2 = re.search(r"Without pairs that had a fault: (\d+) ± (\d+) .*?(\d+) games",
                           out2.stdout)
            self.assertIsNotNone(m2, out2.stdout)
            self.assertEqual(int(m2.group(1)), round(2700 + p))
            self.assertEqual(int(m2.group(3)), 100)


if __name__ == "__main__":
    unittest.main()
