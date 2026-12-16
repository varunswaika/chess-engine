# Strength tool notes

Facts behind `scripts/strength/`. Quotes and limits from the sources listed below.

## Stockfish 19 UCI_Elo

- Installed binary reports `option name UCI_Elo type spin default 1320 min 1320 max 3190`.
  `UCI_LimitStrength true` with `UCI_Elo` 1320..3190 is the only supported weakened range.
- Source: `Option(Search::Skill::LowestElo, LowestElo, HighestElo)`, `LowestElo = 1320`,
  `HighestElo = 3190` (`src/engine.cpp`, `src/search.h` at `sf_19`).
- Out-of-range values are ignored, not clamped (`src/ucioption.cpp`: `value_in_range` fails,
  current value stays). Since the default is 1320, `UCI_Elo=3200` silently plays at 1320.
  `gauntlet.sh` rejects levels outside 1320..3190.
- 3190 maps to fractional skill level about 18.38 (`src/search.cpp`, `struct Skill`), not
  full strength (20). Test near the top with `LEVELS="3000 3100 3190"`. To test 3200
  strength, use another engine around 3200, full-strength Stockfish with time odds, or a
  handicap; do not pass `UCI_Elo=3200`.
- At skill < 20 Stockfish picks among multi-PV lines with a `static PRNG(now())`; fixed
  opening seeds do not make its moves deterministic.

## SPRT and pairing

- Games are paired by opening with colours swapped; pair outcomes are pentanomial
  (0, 0.5, 1, 1.5, 2 game points). Games in a pair correlate strongly, so scoring games
  independently underestimates the error. `sprtstat.py` and `rate.py` pair by file and
  `Round` tag, require two games with opposite colours, and skip invalid rounds with a
  warning.
- `sprtstat.py` computes the exact pentanomial generalized SPRT LLR matching Fishtest
  `LLRcalc.LLR_logistic`: for each hypothesis score `s0, s1`, solve the secular equation
  for the constrained multinomial MLE (zero cells regularized to 1e-3 as in Fishtest) and
  take the log-likelihood ratio. The normal approximation
  `LLR = (s1 - s0)(2p - s0 - s1) / (2 Var(pair)/N)` (`LLR_alt2`) is reported alongside as
  a cross-check. Bounds are `log(beta/(1-alpha))` and `log((1-beta)/alpha)`; alpha =
  beta = 0.05 gives ±2.94. `--decide` uses the exact LLR; `--json` emits all stats.
- Normalized Elo in Fishtest makes expected test length independent of draw rate and book;
  logistic Elo bounds (used here for compatibility with STRENGTH.md) do not.
- Reaching a pair cap undecided is "not kept". `sprt.sh` defaults to 2,500 pairs per
  PROTOCOL.md; a test can still overshoot the cap by one batch.
- `rate.py` uses the sample variance of pair scores over n pairs (delta method to Elo) for
  the 95% interval, and combines level estimates weighted by 1/SE². It also fits a
  fractional logistic regression of pair score on labelled `UCI_Elo` level with
  cluster-robust SE by opening pair (files plus round, so the same opening across levels
  is clustered), tests slope = 1, and reports the slope-free 50% crossing. Faulty pairs
  are dropped in the sensitivity estimate. `--json` emits rows and diagnostics.
- `ledger.py` appends `chess-engine-ledger/v1` JSONL records with all schema keys
  (missing values null/empty), computing results from PGNs with the same analysis code.
  `sprt.sh` and `gauntlet.sh` write a record per run/engine to `LEDGER_FILE` (default
  `OUTDIR/ledger.jsonl`), including load/memory monitor samples, wall/child CPU seconds,
  hashes and fault sensitivity. Seed, cap and `LEDGER_FILE`/`EXPERIMENT_ID` etc. are
  passed through the environment.

## fastchess and openings

- `-srand SEED` seeds opening book shuffling only. `-seeds N` is the number of gauntlet
  seeds (first N engines), not an RNG seed. `-repeat` equals `-games 2`.
- In one fastchess run both games of a round share the `Round` tag and use the same
  opening with colours swapped. Batch files therefore pair by `(file, Round)`.
- `-pgnout` appends by default; the scripts pass `append=false` so rerunning a batch
  overwrites it instead of duplicating rounds. Complete batch files are skipped on rerun;
  `sprt.sh` saves its opening seed in `OUTDIR/seed` and uses a fixed default seed
  `20261205`, so a resumed run reuses the same openings.
- `-startup-ms 60000` is set for loaded machines. Games are never paused mid-play; scripts
  wait for `MIN_GB` free between batches.
- Books: `8moves_v3.pgn` has 34,700 lines; `UHO_Lichess_4852_v1.epd` has 2,632,036
  positions; `fetch-tools.sh` cuts a fixed 200,000-line sample and checks its hash.
  Fixed seeds remove opening-selection drift between builds; book bias remains and shows
  up as pair-score variance (pentanomial model absorbs pair correlation, not one-sided
  book bias).
- `sprt.sh` accepts `NEW_NAME`, `BASE_NAME`, `NEW_OPTS`, `BASE_OPTS`, `SEED`, `START`,
  `MAX_PAIRS`, `TC`, `HASH`, `CONCURRENCY`, `MIN_GB`, `LEDGER_FILE`, `EXPERIMENT_ID`,
  `STAGE`, `FAMILY_ID`, `HYPOTHESIS_ID`, `BASE_COMMIT`, `BUILD_COMMAND`, `NOTES`,
  `DEVIATION`.
- `gauntlet.sh` accepts `LEVELS`, `ROUNDS`, `BATCH`, `TC`, `HASH`, `CONCURRENCY`,
  `MIN_GB`, `ENGINE_OPTS`, and the same ledger variables.
- `test_strength.py` checks exact and approximate pentanomial LLR against Fishtest
  fixtures, decisions, faults, partial PGNs, pairing validation, rating/slope/crossing,
  ledger schema fields and null/empty defaults on synthetic PGNs.

## Sources

- Stockfish sf_19 source:
  https://github.com/official-stockfish/Stockfish/blob/sf_19/src/engine.cpp
  https://github.com/official-stockfish/Stockfish/blob/sf_19/src/ucioption.cpp
  https://github.com/official-stockfish/Stockfish/blob/sf_19/src/search.h
  https://github.com/official-stockfish/Stockfish/blob/sf_19/src/search.cpp
- Fishtest LLR and SPRT code:
  https://github.com/official-stockfish/fishtest/blob/master/server/fishtest/stats/LLRcalc.py
  https://github.com/official-stockfish/fishtest/blob/master/server/fishtest/stats/sprt.py
- GSPRT approximation, M. Van den Bergh: https://cantate.be/Fishtest/GSPRT_approximation.pdf
- Normalized Elo: https://cantate.be/Fishtest/normalized_elo_practical.pdf
- Fishtest mathematics and FAQ:
  https://official-stockfish.github.io/docs/fishtest-wiki/Fishtest-Mathematics.html
  https://official-stockfish.github.io/docs/fishtest-wiki/Fishtest-FAQ.html
- Game-pair correlation (Fishtest issue 348): https://github.com/glinscott/fishtest/issues/348
- fastchess manual and options: https://github.com/Disservin/fastchess/blob/master/man.md
- Books list: https://github.com/official-stockfish/books/blob/master/README.md
