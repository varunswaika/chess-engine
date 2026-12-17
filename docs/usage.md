# Using it

## The page

- **Moving.** Drag a piece, or click it and then a marked square; both work with a mouse and
  with a finger. While the engine thinks you can line up your reply. With the board focused,
  Enter picks up and puts down and the arrow keys move between squares.
- **Drawing.** Right-click and drag for an arrow, right-click a square to mark it; Shift, Alt
  and Ctrl give other colours. On a touch screen press and hold a square that has no
  piece of yours, then drag; the arrow button makes every drag draw. A click or tap clears them.
- **New game.** Play White, Black, a random side, or both sides for two players at one board
  as in the original. Eight engine levels, from very easy to full strength, each described
  in a line; they are not matched to ratings. No clock, or one of seven time controls.
- **During a game.** Takeback, hint, offer a draw (the engine accepts when it stands worse),
  resign. The engine's evaluation is hidden while you play it, unless you switch it on. When
  the game ends a dialog says how, and offers a rematch, a review and the PGN.
- **Looking back.** Click a move or use the arrow keys; F flips the board, M mutes. Review
  marks inaccuracies, mistakes and blunders, shows the better move as an arrow, and draws the
  evaluation as a graph that can be clicked to jump. A move made while looking back at a
  finished game starts a new game from that point.
- **Position.** Copy or load FEN and PGN. The editor sets up any position the engine accepts,
  with castling rights and an en passant square, and says what is wrong with one it does not.
  A position can also be given by URL: `/web/?side=black&fen=...`.
- **Games** are kept in the browser's localStorage and can be reopened from the list.
- **Settings.** Light or dark, four board colours, sounds, coordinates, legal-move dots.

## Rebuilding the engine

`web/engine.wasm` is checked in, so the page runs without building anything. To rebuild it
after changing the engine:

```
npm run build:wasm
```

This needs the `wasm32-unknown-unknown` target (`rustup target add wasm32-unknown-unknown`, or
your distribution's package, for example `rust-wasm` on Arch), and uses `wasm-opt` if present.

As a UCI engine, build it and give a chess GUI the program:

```
cargo build --release --manifest-path engine/Cargo.toml
engine/target/release/uci
```

Supported: `uci`, `isready`, `ucinewgame`, `setoption name Threads|Hash|EvalFile|BookFile|BookDepth|BookRandom|SyzygyPath|SyzygyProbeLimit|Syzygy50MoveRule`,
`position`, `go` (`depth`, `nodes`, `movetime`, `wtime`/`btime`/`winc`/`binc`/`movestogo`,
`infinite`, `perft`), `stop`, `quit`. An optional network can be installed with
`setoption name EvalFile value engine/nets/net-64.bin` (or the strongest `net-512-residual.bin`, a
width-512 residual network, or the older width-64 `net-64-residual.bin`); without one the
hand-written evaluation is used.

`Threads` sets the number of Lazy SMP search workers (default 1, max 64). Workers share the
`Hash` table and stop flag, so `Hash` memory is not multiplied; the main worker reports `info` and
`bestmove` while helpers search at offset depths and with different move-order tie breaks.
`Threads=1` keeps the deterministic single-thread search. `uci bench` takes the same setting:
`engine/target/release/uci bench 12 --threads 8`.

## Opening book

Off unless `BookFile` is set. A book is built with `bookgen` and loaded with a UCI option:

```
engine/target/release/bookgen --out book.cbk --random 4 --seed 1 --plies 6 --nodes 2000 --max-entries 64
engine/target/release/uci
setoption name BookFile value book.cbk
setoption name BookDepth value 16
setoption name BookRandom value 0
```

`BookDepth` is the deepest book ply (default 16, 0 disables); `BookRandom` is the percent chance
of a weighted random book move (default 0). Book moves are checked for legality and returned
without searching; a miss falls back to the search. The CBK1 format, generator options, expected
benefit, limitations and benchmark/licensing notes are in
[docs/opening-book.md](opening-book.md).

## Endgame tablebases

Tablebases are an optional build feature, then configured with `SyzygyPath`:

```
cargo build --release --manifest-path engine/Cargo.toml --features syzygy
```

[tablebases.md](tablebases.md) covers the table files, licences, sizes and options.

Counting positions and timing the search from the command line:

```
npm run perft -- 5
npm run perft -- 4 "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"
engine/target/release/uci bench 14
engine/target/release/uci bench 14 --eval net.bin
engine/target/release/uci explain 8 "<fen>"
```

`uci explain` searches every legal move on its own and prints each one's score and expected line,
best first, then the opponent's threat if there is one. The page gets the same from
`engine.explain(fen, moves, depth)` in `web/engine.js`.

`npm run perft:suite` builds the `perft` runner and checks the engine against every position in
`engine/tests/perft.epd`. The runner works with any UCI engine that answers `go perft`:
`engine/target/release/perft <engine> [--max-nodes N]`.

Playing two UCI engines against each other, with an Elo difference and error bars:

```
engine/target/release/match --engine1 engine/target/release/uci --engine2 "some other engine" --games 200 --tc 1+0.01
```

## Training data

Self-play positions for tuning and the network trainer:

```
engine/target/release/datagen --out data/pos --threads 8 --seconds 600 --nodes 5000 --seed 1
engine/target/release/datagen --out data/pos --threads 8 --seconds 600 --nodes 5000 \
  --book "$HOME/.cache/chess-engine/tools/8moves_v3.pgn" --min-ply 16
engine/target/release/datagen --out data/pos --threads 8 --seconds 600 --binary
engine/target/release/datagen --out data/pos --threads 8 --seconds 600 --binary --net net.bin
engine/target/release/train --data data/pos.0 data/pos.1 --out net.bin
```

Text files (`PREFIX.THREAD`) hold `FEN;score;result` lines with White-relative centipawns and
result; `--binary` writes 32-byte bulletformat records to `PREFIX.THREAD.bin`, and `train` reads
either. `--book` takes an EPD or PGN opening book; `8moves_v3.pgn` gives balanced openings and
`UHO_Lichess_4852_v1.epd` more varied ones. `--net FILE` installs a CNN1/CNN2 network before
workers start, so self-play moves and scores use it instead of the hand-written evaluation.
`--depth` sets a depth limit in place of (if `--nodes` is omitted) or alongside the node budget;
`--min-ply` skips early positions and `--max-score` drops positions whose score is far from level.

`train --mode replace` (the default) writes a `CNN1` network that replaces the hand-written
evaluation. `--mode residual --alpha F` writes a `CRES` network trained on the logit correction
to the hand-written evaluation, and `--mode blend --alpha F` blends the two at inference;
`--hidden` supports 64, 128, 256 and 512 hidden units, the engine accepts any stored width
from 1 to 512, and `--stride N` and `--max-positions N` bound a run. The common widths have
fixed-width inference loops and runtime-dispatched x86_64 AVX2 kernels with a scalar
fallback. All load with `setoption name EvalFile`.

## Distillation

`sflabel` labels positions from the same files with Stockfish 19's evaluation and writes
32-byte bulletformat records with the score field replaced by the side-to-move Stockfish
centipawn label (capped at 3000 by default). Each worker keeps one Stockfish process alive;
`--method eval` uses the static evaluation, and `--method depth`/`nodes` use a shallow search.

```
engine/target/release/sflabel --data data/pos.0 data/pos.1 --out labels.bin \
  --stockfish "$HOME/.cache/chess-engine/tools/stockfish" --method eval --workers 2
engine/target/release/train --data labels.bin --out net.bin \
  --target distill --mode residual --alpha 1.0 --lambda 0
```

`--target distill` (or `--sf-labels`) uses `sigmoid(sf_cp / scale)` as the target, with
`--lambda F` optionally blending in the preserved game result. `--valid-data FILE ...` sets a
fixed held-out slice and `--baseline FILE` reports another network's loss, score SD and
correlation on that slice. See [distillation.md](distillation.md) for the method, measured
throughput, sources, pilot numbers and the full-run plan.

## Tests

The tests are few on purpose. The move generator is checked against the published node counts
for the six standard perft positions, which exercises every rule of movement. The rest cover the
ways a game ends, a handful of search results (forced mates, a basic endgame mate, an
evaluation that is the same for both colours), the UCI program run as a real process, and the
page's logic against the real `engine.wasm`: a game played through it, PGN out and back, the
review's marks, the clock, a flag fall that is a draw, every line of the opening table, and
the weak levels' choice of move.
