# Opening book

The engine can use a small opening book to play known opening moves without
searching. It is off by default: `BookFile` is empty unless set. The format is
our own compact binary format (`CBK1`), the reader is in
[`engine/src/book.rs`](../engine/src/book.rs), and the generator is
[`engine/src/bin/bookgen.rs`](../engine/src/bin/bookgen.rs).

## What other engines do

- **Polyglot `.bin`** is the common open format. A book is a sorted array of
  16-byte big-endian entries: 64-bit Zobrist key, 16-bit move, 16-bit weight
  and 32-bit learn field ([format description](http://hgm.nubati.net/book_format.html)).
  Its Zobrist hash uses a fixed table of 781 random numbers (768 piece-square,
  4 castling, 8 en passant file, 1 side to move) that differs from our engine's
  hash. The weight is a quality/frequency measure; Polyglot's generator uses
  `2*wins + draws`, and weighted random selection picks a move with probability
  proportional to its weight. Zero-weight entries are excluded by readers
  ([python-chess](https://python-chess.readthedocs.io/en/latest/polyglot.html)).
- **CTG** is ChessBase's format. It is proprietary, with only a partial leaked
  specification, uses four files (`.ctg`, `.ctb`, `.cto`, `.ini`), stores only
  White-to-move positions and flips colours (and sometimes mirrors) on lookup
  ([CPW CTG](https://www.chessprogramming.org/CTG)). Its terms make it a poor
  choice for an MIT engine.
- **ABK** is Arena's format. It is a flat array of 28-byte little-endian
  entries with from/to/promotion/priority, game statistics and `nextMove` /
  `nextSibling` tree indices ([CPW ABK](https://www.chessprogramming.org/ABK)).
  It is a tree, not a hash-sorted table, and is tied to one GUI's builder.
- **UCI options.** The UCI specification defines `OwnBook` as "the engine has
  its own book which is accessed by the engine itself"
  ([UCI spec](https://www.hiarcs.com/resources/universal-chess-interface.txt)).
  `BookFile`, `BookDepth` and `BookRandom` are engine-specific names rather
  than standardised UCI options; many engines use similar names. By default
  UCI expects the GUI to handle opening books, which is how fastchess and
  cutechess use opening files such as `8moves_v3.pgn` and UHO EPDs.

## CBK1 format

CBK1 is a hash-sorted table using this engine's own `Position::hash` Zobrist
key, so no conversion table or Polyglot key array is needed. All integers are
little-endian.

| Bytes | Field |
| ---: | --- |
| 4 | magic `CBK1` |
| 4 | position count, `u32` |
| 4 | move count, `u32` |
| 4 | flags, `u32` (must be 0) |

Then, repeated position count times, sorted by key ascending with unique keys:

| Bytes | Field |
| ---: | --- |
| 8 | position key (engine Zobrist hash), `u64` |
| 2 | move count for this position, `u16` (1 to 218) |

Then for each move:

| Bytes | Field |
| ---: | --- |
| 2 | move, `u16`: from bits 0-5, to bits 6-11, promotion bits 12-14 |
| 2 | weight, `u16` (0 disables the move) |
| 2 | count, `u16` (how many generated lines used it) |

Promotion code: 0 none, 1 knight, 2 bishop, 3 rook, 4 queen. Castling is
stored as the king move (`e1g1`, `e1c1`, `e8g8`, `e8c8`); en passant uses the
normal from/to squares. A file is exactly `16 + 10*positions + 6*moves` bytes;
a one-move position costs 16 bytes, the same as one Polyglot entry, and extra
moves cost 6 bytes each. Keys include pieces, side to move, castling rights and
en passant only when a capture is legal, matching `Position::compute_hash`.

The loader rejects a short file, bad magic, non-zero flags, a size that does
not match the header, zero or oversized move counts, keys that are not
strictly increasing, or malformed move encodings. Lookup is one binary search.

## UCI options and probing

| Option | Type | Default | Meaning |
| --- | --- | --- | --- |
| `BookFile` | string | `<empty>` | Path to a CBK1 book; empty or `<empty>` unloads it. |
| `BookDepth` | spin | 16 | Deepest book ply from the start of the game, 0 to 64. 0 disables the book without unloading it. |
| `BookRandom` | spin | 0 | Percent chance (0 to 100) of a weighted random book move instead of the top move. |

`BookDepth` is computed as `2*(fullmove - 1) + (black to move)` from the
position, so it does not depend on the move list sent by the GUI.

On `go` (except `go perft`) the engine probes the book before starting a
search. Only book moves with weight above zero that match a legal move in the
current position are considered; illegal, stale or malformed entries are
ignored. With `BookRandom` 0 it picks the highest weight, breaking ties by
higher count and then lower encoded move. With `BookRandom` above 0 it first
rolls against the percentage; on success it picks among valid moves
proportional to weight. A hit prints

```
info string book move e2e4
bestmove e2e4
```

immediately, without a search thread or nodes. A miss, an exhausted
`BookDepth`, or a position whose entries are all illegal falls through to the
normal search. `ucinewgame` clears the search state but keeps the book loaded,
and `quit` stops any worker as before. A load error prints `info string cannot
use book PATH: REASON` and leaves the book unloaded. A successful load prints
`info string book PATH loaded: N positions, M moves`.

`go infinite` also returns an immediate book move on a hit; unload the book or
set `BookDepth` to 0 when analysing a book position with `go infinite`.

## Generating a book

Build `bookgen` with the engine and run:

```
cargo build --release --manifest-path engine/Cargo.toml --bin bookgen --bin uci
engine/target/release/bookgen --out book.cbk --random 4 --seed 1 \
    --plies 6 --nodes 2000 --max-entries 64
```

Options:

```
bookgen --out FILE [--seeds FILE] [--random N] [--seed N]
        [--plies N] [--depth N] [--nodes N] [--movetime MS]
        [--max-entries N]
```

- `--seeds FILE` reads a PGN game list or an EPD position file. PGN openings
  are replayed in SAN; the moves up to the seed position are stored in the
  book and then the engine continues the line. EPD seeds are starting
  positions; the engine extends each one. At least one of `--seeds` and
  `--random` is required.
- `--random N` makes `N` deterministic random openings of 4 to 8 legal plies
  from the start position, stores those moves, then lets the engine extend
  each line. Random moves come from a seeded xorshift generator (`--seed`,
  default 1).
- `--plies N` is how many engine-searched moves to add to each seed line
  (default 16).
- `--depth`, `--nodes` and `--movetime` bound each search; more than one may
  be given and the first limit reached stops the move. If none is given,
  `--nodes 10000` is used. `--max-entries N` caps the number of stored
  positions (default 4096) and stops the generator when full.
- Every selected move is checked against the legal move list before it is
  stored and replayed; a failure is an error. Every generated file is parsed
  back through the loader before it is written. Positions and moves are sorted
  so the same seed, seed file and engine build produce identical bytes.

PGN and random prefix moves are stored with weight and count 1 even though the
engine did not search them, so a book made from random openings or an arbitrary
PGN can contain weak early moves. For a stronger book seed `startpos` (to get
an engine self-play line), selected EPD positions, or engine self-play lines;
to vary lines, use more seeds or `--random`.

## Benefit and limitations

A book move costs no search nodes and no clock time, so every book ply saves
the time the time manager would otherwise spend on that opening move. In a
sudden-death game the engine allocates roughly `clock/25 + 0.75*increment`
per move; six to eight book plies therefore carry a noticeable amount of time
into the middlegame, especially at fast time controls. This is a time saving,
not a measured Elo gain: we have not run a book match or SPRT here. A book
generated by the engine from its own preferred moves mostly reproduces what
the search would already play, so its strength effect against the same engine
is near zero apart from saved time and move variety; a strong external opening
book can add Elo in the opening but can also clash with the engine's style or
lead into positions it evaluates poorly. Book hits also add variety (with
`BookRandom` above 0) and remove opening variance in matches.

Limitations:

- CBK1 uses this engine's Zobrist keys. It cannot read Polyglot `.bin`, CTG or
  ABK files, and a future change to the engine's hash keys requires rebuilding
  the book. Standard chess only; no Chess960/FRC support or colour-flip or
  mirror transpositions.
- There is no learning or write-back; weights and counts are whatever
  `bookgen` or an external tool wrote, saturated at 65535.
- Legality is checked on every probe, not on load. A book entry is only a
  hash, from/to/promotion, weight and count; a corrupted key that hashes to a
  real position still has its moves checked for legality.
- Book depth is counted from the FEN fullmove counter and side to move, not
  from the number of moves in the `position` command's move list.
- `BookRandom` uses a process-seeded xorshift generator; with it above 0 the
  choice varies between runs. With `BookRandom` 0 selection is deterministic.
- `bookgen` is single-threaded and unweighted beyond counting line
  occurrences; it stores random/PGN prefix moves as noted above.

## Testing use, contamination and licensing

The paper gauntlet uses the openings in `8moves_v3.pgn` and
`UHO_Lichess_4852_v1.epd` from
[official-stockfish/books](https://github.com/official-stockfish/books). That
repository is released under
[CC0 1.0 Universal](https://github.com/official-stockfish/books/blob/master/LICENSE),
and its README lists `8moves_v3.pgn` as 34,700 eight-move openings (depth 16)
and `UHO_Lichess_4852_v1.epd` as 2,632,036 unbalanced human openings (2 to 16
plies). Other public books, especially hand-built Polyglot books, often have
no clear licence or are non-commercial; check a file's source and licence
before redistributing it. Polyglot's GPL covers the Polyglot program, not the
book format algorithm or a book's data.

Do not train or tune a book on the exact gauntlet opening positions or their
lines. That memorises the test openings, removes the diversity the openings
are meant to provide and games the metric. The Fishtest FAQ notes book-related
selection bias (patches selected with one testing book can score worse with
another) and that unbalanced books reduce draws for engine testing
([Fishtest FAQ](https://official-stockfish.github.io/docs/fishtest-wiki/Fishtest-FAQ.html)).
So:

- Keep `BookFile` empty (the default) for SPRT and gauntlet ablations. The GUI
  already supplies the opening; both engines see the same opening position and
  colours, and the book cannot affect the result or contaminate the test.
- If book play itself is being evaluated, treat it as a separate condition:
  generate the book from the engine's own self-play or from broad seeds (for
  example random openings or EPD positions) disjoint from the gauntlet test
  set, use the same book or setting for both sides where appropriate, and
  report the seeded source and split. Never include the benchmark test
  positions in the generator seeds for a paper claim.

## Sources

Accessed 16 December 2026.

- Chess Programming Wiki: [Opening Book](https://www.chessprogramming.org/Opening_Book),
  [PolyGlot](https://www.chessprogramming.org/PolyGlot),
  [CTG](https://www.chessprogramming.org/CTG),
  [ABK](https://www.chessprogramming.org/ABK),
  [UCI](https://www.chessprogramming.org/UCI).
- Harm Geert Muller, [Polyglot book format](http://hgm.nubati.net/book_format.html)
  (entry layout, keys, weights, move encoding).
- UCI specification, April 2006,
  [hiarcs.com copy](https://www.hiarcs.com/resources/universal-chess-interface.txt).
- python-chess, [Polyglot opening book reading](https://python-chess.readthedocs.io/en/latest/polyglot.html).
- official-stockfish/books: [README](https://github.com/official-stockfish/books),
  [books.json](https://github.com/official-stockfish/books/blob/master/books.json),
  [CC0 1.0 licence](https://github.com/official-stockfish/books/blob/master/LICENSE).
- Stockfish Fishtest, [Fishtest FAQ](https://official-stockfish.github.io/docs/fishtest-wiki/Fishtest-FAQ.html)
  (custom books, book selection bias, comparing books).
