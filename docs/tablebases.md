# Endgame tablebases

Research and decision note, 16 December 2026. Prototype on branch `tablebase-scout`.

## Recommendation

**Keep tablebases as an optional, feature-gated root probe using `pyrrhic-rs` 0.2.0
(MIT, pure Rust). Do not make it a default dependency.**

- The default build stays dependency-free and WebAssembly-safe; `cargo test` and the
  page are unchanged.
- `cargo build --features syzygy` adds root probing: `SyzygyPath` is advertised in UCI,
  the legal root moves are ranked by WDL/DTZ and filtered to the best rank, and the
  normal search picks among equals. A secure win/loss is reported as `cp 16000`, a
  cursed win/blessed loss as `cp ±2`, a draw as `0`.
- 3-4-5-man tables are small enough for users to download (WDL 396 MB decimal, DTZ
  588 MB; 3-4-man only 4.35 MB). 6-man tables are about 160 GB and are not recommended
  for this engine yet.
- For a strength claim, report tablebase-off and tablebase-on results separately, with
  the exact table set and options; both engines in a match must see the same tables.
  See [Benchmark fairness](#benchmark-fairness-and-reporting).
- `shakmaty-syzygy` is GPL-3.0-or-later and is rejected for this MIT project.
- `pyrrhic-rs` 0.2.0 has two bugs worked around here (missing-table registration and a
  failed DTZ open clearing the WDL hash entry). For deeper in-search probing, fork or
  vendor a patched MIT probing layer rather than relying on the unmodified crate.

What is implemented is root probing only. There is no per-node WDL probing, no
`SyzygyProbeDepth`, no DTM tables and no `searchmoves`/MultiPV integration. The minimum
useful path is complete and tested; the rest needs match evidence first.

## Tablebase format (Syzygy)

Ronald de Man's Syzygy format is documented by the [generator README](https://github.com/syzygy1/tb)
and the [probing tool](https://github.com/syzygy1/probetool). A material class is one
file pair named by its canonical material signature, for example `KRPvKR.rtbw` and
`KRPvKR.rtbz`; one pair covers both colours. The standard 3-4-5 and 6-man downloads
contain WDL and DTZ files (`.rtbw`, `.rtbz`); optional DTM files (`.rtbm`) are not part
of those sets.

- **WDL (`*.rtbw`).** Five-valued win/draw/loss from the side to move: loss, blessed
  loss (lost but draws under the fifty-move rule), draw, cursed win (won but draws
  under the fifty-move rule), win. It is two-sided (both side-to-move values are in one
  file) and used during search. Tables are pairs-compressed blocks with a sparse index
  table and symmetry/pawn-file canonicalisation. First four bytes are the little-endian
  magic `0x5d23e871` (bytes `71 e8 23 5d`).
- **DTZ (`*.rtbz`).** Distance to the next zeroing move (pawn move or capture) in
  plies, with a five-value mapping and rounding under the fifty-move rule. It is
  single-sided and normally read only at the root. First four bytes are magic
  `0xa50c66d7` (bytes `d7 66 0c a5`). DTZ50 values can be off by one for a few
  positions unless generated with the generator's `-p` option
  ([syzygy1/tb README](https://github.com/syzygy1/tb)).
- **No castling.** Syzygy positions have up to 7 pieces and no castling rights.
- **No DTM in the public sets.** Mates are found by search/DTZ tie-breaking, not by
  exact distance-to-mate.

## Licences and redistribution

| Component | Licence / terms | Consequence |
|---|---|---|
| Tablebase data files (`.rtbw`, `.rtbz`) | [syzygy1/tb README, Terms of use](https://github.com/syzygy1/tb#terms-of-use): generated files "may be freely redistributed", stated free of copyright under US and EU law | Can redistribute and bundle small fixtures; credit Ronald de Man and keep the source/hash record |
| Generator (`syzygy1/tb`) | GPL-2.0-only for `src/` except BSD-2/public-domain components ([terms](https://github.com/syzygy1/tb#terms-of-use)) | Not vendored here |
| Probing tool (`syzygy1/probetool`) | "do whatever you want with it (but don't hold me liable for any games your loses)" ([README](https://github.com/syzygy1/probetool)) | Unrestricted, MIT-compatible |
| Fathom (`jdart1/Fathom`) | [MIT](https://github.com/jdart1/Fathom/blob/master/LICENSE); README notes `tbprobe.c` is Ronald de Man's unrestricted code | MIT-compatible; alternative C probing layer |
| `shakmaty-syzygy` 0.28.1 | [GPL-3.0-or-later](https://crates.io/crates/shakmaty-syzygy) ([repo](https://github.com/niklasf/shakmaty-syzygy)) | Rejected: enabling it makes the distributed binary a GPL work |
| `pyrrhic-rs` 0.2.0 | [MIT](https://crates.io/crates/pyrrhic-rs) ([repo](https://github.com/Algorhythm-sxv/pyrrhic-rs)); C2Rust-derived from Pyrrhic/Fathom, dependencies `libc`, `memmap2` | Chosen for the optional feature; preserve notices if distributing an enabled binary |
| `fathom-syzygy` 0.1.1 | [MIT wrapper](https://crates.io/crates/fathom-syzygy), but `fathom-syzygy-sys` uses `cc` and `libc` to build C ([repo](https://github.com/malu/fathom-syzygy)) | Rejected: not pure Rust, needs a C toolchain |

The tablebase fixtures checked in under `engine/tests/data/syzygy-3/` are 25,824 bytes
in total and freely redistributable under the tablebase terms above; hashes and URLs
are recorded in `engine/tests/data/syzygy-3/README.md`.

## Sources and sizes

Directories measured from the [Lichess tablebase mirror](https://tablebase.lichess.ovh/tables/standard/)
on 16 December 2026:

| Set | Files | WDL size | DTZ size | Total |
|---|---:|---:|---:|---:|
| 3-man | 5 + 5 | 8,464 B (8.3 KiB) | 17,360 B (17.0 KiB) | 25,824 B |
| 4-man | 30 + 30 | 1,254,240 B (1.20 MiB) | 3,066,016 B (2.92 MiB) | 4,346,080 B (4.15 MiB) |
| 5-man | 110 + 110 | 394,842,912 B (376.6 MiB) | 584,768,928 B (557.7 MiB) | 979,611,840 B (934.2 MiB) |
| 3-4-5 total | 145 + 145 | 396,105,616 B (396.1 MB, 377.8 MiB) | 587,852,304 B (587.9 MB, 560.6 MiB) | 983,957,920 B (984.0 MB, 938.4 MiB) |
| 6-man total | 365 + 365 | 72,834,067,472 B (72.83 GB, 67.83 GiB) | 87,391,548,560 B (87.39 GB, 81.39 GiB) | 160,225,616,032 B (160.2 GB, 149.2 GiB) |

The generator README quotes 378 MB WDL and 561 MB DTZ up to 5 pieces, and 68.2 GB
WDL / 81.9 GB DTZ for 6 pieces (binary units). 3-4-man is small enough to download in
seconds; 3-4-5 is the practical default; 6-man is a ~160 GB commitment.

Download places:

- Lichess mirror (used for the fixtures):
  `https://tablebase.lichess.ovh/tables/standard/3-4-5-wdl/`,
  `https://tablebase.lichess.ovh/tables/standard/3-4-5-dtz/`,
  `.../6-wdl/`, `.../6-dtz/` (and `.../7/`). Files such as
  `.../3-4-5-wdl/KQvK.rtbw`, `.../3-4-5-dtz/KQvK.rtbz`.
- Sesse mirror: `http://tablebase.sesse.net/syzygy/3-4-5/` (WDL and DTZ in one
  directory), plus `http://tablebase.sesse.net/syzygy/` for other sets.
- Canonical information page and index: [syzygy-tables.info](https://syzygy-tables.info/)
  (presently behind an Anubis browser check for scripted fetches).

The 3-man fixture hashes (SHA-256):

```
bc0d8ab3560de9038460f0e8f61e3b7efd3e3d0327d19ae0387c0da7ddeb244d  KBvK.rtbw
6246c8a5c643eec9d4758d55ed843e31cc28a9b82a6f630c1c950d8b7755975b  KBvK.rtbz
9d3518b12df3d2006441df758bce31e961346e70a11920aaad75c647003bb6e7  KNvK.rtbw
0e49a0f2810a131c32fc14872e83044aa9810ce2c86df071851512077291fc25  KNvK.rtbz
02fd2bdcd92821c869458f019f63524def1c9e7a2862ca8d2b16dc7712b16183  KPvK.rtbw
ad01af2076183c90ccee662ca6c5d74da3222ff1fee47c01b5d4e56ed01938de  KPvK.rtbz
517667dff787162dbb1ed9d5d6484d30ee854e686ee0675c08d99ecf045d2d50  KQvK.rtbw
71ea9444fa5bd42897d781a0c356975ea6f23e0f65a4254e470897031c161c8c  KQvK.rtbz
386fbde73308e49a4207836922c68b30b664e83c5a37f7fa37305a15cd16f2f1  KRvK.rtbw
cab59f42e75c2a25da3939231850a79fa838593fff5c28d7772da92062ed965a  KRvK.rtbz
```

## Rust crates considered

| Crate | Version checked | Licence | Pure Rust | Notes |
|---|---:|---|---|---|
| `pyrrhic-rs` | 0.2.0 | MIT | Yes (C2Rust transliteration, safe `TableBases` wrapper; `libc` + `memmap2`) | Chosen for the optional feature. Safe API, mmap loading, WDL and root DTZ probing. Process-global singleton; `probe_root` requires one handle; internal unsafe. 0.2.0 bugs: `test_tb` returns -1/1 while `init_tb` checks `== 0`, so missing files are registered and `max_pieces()` reports 7 even on an empty directory; a failed DTZ open clears the shared material hash entry, breaking later WDL probes for that material. |
| `shakmaty-syzygy` | 0.28.1 | GPL-3.0-or-later | Yes (with `shakmaty`, `arrayvec`, `bitflags`, `memmap2`, `once_cell`, `rustc-hash`, `libc`) | Mature, well-tested, but GPL-3.0-or-later. Not usable while the project stays MIT-licensed. |
| `fathom-syzygy` | 0.1.1 | MIT | No: FFI over C Fathom, build script uses `cc` | Permissive and full-featured, but adds a C build dependency and unsafe FFI; not chosen. |

How the chosen crate's bugs are contained: `set_path` scans the directories first,
checks the WDL magic and file-size alignment, and derives the piece count from file
names. `Loaded::probe` uses DTZ only when every WDL table found has a readable matching
DTZ file; otherwise it uses the WDL-only path so a failed DTZ open never clears a WDL
entry. A probe that still fails returns `None` and the search runs normally.

## UCI options

Stockfish's definitions are the reference
([`engine.cpp`](https://github.com/official-stockfish/Stockfish/blob/master/src/engine.cpp),
[`syzygy/tbprobe.cpp`](https://github.com/official-stockfish/Stockfish/blob/master/src/syzygy/tbprobe.cpp),
[`ucioption.cpp`](https://github.com/official-stockfish/Stockfish/blob/master/src/ucioption.cpp)):

| Option | Type / default | Semantics |
|---|---|---|
| `SyzygyPath` | string, default `<empty>` | Colon-separated directories on Unix, semicolon-separated on Windows. Empty (or `<empty>`) disables probing and frees mapped tables. Setting it re-initialises the tables and is not safe during a search; GUIs set it before `go` and wait for `isready`. |
| `SyzygyProbeDepth` | spin 1..100, default 1 | Minimum remaining search depth before probing inside the tree. Not implemented in this root-only prototype. |
| `Syzygy50MoveRule` | check, default `true` | When false, cursed wins count as wins and blessed losses as losses; the tables' fifty-move draw is ignored. |
| `SyzygyProbeLimit` | spin 0..7, default 7 | Maximum piece count to probe; 0 disables probing. Effectively clamped to the largest loaded table and the `SyzygyPath` set. |

This prototype advertises `SyzygyPath`, `SyzygyProbeLimit` and `Syzygy50MoveRule` in
both builds. Without the `syzygy` feature a non-empty path answers
`info string tablebase support not built (build with --features syzygy)`. With the
feature, loading validates files and answers with an `info string` (loaded pages, error
or disabled). Because `pyrrhic-rs` splits paths only on `:` and mishandles Windows drive
letters, multi-directory paths are supported on Unix in this prototype; Windows paths
are a known limitation. `setoption` is already ignored while a search is running in
this UCI loop, and reloading drops the old singleton before creating the new one.

## Root probing rules

The root is probed before iterative deepening, only when there are no castling rights
and `pieces <= min(SyzygyProbeLimit, largest loaded table)`. The engine's terminal
checks (no legal move, insufficient material, 100-halfmove draw, threefold repetition)
still run first.

1. **Legal moves only.** Each legal move is scored from the side to move's view. A move
   that checkmates is a win with DTZ 1. A move that immediately draws by stalemate,
   insufficient material, the fifty-move rule or repetition is a draw with DTZ 0.
2. **DTZ path (WDL+DTZ available).** `pyrrhic-rs` probes the root with the
   halfmove clock. For a zeroing move (pawn move or capture), DTZ comes from the
   child's WDL negated and mapped to ±1/±101; otherwise it is the negated child DTZ
   ±1, with a mating move set to 1. The result is five-valued WDL (with halfmove clock
   included) and signed DTZ in plies.
3. **WDL fallback (no DTZ tables).** Each child is probed with WDL only and negated.
   Rank is from the five WDL values (`-MAX_DTZ`, `-MAX_DTZ+101`, `0`, `MAX_DTZ-101`,
   `MAX_DTZ`). Immediate game-rule draws are still seen, but a non-immediate child does
   not otherwise adjust for an existing halfmove clock; this is a known WDL-only
   approximation.
4. **Ranking.** With `MAX_DTZ = 1 << 18` (Stockfish's formula):
   - secure win (`dtz > 0`, `dtz + halfmove <= 99`, root not repeated): rank `MAX_DTZ`,
     equal for all secure winning moves;
   - other positive DTZ (cursed win): `MAX_DTZ/2 - (dtz + halfmove)`, shorter DTZ better;
   - draw: `0`;
   - secure loss (`-dtz*2 + halfmove < 100`): `-MAX_DTZ`, equal for all secure losses;
   - other negative DTZ (blessed loss): `-MAX_DTZ/2 + (-dtz + halfmove)`, longer
     resistance better.
   
   With `Syzygy50MoveRule=false`, cursed wins and blessed losses collapse to win/loss
   and all wins get `MAX_DTZ`, all losses `-MAX_DTZ`.
5. **Filter, then search naturally.** Root moves with rank below the best rank are
   removed; the engine searches only the top group. Keeping all secure wins equally
   ranked lets the normal evaluation/search choose a natural winning move instead of
   an arbitrary DTZ-optimal queen sacrifice
   ([probetool README](https://github.com/syzygy1/probetool)). If the top group has one
   move it is forced; if several, normal search picks. Stockfish does the same in
   single-PV search by searching only the highest `tbRank` group
   ([`search.cpp`](https://github.com/official-stockfish/Stockfish/blob/master/src/search.cpp)).
6. **Score display.** Secure wins/losses override the displayed UCI score with
   `cp 16000`/`-16000`; cursed wins/blessed losses show `cp 2`/`-2`; draws `0`. The
   search still runs on the filtered moves; internal scores are used for aspiration and
   move choice. These are tablebase scores, not mate distances.

Both sides of a position use the same code path; scores are relative to the side to
move. Promotion matching uses from/to/promoted piece; en passant matches from/to and is
handled by the backend. Incomplete probe results (a legal move missing from the
back-end list, missing file, too many pieces, castling rights) fail closed and leave
the full legal move list and normal search untouched.

## Performance and caching

- `pyrrhic-rs` memory-maps each table file lazily (`memmap2`) and keeps a 4096-entry
  material hash. A material's table is decompressed per probe; the OS page cache holds
  hot pages. Cold probes fault pages from disk, so an SSD matters for 5-6-man sets.
- Root probing is one probe per legal move, once per `go`, before search. The probe
  time is inside the engine's clock (`search_inner` starts its timer before probing),
  so UCI `time`/`nps` include it. No nodes are counted for probes. Root cost is tiny
  compared with search when pages are warm; cold load can add latency to the first
  endgame move.
- The prototype stores one `Tablebases` per `Searcher`; `ucinewgame`/`clear()` keep
  the mapping (no reload), `setoption SyzygyPath` drops the old tables first and
  remaps. Without the feature the only cost is a few branches and option strings.
- Future in-search probing needs per-thread/nodetree WDL probes, `SyzygyProbeDepth`,
  a probe budget, and a thread-safe cache; `pyrrhic-rs`'s WDL probe is documented
  thread-safe, but its root probe requires a single handle and its internals use
  global mutable state. Do not add per-node probing without addressing that.

## Benchmark fairness and reporting

Tablebases are external data, like an opening book or NNUE file: they change endgame
outcomes and add I/O-dependent latency, so a strength number is only meaningful with
the setup stated.

- State whether the engine was built with `--features syzygy`, the exact data set
  (3-4-5 vs 6 vs 7, WDL only or WDL+DTZ, source and hashes), `SyzygyProbeLimit`,
  `Syzygy50MoveRule`, and (once implemented) `SyzygyProbeDepth`.
- For engine-vs-engine matches, give both engines the same tablebases, or disable
  tablebases for both. If the opponent is Stockfish limited by `UCI_Elo`, set its
  `SyzygyPath`/limit/50-move options to match or explicitly leave both off. Do not mix
  TB-on and TB-off games in one Elo sample; report separate rows with confidence
  intervals and label the gain as tablebase-assisted.
- Avoid claiming a search improvement from tablebase-on Elo. Keep the existing
  `STRENGTH.md` baseline conditions (fixed opening book, time control, hardware) and
  add tablebase-on as a separate configuration. State whether tablebase load/first
  probe time is included; in this prototype it is charged to the move clock.
- Fixed-depth benchmarks are unaffected unless a path is set (`Searcher::new` has no
  path; `bench()` never loads tables). Endgame test suites or openings that start in
  <=5-6-piece positions become tablebase lookups rather than search tests; keep them
  in a separate endgame correctness suite and use openings outside the tablebase range
  for general strength comparisons.
- Data generation with tablebase moves changes self-play targets and endgame labels;
  document it separately if used for NNUE training.
- When distributing an enabled binary, include the MIT/Apache notices for
  `pyrrhic-rs`, `libc` and `memmap2`, and credit Ronald de Man for the tablebases.

## Prototype on this branch

- `engine/Cargo.toml`: feature `syzygy = ["dep:pyrrhic-rs"]`; optional
  `pyrrhic-rs = "0.2.0"`; default features empty. `Cargo.lock` records `libc` and
  `memmap2` only for the optional graph; the default build has no dependencies.
- `engine/src/tablebase.rs`: WDL enum, ranking and score rules, `Tablebases` config and
  root probe API, test mock injection.
- `engine/src/syzygy.rs`: `EngineAdapter` over this engine's bitboards, path
  validation (magic/size check, piece count, DTZ coverage), WDL/DTZ probing through
  `pyrrhic-rs`.
- `engine/src/search.rs`: root probe and move filtering (`root_filter`), TB score in
  `Info`; `engine/src/movegen.rs`: `MoveList::retain`.
- `engine/src/uci.rs`: `SyzygyPath`, `SyzygyProbeLimit`, `Syzygy50MoveRule` options and
  `info string` replies.
- Tests:
  - default `cargo test`: synthetic/mock ranking, filtering, score and 50-move tests,
    and UCI option/error tests; no external data or network.
  - `cargo test --features syzygy`: 6 tests using the 3-man fixtures in
    `engine/tests/data/syzygy-3/` (root ranking, search filtering and score, halfmove
    clock and rule-50 switch, WDL-only fallback, promotion move matching, synthetic
    invalid-file rejection), plus a UCI subprocess test in `tests/uci.rs`.
- Not done: 4-5-6-man downloads, in-tree WDL probing, probe depth, MultiPV/searchmoves,
  DTM, multi-instance tablebase handles, Windows path handling, real strength match.
