# External opponents

Pool for testing the engine against ordinary open-source engines rather than
only Stockfish limited by `UCI_Elo`. No engine code is copied into this
repository; downloads, sources and binaries live under `$CHESS_OPPONENTS`
(default `~/.cache/chess-engine/opponents`) and are run as separate binaries.

- Manifest: [`opponents.json`](opponents.json), used by `pool.sh`.
- Fetch/build: [`fetch-opponents.sh`](fetch-opponents.sh). Archive SHA256s are
  pinned; sources are built where no usable Linux binary is published.
- Tools: [`fetch-tools.sh`](fetch-tools.sh) supplies fastchess 1.8.3-alpha,
  Stockfish 19 and the opening books. Stockfish 19 is not in the default pool.
- Match runner: [`pool.sh`](pool.sh); analysis: [`poolstat.py`](poolstat.py).

All eight pool engines were downloaded, built/prepared and checked on
16 December 2026 on this x86-64 Linux host (gcc 16.2.1, clang 23.1.5).
Archive SHA256s are reproducible; binary SHA256s for compiled engines depend
on the compiler versions above.

## Available engines

UCI paths below use `$CHESS_OPPONENTS` (`~/.cache/chess-engine/opponents`) or
`$CHESS_TOOLS` (`~/.cache/chess-engine/tools`). `pool.sh` adds the options in
`opponents.json`: `Hash=64`, `Threads=1` where supported, and book/online
options off where present.

| id            | Engine    | Version | License          | UCI command                                 | Binary SHA256                                                      | Status              |
| ------------- | --------- | ------- | ---------------- | ------------------------------------------- | ------------------------------------------------------------------ | ------------------- |
| `fruit21`     | Fruit     | 2.1     | GPL-2.0-or-later | `$CHESS_OPPONENTS/bin/fruit-2.1`            | `3a339675f30182947a2e9d1daa3881018e9a7540a6890510d7ea3a17d93254af` | works               |
| `gnuchess62`  | GNU Chess | 6.2.9   | GPL-3.0-or-later | `$CHESS_OPPONENTS/bin/gnuchess-6.2.9 --uci` | `b5921e82040f73fc91c4ab4675c39d8cceead800b8a66fc14642acc5828c16da` | works, patched exit |
| `blunder855`  | Blunder   | 8.5.5   | MIT              | `$CHESS_OPPONENTS/bin/blunder-8.5.5`        | `88e27caef5656bcd2879afac828476e5b8d1c7a0168978e29015cef9c27d634e` | works               |
| `senpai20`    | Senpai    | 2.0     | GPL-3.0          | `$CHESS_OPPONENTS/bin/senpai-2.0`           | `7e1d207a347350c1bbf1411a3bf4b6a69449cd94bf7a34b9447df960950809d2` | works, patched exit |
| `weiss20`     | Weiss     | 2.0     | GPL-3.0-or-later | `$CHESS_OPPONENTS/bin/weiss-2.0`            | `d6eb903416c0a6e93307ad5ecba90fcfe1eb41afeaa8982760081f561f64a409` | works               |
| `stash37`     | Stash     | 37.0    | GPL-3.0-or-later | `$CHESS_OPPONENTS/bin/stash-37.0`           | `b900b888b6bbd726df54817f9637d4cb695c2e5462e9da526eb1bb02f1aa9282` | works               |
| `ethereal140` | Ethereal  | 14.00   | GPL-3.0-or-later | `$CHESS_OPPONENTS/bin/ethereal-14.00`       | `7b7eb4574bf4ac73281284146d6e17219ccb61da12956603f91c6d540a00667c` | works               |
| `texel112`    | Texel     | 1.12    | GPL-3.0          | `$CHESS_OPPONENTS/bin/texel-1.12`           | `9c602d3e930087b98839c55415b45e9349216c0084e28ae57f75a5e6667086ac` | works               |
| `stockfish19` | Stockfish | 19      | GPL-3.0-or-later | `$CHESS_TOOLS/stockfish`                    | `0f83d24cc46d2c66c60f16001af5444873bc112b7d028594513426894c12da19` | works, optional     |

## Sources and builds

| id            | Source / tag                                                       | Archive URL                                                                                                     | Archive SHA256                                                     | Build                                                                                       |
| ------------- | ------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------ | ------------------------------------------------------------------------------------------- |
| `fruit21`     | https://arctrix.com/nas/chess/fruit/                               | https://arctrix.com/nas/chess/fruit/fruit_21_linux.zip                                                          | `ad13f6099dc2acebf0112c36cc7d38fd4009316ad60ecc294c5e828380dcd2c0` | prebuilt static 32-bit x86 ELF `fruit_21_static` from official zip                          |
| `gnuchess62`  | https://www.gnu.org/software/chess/ (6.2.9)                        | https://ftp.gnu.org/gnu/chess/gnuchess-6.2.9.tar.gz                                                             | `ddfcc20bdd756900a9ab6c42c7daf90a2893bf7f19ce347420ce36baebc41890` | `./configure --disable-nls --with-readline`; `make -C src -j1`; shutdown-only patches below |
| `blunder855`  | https://github.com/deanmchris/blunder/tree/v8.5.5                  | https://github.com/deanmchris/blunder/releases/download/v8.5.5/blunder-8.5.5.zip                                | `138931552c49693b9460c6a9914c67aa980d72998e571ea26c4a3812b81a294d` | prebuilt static x86-64 Go binary `linux/blunder-8.5.5-default`                              |
| `senpai20`    | https://github.com/B4dT0bi/senpai/releases/tag/2.0                 | https://codeload.github.com/B4dT0bi/senpai/tar.gz/refs/tags/2.0                                                 | `ac507c394ccd69d5107cf83d0bc3c27c40cf539e8addf3c6d132dd600eebfe31` | `make -j1` (clang++, POPCNT/BMI2); exit-only patch below                                    |
| `weiss20`     | https://github.com/TerjeKir/weiss/releases/tag/v2.0                | https://codeload.github.com/TerjeKir/weiss/tar.gz/refs/tags/v2.0                                                | `ddcd263e493987bd7408a5267bc708f667142e5a3f47b0912cd122f2be643a98` | `make basic WARN="" -j1` (gcc, native PEXT)                                                 |
| `stash37`     | https://gitlab.com/mhouppin/stash-bot/-/tags/v37.0                 | https://gitlab.com/mhouppin/stash-bot/-/archive/v37.0/stash-bot-v37.0.tar.gz                                    | `6d6d259d76a32298b8922db170b6187abaa39289701a0c5886403fa6590d7dd7` | `make ARCH=x86-64-popcnt -j1` (gcc; commit `077a9382`)                                      |
| `ethereal140` | https://github.com/AndyGrant/Ethereal/releases/tag/v14.00          | https://codeload.github.com/AndyGrant/Ethereal/tar.gz/refs/tags/v14.00                                          | `ca2c578810b0dc9d19543806df1a5482d334f53f960a3192042cb8722953a528` | `make basic -j1` (clang, classical `USE_NNUE=0`)                                            |
| `texel112`    | https://github.com/peterosterlund2/texel/releases/tag/1.12         | https://github.com/peterosterlund2/texel/releases/download/1.12/texel112.7z                                     | `d9942f0c73089932a01121c7cfaef20c343285e2f218a6b967a86025c30ec87c` | prebuilt Linux x86-64 ELF `bin/texel64` from release 7z                                     |
| `stockfish19` | https://github.com/official-stockfish/Stockfish/releases/tag/sf_19 | https://github.com/official-stockfish/Stockfish/releases/download/sf_19/stockfish-linux-x86-64-universal.tar.gz | `9defc0d4e55d49c65a6d042f3e571a39fcea499ade6dbe741b53b8c65e03611f` | prebuilt universal Linux x86-64 binary from `fetch-tools.sh`                                |

### Notes and patches

- **Fruit 2.1**: official Linux zip is a 32-bit static ELF; runs here through
  IA32 compatibility. `OwnBook=false` avoids missing book files. Oldest/simple
  classical engine in the low tier.
- **GNU Chess 6.2.9**: UCI mode is `--uci`; needs readline headers to build.
  Two shutdown-only patches in `fetch-opponents.sh`: detect a `quit` line in a
  buffered stdin read (`src/frontend/engine.cc`) and call `_exit(0)` after the
  UCI loop (`src/main.cc`). Upstream otherwise hangs in fastchess when stdin
  stays open. No search/evaluation changes.
- **Blunder 8.5.5**: prebuilt Go binary, no `Threads` option; `UseBook=false`.
- **Senpai 2.0**: built from the official 2.0 tag; Makefile requires POPCNT and
  BMI2 and `clang++`. Four `std::exit(EXIT_SUCCESS)` calls in `main.cpp` and
  `search.cpp` are changed to `std::_Exit(EXIT_SUCCESS)` because the detached
  stdin reader otherwise deadlocks on exit with an open pipe. No search or
  evaluation changes.
- **Weiss 2.0**: official release assets are Windows-only, so build from the
  tag. `WARN=""` disables upstream `-Werror` because bundled Pyrrhic triggers
  sign-compare warnings with gcc 16. No source change; native PEXT build.
- **Stash 37.0**: GitLab release binaries are upload links that returned
  403/sign-in here, so build from the official v37.0 source tag. Classical C;
  `ARCH=x86-64-popcnt` keeps the binary portable across modern x86-64.
- **Ethereal 14.00**: free source release is classical (`USE_NNUE=0`); the
  newer NNUE Ethereal 14.25 is commercial and not included. Binary id reports
  the compiled feature set, here `Ethereal 14.00 (PEXT)`.
- **Texel 1.12**: release Linux binary (`bin/texel64`) needs AVX2+POPCNT and
  `libnuma.so.1`; no external network file is needed. NNUE engine.
- **Stockfish 19**: already fetched by `fetch-tools.sh`; optional full-strength
  ceiling anchor, not in `default_pool` because the existing gauntlet uses it
  with `UCI_LimitStrength`/`UCI_Elo`.

## Strength and recommended pool

External context from the CCRL 40/15 list on 11 December 2026
(https://computerchess.org.uk/4040/, single/4CPU results differ; not measured
here): strongest independent engines are **Ethereal 14.00** (3531 single CPU,
3578 4CPU) and **Texel 1.12** (3531 4CPU; 3563 blitz), followed by **Stash 37.0**
(~3420 blitz), **Weiss 2.0** (~3270-3380), and **Senpai 2.0** (3071). The
lowest tier is **Fruit 2.1** (2693), **Blunder 8.5.5** (2692-2695), and
**GNU Chess 6.2.9** (older, not on the current top list; expected similar low
tier). Stockfish 19 full strength is the optional ceiling.

Recommended pool for paper external validation: **all eight engines in
`default_pool`** (`fruit21`, `gnuchess62`, `blunder855`, `senpai20`, `weiss20`,
`stash37`, `ethereal140`, `texel112`). They are eight independent codebases,
seven classical and one NNUE (Texel 1.12), in C, C++ and Go, with OSI-approved
licences (GPL-2.0-or-later, GPL-3.0, GPL-3.0-or-later, MIT), spanning the low
2690s to the low 3500s on CCRL 40/15. Total archive download is about 40 MB
and the cache including extracted sources is about 206 MB.

For a smaller run keep at least `fruit21`, `blunder855`, `senpai20`, `stash37`
and `texel112` (low, low, mid, high classical, strongest NNUE). Report each
opponent separately, not only a pooled average: opponents differ in strength
and eval paradigm. Use paired openings with colours swapped, a fixed seed,
one thread and 64 MB hash per engine, and quote per-opponent score and
pentanomial Elo difference with 95% intervals from `poolstat.py`.

## Excluded or not used

- **Crafty 25.2** (`Crafty-25.2-Linux.zip`, SHA256
  `82ffed871f5fe6b386c3611dad05daa683b32e0c44aa66b7363144c358f8cffb`): its
  Linux binary speaks XBoard/CECP only (`uci` is rejected as an illegal move),
  so fastchess cannot run it; its README licence is restrictive ("All rights
  reserved", no computer-chess competition without permission), not open
  source. Not included.
- **Ethereal 14.25**: NNUE builds are commercial/paid; only the free classical
  14.00 source release is included.
- **Stash 37.0 GitLab binary uploads**: blocked by sign-in/403 here; official
  v37.0 source tag is built instead (same version).

## Smoke tests (16 December 2026)

Host: Intel Core Ultra 7 265K, 20 logical CPUs, Linux; background datagen and
other jobs kept load average around 23-31 during these checks. All runs used
`nice -n 19` and concurrency 1.

1. Reproducible fetch/build:

   ```
   nice -n 19 ./scripts/strength/fetch-opponents.sh
   ```

   Result: rc 0. All eight binaries' SHA256s matched the manifest and the
   rows above. UCI handshake check for all eight plus Stockfish 19:
   `uciok`, `readyok`, and `bestmove` at depth 3. After the shutdown patches,
   GNU Chess 6.2.9 and Senpai 2.0 exit with status 0 on `stop` + `quit` while
   stdin stays open.

2. Pool runner smoke (two opponents, 2 rounds = 8 games):

   ```
   TC=1+0.01 ROUNDS=2 BATCH=2 CONCURRENCY=1 SEED=20261216 \
   ENGINE_OPTIONS="option.Hash=64 option.UCI_LimitStrength=true option.UCI_Elo=2500" \
   nice -n 19 ./scripts/strength/pool.sh /var/tmp/varun-tmp/opencode/pool-smoke \
     ~/.cache/chess-engine/tools/stockfish fruit21 gnuchess62
   python3 scripts/strength/poolstat.py /var/tmp/varun-tmp/opencode/pool-smoke/*.pgn engine
   ```

   Result: rc 0, 8 games, 0 faults. `poolstat.py` output:

   ```
   opponent       games  +W =D -L        score    Elo diff ±95%
   fruit21            4  +2 =0 -2      50.0%    +0.0 ±681.0
   gnuchess62         4  +2 =1 -1      62.5%   +88.7 ±544.8

   Overall: 56.2% in 8 games, Elo diff +43.7 ±356.5 (95%)
   ```

3. Full default-pool smoke (all eight opponents, 1 round = 16 games, fast
   `0.5+0.005` control, Stockfish 19 at `UCI_Elo=2500` used as a test engine
   because no engine binary was built in this worktree):

   ```
   TC=0.5+0.005 ROUNDS=1 BATCH=1 CONCURRENCY=1 SEED=20261216 \
   ENGINE_OPTIONS="option.Hash=64 option.UCI_LimitStrength=true option.UCI_Elo=2500" \
   nice -n 19 ./scripts/strength/pool.sh /var/tmp/varun-tmp/opencode/pool-all-smoke \
     ~/.cache/chess-engine/tools/stockfish
   python3 scripts/strength/poolstat.py /var/tmp/varun-tmp/opencode/pool-all-smoke/*.pgn engine
   ```

   Result: rc 0; all eight engines started, played both games and exited;
   16 games, 10 adjudication and 6 normal terminations, 0 faults; overall
   50.0% and Elo difference `+0.0 ±222.9` in `poolstat.py`. These 1-pair
   results at 0.5+0.005 under heavy background load are only a harness smoke
   test, not strength evidence.

## Usage

```
# fetch tools and opponents
./scripts/strength/fetch-tools.sh
./scripts/strength/fetch-opponents.sh

# paired matches of the engine against the default pool
TC=10+0.1 ROUNDS=100 BATCH=5 CONCURRENCY=4 SEED=20261216 \
  ./scripts/strength/pool.sh out/engine-pool engine/target/release/uci

python3 scripts/strength/poolstat.py out/engine-pool/*.pgn engine
```

`OPENINGS` defaults to `$CHESS_TOOLS/8moves_v3.pgn` (`format=pgn` inferred; use
an `.epd` path such as `UHO_Lichess_4852_v1-200k.epd` for EPD). `CONCURRENCY`
defaults to 4 so the run stays light beside other work; raise it on an idle
machine. `MIN_GB` defaults to 6 and batches wait for free memory like the
existing strength scripts.
