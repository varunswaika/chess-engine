# Status

Working, as of 16 December 2026.

- Strength: about 2890 (2888 ± 20, 95%) on Stockfish's `UCI_Elo` scale. Measured with fastchess against Stockfish 19 limited to `UCI_Elo` 2700, 2800 and 2900, at 10 s + 0.1 s, with `8moves_v3` openings played with both colours, 900 games. `STRENGTH.md` has the full method.
- Development: optional NNUE evaluation (`EvalFile`, example network in `engine/nets/net-64.bin`), faster binary/book datagen and SIMD trainer, search/evaluation correctness fixes and tuned weights. In screening SPRT (3 s + 0.03 s) the combined build with the example network scored +60.3 ± 18.8 Elo over the 2888 baseline (832 games, no faults); final 10 s gauntlet pending.
- Tested: `make check` runs the Rust tests and the page test, in CI.
