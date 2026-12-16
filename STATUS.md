# Status

Working, as of 16 December 2026.

- Strength: about 2980 (2980 ± 18, 95%) on Stockfish's `UCI_Elo` scale. Measured with fastchess against Stockfish 19 limited to `UCI_Elo` 3000, 3100 and 3190, at 10 s + 0.1 s, with `8moves_v3` openings played with both colours, 900 games, using `engine/nets/net-64-residual.bin`; no faults. `STRENGTH.md` has the full method.
- Development: optional NNUE evaluation (`EvalFile`, example networks in `engine/nets/net-64.bin` and `engine/nets/net-64-residual.bin`), faster binary/book datagen and SIMD trainer, search/evaluation correctness fixes and tuned weights. In screening SPRT (3 s + 0.03 s) the combined build with the example network scored +60.3 ± 18.8 Elo over the 2888 baseline (832 games, no faults); the residual network scored +59.4 ± 20.9 Elo over the example network in a 608-game 2 s + 0.02 s SPRT (cap reached, exact LLR +2.38, no faults), and its scale-270 version scored +37.9 ± 16.1 Elo over the unscaled residual in an 800-game SPRT (exact LLR +2.59, 3 time forfeits).
- Tested: `make check` runs the Rust tests and the page test, in CI.
