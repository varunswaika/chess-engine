# Status

Working, as of 17 December 2026.

- Strength: **3232 ± 18** (95%) on Stockfish's `UCI_Elo` scale. Measured with fastchess against Stockfish 19 limited to `UCI_Elo` 3000, 3100 and 3190, at 10 s + 0.1 s, with `8moves_v3` openings played with both colours, 900 games, using `engine/nets/net-512-residual.bin`. Score against 3190 was 54.3% (+30 ± 28 Elo); slope 1.07 ± 0.12, 50% crossing 3224 ± 30. Six fault pairs (7 time forfeits: engine 1, Stockfish 6) occurred under heavy host load; without them the rating is 3230 ± 18 (888 games). `STRENGTH.md` has the full method.
- Development: optional NNUE evaluation (`EvalFile`, example networks in `engine/nets/net-64.bin`, `engine/nets/net-64-residual.bin` and the strongest `engine/nets/net-512-residual.bin`), Stockfish-19 static-eval distillation trainer and labeller, width 512 with runtime AVX2 kernels, Lazy SMP `Threads` 1–64, opening book, Syzygy root probing, and search/speed improvements (~+35% NPS bit-identical, 3.27M NPS single-thread width-512; 19.9M NPS at 8 threads).
- Tested: `make check` runs the Rust tests and the page test, in CI.
