# Status

Working, as of 6 December 2026.

- Strength: about 2890 (2888 ± 20, 95%) on Stockfish's `UCI_Elo` scale. Measured with fastchess against Stockfish 19 limited to `UCI_Elo` 2700, 2800 and 2900, at 10 s + 0.1 s, with `8moves_v3` openings played with both colours, 900 games. `STRENGTH.md` has the full method.
- Tested: `make check` runs the Rust tests and the page test, in CI.
