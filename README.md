# Chess engine

A chess engine in Rust with alpha-beta search and UCI, and a browser board that runs it as WebAssembly.

**About 3232** on Stockfish's strength-limited `UCI_Elo` scale, at 10 s + 0.1 s a game
(3232 ± 18 at 95%, from 900 games with the example width-512 residual network), scoring 54.3%
against Stockfish 19's maximum setting `UCI_Elo` 3190. `STRENGTH.md` says how it was measured
and what the number does and does not mean.

![The board page in the browser: a game against the engine at level 5 of 8](docs/screenshot.png)

## Try it

[varunswaika.github.io/chess-engine](https://varunswaika.github.io/chess-engine/). As a UCI engine for a chess GUI:

```
cargo build --release --manifest-path engine/Cargo.toml
engine/target/release/uci
engine/target/release/uci explain 8   # each move's score and line, and the threat
```

## Build and test

You need Node 22 or newer and Rust (stable).

```
npm install     # lint and format tools only
npm start       # the page at http://localhost:8000/
npm test        # Rust tests and the page test
npm run perft:suite   # the move generator against engine/tests/perft.epd
make lint       # clippy, eslint, rustfmt and prettier
```

How it works, and its limits: [docs/how-it-works.md](docs/how-it-works.md). The page, UCI options and rebuilding `engine.wasm`: [docs/usage.md](docs/usage.md).

Rewrite of a 2021 Pygame game. MIT licence.
