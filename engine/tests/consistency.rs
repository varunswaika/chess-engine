//! Invariants over random games, searches and malformed input.

use chess::bitboard::WHITE;
use chess::eval::evaluate;
use chess::game::status;
use chess::movegen::legal_moves;
use chess::notation::move_to_uci;
use chess::position::{Move, Position, START_FEN};
use chess::search::{Limits, Searcher, MATE};
use chess::uci::{parse_go, parse_position, search_limits};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

fn assert_same(a: &Position, b: &Position) {
    assert_eq!(a.fen(), b.fen());
    assert_eq!(a.hash, b.hash);
    assert_eq!(a.pieces, b.pieces);
    assert_eq!(a.colours, b.colours);
    assert_eq!(a.board, b.board);
    assert_eq!(
        (a.side, a.castling, a.ep, a.halfmove, a.fullmove, a.mg, a.eg, a.phase),
        (b.side, b.castling, b.ep, b.halfmove, b.fullmove, b.mg, b.eg, b.phase)
    );
}

fn assert_same_history(a: &Position, b: &Position) {
    assert_same(a, b);
    assert_eq!(a.ply(), b.ply());
    assert_eq!(a.repetitions(), b.repetitions());
}

fn assert_move_and_undo(pos: &mut Position, m: Move) {
    let before = pos.clone();
    let mover = pos.side;
    let gives_check = pos.gives_check(m);
    pos.make(m);
    assert_eq!(pos.in_check(), gives_check, "gives_check for {} in {}", move_to_uci(m), before.fen());
    assert_eq!(pos.hash, pos.compute_hash(), "hash after {}", move_to_uci(m));
    assert_eq!(pos.attackers_to(pos.king_square(mover), pos.occupied()) & pos.colours[pos.side], 0);
    pos.unmake(m);
    assert_same_history(pos, &before);
}

fn mirrored(fen: &str) -> String {
    let fields: Vec<&str> = fen.split_whitespace().collect();
    let swap = |text: &str| -> String {
        text.chars()
            .map(|c| if c.is_ascii_uppercase() { c.to_ascii_lowercase() } else { c.to_ascii_uppercase() })
            .collect()
    };
    let board: Vec<String> = fields[0].split('/').rev().map(swap).collect();
    let side = if fields[1] == "w" { "b" } else { "w" };
    let castling = if fields[2] == "-" { "-".to_string() } else { swap(fields[2]) };
    format!("{} {side} {castling} - 0 1", board.join("/"))
}

#[test]
fn perft_positions_preserve_state_for_every_legal_move() {
    let lines: Vec<&str> = include_str!("perft.epd").lines().collect();
    assert_eq!(lines.len(), 22);
    for line in lines {
        let fen = line.split(';').next().unwrap().trim();
        let mut pos = Position::from_fen(fen).unwrap();
        assert_eq!(pos.hash, pos.compute_hash());
        let round_trip = Position::from_fen(&pos.fen()).unwrap();
        assert_same(&pos, &round_trip);
        for &m in legal_moves(&pos).as_slice() {
            assert_move_and_undo(&mut pos, m);
        }
    }
}

#[test]
fn random_games_keep_position_invariants() {
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    for _ in 0..10 {
        let mut pos = Position::start();
        for _ in 0..140 {
            assert_eq!(pos.hash, pos.compute_hash());
            let round_trip = Position::from_fen(&pos.fen()).unwrap();
            assert_same(&pos, &round_trip);
            if !pos.in_check() {
                let flip = Position::from_fen(&mirrored(&pos.fen())).unwrap();
                assert_eq!(evaluate(&pos), evaluate(&flip), "eval mirror {}", pos.fen());
            }
            let state = status(&pos);
            assert_eq!(state.check, pos.in_check());
            let list = legal_moves(&pos);
            if list.is_empty() {
                assert!(state.over);
                assert!(matches!(state.reason, Some("checkmate" | "stalemate")));
                break;
            }
            assert!(list.len() <= 218);
            if state.over {
                assert!(matches!(
                    state.reason,
                    Some("threefold repetition" | "fifty-move rule" | "insufficient material")
                ));
                break;
            }
            for &m in list.as_slice() {
                assert_move_and_undo(&mut pos, m);
            }
            if !pos.in_check() {
                let before = pos.clone();
                pos.make_null();
                assert_eq!(pos.hash, pos.compute_hash());
                pos.unmake_null();
                assert_same_history(&pos, &before);
            }
            let m = list.as_slice()[rng.below(list.len() as u64) as usize];
            pos.make(m);
        }
    }
}

#[test]
fn random_searches_with_tiny_limits_return_legal_moves() {
    let mut rng = Rng(0x2545_f491_4f6c_dd1d);
    let mut searcher = Searcher::new(1);
    for i in 0..24 {
        let mut pos = Position::start();
        for _ in 0..rng.below(24) {
            let list = legal_moves(&pos);
            if list.is_empty() {
                break;
            }
            pos.make(list.as_slice()[rng.below(list.len() as u64) as usize]);
        }
        let before = pos.clone();
        let depth = (i % 5 != 0).then(|| 1 + rng.below(3) as i32);
        let nodes = if depth.is_none() || i % 3 == 0 { Some(rng.below(250)) } else { None };
        let move_time = if (depth.is_none() || i % 4 == 0) && i % 2 == 0 { Some(rng.below(3) as f64) } else { None };
        let soft_time = if i % 6 == 0 { Some(rng.below(2) as f64) } else { None };
        let limits = Limits { depth, nodes, move_time, soft_time };
        let legal = legal_moves(&pos);
        let outcome = searcher.search(&mut pos, &limits, &mut |_| {});
        assert_same_history(&pos, &before);
        match outcome.best {
            Some(m) => assert!(legal.as_slice().contains(&m), "illegal bestmove {}", move_to_uci(m)),
            None => assert!(legal.is_empty()),
        }
        assert!(outcome.info.score.abs() <= MATE);
        assert!(outcome.info.time.is_finite() && outcome.info.time >= 0.0);
        let mut line = pos.clone();
        for &m in &outcome.info.pv {
            let list = legal_moves(&line);
            assert!(list.as_slice().contains(&m), "illegal pv move {}", move_to_uci(m));
            line.make(m);
        }
    }

    for (fen, checkmate) in [
        ("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1", false),
        ("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3", true),
    ] {
        let mut pos = Position::from_fen(fen).unwrap();
        for limits in [
            Limits { depth: Some(1), ..Limits::default() },
            Limits { nodes: Some(0), ..Limits::default() },
            Limits { move_time: Some(0.0), ..Limits::default() },
        ] {
            let outcome = Searcher::new(1).search(&mut pos, &limits, &mut |_| {});
            assert!(outcome.best.is_none());
            assert_eq!(outcome.info.score, if checkmate { -MATE } else { 0 });
        }
    }
}

#[test]
fn random_input_parsing_does_not_panic() {
    let mut rng = Rng(0xdead_beef_cafe_f00d);
    let words = [
        "uci",
        "isready",
        "go",
        "depth",
        "nodes",
        "movetime",
        "wtime",
        "btime",
        "winc",
        "binc",
        "movestogo",
        "infinite",
        "perft",
        "position",
        "startpos",
        "fen",
        "moves",
        "e2e4",
        "e7e8q",
        "a1a1",
        "0000",
        "-1",
        "0",
        "1",
        "4294967297",
        "999999999999999999999999",
        "abc",
        "w",
        "b",
        "KQkq",
        "-",
        "3",
    ];
    for _ in 0..2000 {
        let n = rng.below(8) as usize;
        let tokens: Vec<&str> = (0..n).map(|_| words[rng.below(words.len() as u64) as usize]).collect();
        let go = parse_go(&tokens);
        let _ = search_limits(&go, WHITE);
        let _ = search_limits(&go, 1);
        let _ = parse_position(&tokens);
        let _ = Position::from_fen(&tokens.join(" "));
    }
    let chars: Vec<char> = "pnbrqkPNBRQK1234567809/- wbKQkqabcdefgh018".chars().collect();
    for _ in 0..1000 {
        let n = rng.below(40) as usize;
        let text: String = (0..n).map(|_| chars[rng.below(chars.len() as u64) as usize]).collect();
        if let Ok(pos) = Position::from_fen(&text) {
            assert_eq!(pos.hash, pos.compute_hash());
        }
        let _ = parse_position(&["fen", &text]);
        let _ = parse_position(&["startpos", "moves", &text]);
    }

    let huge = parse_go(&["depth", "4294967297"]);
    assert_eq!(search_limits(&huge, WHITE).depth, Some(i32::MAX));
    let zero_nodes = parse_go(&["nodes", "-1"]);
    assert_eq!(search_limits(&zero_nodes, WHITE).nodes, Some(0));
    let zero_depth = parse_go(&["depth", "0"]);
    assert_eq!(search_limits(&zero_depth, WHITE).depth, Some(0));
    let clock = parse_go(&["wtime", "1000", "btime", "1000", "winc", "10", "binc", "10"]);
    let limits = search_limits(&clock, WHITE);
    assert!(limits.soft_time.is_some() && limits.move_time.is_some());
    assert!(parse_position(&["startpos"]).is_ok());
    assert_eq!(parse_position(&["startpos"]).unwrap().fen(), START_FEN);
}
