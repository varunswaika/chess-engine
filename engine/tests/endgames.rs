//! Endgame evaluation and search: basic mates, pawn endings and draw scaling.

use chess::eval::{evaluate, scale_factor};
use chess::game::status;
use chess::position::Position;
use chess::search::{Limits, Searcher, MATE};

fn pos(fen: &str) -> Position {
    Position::from_fen(fen).expect("a valid FEN")
}

fn depth(depth: i32) -> Limits {
    Limits { depth: Some(depth), ..Limits::default() }
}

fn best(fen: &str, limits: Limits) -> (String, i32) {
    let mut board = pos(fen);
    let outcome = Searcher::new(4).search(&mut board, &limits, &mut |_| {});
    (chess::notation::move_to_uci(outcome.best.unwrap()), outcome.info.score)
}

/// The same position seen from the other side: colours swapped, board
/// turned upside down. Counters stay as they are.
fn mirrored(fen: &str) -> String {
    let fields: Vec<&str> = fen.split_whitespace().collect();
    let swap_case = |text: &str| -> String {
        text.chars()
            .map(|c| if c.is_ascii_uppercase() { c.to_ascii_lowercase() } else { c.to_ascii_uppercase() })
            .collect()
    };
    let board: Vec<String> = fields[0].split('/').rev().map(swap_case).collect();
    let side = if fields[1] == "w" { "b" } else { "w" };
    format!("{} {side} {} - {} {}", board.join("/"), swap_case(fields[2]), fields[4], fields[5])
}

#[test]
fn dead_positions_and_safe_draws_evaluate_to_zero() {
    for fen in [
        "8/8/4k3/8/8/4K3/8/8 w - - 0 1",  // K vs K
        "8/8/4k3/8/8/4KB2/8/8 w - - 0 1", // K+B vs K
        "8/8/4k3/8/8/4KN2/8/8 w - - 0 1", // K+N vs K
        "7k/8/8/8/8/8/8/KB3n2 w - - 0 1", // K+B vs K+N
        "7k/8/8/8/8/8/8/KNN5 w - - 0 1",  // K+NN vs K
        "7k/8/8/8/8/8/7P/5B1K w - - 0 1", // wrong bishop and rook pawn
    ] {
        assert_eq!(evaluate(&pos(fen)), 0, "{fen}");
    }
    let same_colour = pos("7k/8/8/8/8/2b5/8/K1B5 w - - 0 1");
    assert!(same_colour.insufficient_material());
    let opposite_colour = pos("2b4k/8/8/8/4P3/8/8/K1B5 w - - 0 1");
    assert!(!opposite_colour.insufficient_material());
}

#[test]
fn drawish_material_and_the_fifty_move_clock_scale_the_score() {
    let ocb = pos("2b4k/8/8/8/4P3/8/8/K1B5 w - - 0 1");
    assert_eq!(scale_factor(&ocb), 75);
    let rook_ending = pos("r3k3/8/8/8/4P3/8/8/1K5R w - - 0 1");
    assert_eq!(scale_factor(&rook_ending), 75);
    let level_rook_ending = pos("r3k3/8/8/4p3/4P3/8/8/1K5R w - - 0 1");
    assert_eq!(scale_factor(&level_rook_ending), 100);
    let krk = pos("7k/8/8/8/8/8/8/KR6 w - - 0 1");
    assert_eq!(scale_factor(&krk), 100);
    let late = pos("7k/8/8/8/8/8/8/KR6 w - - 90 1");
    assert_eq!(scale_factor(&late), 50);
    let full = pos("7k/8/8/8/8/8/8/KR6 w - - 100 1");
    assert_eq!(scale_factor(&full), 0);
    assert_eq!(evaluate(&full), 0);
    let normal = evaluate(&krk);
    let brisk = evaluate(&late);
    assert!(normal.abs() > brisk.abs());
    assert_eq!(normal.signum(), brisk.signum());
}

#[test]
fn mop_up_drives_the_lone_king_to_the_edge_and_brings_kings_closer() {
    let centre = evaluate(&pos("8/8/8/4k3/8/8/8/KR6 w - - 0 1"));
    let edge = evaluate(&pos("4k3/8/8/8/8/8/8/KR6 w - - 0 1"));
    let corner = evaluate(&pos("7k/8/8/8/8/8/8/KR6 w - - 0 1"));
    let close = evaluate(&pos("7k/8/8/8/8/8/6K1/1R6 w - - 0 1"));
    assert!(edge > centre, "{edge} > {centre}");
    assert!(corner > edge, "{corner} > {edge}");
    assert!(close > corner, "{close} > {corner}");
}

#[test]
fn bishop_and_knight_mop_up_drives_king_to_the_right_corner() {
    let right = evaluate(&pos("7k/8/5K2/4N3/8/8/8/2B5 w - - 0 1"));
    let wrong = evaluate(&pos("k7/8/5K2/4N3/8/8/8/2B5 w - - 0 1"));
    assert!(right > wrong + 50, "{right} vs {wrong}");
}

#[test]
fn endgame_evaluation_is_symmetric() {
    for fen in [
        "7k/8/8/8/8/6K1/8/1R6 w - - 0 1",
        "8/8/8/4k3/8/8/8/4K2Q w - - 0 1",
        "7k/8/5K2/4N3/8/8/8/2B5 w - - 0 1",
        "k7/8/5K2/4N3/8/8/8/2B5 b - - 0 1",
        "4k3/8/8/4P3/8/8/8/4K3 b - - 0 1",
        "2b4k/8/8/8/4P3/8/8/K1B5 w - - 0 1",
        "r3k3/8/8/4p3/4P3/8/8/1K5R w - - 0 1",
        "7k/8/8/8/8/8/7P/5B1K w - - 0 1",
        "7k/8/8/8/8/8/8/KR6 w - - 90 1",
    ] {
        let a = pos(fen);
        let b = pos(&mirrored(fen));
        assert_eq!(evaluate(&a), evaluate(&b), "{fen}");
        assert_eq!(scale_factor(&a), scale_factor(&b), "{fen}");
    }
}

#[test]
fn mates_with_king_and_queen_against_king() {
    let mut board = pos("8/8/8/4k3/8/8/8/4K2Q w - - 0 1");
    let mut searcher = Searcher::new(4);
    for _ in 0..30 {
        if status(&board).over {
            break;
        }
        let m = searcher.search(&mut board, &depth(6), &mut |_| {}).best.unwrap();
        board.make(m);
    }
    let end = status(&board);
    assert_eq!((end.reason, end.result), (Some("checkmate"), Some("white")));
}

#[test]
fn king_and_pawn_endings() {
    // Promotion is seen at once.
    let (promotion, score) = best("7k/4P3/8/8/8/8/8/4K3 w - - 0 1", depth(4));
    assert_eq!(promotion, "e7e8q");
    assert!(score > 500, "{score}");
    // Rook pawn in the corner: all king moves abandon the pawn or stalemate.
    let (_, draw) = best("k7/P7/1K6/8/8/8/8/8 w - - 0 1", depth(6));
    assert_eq!(draw, 0);
}

#[test]
fn fifty_move_rule_is_respected_in_search() {
    // Checkmate on the hundredth half-move still wins.
    assert_eq!(best("7k/8/6K1/8/8/8/8/1R6 w - - 99 80", depth(4)), ("b1b8".to_string(), MATE - 1));
    // A position already at the fifty-move limit is a draw, though a legal
    // move is still returned.
    let mut board = pos("7k/8/8/8/8/8/8/KR6 w - - 100 80");
    let outcome = Searcher::new(4).search(&mut board, &depth(4), &mut |_| {});
    assert_eq!(outcome.info.score, 0);
    assert!(outcome.best.is_some());
}
