//! A handful of search results that must hold whatever the tuning.

use chess::eval::evaluate;
use chess::game::status;
use chess::notation::move_to_uci;
use chess::position::{Position, START_FEN};
use chess::search::{Limits, Searcher, MATE};
use chess::uci::{parse_go, search_limits};
use std::time::{Duration, Instant};

fn best(fen: &str, limits: Limits) -> (String, i32) {
    let mut pos = Position::from_fen(fen).unwrap();
    let outcome = Searcher::new(4).search(&mut pos, &limits, &mut |_| {});
    (move_to_uci(outcome.best.unwrap()), outcome.info.score)
}

fn depth(depth: i32) -> Limits {
    Limits { depth: Some(depth), ..Limits::default() }
}

/// The same position seen from the other side: colours swapped, board
/// turned upside down.
fn mirrored(fen: &str) -> String {
    let fields: Vec<&str> = fen.split(' ').collect();
    let swap_case = |text: &str| -> String {
        text.chars()
            .map(|c| if c.is_ascii_uppercase() { c.to_ascii_lowercase() } else { c.to_ascii_uppercase() })
            .collect()
    };
    let board: Vec<String> = fields[0].split('/').rev().map(swap_case).collect();
    let side = if fields[1] == "w" { "b" } else { "w" };
    format!("{} {side} {} - 0 1", board.join("/"), swap_case(fields[2]))
}

#[test]
fn evaluation_is_level_at_the_start_and_the_same_for_both_colours() {
    // Level apart from the bonus for having the move.
    assert_eq!(evaluate(&Position::start()), chess::weights::WEIGHTS[chess::eval::TEMPO].0);
    assert!(evaluate(&Position::from_fen("4k3/8/8/8/8/8/8/Q3K3 w - - 0 1").unwrap()) > 800);
    assert!(evaluate(&Position::from_fen("4k3/8/8/8/8/8/8/Q3K3 b - - 0 1").unwrap()) < -800);
    // Any term with a sign or table error for one colour breaks this.
    for fen in [
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "2kr3r/ppp2ppp/2n5/8/1b1P4/2N1PN2/PP3PPP/R4RK1 b - - 0 12",
        "4k3/1R6/8/8/8/8/4P3/4K3 w - - 0 1",
        "r3k2r/1pp1ppp1/8/8/8/8/1PP1PPP1/R3K2R w KQkq - 0 1",
    ] {
        let (pos, flipped) = (Position::from_fen(fen).unwrap(), Position::from_fen(&mirrored(fen)).unwrap());
        assert_eq!(evaluate(&pos), evaluate(&flipped), "{fen}");
    }
}

#[test]
fn finds_forced_mates_in_one_two_and_three() {
    assert_eq!(best("6k1/5ppp/8/8/8/8/8/R3K3 w - - 0 1", depth(3)), ("a1a8".into(), MATE - 1));
    // A queen sacrifice: 1.Qh6+ Kxh6 2.Bxf6 mate.
    let two = best("r1bq2r1/b4pk1/p1pp1p2/1p2pP2/1P2P1PB/3P4/1PPQ2P1/R3K2R w - - 0 1", depth(6));
    assert_eq!(two, ("d2h6".into(), MATE - 3));
    assert_eq!(best("r5rk/5p1p/5R2/4B3/8/8/7P/7K w - - 0 1", depth(8)), ("f6a6".into(), MATE - 5));
}

#[test]
fn takes_a_hanging_queen() {
    assert_eq!(best("4k3/8/8/3q4/8/8/3R4/4K3 w - - 0 1", depth(4)).0, "d2d5");
}

#[test]
fn always_returns_a_legal_move_however_tight_the_limit() {
    let tight = [
        Limits { move_time: Some(0.0), ..Limits::default() },
        Limits { nodes: Some(1), ..Limits::default() },
        depth(1),
    ];
    for limits in tight {
        let (text, _) = best(START_FEN, limits);
        assert!(chess::notation::find_move(&Position::start(), &text).is_some());
    }
}

#[test]
fn mates_with_king_and_rook_against_king() {
    let mut pos = Position::from_fen("8/8/8/3k4/8/8/8/KR6 w - - 0 1").unwrap();
    let mut searcher = Searcher::new(4);
    for _ in 0..80 {
        if status(&pos).over {
            break;
        }
        let m = searcher.search(&mut pos, &depth(8), &mut |_| {}).best.unwrap();
        pos.make(m);
    }
    let end = status(&pos);
    assert_eq!((end.reason, end.result), (Some("checkmate"), Some("white")));
}

#[test]
fn checkmate_on_the_hundredth_halfmove_still_wins() {
    assert_eq!(best("7k/8/6K1/8/8/8/8/1R6 w - - 99 80", depth(3)), ("b1b8".into(), MATE - 1));
}

#[test]
fn finds_mate_in_one_when_a_capture_is_tempting() {
    // 1.Ra8# beats 1.Bxd5.
    assert_eq!(best("6k1/5ppp/8/3n4/2B5/8/5PPP/R3K3 w - - 0 1", depth(4)), ("a1a8".into(), MATE - 1));
    // 1.Qxf7# is also a capture.
    let scholar = "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5Q2/PPPP1PPP/RNB1K1NR w KQkq - 0 1";
    assert_eq!(best(scholar, depth(4)), ("f3f7".into(), MATE - 1));
}

#[test]
fn wins_material_in_capture_and_promotion_positions() {
    let (m, score) = best("4k3/8/8/3q4/8/8/3R4/4K3 w - - 0 1", depth(6));
    assert_eq!(m, "d2d5");
    assert!(score > 500, "{score}");
    let (m, score) = best("4k3/1P6/8/8/8/8/8/4K3 w - - 0 1", depth(6));
    assert_eq!(m, "b7b8q");
    assert!(score > 800, "{score}");
}

#[test]
fn tactical_searches_always_return_a_legal_move() {
    let positions = [
        "4k3/8/8/3q4/8/8/3R4/4K3 w - - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "4k3/1P6/8/8/8/8/8/4K3 w - - 0 1",
        "r1bq1rk1/pp2ppbp/2np1np1/8/3NP3/2N1BP2/PPPQ2PP/R3KB1R w KQ - 3 9",
    ];
    for fen in positions {
        let mut pos = Position::from_fen(fen).unwrap();
        let outcome = Searcher::new(4).search(&mut pos, &depth(6), &mut |_| {});
        let m = outcome.best.unwrap();
        assert!(chess::movegen::legal_moves(&pos).as_slice().contains(&m), "{fen}");
    }
}

#[test]
fn low_eval_nodes_still_find_captures_and_mates() {
    let (m, _) = best("4k3/8/8/3q4/2P5/8/8/4K3 w - - 0 1", depth(6));
    assert_eq!(m, "c4d5");
    // Down material, but 1.Ra8# still wins.
    assert_eq!(best("6k1/5ppp/8/3n3n/8/8/8/R3K3 w - - 0 1", depth(4)), ("a1a8".into(), MATE - 1));
}

#[test]
fn a_losing_position_gets_a_legal_move_and_a_negative_score() {
    let fen = "4k3/8/8/8/8/8/8/Q3K3 b - - 0 1";
    let (m, score) = best(fen, depth(6));
    assert!(chess::notation::find_move(&Position::from_fen(fen).unwrap(), &m).is_some());
    assert!(score < 0, "{score}");
}

#[test]
fn stalemate_scores_zero_and_has_no_move() {
    let fen = "k7/2K5/1Q6/8/8/8/8/8 b - - 0 1";
    let mut pos = Position::from_fen(fen).unwrap();
    let outcome = Searcher::new(4).search(&mut pos, &depth(4), &mut |_| {});
    assert!(outcome.best.is_none());
    assert_eq!(outcome.info.score, 0);
}

#[test]
fn singular_search_is_deterministic_and_returns_legal_moves() {
    let fens = [
        "r1bq2r1/b4pk1/p1pp1p2/1p2pP2/1P2P1PB/3P4/1PPQ2P1/R3K2R w - - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "2kr3r/ppp2ppp/2n5/8/1b1P4/2N1PN2/PP3PPP/R4RK1 b - - 0 12",
    ];
    for fen in fens {
        let run = || {
            let mut pos = Position::from_fen(fen).unwrap();
            let mut searcher = Searcher::new(4);
            let outcome = searcher.search(&mut pos, &depth(6), &mut |_| {});
            let best = outcome.best.unwrap();
            assert!(chess::movegen::legal_moves(&pos).as_slice().contains(&best), "{fen}");
            (move_to_uci(best), outcome.info.score, outcome.info.nodes)
        };
        assert_eq!(run(), run(), "{fen}");
    }
}

#[test]
fn finds_the_tactic_after_a_tight_limited_search_on_the_same_searcher() {
    let fen = "r1bq2r1/b4pk1/p1pp1p2/1p2pP2/1P2P1PB/3P4/1PPQ2P1/R3K2R w - - 0 1";
    let mut pos = Position::from_fen(fen).unwrap();
    let mut searcher = Searcher::new(4);
    let tight = Limits { nodes: Some(1), ..Limits::default() };
    let first = searcher.search(&mut pos, &tight, &mut |_| {});
    let first = first.best.unwrap();
    assert!(chess::movegen::legal_moves(&pos).as_slice().contains(&first));
    let outcome = searcher.search(&mut pos, &depth(6), &mut |_| {});
    assert_eq!(move_to_uci(outcome.best.unwrap()), "d2h6");
}

#[test]
fn pv_starts_with_the_best_move_and_every_iteration_is_legal() {
    let positions = [
        START_FEN,
        "4k3/8/8/8/8/8/4r3/4K3 w - - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "r1bq2r1/b4pk1/p1pp1p2/1p2pP2/1P2P1PB/3P4/1PPQ2P1/R3K2R w - - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    ];
    for fen in positions {
        let mut pos = Position::from_fen(fen).unwrap();
        let mut infos = Vec::new();
        let outcome = Searcher::new(4).search(&mut pos, &depth(7), &mut |info| infos.push(info.clone()));
        let best = outcome.best.unwrap();
        assert!(chess::notation::find_move(&pos, &move_to_uci(best)).is_some(), "{fen}");
        assert_eq!(outcome.info.pv.first(), Some(&best), "{fen}");
        assert_eq!(infos.last().unwrap().pv.first(), Some(&best), "{fen}");
        assert!(infos.windows(2).all(|pair| pair[0].depth < pair[1].depth), "{fen}");
    }
}

#[test]
fn finds_a_mate_for_black_and_keeps_the_score_exact() {
    assert_eq!(best("r3k3/8/8/8/8/8/5PPP/6K1 b - - 0 1", depth(4)), ("a8a1".into(), MATE - 1));
}

#[test]
fn tight_limits_never_return_an_illegal_move_or_break_the_pv() {
    let positions = [
        START_FEN,
        "4k3/8/8/8/8/8/4r3/4K3 w - - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "r1bq2r1/b4pk1/p1pp1p2/1p2pP2/1P2P1PB/3P4/1PPQ2P1/R3K2R w - - 0 1",
    ];
    let limits = [
        Limits { move_time: Some(0.0), ..Limits::default() },
        Limits { move_time: Some(1.0), ..Limits::default() },
        Limits { nodes: Some(1), ..Limits::default() },
        Limits { nodes: Some(128), ..Limits::default() },
        Limits { nodes: Some(4_000), ..Limits::default() },
        depth(1),
    ];
    for fen in positions {
        for limit in &limits {
            let mut pos = Position::from_fen(fen).unwrap();
            let outcome = Searcher::new(1).search(&mut pos, limit, &mut |_| {});
            let m = outcome.best.unwrap();
            assert!(chess::notation::find_move(&pos, &move_to_uci(m)).is_some(), "{fen} {limit:?}");
            assert_eq!(outcome.info.pv.first(), Some(&m), "{fen} {limit:?}");
        }
    }
}

#[test]
fn a_reused_searcher_still_finds_the_same_mate() {
    let mut searcher = Searcher::new(4);
    let mut pos = Position::from_fen("r1bq2r1/b4pk1/p1pp1p2/1p2pP2/1P2P1PB/3P4/1PPQ2P1/R3K2R w - - 0 1").unwrap();
    let first = searcher.search(&mut pos, &depth(6), &mut |_| {});
    let second = searcher.search(&mut pos, &depth(8), &mut |_| {});
    assert_eq!(move_to_uci(first.best.unwrap()), "d2h6");
    assert_eq!(first.info.score, MATE - 3);
    assert_eq!(move_to_uci(second.best.unwrap()), "d2h6");
    assert_eq!(second.info.score, MATE - 3);
}

#[test]
fn search_is_deterministic_and_clears_cleanly() {
    let fens =
        ["r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", "4k3/8/8/8/8/8/4r3/4K3 w - - 0 1"];
    let limits = depth(6);
    let run = |searcher: &mut Searcher, fen: &str| {
        let mut pos = Position::from_fen(fen).unwrap();
        let out = searcher.search(&mut pos, &limits, &mut |_| {});
        let pv: Vec<String> = out.info.pv.iter().map(|&m| move_to_uci(m)).collect();
        (move_to_uci(out.best.unwrap()), out.info.score, out.info.nodes, pv)
    };
    for fen in fens {
        let first = run(&mut Searcher::new(4), fen);
        let mut fresh = Searcher::new(4);
        assert_eq!(run(&mut fresh, fen), first, "{fen}");
        let mut reused = Searcher::new(4);
        let _ = run(&mut reused, fen);
        reused.clear();
        assert_eq!(run(&mut reused, fen), first, "{fen}");
    }
}

#[test]
fn evades_checks_with_legal_moves() {
    for fen in ["4k3/8/8/8/8/8/4r3/4K3 w - - 0 1", "4k3/8/8/8/8/8/2n5/4K3 w - - 0 1"] {
        let mut pos = Position::from_fen(fen).unwrap();
        assert!(pos.in_check(), "{fen}");
        let out = Searcher::new(4).search(&mut pos, &depth(6), &mut |_| {});
        let text = move_to_uci(out.best.unwrap());
        assert!(chess::notation::find_move(&pos, &text).is_some(), "{fen}: {text}");
        assert!(out.info.score > -MATE, "{fen}");
    }
}

#[test]
fn reports_mate_and_stalemate_when_there_is_no_legal_move() {
    let mut mated = Position::from_fen("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1").unwrap();
    let out = Searcher::new(4).search(&mut mated, &depth(4), &mut |_| {});
    assert!(out.best.is_none());
    assert_eq!(out.info.score, -MATE);

    let mut stalemate = Position::from_fen("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1").unwrap();
    let out = Searcher::new(4).search(&mut stalemate, &depth(4), &mut |_| {});
    assert!(out.best.is_none());
    assert_eq!(out.info.score, 0);
}

#[test]
fn clock_limits_always_finish_with_a_legal_move() {
    let scenarios: [&[&str]; 6] = [
        &["wtime", "50"],
        &["wtime", "100", "winc", "20"],
        &["wtime", "200", "movestogo", "1"],
        &["btime", "50"],
        &["movetime", "40"],
        &["wtime", "0"],
    ];
    for tokens in scenarios {
        let go = parse_go(tokens);
        let side = if tokens[0] == "btime" { 1 } else { 0 };
        let limits = search_limits(&go, side);
        let started = Instant::now();
        let mut pos = Position::start();
        let outcome = Searcher::new(4).search(&mut pos, &limits, &mut |_| {});
        assert!(outcome.best.is_some(), "{tokens:?}");
        assert!(started.elapsed() < Duration::from_secs(1), "{tokens:?}");
        let text = move_to_uci(outcome.best.unwrap());
        assert!(chess::notation::find_move(&Position::start(), &text).is_some(), "{tokens:?}");
    }
}

#[test]
fn threads_setting_clamps_and_threads_one_matches_the_single_thread_bench() {
    let mut searcher = Searcher::new(4);
    assert_eq!(searcher.threads(), 1);
    searcher.set_threads(0);
    assert_eq!(searcher.threads(), 1);
    searcher.set_threads(4);
    assert_eq!(searcher.threads(), 4);
    searcher.set_threads(1000);
    assert_eq!(searcher.threads(), chess::search::MAX_THREADS);
    searcher.set_threads(1);
    assert_eq!(searcher.threads(), 1);

    let reference = chess::uci::bench(&mut Searcher::new(64), 6).0;
    assert_eq!(reference, 11912);
    let mut explicit = Searcher::new(64);
    explicit.set_threads(1);
    assert_eq!(chess::uci::bench(&mut explicit, 6).0, reference);
    explicit.set_threads(4);
    explicit.set_threads(1);
    assert_eq!(chess::uci::bench(&mut explicit, 6).0, reference);

    let mut mixed = Searcher::new(64);
    mixed.set_threads(4);
    let mut pos = Position::start();
    mixed.search(&mut pos, &depth(4), &mut |_| {});
    mixed.set_threads(1);
    assert_eq!(chess::uci::bench(&mut mixed, 6).0, reference);
}

#[test]
fn threads_resize_clear_and_switch_cleanup() {
    let mut searcher = Searcher::new(4);
    searcher.set_threads(4);
    let mut pos = Position::start();
    assert!(searcher.search(&mut pos, &depth(3), &mut |_| {}).best.is_some());
    searcher.clear();
    searcher.resize(2);
    assert!(searcher.search(&mut pos, &depth(3), &mut |_| {}).best.is_some());
    searcher.set_threads(2);
    assert!(searcher.search(&mut pos, &depth(3), &mut |_| {}).best.is_some());
    searcher.set_threads(1);
    let out = searcher.search(&mut pos, &depth(3), &mut |_| {});
    assert!(out.best.is_some());
    assert_eq!(searcher.threads(), 1);
}

#[test]
fn threads_two_and_four_search_smoke() {
    for threads in [2usize, 4] {
        let mut searcher = Searcher::new(4);
        searcher.set_threads(threads);
        let mut mate = Position::from_fen("6k1/5ppp/8/8/8/8/8/R3K3 w - - 0 1").unwrap();
        let mut depths = Vec::new();
        let out = searcher.search(&mut mate, &depth(6), &mut |info| depths.push(info.depth));
        assert_eq!(move_to_uci(out.best.unwrap()), "a1a8", "threads {threads}");
        assert_eq!(out.info.score, MATE - 1);
        assert!(out.info.nodes > 0);
        assert!(depths.windows(2).all(|pair| pair[0] < pair[1]), "threads {threads}: {depths:?}");

        let mut pos = Position::start();
        let mut depths = Vec::new();
        let out = searcher.search(&mut pos, &depth(5), &mut |info| depths.push(info.depth));
        let m = out.best.unwrap();
        assert!(chess::notation::find_move(&pos, &move_to_uci(m)).is_some(), "threads {threads}");
        assert!(out.info.nodes > 0);
        assert!(!depths.is_empty());
        assert!(depths.windows(2).all(|pair| pair[0] < pair[1]), "threads {threads}: {depths:?}");

        let tight =
            [Limits { nodes: Some(128), ..Limits::default() }, Limits { move_time: Some(0.0), ..Limits::default() }];
        for limits in tight {
            let mut pos = Position::start();
            let out = searcher.search(&mut pos, &limits, &mut |_| {});
            let m = out.best.unwrap();
            assert!(chess::notation::find_move(&pos, &move_to_uci(m)).is_some(), "threads {threads} {limits:?}");
        }
    }
}

#[test]
fn threads_stop_ends_all_workers() {
    let mut searcher = Searcher::new(4);
    searcher.set_threads(4);
    let stop = searcher.stop.clone();
    let handle = std::thread::spawn(move || {
        let mut pos = Position::start();
        let limits = Limits { move_time: Some(10_000.0), ..Limits::default() };
        let started = Instant::now();
        let outcome = searcher.search(&mut pos, &limits, &mut |_| {});
        (outcome, started.elapsed())
    });
    std::thread::sleep(Duration::from_millis(100));
    stop.store(true, std::sync::atomic::Ordering::Relaxed);
    let (outcome, elapsed) = handle.join().expect("search thread");
    assert!(elapsed < Duration::from_secs(5), "threads took {elapsed:?}");
    assert!(outcome.info.nodes > 0);
    let m = outcome.best.expect("a legal move");
    assert!(chess::notation::find_move(&Position::start(), &move_to_uci(m)).is_some());
}

#[test]
fn concurrent_searches_on_separate_searchers_stay_legal() {
    let fens = [
        START_FEN,
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "6k1/5ppp/8/8/8/8/8/R3K3 w - - 0 1",
    ];
    let barrier = std::sync::Arc::new(std::sync::Barrier::new(fens.len()));
    let handles: Vec<_> = fens
        .into_iter()
        .enumerate()
        .map(|(i, fen)| {
            let barrier = barrier.clone();
            std::thread::spawn(move || {
                let mut searcher = Searcher::new(4);
                searcher.set_threads(if i % 2 == 0 { 2 } else { 4 });
                let mut pos = Position::from_fen(fen).unwrap();
                barrier.wait();
                let outcome = searcher.search(&mut pos, &depth(4), &mut |_| {});
                let m = outcome.best.expect("a legal move");
                assert!(chess::notation::find_move(&pos, &move_to_uci(m)).is_some(), "{fen}");
                outcome.info.nodes
            })
        })
        .collect();
    for handle in handles {
        assert!(handle.join().expect("search thread") > 0);
    }
}
