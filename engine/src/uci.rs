//! The Universal Chess Interface: parsing and formatting as pure functions,
//! and the program loop that reads standard input while a search runs on
//! its own thread, so that `stop` and `isready` are answered at once.

use crate::bitboard::WHITE;
use crate::game::position_from_moves;
use crate::notation::move_to_uci;
use crate::position::{Position, START_FEN};
use crate::search::{Info, Limits, MATE, MATE_BOUND};

pub const ENGINE_NAME: &str = "Chess 2.0";
pub const ENGINE_AUTHOR: &str = "Varun Agarwal";

/// The numbers given to `go`.
#[derive(Debug, Default, PartialEq)]
pub struct Go {
    pub depth: Option<u64>,
    pub nodes: Option<u64>,
    pub movetime: Option<u64>,
    pub wtime: Option<u64>,
    pub btime: Option<u64>,
    pub winc: Option<u64>,
    pub binc: Option<u64>,
    pub movestogo: Option<u64>,
    pub infinite: bool,
}

/// A whole number in a `go` command. Negative clocks count as no time left;
/// positive values above `i64::MAX` are kept rather than read as absent.
fn parse_number(token: &str) -> Option<u64> {
    if let Some(digits) = token.strip_prefix('-') {
        return digits.parse::<u128>().ok().map(|_| 0);
    }
    token.parse::<u64>().ok()
}

pub fn parse_go(tokens: &[&str]) -> Go {
    let mut go = Go { infinite: tokens.contains(&"infinite"), ..Go::default() };
    for pair in tokens.windows(2) {
        let Some(value) = parse_number(pair[1]) else { continue };
        let value = Some(value);
        match pair[0] {
            "depth" => go.depth = value,
            "nodes" => go.nodes = value,
            "movetime" => go.movetime = value,
            "wtime" => go.wtime = value,
            "btime" => go.btime = value,
            "winc" => go.winc = value,
            "binc" => go.binc = value,
            "movestogo" => go.movestogo = value,
            _ => {}
        }
    }
    go
}

/// Time kept back from the clock for scheduling, pipes and the GUI.
const MOVE_OVERHEAD_MS: f64 = 30.0;
/// Moves the remaining clock is spread over when `movestogo` is not given.
const MOVES_LEFT: f64 = 25.0;
/// Upper bound on the `movestogo` horizon.
const MAX_MOVES_TO_GO: u64 = 50;
/// Fraction of the increment treated as available on this move.
const INCREMENT_SHARE: f64 = 0.75;
/// Hard limit as a multiple of the soft target, and as a share of usable time.
const HARD_SCALE: f64 = 3.0;
const HARD_TIME_SHARE: f64 = 0.5;
/// Keep the soft limit below the hard limit so a move can stop cleanly.
const SOFT_OF_HARD: f64 = 0.9;

/// Stockfish 19's time allocation shape by game ply and clock, used only as
/// a relative factor between ply 20 and the current ply so the existing
/// base share and its tests stay calibrated.
fn stockfish_opt_scale(clock: f64, increment: f64, movestogo: Option<u64>, ply: usize) -> f64 {
    let scaled_time = clock.max(1.0);
    let mut mtg = movestogo.map_or(50u64, |m| m.min(50));
    if movestogo.is_none() && scaled_time < 1000.0 {
        mtg = ((scaled_time * 0.05) as u64).max(1);
    }
    let time_left = (scaled_time
        + increment * mtg.saturating_sub(1) as f64
        - MOVE_OVERHEAD_MS * (2 + mtg) as f64)
        .max(1.0);
    if movestogo.is_none() {
        let log_time = (scaled_time / 1000.0).log10();
        let opt_constant = (0.0029869 + 0.00033554 * log_time).min(0.004905);
        let opt_scale = 0.012112
            + (ply as f64 + 3.22713).powf(0.46866) * opt_constant;
        let original_adjust = (0.3272 * time_left.log10() - 0.4141).max(0.01);
        (opt_scale.min(0.19404 * scaled_time / time_left) * original_adjust).max(1e-9)
    } else {
        let moves = mtg as f64;
        ((0.88 + ply as f64 / 116.4) / moves).min(0.88 * scaled_time / time_left).max(1e-9)
    }
}

/// Turns `go` parameters into limits for the search. With a clock, plan to
/// spend a share of the remaining time plus most of the increment, scaled
/// down when behind on the clock and by the game phase as in Stockfish 19.
/// The soft limit is where the search stops deepening; the hard limit
/// catches an iteration that runs long and keeps `MOVE_OVERHEAD_MS` in
/// reserve so the clock is never flagged.
pub fn search_limits(go: &Go, side: usize) -> Limits {
    search_limits_at_ply(go, side, 20)
}

/// The same limits for a given game ply from the start position.
pub fn search_limits_at_ply(go: &Go, side: usize, game_ply: usize) -> Limits {
    let mut limits = Limits {
        depth: go.depth.map(|d| d.min(i32::MAX as u64) as i32),
        nodes: go.nodes,
        move_time: None,
        soft_time: None,
    };

    if go.infinite {
        return limits;
    }
    if let Some(movetime) = go.movetime {
        limits.move_time = Some((movetime as f64 - MOVE_OVERHEAD_MS).max(0.0));
        return limits;
    }

    let (clock, increment, opponent) = if side == WHITE {
        (go.wtime, go.winc.unwrap_or(0), go.btime)
    } else {
        (go.btime, go.binc.unwrap_or(0), go.wtime)
    };
    let Some(clock) = clock else { return limits };
    let (clock, increment) = (clock as f64, increment as f64);
    let movestogo = go.movestogo.filter(|&m| m > 0);
    let moves_left = movestogo.map_or(MOVES_LEFT, |m| m.min(MAX_MOVES_TO_GO) as f64 + 1.0);
    let reference = stockfish_opt_scale(clock, increment, movestogo, 20);
    let ply_scale = (stockfish_opt_scale(clock, increment, movestogo, game_ply) / reference).clamp(0.5, 1.5);
    let mut share = (clock / moves_left + increment * INCREMENT_SHARE) * ply_scale;

    // Behind on the clock, save time. Not at the last move of a time control,
    // where the opponent's clock may already include the next cycle.
    if let (Some(opponent), false) = (opponent, movestogo == Some(1)) {
        let opponent = opponent as f64;
        let advantage = (clock - opponent) / (1.0 + clock + opponent);
        share *= 1.0 + 0.9 * advantage.min(0.0);
    }

    let available = (clock - MOVE_OVERHEAD_MS).max(0.0);
    let hard = (share * HARD_SCALE).min(available * HARD_TIME_SHARE).max(0.0);
    let soft = share.min(hard * SOFT_OF_HARD).min(available).max(0.0);
    limits.soft_time = Some(soft);
    limits.move_time = Some(hard);
    limits
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitboard::{BLACK, WHITE};

    fn limits(tokens: &[&str], side: usize) -> Limits {
        search_limits(&parse_go(tokens), side)
    }

    fn limits_at(tokens: &[&str], side: usize, ply: usize) -> Limits {
        search_limits_at_ply(&parse_go(tokens), side, ply)
    }

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-9
    }

    #[test]
    fn parse_go_reads_clocks_and_tolerates_odd_values() {
        let go = parse_go(&[
            "wtime",
            "1000",
            "btime",
            "-50",
            "winc",
            "20",
            "binc",
            "-5",
            "movestogo",
            "3",
            "depth",
            "12",
            "nodes",
            "99",
            "movetime",
            "7",
        ]);
        assert_eq!((go.wtime, go.btime), (Some(1000), Some(0)));
        assert_eq!((go.winc, go.binc), (Some(20), Some(0)));
        assert_eq!(go.movestogo, Some(3));
        assert_eq!(go.depth, Some(12));
        assert_eq!(go.nodes, Some(99));
        assert_eq!(go.movetime, Some(7));
        assert!(!go.infinite);

        assert_eq!(parse_go(&[]), Go::default());
        assert!(parse_go(&["wtime", "10", "infinite"]).infinite);
        assert!(parse_go(&["infinite"]).infinite);
        assert_eq!(parse_go(&["wtime"]).wtime, None);
        assert_eq!(parse_go(&["wtime", "abc"]).wtime, None);
        assert_eq!(parse_go(&["foo", "5", "depth", "3"]).depth, Some(3));

        let max = u64::MAX.to_string();
        assert_eq!(parse_go(&["wtime", &max]).wtime, Some(u64::MAX));
        assert_eq!(parse_go(&["wtime", "-999999999999999999999999999999"]).wtime, Some(0));
    }

    #[test]
    fn search_limits_spreads_time_over_sudden_death_and_movestogo() {
        let sudden = limits(&["wtime", "5000", "winc", "50"], WHITE);
        assert!(close(sudden.soft_time.unwrap(), 237.5));
        assert!(close(sudden.move_time.unwrap(), 712.5));
        assert_eq!(sudden.depth, None);
        assert_eq!(sudden.nodes, None);

        let black = limits(&["wtime", "100", "btime", "5000", "binc", "50"], BLACK);
        assert_eq!(black.soft_time, limits(&["btime", "5000", "binc", "50"], BLACK).soft_time);

        let moves = limits(&["wtime", "5000", "winc", "50", "movestogo", "9"], WHITE);
        assert!(close(moves.soft_time.unwrap(), 537.5));
        assert!(close(moves.move_time.unwrap(), 1612.5));

        let last = limits(&["wtime", "5000", "winc", "50", "movestogo", "1"], WHITE);
        assert!(close(last.soft_time.unwrap(), 2236.5));
        assert!(close(last.move_time.unwrap(), 2485.0));

        let none = limits(&["wtime", "5000", "winc", "50", "movestogo", "0"], WHITE);
        assert!(close(none.soft_time.unwrap(), sudden.soft_time.unwrap()));
        assert!(close(none.move_time.unwrap(), sudden.move_time.unwrap()));
    }

    #[test]
    fn search_limits_keeps_overhead_and_caps_increment_heavy_clocks() {
        let low = limits(&["wtime", "100"], WHITE);
        assert!(close(low.soft_time.unwrap(), 4.0));
        assert!(close(low.move_time.unwrap(), 12.0));
        assert!(low.move_time.unwrap() <= 100.0 - MOVE_OVERHEAD_MS);

        for clock in ["0", "10", "30", "31", "50", "100", "1000"] {
            let l = limits(&["wtime", clock, "winc", "5000"], WHITE);
            let (soft, hard) = (l.soft_time.unwrap(), l.move_time.unwrap());
            assert!(soft <= hard + 1e-9, "{clock}: {soft} > {hard}");
            let clock = clock.parse::<f64>().unwrap();
            assert!(hard <= ((clock - MOVE_OVERHEAD_MS).max(0.0)) * HARD_TIME_SHARE + 1e-9);
        }
        let tiny = limits(&["wtime", "20"], WHITE);
        assert_eq!((tiny.soft_time, tiny.move_time), (Some(0.0), Some(0.0)));
    }

    #[test]
    fn search_limits_saves_time_when_behind_on_the_clock() {
        let equal = limits(&["wtime", "1000", "btime", "1000"], WHITE);
        let behind = limits(&["wtime", "1000", "btime", "10000"], WHITE);
        let ahead = limits(&["wtime", "1000", "btime", "100"], WHITE);
        assert!(behind.soft_time.unwrap() < equal.soft_time.unwrap());
        assert_eq!(ahead.soft_time, equal.soft_time);

        // At the last move before a time control the opponent's clock may
        // already include the next cycle, so no time-advantage scaling.
        let last_equal = limits(&["wtime", "1000", "btime", "1000", "movestogo", "1"], WHITE);
        let last_behind = limits(&["wtime", "1000", "btime", "10000", "movestogo", "1"], WHITE);
        assert_eq!(last_behind.soft_time, last_equal.soft_time);
    }

    #[test]
    fn search_limits_scales_with_game_ply() {
        let early = limits_at(&["wtime", "10000", "winc", "100"], WHITE, 0);
        let middle = limits_at(&["wtime", "10000", "winc", "100"], WHITE, 20);
        let late = limits_at(&["wtime", "10000", "winc", "100"], WHITE, 60);
        assert!(early.soft_time.unwrap() < middle.soft_time.unwrap());
        assert!(middle.soft_time.unwrap() < late.soft_time.unwrap());
        assert_eq!(middle.soft_time, limits(&["wtime", "10000", "winc", "100"], WHITE).soft_time);
        assert!(early.soft_time.unwrap() <= early.move_time.unwrap());
        assert!(late.soft_time.unwrap() <= late.move_time.unwrap());

        let moves_early = limits_at(&["wtime", "10000", "winc", "100", "movestogo", "20"], WHITE, 0);
        let moves_late = limits_at(&["wtime", "10000", "winc", "100", "movestogo", "20"], WHITE, 80);
        assert!(moves_early.soft_time.unwrap() < moves_late.soft_time.unwrap());

        // Very early and very late plies stay finite and ordered.
        let start = Position::start();
        assert_eq!(start.game_ply(), 0);
        let black = Position::from_fen("4k3/8/8/8/8/8/8/4K3 b - - 0 10").unwrap();
        assert_eq!(black.game_ply(), 19);
    }

    #[test]
    fn search_limits_handles_movetime_infinite_depth_and_huge_numbers() {
        let mt = limits(&["movetime", "1000", "wtime", "10"], WHITE);
        assert_eq!(mt.move_time, Some(1000.0 - MOVE_OVERHEAD_MS));
        assert_eq!(mt.soft_time, None);
        assert_eq!(limits(&["movetime", "20"], WHITE).move_time, Some(0.0));
        assert_eq!(limits(&["movetime", "0"], WHITE).move_time, Some(0.0));

        let inf = limits(&["infinite", "wtime", "1000", "movetime", "100", "depth", "4"], WHITE);
        assert_eq!((inf.soft_time, inf.move_time), (None, None));
        assert_eq!(inf.depth, Some(4));

        let max_depth = limits(&["depth", "18446744073709551615"], WHITE);
        assert_eq!(max_depth.depth, Some(i32::MAX));
        assert_eq!(limits(&["nodes", "0"], WHITE).nodes, Some(0));
        assert_eq!(limits(&["nodes", "77"], WHITE).nodes, Some(77));
        let empty = limits(&[], WHITE);
        assert_eq!((empty.depth, empty.nodes, empty.soft_time, empty.move_time), (None, None, None, None));

        let big = u64::MAX.to_string();
        let huge = limits(&["wtime", &big, "btime", &big, "winc", &big, "binc", &big, "movestogo", &big], WHITE);
        assert!(huge.soft_time.unwrap().is_finite());
        assert!(huge.move_time.unwrap().is_finite());
        assert!(huge.soft_time.unwrap() <= huge.move_time.unwrap());
        assert!(huge.move_time.unwrap() > 0.0);
    }
}

/// "position startpos moves e2e4" or "position fen <six fields> moves ...".
pub fn parse_position(tokens: &[&str]) -> Result<Position, String> {
    let split = tokens.iter().position(|&t| t == "moves").unwrap_or(tokens.len());
    let (head, moves) = (&tokens[..split], tokens.get(split + 1..).unwrap_or(&[]));
    match head.first() {
        Some(&"startpos") => position_from_moves(START_FEN, moves),
        Some(&"fen") if head.len() > 1 => position_from_moves(&head[1..].join(" "), moves),
        _ => Err("expected \"startpos\" or \"fen\"".into()),
    }
}

/// Moves to mate, positive when the side to move is mating; `None` for an
/// ordinary score.
pub fn mate_in(score: i32) -> Option<i32> {
    if score >= MATE_BOUND {
        Some((MATE - score + 1) / 2)
    } else if score <= -MATE_BOUND {
        Some(-(MATE + score + 1) / 2)
    } else {
        None
    }
}

pub fn format_score(score: i32) -> String {
    match mate_in(score) {
        Some(moves) => format!("mate {moves}"),
        None => format!("cp {score}"),
    }
}

pub fn format_info(info: &Info) -> String {
    let nps = (info.nodes as f64 * 1000.0 / info.time.max(1.0)) as u64;
    let mut line = format!(
        "info depth {} score {} nodes {} nps {} time {}",
        info.depth,
        format_score(info.score),
        info.nodes,
        nps,
        info.time as u64
    );
    if !info.pv.is_empty() {
        line.push_str(" pv");
        for &m in &info.pv {
            line.push(' ');
            line.push_str(&move_to_uci(m));
        }
    }
    line
}

#[cfg(not(target_arch = "wasm32"))]
pub use program::{bench, run};

#[cfg(not(target_arch = "wasm32"))]
mod program {
    use super::*;
    use crate::book::Book;
    use crate::clock::now_ms;
    use crate::explain::{explain, explain_text};
    use crate::movegen::perft;
    use crate::search::{Searcher, MAX_THREADS};
    use std::io::BufRead;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};
    use std::thread::{self, JoinHandle};
    use std::time::{Duration, SystemTime, UNIX_EPOCH};

    const DEFAULT_HASH: usize = 64;
    const DEFAULT_BOOK_DEPTH: usize = 16;
    const MAX_BOOK_DEPTH: usize = 64;

    const BENCH_POSITIONS: [&str; 8] = [
        START_FEN,
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
        "r1bq1rk1/pp2ppbp/2np1np1/8/3NP3/2N1BP2/PPPQ2PP/R3KB1R w KQ - 3 9",
        "8/5pk1/6p1/1p2P2p/1P3P1P/4K1P1/8/8 w - - 0 40",
    ];

    /// Searches a fixed set of positions to a fixed depth. Returns nodes and
    /// milliseconds. A speed and regression check, not a measure of strength.
    pub fn bench(searcher: &mut Searcher, depth: i32) -> (u64, f64) {
        let (mut nodes, mut time) = (0, 0.0);
        for fen in BENCH_POSITIONS {
            searcher.clear();
            let mut pos = Position::from_fen(fen).expect("bench positions are valid");
            let limits = Limits { depth: Some(depth), ..Limits::default() };
            let outcome = searcher.search(&mut pos, &limits, &mut |_| {});
            nodes += outcome.info.nodes;
            time += outcome.info.time;
        }
        (nodes, time)
    }

    fn set_option(
        searcher: &mut Searcher,
        book: &mut Option<Book>,
        book_depth: &mut usize,
        book_random: &mut u8,
        name: &str,
        value: &str,
    ) {
        if name.eq_ignore_ascii_case("hash") {
            searcher.resize(value.parse().unwrap_or(DEFAULT_HASH).clamp(1, 4096));
        } else if name.eq_ignore_ascii_case("threads") {
            if let Ok(threads) = value.trim().parse::<usize>() {
                searcher.set_threads(threads);
            }
        } else if name.eq_ignore_ascii_case("evalfile") {
            // A network replaces the hand-written evaluation for positions
            // set up from now on.
            match std::fs::read(value).map_err(|e| e.to_string()).and_then(|bytes| crate::nnue::install(&bytes)) {
                Ok(()) => println!("info string network {value} installed"),
                Err(error) => println!("info string cannot use network {value}: {error}"),
            }
        } else if name.eq_ignore_ascii_case("bookfile") {
            if value.is_empty() || value.eq_ignore_ascii_case("<empty>") {
                *book = None;
            } else {
                match Book::load(std::path::Path::new(value)) {
                    Ok(loaded) => {
                        println!(
                            "info string book {value} loaded: {} positions, {} moves",
                            loaded.len(),
                            loaded.move_count()
                        );
                        *book = Some(loaded);
                    }
                    Err(error) => {
                        *book = None;
                        println!("info string cannot use book {value}: {error}");
                    }
                }
            }
        } else if name.eq_ignore_ascii_case("bookdepth") {
            if let Ok(depth) = value.trim().parse::<usize>() {
                *book_depth = depth.min(MAX_BOOK_DEPTH);
            }
        } else if name.eq_ignore_ascii_case("bookrandom") {
            if let Ok(percent) = value.trim().parse::<u32>() {
                *book_random = percent.min(100) as u8;
            }
        } else if name.eq_ignore_ascii_case("syzygypath") {
            match searcher.set_syzygy_path(value) {
                Ok(message) => println!("info string {message}"),
                Err(error) => println!("info string {error}"),
            }
        } else if name.eq_ignore_ascii_case("syzygyprobelimit") {
            searcher.set_syzygy_limit(value.parse().unwrap_or(7));
        } else if name.eq_ignore_ascii_case("syzygy50moverule") {
            let on = !matches!(value.to_ascii_lowercase().as_str(), "false" | "0" | "no");
            searcher.set_syzygy_rule50(on);
        }
    }

    fn next_random(state: &mut u64) -> u64 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *state = x;
        x
    }

    /// Runs the engine on standard input and output until `quit` or the
    /// end of input.
    pub fn run() {
        let searcher = Arc::new(Mutex::new(Searcher::new(DEFAULT_HASH)));
        let stop = searcher.lock().expect("searcher lock").stop.clone();
        let mut pos = Position::start();
        let mut worker: Option<JoinHandle<()>> = None;
        let mut infinite = false;
        let searching = Arc::new(AtomicBool::new(false));
        let mut book: Option<Book> = None;
        let mut book_depth = DEFAULT_BOOK_DEPTH;
        let mut book_random: u8 = 0;
        let mut rng_state =
            SystemTime::now().duration_since(UNIX_EPOCH).map_or(0x9e37_79b9_7f4a_7c15, |d| d.as_nanos() as u64)
                ^ (std::process::id() as u64).rotate_left(32);
        rng_state |= 1;

        for line in std::io::stdin().lock().lines() {
            let Ok(line) = line else { break };
            let tokens: Vec<&str> = line.split_whitespace().collect();
            let Some(&command) = tokens.first() else { continue };
            // The worker clears `searching` just before it prints its move, so
            // a command sent in reply to "bestmove" never finds it busy; all
            // that is left of the thread by then is to end, which is awaited.
            let busy = searching.load(Ordering::Acquire);
            if !busy {
                if let Some(worker) = worker.take() {
                    let _ = worker.join();
                }
            }
            match command {
                "uci" => {
                    println!("id name {ENGINE_NAME}");
                    println!("id author {ENGINE_AUTHOR}");
                    println!("option name Hash type spin default {DEFAULT_HASH} min 1 max 4096");
                    println!("option name Threads type spin default 1 min 1 max {MAX_THREADS}");
                    println!("option name EvalFile type string default <empty>");
                    println!("option name BookFile type string default <empty>");
                    println!("option name BookDepth type spin default {DEFAULT_BOOK_DEPTH} min 0 max {MAX_BOOK_DEPTH}");
                    println!("option name BookRandom type spin default 0 min 0 max 100");
                    println!("option name SyzygyPath type string default <empty>");
                    println!("option name SyzygyProbeLimit type spin default 7 min 0 max 7");
                    println!("option name Syzygy50MoveRule type check default true");
                    println!("uciok");
                }
                "isready" => println!("readyok"),
                "ucinewgame" => {
                    if !busy {
                        searcher.lock().expect("searcher lock").clear();
                    }
                    pos = Position::start();
                }
                "position" => match parse_position(&tokens[1..]) {
                    Ok(parsed) => pos = parsed,
                    Err(message) => println!("info string {message}"),
                },
                "setoption" if !busy => {
                    let value_at = tokens.iter().position(|&t| t == "value").unwrap_or(tokens.len());
                    let name = tokens.get(2..value_at).unwrap_or(&[]).join(" ");
                    let value = tokens.get(value_at + 1..).unwrap_or(&[]).join(" ");
                    set_option(
                        &mut searcher.lock().expect("searcher lock"),
                        &mut book,
                        &mut book_depth,
                        &mut book_random,
                        &name,
                        &value,
                    );
                }
                "go" if busy => println!("info string search already running"),
                "go" if tokens.get(1) == Some(&"perft") => {
                    let depth = tokens.get(2).and_then(|t| t.parse().ok()).unwrap_or(1);
                    println!("nodes {}", perft(&mut pos.clone(), depth));
                }
                "go" => {
                    let go = parse_go(&tokens[1..]);
                    if let Some(book) = book.as_ref() {
                        let mut random = || next_random(&mut rng_state);
                        if let Some(mv) = book.probe(&pos, book_depth, book_random, &mut random) {
                            let text = move_to_uci(mv);
                            println!("info string book move {text}");
                            println!("bestmove {text}");
                            infinite = false;
                            continue;
                        }
                    }
                    let limits = search_limits_at_ply(&go, pos.side, pos.game_ply());
                    let bounded = limits.depth.is_some() || limits.nodes.is_some() || limits.move_time.is_some();
                    let wait_for_stop = go.infinite || !bounded;
                    infinite = wait_for_stop;
                    stop.store(false, Ordering::Relaxed);
                    searching.store(true, Ordering::Release);
                    let (searcher, stop, searching, mut pos) =
                        (searcher.clone(), stop.clone(), searching.clone(), pos.clone());
                    worker = Some(thread::spawn(move || {
                        let mut searcher = searcher.lock().expect("searcher lock");
                        let outcome = searcher.search(&mut pos, &limits, &mut |info| println!("{}", format_info(info)));
                        // "go infinite" and a search with no limit may not answer
                        // until told to stop, even if the search has nothing left to do.
                        while wait_for_stop && !stop.load(Ordering::Relaxed) {
                            thread::sleep(Duration::from_millis(1));
                        }
                        drop(searcher);
                        searching.store(false, Ordering::Release);
                        println!("bestmove {}", outcome.best.map_or("0000".into(), move_to_uci));
                    }));
                }
                "stop" => stop.store(true, Ordering::Relaxed),
                "quit" => {
                    stop.store(true, Ordering::Relaxed);
                    break;
                }
                // The protocol says to ignore anything unknown.
                _ => {}
            }
        }
        // At the end of input, let a running search report its move before
        // leaving. An infinite one would never end, so it is stopped.
        if let Some(worker) = worker {
            if infinite {
                stop.store(true, Ordering::Relaxed);
            }
            let _ = worker.join();
        }
    }

    /// `uci bench [depth]`, `uci perft <depth> [fen]` and
    /// `uci explain <depth> [fen]` from the command line.
    pub fn command_line(args: &[String]) -> bool {
        match args.first().map(String::as_str) {
            Some("bench") => {
                let mut depth = 10;
                let mut threads = 1;
                let mut eval_file = None;
                let mut rest = args[1..].iter();
                while let Some(arg) = rest.next() {
                    if arg == "--eval" {
                        eval_file = rest.next().map(String::as_str);
                    } else if arg == "--threads" {
                        threads = rest.next().and_then(|value| value.parse().ok()).unwrap_or(1);
                    } else if let Ok(parsed) = arg.parse() {
                        depth = parsed;
                    }
                }
                if let Some(path) = eval_file {
                    match std::fs::read(path).map_err(|e| e.to_string()).and_then(|bytes| crate::nnue::install(&bytes))
                    {
                        Ok(()) => {}
                        Err(error) => {
                            eprintln!("cannot use network {path}: {error}");
                            std::process::exit(2);
                        }
                    }
                }
                let mut searcher = Searcher::new(DEFAULT_HASH);
                searcher.set_threads(threads);
                let (nodes, time) = bench(&mut searcher, depth);
                println!(
                    "{nodes} nodes, {:.0} ms, {:.0} nodes per second",
                    time,
                    nodes as f64 * 1000.0 / time.max(1.0)
                );
            }
            Some("perft") => {
                let depth = args.get(1).and_then(|d| d.parse().ok()).unwrap_or(5);
                let fen = if args.len() > 2 { args[2..].join(" ") } else { START_FEN.to_string() };
                match Position::from_fen(&fen) {
                    Ok(mut pos) => {
                        let start = now_ms();
                        let nodes = perft(&mut pos, depth);
                        let time = now_ms() - start;
                        println!(
                            "perft {depth}: {nodes} positions, {time:.0} ms, {:.0} per second",
                            nodes as f64 * 1000.0 / time.max(1.0)
                        );
                    }
                    Err(message) => eprintln!("{message}"),
                }
            }
            Some("explain") => {
                let depth = args.get(1).and_then(|d| d.parse().ok()).unwrap_or(8);
                let fen = if args.len() > 2 { args[2..].join(" ") } else { START_FEN.to_string() };
                match Position::from_fen(&fen) {
                    Ok(mut pos) => {
                        let explanation = explain(&mut Searcher::new(DEFAULT_HASH), &mut pos, depth);
                        print!("{}", explain_text(&mut pos, &explanation, 5));
                    }
                    Err(message) => eprintln!("{message}"),
                }
            }
            _ => return false,
        }
        true
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub use program::command_line;
