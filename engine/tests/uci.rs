//! The UCI program run as a real process.

use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::time::{Duration, Instant};

use chess::book::{encode_move, Book, BookMove, BookPosition};
use chess::notation::find_move;
use chess::position::Position;

struct Engine {
    child: Child,
    input: ChildStdin,
    output: BufReader<ChildStdout>,
    lines: Vec<String>,
}

impl Engine {
    fn start() -> Engine {
        let mut child =
            Command::new(env!("CARGO_BIN_EXE_uci")).stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().unwrap();
        let (input, output) = (child.stdin.take().unwrap(), BufReader::new(child.stdout.take().unwrap()));
        Engine { child, input, output, lines: Vec::new() }
    }

    fn send(&mut self, text: &str) {
        writeln!(self.input, "{text}").unwrap();
    }

    /// Reads until a line starting with `prefix`, keeping everything read.
    fn wait_for(&mut self, prefix: &str) -> String {
        loop {
            let mut line = String::new();
            assert!(self.output.read_line(&mut line).unwrap() > 0, "engine exited before \"{prefix}\"");
            self.lines.push(line.trim_end().to_string());
            if line.starts_with(prefix) {
                return line.trim_end().to_string();
            }
        }
    }

    fn end(mut self) {
        drop(self.input);
        assert!(self.child.wait().unwrap().success());
    }
}

#[test]
fn handshake_a_mate_score_and_repetition_history_from_the_move_list() {
    let mut engine = Engine::start();
    engine.send("uci");
    engine.wait_for("uciok");
    assert!(engine.lines.iter().any(|l| l == "option name Threads type spin default 1 min 1 max 64"));
    assert!(engine.lines.iter().any(|l| l == "option name SyzygyPath type string default <empty>"));
    assert!(engine.lines.iter().any(|l| l == "option name SyzygyProbeLimit type spin default 7 min 0 max 7"));
    assert!(engine.lines.iter().any(|l| l == "option name Syzygy50MoveRule type check default true"));

    engine.send("position fen 6k1/5ppp/8/8/8/8/8/R3K3 w - - 0 1");
    engine.send("go depth 4");
    assert_eq!(engine.wait_for("bestmove"), "bestmove a1a8");
    assert!(engine.lines.iter().any(|l| l.contains("score mate 1")));

    // White has a rook against a queen. The moves shuffle there and back,
    // so the position after Ra2 has occurred before; playing it again is a
    // draw the engine can only know about from the move list.
    engine.send("position fen 3q3k/8/8/8/8/8/8/R6K w - - 0 1 moves a1a2 d8d7 a2a1 d7d8");
    engine.send("go depth 4");
    assert_eq!(engine.wait_for("bestmove"), "bestmove a1a2");
    let last_info = &engine.lines[engine.lines.len() - 2];
    assert!(last_info.contains("score cp 0 "), "{last_info}");
    engine.end();
}

#[test]
fn answers_during_a_search_and_stop_ends_it_at_once() {
    let mut engine = Engine::start();
    engine.send("position startpos moves e2e4");
    engine.send("go infinite");
    engine.wait_for("info depth 6");
    engine.send("isready");
    engine.wait_for("readyok");
    assert!(!engine.lines.iter().any(|l| l.starts_with("bestmove")), "still searching");
    let started = Instant::now();
    engine.send("stop");
    let reply = engine.wait_for("bestmove");
    assert!(started.elapsed().as_millis() < 1000);
    assert!(chess::notation::find_move(
        &chess::uci::parse_position(&["startpos", "moves", "e2e4"]).unwrap(),
        reply.trim_start_matches("bestmove ")
    )
    .is_some());
    engine.end();
}

#[test]
fn malformed_commands_and_tiny_go_return_legal_moves() {
    let mut engine = Engine::start();
    engine.send("uci");
    engine.wait_for("uciok");
    engine.send("this is not a command");
    engine.send("position fen not a fen");
    engine.send("position startpos moves e2e4 e2e4");
    engine.send("setoption name Hash value not-a-number");
    engine.send("setoption name EvalFile value /no/such/network");
    engine.send("position startpos moves e2e4");
    engine.send("go movetime 0");
    let reply = engine.wait_for("bestmove");
    let pos = chess::uci::parse_position(&["startpos", "moves", "e2e4"]).unwrap();
    assert!(chess::notation::find_move(&pos, reply.trim_start_matches("bestmove ")).is_some());
    engine.send("position startpos");
    engine.send("go nodes 0");
    let reply = engine.wait_for("bestmove");
    assert!(chess::notation::find_move(&Position::start(), reply.trim_start_matches("bestmove ")).is_some());
    engine.send("go");
    engine.send("stop");
    let reply = engine.wait_for("bestmove");
    assert!(chess::notation::find_move(&Position::start(), reply.trim_start_matches("bestmove ")).is_some());
    engine.end();
}

#[test]
fn book_option_returns_a_legal_move_at_once_and_falls_back_to_search() {
    let start = Position::start();
    let e4 = find_move(&start, "e2e4").unwrap();
    let d4 = find_move(&start, "d2d4").unwrap();
    let after_e4 = chess::uci::parse_position(&["startpos", "moves", "e2e4"]).unwrap();
    let mut positions = vec![
        BookPosition::from_moves(
            start.hash,
            vec![
                BookMove { raw: encode_move(d4), weight: 1, count: 1 },
                BookMove { raw: encode_move(e4), weight: 5, count: 2 },
            ],
        ),
        // An entry that is illegal after 1.e4 must be skipped, not played.
        BookPosition::from_moves(after_e4.hash, vec![BookMove { raw: encode_move(e4), weight: 7, count: 1 }]),
    ];
    positions.sort_by_key(|p| p.key);
    let book = Book::from_positions(positions).unwrap();
    let path = std::env::temp_dir().join(format!("uci-book-hit-{}.cbk", std::process::id()));
    book.save(&path).unwrap();

    let mut engine = Engine::start();
    engine.send("uci");
    engine.wait_for("uciok");
    assert!(engine.lines.iter().any(|l| l == "option name BookFile type string default <empty>"));
    assert!(engine.lines.iter().any(|l| l == "option name BookDepth type spin default 16 min 0 max 64"));
    assert!(engine.lines.iter().any(|l| l == "option name BookRandom type spin default 0 min 0 max 100"));

    engine.send(&format!("setoption name BookFile value {}", path.display()));
    engine.send("isready");
    engine.wait_for("readyok");
    assert!(engine.lines.iter().any(|l| l.contains("book") && l.contains("loaded")));

    engine.send("position startpos");
    let started = Instant::now();
    engine.send("go movetime 5000");
    let reply = engine.wait_for("bestmove");
    assert_eq!(reply, "bestmove e2e4");
    assert!(started.elapsed().as_millis() < 1000, "book move took {:?}", started.elapsed());
    assert!(engine.lines.iter().any(|l| l == "info string book move e2e4"));
    let book_lines = |engine: &Engine| engine.lines.iter().filter(|l| l.contains("info string book move")).count();
    assert_eq!(book_lines(&engine), 1);

    // The only book move for the position after 1.e4 is illegal, so the
    // engine searches and returns a legal move.
    engine.send("position startpos moves e2e4");
    engine.send("go nodes 50");
    let reply = engine.wait_for("bestmove");
    assert!(find_move(&after_e4, reply.trim_start_matches("bestmove ")).is_some());
    assert_eq!(book_lines(&engine), 1);

    // No entry for this position: same fallback.
    engine.send("position startpos moves e2e4 e7e5");
    engine.send("go nodes 50");
    let reply = engine.wait_for("bestmove");
    let pos = chess::uci::parse_position(&["startpos", "moves", "e2e4", "e7e5"]).unwrap();
    assert!(find_move(&pos, reply.trim_start_matches("bestmove ")).is_some());
    assert_eq!(book_lines(&engine), 1);

    // BookDepth 0 turns the book off without unloading it.
    engine.send("setoption name BookDepth value 0");
    engine.send("position startpos");
    engine.send("go depth 1");
    let reply = engine.wait_for("bestmove");
    assert!(find_move(&start, reply.trim_start_matches("bestmove ")).is_some());
    assert_eq!(book_lines(&engine), 1);

    // The book stays loaded across ucinewgame.
    engine.send("setoption name BookDepth value 16");
    engine.send("ucinewgame");
    engine.send("isready");
    engine.wait_for("readyok");
    engine.send("position startpos");
    engine.send("go movetime 5000");
    assert_eq!(engine.wait_for("bestmove"), "bestmove e2e4");
    assert_eq!(book_lines(&engine), 2);

    // And unloads with <empty>.
    engine.send("setoption name BookFile value <empty>");
    engine.send("position startpos");
    engine.send("go depth 1");
    let reply = engine.wait_for("bestmove");
    assert!(find_move(&start, reply.trim_start_matches("bestmove ")).is_some());
    assert_eq!(book_lines(&engine), 2);

    engine.send("quit");
    engine.end();
    std::fs::remove_file(path).unwrap();
}

#[test]
fn bad_book_files_and_illegal_entries_fall_back_to_search() {
    let start = Position::start();
    let bad_path = std::env::temp_dir().join(format!("uci-book-bad-{}.cbk", std::process::id()));
    std::fs::write(&bad_path, b"not a book").unwrap();
    let illegal_path = std::env::temp_dir().join(format!("uci-book-illegal-{}.cbk", std::process::id()));

    let mut engine = Engine::start();
    engine.send("uci");
    engine.wait_for("uciok");
    engine.send("setoption name BookFile value /no/such/book.cbk");
    engine.send("isready");
    engine.wait_for("readyok");
    assert!(engine.lines.iter().any(|l| l.contains("cannot use book")));
    engine.send("position startpos");
    engine.send("go nodes 50");
    let reply = engine.wait_for("bestmove");
    assert!(find_move(&start, reply.trim_start_matches("bestmove ")).is_some());
    assert!(!engine.lines.iter().any(|l| l.contains("book move")));

    engine.send(&format!("setoption name BookFile value {}", bad_path.display()));
    engine.send("isready");
    engine.wait_for("readyok");
    engine.send("position startpos");
    engine.send("go nodes 50");
    let reply = engine.wait_for("bestmove");
    assert!(find_move(&start, reply.trim_start_matches("bestmove ")).is_some());

    // A syntactically valid book entry whose move is illegal in the position.
    let illegal_book = Book::from_positions(vec![BookPosition::from_moves(
        start.hash,
        vec![BookMove { raw: 12 | (36 << 6), weight: 100, count: 1 }],
    )])
    .unwrap();
    illegal_book.save(&illegal_path).unwrap();
    engine.send(&format!("setoption name BookFile value {}", illegal_path.display()));
    engine.send("setoption name BookRandom value 100");
    engine.send("isready");
    engine.wait_for("readyok");
    engine.send("position startpos");
    engine.send("go nodes 50");
    let reply = engine.wait_for("bestmove");
    assert!(find_move(&start, reply.trim_start_matches("bestmove ")).is_some());
    assert!(!engine.lines.iter().any(|l| l.contains("book move")));

    engine.send("quit");
    engine.end();
    std::fs::remove_file(bad_path).unwrap();
    std::fs::remove_file(illegal_path).unwrap();
}

#[test]
fn unavailable_syzygy_path_reports_an_error_and_search_still_runs() {
    let mut engine = Engine::start();
    engine.send("uci");
    engine.wait_for("uciok");
    engine.send("setoption name SyzygyPath value /no/such/chess-tablebase-directory");
    let reply = engine.wait_for("info string");
    assert!(reply.contains("tablebase"), "{reply}");
    engine.send("setoption name SyzygyProbeLimit value 5");
    engine.send("setoption name Syzygy50MoveRule value false");
    engine.send("position fen 4k3/8/8/8/8/8/8/3QK3 w - - 0 1");
    engine.send("go depth 1");
    let reply = engine.wait_for("bestmove");
    let pos = chess::position::Position::from_fen("4k3/8/8/8/8/8/8/3QK3 w - - 0 1").unwrap();
    assert!(chess::notation::find_move(&pos, reply.trim_start_matches("bestmove ")).is_some());
    engine.send("setoption name SyzygyPath value <empty>");
    let reply = engine.wait_for("info string");
    assert!(reply.contains("disabled"), "{reply}");
    engine.end();
}

#[cfg(feature = "syzygy")]
#[test]
fn syzygy_tables_filter_root_moves_through_uci() {
    let path = format!("{}/tests/data/syzygy-3", env!("CARGO_MANIFEST_DIR"));
    let mut engine = Engine::start();
    engine.send("uci");
    engine.wait_for("uciok");
    engine.send(&format!("setoption name SyzygyPath value {path}"));
    let reply = engine.wait_for("info string");
    assert!(reply.contains("syzygy tables loaded"), "{reply}");
    engine.send("position fen 4k3/8/8/8/8/8/8/3QK3 w - - 0 1");
    engine.send("go depth 1");
    let reply = engine.wait_for("bestmove");
    assert_ne!(reply, "bestmove d1d7");
    assert_ne!(reply, "bestmove d1d8");
    assert!(engine.lines.iter().any(|l| l.contains("score cp 16000")), "{:?}", engine.lines);
    engine.end();
}

#[test]
fn an_unbounded_go_ends_at_end_of_input() {
    let mut child = Command::new(env!("CARGO_BIN_EXE_uci"))
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let mut input = child.stdin.take().unwrap();
    input.write_all(b"uci\nposition startpos\ngo\n").unwrap();
    drop(input);
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        if let Some(status) = child.try_wait().unwrap() {
            assert!(status.success());
            break;
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            panic!("engine did not exit after end of input");
        }
        std::thread::sleep(Duration::from_millis(10));
    }
}

#[test]
fn threads_option_parses_and_searches_with_helpers() {
    let mut engine = Engine::start();
    engine.send("uci");
    engine.wait_for("uciok");
    assert!(engine.lines.iter().any(|l| l == "option name Threads type spin default 1 min 1 max 64"));
    engine.send("setoption name Threads value not-a-number");
    engine.send("setoption name Threads value 0");
    engine.send("setoption name Threads value 100");
    engine.send("setoption name Threads value 4");
    engine.send("setoption name Threads value 100");
    engine.send("setoption name Threads value 4");
    engine.send("isready");
    engine.wait_for("readyok");

    engine.send("position fen 6k1/5ppp/8/8/8/8/8/R3K3 w - - 0 1");
    engine.send("go depth 4");
    assert_eq!(engine.wait_for("bestmove"), "bestmove a1a8");
    assert!(engine.lines.iter().any(|l| l.contains("score mate 1")));

    let start = Position::start();
    engine.send("position startpos");
    engine.send("go movetime 120");
    let reply = engine.wait_for("bestmove");
    assert!(find_move(&start, reply.trim_start_matches("bestmove ")).is_some(), "{reply}");
    engine.send("quit");
    engine.end();
}

#[test]
fn threads_stop_during_infinite_search_reports_a_legal_move() {
    let mut engine = Engine::start();
    engine.send("setoption name Threads value 4");
    engine.send("position startpos moves e2e4");
    engine.send("go infinite");
    engine.wait_for("info depth 6");
    engine.send("isready");
    engine.wait_for("readyok");
    let bestmoves = engine.lines.iter().filter(|l| l.starts_with("bestmove")).count();
    assert_eq!(bestmoves, 0, "still searching");
    let started = Instant::now();
    engine.send("stop");
    let reply = engine.wait_for("bestmove");
    assert!(started.elapsed().as_millis() < 1000);
    let pos = chess::uci::parse_position(&["startpos", "moves", "e2e4"]).unwrap();
    assert!(find_move(&pos, reply.trim_start_matches("bestmove ")).is_some(), "{reply}");
    engine.send("quit");
    engine.end();
}

#[test]
fn bench_command_accepts_a_thread_count() {
    let output = Command::new(env!("CARGO_BIN_EXE_uci")).args(["bench", "4", "--threads", "2"]).output().unwrap();
    assert!(output.status.success());
    let text = String::from_utf8_lossy(&output.stdout);
    assert!(text.contains("nodes,") && text.contains("nodes per second"), "{text}");
}
