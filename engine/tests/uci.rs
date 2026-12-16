//! The UCI program run as a real process.

use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::time::{Duration, Instant};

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
