//! Labels positions from `datagen` data with Stockfish's evaluation, for
//! training a distillation network (`train --target distill`).
//!
//!   sflabel --data FILE [FILE ...] --out labels.bin [--stockfish PATH]
//!           [--method eval|depth|nodes] [--depth N] [--nodes N] [--workers 2]
//!           [--stride N] [--offset N] [--max-positions N] [--score-cap 3000]
//!
//! Input files ending in `.bin` are 32-byte bulletformat records; other files
//! are `FEN;score;result` lines. Output is one 32-byte bulletformat record per
//! labeled position: the board is turned so the side to move is White, the
//! score field is Stockfish's side-to-move centipawn label (capped to
//! `+/- score-cap`), and the result field is kept for blending.
//!
//! Each worker owns one persistent Stockfish process, so there is no process
//! spawn per position; `--workers N` runs N processes, each with one thread.
//! `--method eval` sends `position fen ...` and `eval`, and reads the
//! `Final evaluation` line (white-relative) and converts it to the side to
//! move. `--method depth` and `--method nodes` send `go depth D` or
//! `go nodes N` and read the last `info ... score cp` before `bestmove`
//! (side-to-move relative). Batching positions into one UCI stream was tried
//! and can deadlock when both pipes fill, so each worker writes one position
//! at a time; the persistent process still removes spawn overhead.
//!
//! `--stride N --offset R` takes stream positions whose zero-based index,
//! counting every record or line in the input file order, is `R mod N`;
//! `--max-positions N` stops after taking N selected positions. This makes a
//! fixed training sample and a disjoint validation slice reproducible.
//!
//! Static `eval` is the default: on this machine one worker labeled about
//! 8.4k positions/s with `eval`, about 4.6k/s with `go depth 1` and about
//! 5.3k/s with `go nodes 1`, and `go nodes 1000` was about 0.9k/s. Static eval
//! is also the evaluation function we want to copy, and it does not need the
//! castling or en-passant fields that bulletformat records do not store.

use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread;
use std::time::Instant;

use chess::bitboard::{BLACK, WHITE};

const MAX_PIECES: usize = 32;
const CHUNK_RECORDS: usize = 256;

const USAGE: &str = "usage: sflabel --data FILE [FILE ...] --out labels.bin [--stockfish PATH]
       [--method eval|depth|nodes] [--depth N] [--nodes N] [--workers 2]
       [--stride N] [--offset N] [--max-positions N] [--score-cap 3000]";

#[derive(Clone, Copy)]
enum Method {
    Eval,
    Depth(u32),
    Nodes(u64),
}

struct Stockfish {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

impl Drop for Stockfish {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Stockfish {
    fn spawn(path: &str) -> Result<Stockfish, String> {
        let mut child = Command::new(path)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("cannot start Stockfish {path}: {e}"))?;
        let stdin = child.stdin.take().ok_or_else(|| format!("cannot open stdin for {path}"))?;
        let stdout = child.stdout.take().ok_or_else(|| format!("cannot open stdout for {path}"))?;
        let mut sf = Stockfish { child, stdin, stdout: BufReader::with_capacity(1 << 16, stdout) };
        sf.send("uci")?;
        sf.wait_for("uciok")?;
        sf.send("setoption name Threads value 1\nisready")?;
        sf.wait_for("readyok")?;
        Ok(sf)
    }

    fn send(&mut self, text: &str) -> Result<(), String> {
        self.stdin.write_all(text.as_bytes()).map_err(|e| format!("write to Stockfish: {e}"))?;
        if !text.ends_with('\n') {
            self.stdin.write_all(b"\n").map_err(|e| format!("write to Stockfish: {e}"))?;
        }
        self.stdin.flush().map_err(|e| format!("flush Stockfish: {e}"))
    }

    fn read_line(&mut self, line: &mut String) -> Result<usize, String> {
        line.clear();
        let n = self.stdout.read_line(line).map_err(|e| format!("read from Stockfish: {e}"))?;
        if n == 0 {
            return Err("Stockfish closed stdout unexpectedly".into());
        }
        Ok(n)
    }

    fn wait_for(&mut self, token: &str) -> Result<(), String> {
        let mut line = String::new();
        loop {
            self.read_line(&mut line)?;
            if line.trim() == token {
                return Ok(());
            }
        }
    }

    fn evaluate(
        &mut self,
        fen: &str,
        side_black: bool,
        method: Method,
        line: &mut String,
    ) -> Result<Option<i64>, String> {
        self.send(&format!("position fen {fen}"))?;
        match method {
            Method::Eval => {
                self.send("eval")?;
                loop {
                    self.read_line(line)?;
                    if line.starts_with("Final evaluation") {
                        let cp = parse_final_eval_line(line)
                            .ok_or_else(|| format!("cannot parse Stockfish evaluation line: {}", line.trim()))?;
                        return Ok(cp.map(|cp| side_to_move_cp(cp, side_black)));
                    }
                }
            }
            Method::Depth(depth) => self.search(format!("go depth {depth}"), line),
            Method::Nodes(nodes) => self.search(format!("go nodes {nodes}"), line),
        }
    }

    fn search(&mut self, command: String, line: &mut String) -> Result<Option<i64>, String> {
        self.send(&command)?;
        let mut last = None;
        loop {
            self.read_line(line)?;
            if let Some(score) = parse_info_score(line) {
                last = Some(score);
            }
            if line.starts_with("bestmove") {
                return Ok(last);
            }
        }
    }
}

/// Parses a line from Stockfish's `eval` command. Returns `None` if this is
/// not the final line, `Some(None)` for "none (in check)", and `Some(Some(cp))`
/// for a white-relative centipawn score.
fn parse_final_eval_line(line: &str) -> Option<Option<i32>> {
    if !line.starts_with("Final evaluation") {
        return None;
    }
    if line.contains("none") || line.contains("in check") {
        return Some(None);
    }
    let token = line.split_whitespace().nth(2)?;
    let token = token.strip_prefix('+').unwrap_or(token);
    let pawns: f64 = token.parse().ok()?;
    if !pawns.is_finite() {
        return Some(None);
    }
    Some(Some((pawns * 100.0).round() as i32))
}

/// Parses the side-to-move centipawn score from a UCI `info` line. Mate scores
/// are mapped to a large finite value so the score cap saturates them.
fn parse_info_score(line: &str) -> Option<i64> {
    if !line.starts_with("info ") {
        return None;
    }
    let mut tokens = line.split_whitespace();
    while let Some(token) = tokens.next() {
        if token != "score" {
            continue;
        }
        match tokens.next()? {
            "cp" => return tokens.next()?.parse::<i32>().ok().map(i64::from),
            "mate" => {
                let moves: i32 = tokens.next()?.parse().ok()?;
                return Some(if moves > 0 { 1_000_000 } else { -1_000_000 });
            }
            _ => return None,
        }
    }
    None
}

#[inline]
fn side_to_move_cp(white_cp: i32, side_black: bool) -> i64 {
    if side_black {
        -(white_cp as i64)
    } else {
        white_cp as i64
    }
}

#[inline]
fn capped_cp(cp: i64, cap: i32) -> i16 {
    cp.clamp(-(cap as i64), cap as i64) as i16
}

struct ParsedText {
    board: [u8; 64],
    side: u8,
    result: u8,
    fen: String,
}

fn parse_fen_board(fen: &[u8]) -> Option<([u8; 64], u8)> {
    let mut board = [0xFFu8; 64];
    let mut rank = 7i32;
    let mut file = 0usize;
    let mut side = None;
    let mut i = 0usize;
    let mut kings = [0usize; 2];
    while i < fen.len() {
        let b = fen[i];
        if b == b' ' {
            if rank != 0 || file != 8 || i + 1 >= fen.len() {
                return None;
            }
            side = match fen[i + 1] {
                b'w' => Some(WHITE),
                b'b' => Some(BLACK),
                _ => return None,
            };
            break;
        }
        if b == b'/' {
            if file != 8 || rank == 0 {
                return None;
            }
            rank -= 1;
            file = 0;
            i += 1;
            continue;
        }
        if (b'1'..=b'8').contains(&b) {
            file += (b - b'0') as usize;
            if file > 8 {
                return None;
            }
            i += 1;
            continue;
        }
        let piece = match b.to_ascii_lowercase() {
            b'p' => 0,
            b'n' => 1,
            b'b' => 2,
            b'r' => 3,
            b'q' => 4,
            b'k' => 5,
            _ => return None,
        };
        if file >= 8 || rank < 0 {
            return None;
        }
        let colour = if b.is_ascii_uppercase() { WHITE } else { BLACK };
        let sq = rank as usize * 8 + file;
        board[sq] = (colour * 6 + piece) as u8;
        if piece == 5 {
            kings[colour] += 1;
        }
        file += 1;
        i += 1;
    }
    let side = side?;
    if kings[0] != 1 || kings[1] != 1 {
        return None;
    }
    Some((board, side as u8))
}

fn parse_text_line(line: &[u8]) -> Option<ParsedText> {
    let mut end = line.len();
    while end > 0 && matches!(line[end - 1], b'\n' | b'\r' | b' ' | b'\t') {
        end -= 1;
    }
    if end == 0 {
        return None;
    }
    let line = &line[..end];
    let first = line.iter().position(|&b| b == b';')?;
    let second = first + 1 + line[first + 1..].iter().position(|&b| b == b';')?;
    let fen = std::str::from_utf8(&line[..first]).ok()?.trim();
    if fen.is_empty() {
        return None;
    }
    let result: f32 = std::str::from_utf8(&line[second + 1..]).ok()?.parse().ok()?;
    if !result.is_finite() || !(0.0..=1.0).contains(&result) {
        return None;
    }
    let (board, side) = parse_fen_board(fen.as_bytes())?;
    let result = (result * 2.0).round() as u8;
    let fields = fen.split_whitespace().count();
    let mut full = fen.to_string();
    match fields {
        2 => full.push_str(" - - 0 1"),
        3 => full.push_str(" - 0 1"),
        4 => full.push_str(" 0 1"),
        5 => full.push_str(" 1"),
        _ => {}
    }
    Some(ParsedText { board, side, result, fen: full })
}

/// Packs a board in the side-to-move orientation of a bulletformat record,
/// with the score left as zero for the labeler to fill in.
fn pack_record(board: &[u8; 64], side_black: bool, result_side: u8) -> [u8; 32] {
    let flip = if side_black { 56 } else { 0 };
    let mut record = [0u8; 32];
    let (mut occ, mut pieces, mut index) = (0u64, [0u8; 16], 0usize);
    let (mut our_king, mut their_king) = (0u8, 0u8);
    for sq in 0..64usize {
        let original = sq ^ flip;
        let code = board[original];
        if code == 0xFF {
            continue;
        }
        let colour = code / 6;
        let piece = code % 6;
        let ours = (colour == WHITE as u8) != side_black;
        occ |= 1u64 << sq;
        let nibble = if ours { piece } else { 8 | piece };
        pieces[index / 2] |= nibble << (4 * (index % 2));
        index += 1;
        if piece == 5 {
            if ours {
                our_king = sq as u8;
            } else {
                their_king = (sq as u8) ^ 56;
            }
        }
    }
    record[0..8].copy_from_slice(&occ.to_le_bytes());
    record[8..24].copy_from_slice(&pieces);
    record[26] = result_side;
    record[27] = our_king;
    record[28] = their_king;
    record
}

/// Reconstructs the turned FEN of a bulletformat record (side to move White).
fn bullet_to_fen(record: &[u8; 32]) -> Option<String> {
    if record[26] > 2 {
        return None;
    }
    let occupied = u64::from_le_bytes(record[0..8].try_into().ok()?);
    let count = occupied.count_ones() as usize;
    if count > MAX_PIECES || count == 0 {
        return None;
    }
    let mut board = [0xFFu8; 64];
    let mut kings = [0usize; 2];
    let mut occupied = occupied;
    let mut i = 0usize;
    while occupied != 0 {
        let sq = occupied.trailing_zeros() as usize;
        occupied &= occupied - 1;
        let nibble = (record[8 + i / 2] >> (4 * (i % 2))) & 15;
        let piece = (nibble & 7) as usize;
        if piece >= 6 {
            return None;
        }
        let colour = ((nibble >> 3) & 1) as usize;
        if piece == 5 {
            kings[colour] += 1;
        }
        board[sq] = (piece + colour * 6) as u8;
        i += 1;
    }
    if kings[0] != 1 || kings[1] != 1 {
        return None;
    }
    let mut fen = String::with_capacity(96);
    for rank in (0..8).rev() {
        let mut empty = 0;
        for file in 0..8 {
            let code = board[rank * 8 + file];
            if code == 0xFF {
                empty += 1;
                continue;
            }
            if empty > 0 {
                fen.push((b'0' + empty) as char);
                empty = 0;
            }
            let letter = b"pnbrqk"[(code % 6) as usize] as char;
            // In the turned board colour 0 is the side to move, shown as White.
            fen.push(if code / 6 == 0 { letter.to_ascii_uppercase() } else { letter });
        }
        if empty > 0 {
            fen.push((b'0' + empty) as char);
        }
        if rank > 0 {
            fen.push('/');
        }
    }
    fen.push_str(" w - - 0 1");
    Some(fen)
}

struct ChunkItem {
    record: [u8; 32],
    fen: String,
    side_black: bool,
}

struct Job {
    index: usize,
    fen: String,
    side_black: bool,
}

fn process_chunk(
    chunk: &[ChunkItem],
    senders: &[Sender<Job>],
    results: &Receiver<(usize, Result<Option<i64>, String>)>,
    out: &mut BufWriter<File>,
    score_cap: i32,
    skipped_eval: &mut usize,
    labeled: &mut usize,
) -> Result<(), String> {
    let workers = senders.len();
    for (index, item) in chunk.iter().enumerate() {
        senders[index % workers]
            .send(Job { index, fen: item.fen.clone(), side_black: item.side_black })
            .map_err(|_| "Stockfish worker stopped".to_string())?;
    }
    let mut labels: Vec<Option<Result<Option<i64>, String>>> = (0..chunk.len()).map(|_| None).collect();
    for _ in 0..chunk.len() {
        let (index, result) = results.recv().map_err(|_| "Stockfish workers stopped".to_string())?;
        labels[index] = Some(result);
    }
    for (item, label) in chunk.iter().zip(labels) {
        let label = label.ok_or_else(|| "missing Stockfish result".to_string())??;
        match label {
            Some(cp) => {
                let mut record = item.record;
                record[24..26].copy_from_slice(&capped_cp(cp, score_cap).to_le_bytes());
                out.write_all(&record).map_err(|e| format!("cannot write output: {e}"))?;
                *labeled += 1;
            }
            None => *skipped_eval += 1,
        }
    }
    Ok(())
}

fn is_binary(path: &str) -> bool {
    path.to_ascii_lowercase().ends_with(".bin")
}

fn value(args: &[String], name: &str) -> Option<String> {
    for (i, arg) in args.iter().enumerate() {
        if arg == name {
            return args.get(i + 1).cloned();
        }
        if let Some(rest) = arg.strip_prefix(name) {
            if let Some(text) = rest.strip_prefix('=') {
                return Some(text.to_string());
            }
        }
    }
    None
}

fn number<T: std::str::FromStr>(args: &[String], name: &str) -> Result<Option<T>, String> {
    match value(args, name) {
        None => Ok(None),
        Some(text) => text.parse().map(Some).map_err(|_| format!("bad value for {name}: {text}")),
    }
}

fn run(args: &[String]) -> Result<(), String> {
    let files: Vec<String> = match args.iter().position(|a| a == "--data") {
        Some(at) => args[at + 1..].iter().take_while(|a| !a.starts_with("--")).cloned().collect(),
        None => Vec::new(),
    };
    let out_path = value(args, "--out").ok_or("--out is required")?;
    if files.is_empty() {
        return Err("--data needs at least one file".into());
    }
    let stockfish = value(args, "--stockfish").unwrap_or_else(|| "stockfish".to_string());
    let workers = number::<usize>(args, "--workers")?.unwrap_or(1).clamp(1, 16);
    let stride = number::<usize>(args, "--stride")?.unwrap_or(1);
    if stride == 0 {
        return Err("--stride must be at least 1".into());
    }
    let offset = number::<usize>(args, "--offset")?.unwrap_or(0);
    if offset >= stride {
        return Err("--offset must be less than --stride".into());
    }
    let max_positions = number::<u64>(args, "--max-positions")?.unwrap_or(0);
    let score_cap = number::<i32>(args, "--score-cap")?.unwrap_or(3000);
    if !(1..=i16::MAX as i32).contains(&score_cap) {
        return Err("--score-cap must be between 1 and 32767".into());
    }
    let method = match value(args, "--method").as_deref().unwrap_or("eval") {
        "eval" => Method::Eval,
        "depth" => {
            let depth = number::<u32>(args, "--depth")?.unwrap_or(1);
            if depth == 0 {
                return Err("--depth must be at least 1".into());
            }
            Method::Depth(depth)
        }
        "nodes" => {
            let nodes = number::<u64>(args, "--nodes")?.unwrap_or(1000);
            if nodes == 0 {
                return Err("--nodes must be at least 1".into());
            }
            Method::Nodes(nodes)
        }
        other => return Err(format!("--method must be eval, depth or nodes, not {other}")),
    };

    let start = Instant::now();
    let file = File::create(&out_path).map_err(|e| format!("cannot create {out_path}: {e}"))?;
    let mut out = BufWriter::with_capacity(1 << 20, file);
    let (result_tx, result_rx) = mpsc::channel();
    let mut senders = Vec::with_capacity(workers);
    let mut handles = Vec::with_capacity(workers);
    for _ in 0..workers {
        let (job_tx, job_rx) = mpsc::channel::<Job>();
        senders.push(job_tx);
        let result_tx = result_tx.clone();
        let path = stockfish.clone();
        handles.push(thread::spawn(move || worker(path, method, job_rx, result_tx)));
    }
    drop(result_tx);

    let mut seen = 0u64;
    let mut taken = 0u64;
    let mut labeled = 0usize;
    let mut skipped_input = 0usize;
    let mut skipped_eval = 0usize;
    let mut chunk = Vec::with_capacity(workers * CHUNK_RECORDS);
    let mut stop = false;

    let result = (|| -> Result<(), String> {
        for path in &files {
            if stop {
                break;
            }
            if is_binary(path) {
                let file = File::open(path).map_err(|e| format!("cannot read {path}: {e}"))?;
                let mut reader = BufReader::with_capacity(1 << 20, file);
                let mut buffer = vec![0u8; 32 * 8192];
                'records: loop {
                    let mut filled = 0;
                    while filled < buffer.len() {
                        let n = reader.read(&mut buffer[filled..]).map_err(|e| format!("cannot read {path}: {e}"))?;
                        if n == 0 {
                            break;
                        }
                        filled += n;
                    }
                    if filled == 0 {
                        break;
                    }
                    let whole = filled - filled % 32;
                    for record in buffer[..whole].as_chunks::<32>().0 {
                        if max_positions != 0 && taken >= max_positions {
                            stop = true;
                            break 'records;
                        }
                        let take = (seen as usize) % stride == offset;
                        seen += 1;
                        if !take {
                            continue;
                        }
                        taken += 1;
                        match bullet_to_fen(record) {
                            Some(fen) => chunk.push(ChunkItem { record: *record, fen, side_black: false }),
                            None => {
                                skipped_input += 1;
                                continue;
                            }
                        }
                        if chunk.len() >= workers * CHUNK_RECORDS {
                            process_chunk(
                                &chunk,
                                &senders,
                                &result_rx,
                                &mut out,
                                score_cap,
                                &mut skipped_eval,
                                &mut labeled,
                            )?;
                            chunk.clear();
                        }
                    }
                    if filled < buffer.len() {
                        break;
                    }
                }
            } else {
                let file = File::open(path).map_err(|e| format!("cannot read {path}: {e}"))?;
                let mut reader = BufReader::with_capacity(1 << 20, file);
                let mut line = Vec::with_capacity(256);
                loop {
                    if max_positions != 0 && taken >= max_positions {
                        stop = true;
                        break;
                    }
                    line.clear();
                    let n = reader.read_until(b'\n', &mut line).map_err(|e| format!("cannot read {path}: {e}"))?;
                    if n == 0 {
                        break;
                    }
                    let take = (seen as usize) % stride == offset;
                    seen += 1;
                    if !take {
                        continue;
                    }
                    taken += 1;
                    match parse_text_line(&line) {
                        Some(parsed) => {
                            let side_black = parsed.side == BLACK as u8;
                            let result_side =
                                if side_black { 2u8.saturating_sub(parsed.result) } else { parsed.result };
                            let record = pack_record(&parsed.board, side_black, result_side);
                            chunk.push(ChunkItem { record, fen: parsed.fen, side_black });
                        }
                        None => {
                            skipped_input += 1;
                            continue;
                        }
                    }
                    if chunk.len() >= workers * CHUNK_RECORDS {
                        process_chunk(
                            &chunk,
                            &senders,
                            &result_rx,
                            &mut out,
                            score_cap,
                            &mut skipped_eval,
                            &mut labeled,
                        )?;
                        chunk.clear();
                    }
                }
            }
        }
        if !chunk.is_empty() {
            process_chunk(&chunk, &senders, &result_rx, &mut out, score_cap, &mut skipped_eval, &mut labeled)?;
        }
        out.flush().map_err(|e| format!("cannot flush output: {e}"))?;
        Ok(())
    })();

    drop(senders);
    for handle in handles {
        let _ = handle.join();
    }
    result?;
    let elapsed = start.elapsed().as_secs_f64();
    println!(
        "{labeled} labeled, {skipped_input} bad input, {skipped_eval} no eval in {:.2} s ({:.0} positions/s), wrote {out_path}",
        elapsed,
        labeled as f64 / elapsed.max(1e-9)
    );
    Ok(())
}

fn worker(path: String, method: Method, jobs: Receiver<Job>, results: Sender<(usize, Result<Option<i64>, String>)>) {
    let mut sf = match Stockfish::spawn(&path) {
        Ok(sf) => sf,
        Err(error) => {
            while let Ok(job) = jobs.recv() {
                let _ = results.send((job.index, Err(error.clone())));
            }
            return;
        }
    };
    let mut line = String::new();
    while let Ok(job) = jobs.recv() {
        let result = sf.evaluate(&job.fen, job.side_black, method, &mut line);
        let failed = result.is_err();
        let error_text = result.as_ref().err().cloned();
        if results.send((job.index, result)).is_err() {
            break;
        }
        if failed {
            while let Ok(job) = jobs.recv() {
                let _ = results.send((job.index, Err(error_text.clone().unwrap_or_default())));
            }
            break;
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "--help" || a == "-h") {
        println!("{USAGE}");
        return;
    }
    if let Err(error) = run(&args) {
        eprintln!("sflabel: {error}\n{USAGE}");
        std::process::exit(2);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_stockfish_eval_lines() {
        assert_eq!(
            parse_final_eval_line("Final evaluation      +0.32 (white side) [with scaled NNUE, ...]"),
            Some(Some(32))
        );
        assert_eq!(parse_final_eval_line("Final evaluation      -1.25 (white side)"), Some(Some(-125)));
        assert_eq!(parse_final_eval_line("Final evaluation       0.00 (white side)"), Some(Some(0)));
        assert_eq!(parse_final_eval_line("Final evaluation: none (in check)"), Some(None));
        assert_eq!(parse_final_eval_line("NNUE evaluation        +0.25 (white side)"), None);
        assert_eq!(parse_final_eval_line("NNUE evaluation          +71 (side to move, internal units)"), None);
    }

    #[test]
    fn parses_uci_scores_and_handles_mate() {
        let line =
            "info depth 1 seldepth 2 multipv 1 score cp 38 nodes 30 nps 30000 hashfull 0 tbhits 0 time 1 pv c2c3";
        assert_eq!(parse_info_score(line), Some(38));
        assert_eq!(parse_info_score("info depth 4 score cp -27 nodes 100 pv e2e4"), Some(-27));
        assert_eq!(parse_info_score("info depth 5 score mate 3 nodes 100 pv e2e4"), Some(1_000_000));
        assert_eq!(parse_info_score("info depth 5 score mate -2 nodes 100 pv e2e4"), Some(-1_000_000));
        assert_eq!(parse_info_score("info depth 5 nodes 100 pv e2e4"), None);
        assert_eq!(parse_info_score("bestmove e2e4"), None);
    }

    #[test]
    fn converts_white_and_caps_scores() {
        assert_eq!(side_to_move_cp(42, false), 42);
        assert_eq!(side_to_move_cp(42, true), -42);
        assert_eq!(capped_cp(5_000, 3000), 3000);
        assert_eq!(capped_cp(-5_000, 3000), -3000);
        assert_eq!(capped_cp(42, 3000), 42);
    }

    #[test]
    fn parses_text_and_packs_bullet_orientation() {
        let line = b"r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 2 3;35;1\n";
        let parsed = parse_text_line(line).expect("valid line");
        assert_eq!(parsed.side, chess::bitboard::BLACK as u8);
        assert_eq!(parsed.result, 2);
        assert_eq!(parsed.fen, "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 2 3");
        let record = pack_record(&parsed.board, true, 0);
        assert_eq!(record[26], 0);
        let fen = bullet_to_fen(&record).expect("valid record");
        // The side to move was Black, so the turned board has Black as White.
        assert!(fen.ends_with(" w - - 0 1"), "{fen}");
        assert!(fen.starts_with("rnbqkb1r/pppp1ppp/5n2/4p3/4P3/2N5/PPPP1PPP/R1BQKBNR"), "{fen}");
        assert_eq!(bullet_to_fen(&[0u8; 32]), None);
    }

    #[test]
    fn parses_short_fens_and_rejects_bad_lines() {
        let parsed = parse_text_line(b"4k3/8/8/8/8/8/8/4K3 w - - 0 1;0;0.5").unwrap();
        assert_eq!(parsed.result, 1);
        assert!(parse_text_line(b"not a fen;0;0.5").is_none());
        assert!(parse_text_line(b"4k3/8/8/8/8/8/8/4K3 w - - 0 1;0;2.0").is_none());
    }
}
