//! Plays the engine against itself and writes quiet positions with the
//! search score and the game's result, for tuning the evaluation and for
//! training a network.
//!
//!   datagen --out FILE [--threads 4] [--seconds 60] [--nodes 5000] [--seed 1]
//!           [--depth N] [--book FILE] [--min-ply N] [--max-score CP]
//!           [--net FILE] [--binary]
//!
//! Each text line is `FEN;score;result`: the score is in centipawns from
//! White's side, the result is 1, 0.5 or 0 for White. With `--binary` each
//! position is a 32-byte little-endian record in bulletformat layout
//! (`occ u64`, 16 bytes of piece nibbles, `score i16`, `result u8`,
//! `ksq u8`, `opp_ksq u8`, 3 zero bytes), from the side to move's point of
//! view, written to `FILE.THREAD.bin`; `train` reads both forms. Games start
//! with eight or nine random moves, or from a position sampled from `--book`
//! (an EPD or eight-move PGN book). A position is written only when the side
//! to move is not in check and the move the search chose is not a capture or
//! promotion, so the static evaluation of the position is a fair thing to
//! compare with its outcome. `--min-ply` skips the first positions of each
//! game and `--max-score` drops positions already far from level. `--net`
//! installs a CNN1/CNN2 network before workers start, so self-play moves and
//! scores use the network instead of the hand-written evaluation.

use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use chess::bitboard::{EMPTY, KING, PAWN, WHITE};
use chess::movegen::legal_moves;
use chess::position::{parse_square, Move, Position, NO_SQUARE};
use chess::search::{Limits, Searcher, MATE_BOUND};

const WIN_SCORE: i32 = 1500;
const WIN_PLIES: usize = 5;
const MAX_PLIES: usize = 400;

const USAGE: &str = "usage: datagen --out PREFIX [--threads 4] [--seconds 60] [--nodes 5000] [--seed 1]
       [--depth N] [--book FILE] [--min-ply N] [--max-score CP] [--net FILE] [--binary]";

/// A position as it is needed for output, without the search state.
#[derive(Clone, Copy)]
struct Snapshot {
    board: [u8; 64],
    white: u64,
    side: usize,
    castling: u8,
    ep: u8,
    halfmove: u16,
    fullmove: u16,
}

impl Snapshot {
    fn new(pos: &Position) -> Snapshot {
        Snapshot {
            board: pos.board,
            white: pos.colours[WHITE],
            side: pos.side,
            castling: pos.castling,
            ep: pos.ep,
            halfmove: pos.halfmove,
            fullmove: pos.fullmove,
        }
    }

    /// Appends `FEN;score;result\n` to `buf`.
    fn push_text(&self, buf: &mut Vec<u8>, score: i32, result: f32) {
        for rank in (0..8).rev() {
            let mut empty = 0u8;
            for file in 0..8 {
                let sq = rank * 8 + file;
                let piece = self.board[sq];
                if piece == EMPTY {
                    empty += 1;
                    continue;
                }
                if empty > 0 {
                    buf.push(b'0' + empty);
                    empty = 0;
                }
                let letter = b"pnbrqk"[piece as usize];
                buf.push(if self.white & (1u64 << sq) != 0 { letter.to_ascii_uppercase() } else { letter });
            }
            if empty > 0 {
                buf.push(b'0' + empty);
            }
            if rank > 0 {
                buf.push(b'/');
            }
        }
        buf.extend_from_slice(if self.side == WHITE { b" w " } else { b" b " });
        if self.castling == 0 {
            buf.push(b'-');
        } else {
            for (right, letter) in [(1u8, b'K'), (2, b'Q'), (4, b'k'), (8, b'q')] {
                if self.castling & right != 0 {
                    buf.push(letter);
                }
            }
        }
        buf.push(b' ');
        if self.ep == NO_SQUARE {
            buf.push(b'-');
        } else {
            buf.push(b'a' + (self.ep & 7));
            buf.push(b'1' + (self.ep >> 3));
        }
        buf.push(b' ');
        push_number(buf, self.halfmove as i32);
        buf.push(b' ');
        push_number(buf, self.fullmove as i32);
        buf.push(b';');
        push_number(buf, score);
        buf.push(b';');
        match result {
            r if r >= 1.0 => buf.push(b'1'),
            r if r <= 0.0 => buf.push(b'0'),
            _ => buf.extend_from_slice(b"0.5"),
        }
        buf.push(b'\n');
    }

    /// A 32-byte bulletformat record: the board is turned so that the side
    /// to move is White, and the score and result are for the side to move.
    fn bullet(self, score: i32, result: f32) -> [u8; 32] {
        let black = self.side != WHITE;
        let flip = if black { 56 } else { 0 };
        let score = (if black { -score } else { score }).clamp(i16::MIN as i32, i16::MAX as i32) as i16;
        let result = if black { 1.0 - result } else { result };
        let mut record = [0u8; 32];
        let (mut occ, mut pieces, mut index) = (0u64, [0u8; 16], 0usize);
        let (mut our_king, mut their_king) = (0u8, 0u8);
        for sq in 0..64usize {
            let original = sq ^ flip;
            let piece = self.board[original];
            if piece == EMPTY {
                continue;
            }
            let white_piece = self.white & (1u64 << original) != 0;
            let ours = white_piece != black;
            occ |= 1u64 << sq;
            pieces[index / 2] |= (if ours { 0 } else { 8 } | piece) << (4 * (index % 2));
            index += 1;
            if piece == KING as u8 {
                if ours {
                    our_king = sq as u8;
                } else {
                    their_king = (sq as u8) ^ 56;
                }
            }
        }
        record[0..8].copy_from_slice(&occ.to_le_bytes());
        record[8..24].copy_from_slice(&pieces);
        record[24..26].copy_from_slice(&score.to_le_bytes());
        record[26] = (result * 2.0).round() as u8;
        record[27] = our_king;
        record[28] = their_king;
        record
    }
}

fn push_number(buf: &mut Vec<u8>, value: i32) {
    if value < 0 {
        buf.push(b'-');
    }
    let mut magnitude = value.unsigned_abs();
    if magnitude == 0 {
        buf.push(b'0');
        return;
    }
    let mut digits = [0u8; 10];
    let mut len = 0;
    while magnitude > 0 {
        digits[len] = b'0' + (magnitude % 10) as u8;
        magnitude /= 10;
        len += 1;
    }
    for i in (0..len).rev() {
        buf.push(digits[i]);
    }
}

/// Opening positions, either EPD lines indexed by file offset or move lists
/// parsed from a PGN. The EPD file is never loaded into memory.
enum Book {
    Epd { path: PathBuf, offsets: Vec<u64> },
    Pgn { openings: Vec<Vec<Move>> },
}

impl Book {
    fn open(path: &Path) -> Result<Book, String> {
        let mut file = File::open(path).map_err(|e| format!("cannot open book {}: {e}", path.display()))?;
        let mut start = [0u8; 512];
        let n = file.read(&mut start).map_err(|e| format!("cannot read book {}: {e}", path.display()))?;
        let pgn = path.extension().is_some_and(|e| e.eq_ignore_ascii_case("pgn"))
            || start[..n].iter().find(|b| !b.is_ascii_whitespace()) == Some(&b'[');
        if pgn {
            let openings = load_pgn(path)?;
            Ok(Book::Pgn { openings })
        } else {
            let offsets = index_epd(path)?;
            let book = Book::Epd { path: path.to_path_buf(), offsets };
            let mut cursor = None;
            if book.sample(&mut || 0, &mut cursor).is_none() {
                return Err(format!("no valid positions in book {}", path.display()));
            }
            Ok(book)
        }
    }

    fn sample(&self, random: &mut impl FnMut() -> u64, file: &mut Option<File>) -> Option<Position> {
        match self {
            Book::Epd { path, offsets } => {
                if file.is_none() {
                    *file = Some(File::open(path).ok()?);
                }
                let file = file.as_mut()?;
                for _ in 0..3 {
                    let offset = offsets[(random() % offsets.len() as u64) as usize];
                    if let Some(line) = read_line_at(file, offset) {
                        if let Some(pos) = parse_epd(&line) {
                            return Some(pos);
                        }
                    }
                }
                None
            }
            Book::Pgn { openings } => {
                let opening = &openings[(random() % openings.len() as u64) as usize];
                let mut pos = Position::start();
                for &m in opening {
                    pos.make(m);
                }
                Some(pos)
            }
        }
    }
}

fn index_epd(path: &Path) -> Result<Vec<u64>, String> {
    let file = File::open(path).map_err(|e| format!("cannot open book {}: {e}", path.display()))?;
    let mut reader = BufReader::with_capacity(64 * 1024, file);
    let mut offsets = Vec::new();
    let mut buffer = Vec::new();
    let mut offset = 0u64;
    loop {
        buffer.clear();
        let n =
            reader.read_until(b'\n', &mut buffer).map_err(|e| format!("cannot read book {}: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        let line = trim_bytes(&buffer);
        if !line.is_empty() && line[0] != b'#' && line[0] != b';' {
            offsets.push(offset);
        }
        offset += n as u64;
    }
    if offsets.is_empty() {
        return Err(format!("empty book {}", path.display()));
    }
    Ok(offsets)
}

fn trim_bytes(bytes: &[u8]) -> &[u8] {
    let start = bytes.iter().position(|b| !b.is_ascii_whitespace()).unwrap_or(bytes.len());
    let end = bytes.iter().rposition(|b| !b.is_ascii_whitespace()).map_or(start, |i| i + 1);
    &bytes[start..end]
}

fn read_line_at(file: &mut File, offset: u64) -> Option<String> {
    file.seek(SeekFrom::Start(offset)).ok()?;
    let mut buffer = [0u8; 1024];
    let n = file.read(&mut buffer).ok()?;
    let end = buffer[..n].iter().position(|&b| b == b'\n').unwrap_or(n);
    let line = trim_bytes(&buffer[..end]);
    std::str::from_utf8(line).ok().map(str::to_string)
}

/// The first six fields of an EPD line as a FEN.
fn parse_epd(line: &str) -> Option<Position> {
    let fields: Vec<&str> = line.split_whitespace().take(6).collect();
    if fields.len() < 2 {
        return None;
    }
    Position::from_fen(&fields.join(" ")).ok()
}

fn is_pgn_result(token: &str) -> bool {
    matches!(token, "1-0" | "0-1" | "1/2-1/2" | "*")
}

fn load_pgn(path: &Path) -> Result<Vec<Vec<Move>>, String> {
    let file = File::open(path).map_err(|e| format!("cannot open book {}: {e}", path.display()))?;
    let reader = BufReader::new(file);
    let mut openings = Vec::new();
    let mut tokens: Vec<String> = Vec::new();
    let mut comment = false;
    let finish = |tokens: &mut Vec<String>, openings: &mut Vec<Vec<Move>>| {
        if !tokens.is_empty() {
            if let Some(opening) = parse_opening(tokens) {
                openings.push(opening);
            }
            tokens.clear();
        }
    };
    for line in reader.lines() {
        let line = line.map_err(|e| format!("cannot read book {}: {e}", path.display()))?;
        let line = line.trim();
        if line.is_empty() || line.starts_with('%') {
            continue;
        }
        if line.starts_with('[') {
            if !comment {
                finish(&mut tokens, &mut openings);
            }
            continue;
        }
        for token in line.split_whitespace() {
            if comment {
                if token.contains('}') {
                    comment = false;
                }
                continue;
            }
            if let Some(rest) = token.strip_prefix('{') {
                if !rest.contains('}') {
                    comment = true;
                }
                continue;
            }
            if token.starts_with(';') {
                break;
            }
            if is_pgn_result(token) {
                finish(&mut tokens, &mut openings);
                continue;
            }
            if token.ends_with('.') || token.chars().all(|c| c.is_ascii_digit() || c == '.') {
                continue;
            }
            // Move numbers are usually separate tokens ("1. e4"), but PGN
            // also allows them joined to the move ("1.e4").
            let token = if token.as_bytes()[0].is_ascii_digit() {
                token.trim_start_matches(|c: char| c.is_ascii_digit() || c == '.')
            } else {
                token
            };
            if !token.is_empty() {
                tokens.push(token.to_string());
            }
        }
    }
    finish(&mut tokens, &mut openings);
    if openings.is_empty() {
        return Err(format!("no openings in PGN book {}", path.display()));
    }
    Ok(openings)
}

fn parse_opening(tokens: &[String]) -> Option<Vec<Move>> {
    let mut pos = Position::start();
    let mut moves = Vec::with_capacity(tokens.len());
    for token in tokens {
        let m = find_san(&pos, token)?;
        pos.make(m);
        moves.push(m);
    }
    Some(moves)
}

fn piece_from_letter(c: char) -> Option<usize> {
    match c {
        'N' => Some(chess::bitboard::KNIGHT),
        'B' => Some(chess::bitboard::BISHOP),
        'R' => Some(chess::bitboard::ROOK),
        'Q' => Some(chess::bitboard::QUEEN),
        'K' => Some(chess::bitboard::KING),
        _ => None,
    }
}

/// The legal move matching one piece of standard algebraic notation.
fn find_san(pos: &Position, text: &str) -> Option<Move> {
    let san = text.trim().trim_end_matches(['+', '#', '!', '?']);
    let list = legal_moves(pos);
    if san == "O-O" || san == "0-0" {
        return list.as_slice().iter().copied().find(|m| m.kind() == Move::CASTLE_KING);
    }
    if san == "O-O-O" || san == "0-0-0" {
        return list.as_slice().iter().copied().find(|m| m.kind() == Move::CASTLE_QUEEN);
    }
    if san.len() < 2 {
        return None;
    }
    let (body, promotion) = match san.split_once('=') {
        Some((body, promoted)) => (body, Some(piece_from_letter(promoted.chars().next()?)?)),
        None => (san, None),
    };
    let target = parse_square(&body[body.len() - 2..])?;
    let prefix = &body[..body.len() - 2];
    let capture = prefix.contains('x');
    let (piece, disambiguation) = match prefix.chars().next() {
        Some(first) => match piece_from_letter(first) {
            Some(piece) => (Some(piece), &prefix[1..]),
            None => (None, prefix),
        },
        None => (None, prefix),
    };
    let disambiguation: String = disambiguation.chars().filter(|&c| c != 'x').collect();
    for &m in list.as_slice() {
        if m.to() != target || m.is_castle() {
            continue;
        }
        let from = m.from();
        let board_piece = pos.board[from] as usize;
        if piece.map_or(board_piece != PAWN, |p| board_piece != p) {
            continue;
        }
        if m.promotion() != promotion {
            continue;
        }
        if capture != m.is_capture() {
            continue;
        }
        let mut matches = true;
        for c in disambiguation.chars() {
            if ('a'..='h').contains(&c) {
                matches &= from % 8 == (c as u8 - b'a') as usize;
            } else if ('1'..='8').contains(&c) {
                matches &= from / 8 == (c as u8 - b'1') as usize;
            } else {
                matches = false;
            }
        }
        if matches {
            return Some(m);
        }
    }
    None
}

#[derive(Clone, Copy)]
struct Settings {
    min_ply: usize,
    max_score: Option<i32>,
    binary: bool,
}

struct Generator<'a, W: Write> {
    searcher: Searcher,
    limits: Limits,
    settings: Settings,
    book: Option<&'a Book>,
    book_file: Option<File>,
    kept: Vec<(Snapshot, i32)>,
    buffer: Vec<u8>,
    out: W,
}

impl<'a, W: Write> Generator<'a, W> {
    fn new(searcher: Searcher, limits: Limits, settings: Settings, book: Option<&'a Book>, out: W) -> Self {
        Generator {
            searcher,
            limits,
            settings,
            book,
            book_file: None,
            kept: Vec::with_capacity(128),
            buffer: Vec::with_capacity(16 * 1024),
            out,
        }
    }

    fn opening(&mut self, random: &mut impl FnMut() -> u64) -> Option<Position> {
        if let Some(book) = self.book {
            if let Some(pos) = book.sample(random, &mut self.book_file) {
                return Some(pos);
            }
        }
        let mut pos = Position::start();
        for _ in 0..8 + random() % 2 {
            let list = legal_moves(&pos);
            if list.is_empty() {
                return None;
            }
            pos.make(list.as_slice()[(random() % list.len() as u64) as usize]);
        }
        Some(pos)
    }

    fn play(&mut self, random: &mut impl FnMut() -> u64) -> usize {
        let Some(mut pos) = self.opening(random) else { return 0 };
        self.searcher.clear();
        self.kept.clear();
        self.buffer.clear();
        let (mut white_winning, mut black_winning) = (0usize, 0usize);
        let result = loop {
            let draw_rule = pos.insufficient_material() || pos.halfmove >= 100 || pos.repetitions() >= 2;
            let too_long = pos.ply() >= MAX_PLIES;
            if (draw_rule || too_long) && !pos.in_check() {
                break 0.5;
            }
            let outcome = self.searcher.search_move(&mut pos, &self.limits);
            let Some(best) = outcome.best else {
                if pos.in_check() {
                    break if pos.side == WHITE { 0.0 } else { 1.0 };
                }
                break 0.5;
            };
            if draw_rule || too_long {
                break 0.5;
            }
            let score = if pos.side == WHITE { outcome.info.score } else { -outcome.info.score };
            white_winning = if score >= WIN_SCORE { white_winning + 1 } else { 0 };
            black_winning = if score <= -WIN_SCORE { black_winning + 1 } else { 0 };
            if white_winning >= WIN_PLIES {
                break 1.0;
            }
            if black_winning >= WIN_PLIES {
                break 0.0;
            }
            let filtered =
                self.settings.max_score.is_some_and(|max| score.abs() > max) || pos.ply() < self.settings.min_ply;
            if !filtered && !pos.in_check() && best.is_quiet() && score.abs() < MATE_BOUND {
                self.kept.push((Snapshot::new(&pos), score));
            }
            pos.make(best);
        };
        for i in 0..self.kept.len() {
            let (snapshot, score) = self.kept[i];
            if self.settings.binary {
                self.buffer.extend_from_slice(&snapshot.bullet(score, result));
            } else {
                snapshot.push_text(&mut self.buffer, score, result);
            }
        }
        if !self.buffer.is_empty() {
            self.out.write_all(&self.buffer).expect("cannot write the output file");
        }
        self.kept.len()
    }

    fn flush(&mut self) {
        self.out.flush().expect("cannot flush the output file");
    }
}

/// Reads a network file and installs it for the rest of the process.
fn install_network(path: &Path) -> Result<(), String> {
    let bytes = std::fs::read(path).map_err(|e| format!("cannot read network {}: {e}", path.display()))?;
    chess::nnue::install(&bytes).map_err(|e| format!("cannot use network {}: {e}", path.display()))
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

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "--help" || a == "-h") {
        println!("{USAGE}");
        return;
    }
    let fail = |message: String| -> ! {
        eprintln!("datagen: {message}\n{USAGE}");
        std::process::exit(2);
    };
    if value(&args, "--out").is_none() {
        fail("--out is required".into());
    }
    let parse = || -> Result<_, String> {
        let out = value(&args, "--out").unwrap();
        let threads = number::<usize>(&args, "--threads")?.unwrap_or(4).clamp(1, 64);
        let seconds = number::<u64>(&args, "--seconds")?.unwrap_or(60);
        let seed = number::<u64>(&args, "--seed")?.unwrap_or(1).max(1);
        let depth = number::<i32>(&args, "--depth")?;
        if depth.is_some_and(|d| d < 1) {
            return Err("--depth must be at least 1".into());
        }
        let nodes = match number::<u64>(&args, "--nodes")? {
            Some(0) => return Err("--nodes must be at least 1".into()),
            Some(n) => Some(n),
            None if depth.is_some() => None,
            None => Some(5000),
        };
        let min_ply = number::<usize>(&args, "--min-ply")?.unwrap_or(0);
        let max_score = number::<i32>(&args, "--max-score")?;
        if max_score.is_some_and(|m| m < 0) {
            return Err("--max-score must be zero or more".into());
        }
        let book = match value(&args, "--book") {
            Some(path) => Some(Arc::new(Book::open(Path::new(&path))?)),
            None => None,
        };
        if let Some(path) = value(&args, "--net") {
            install_network(Path::new(&path))?;
        }
        Ok((out, threads, seconds, seed, nodes, depth, min_ply, max_score, book))
    };
    let (out, threads, seconds, seed, nodes, depth, min_ply, max_score, book) = parse().unwrap_or_else(|e| fail(e));
    let binary = args.iter().any(|a| a == "--binary");
    let deadline = Instant::now() + Duration::from_secs(seconds);
    let settings = Settings { min_ply, max_score, binary };

    let workers: Vec<_> = (0..threads)
        .map(|t| {
            let path = if binary { format!("{out}.{t}.bin") } else { format!("{out}.{t}") };
            let book = book.clone();
            thread::spawn(move || {
                let mut state = (seed + t as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
                let mut random = move || {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    state
                };
                let file = File::create(&path).expect("cannot create the output file");
                let out = BufWriter::with_capacity(1 << 20, file);
                let limits = Limits { depth, nodes, ..Limits::default() };
                let mut generator = Generator::new(Searcher::new(16), limits, settings, book.as_deref(), out);
                let (mut games, mut positions) = (0usize, 0usize);
                while Instant::now() < deadline {
                    positions += generator.play(&mut random);
                    games += 1;
                }
                generator.flush();
                (games, positions)
            })
        })
        .collect();
    let (mut games, mut positions) = (0, 0);
    for worker in workers {
        let (g, p) = worker.join().expect("datagen worker");
        games += g;
        positions += p;
    }
    let suffix =
        if binary { format!(".0.bin .. {out}.{}.bin", threads - 1) } else { format!(".0 .. {out}.{}", threads - 1) };
    println!("{games} games, {positions} positions in {seconds} s, written to {out}{suffix}");
}

#[cfg(test)]
mod tests {
    use super::*;
    use chess::position::START_FEN;

    #[test]
    fn snapshot_text_matches_the_engine_fen() {
        let pos = Position::from_fen("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq e3 7 9").unwrap();
        let mut line = Vec::new();
        Snapshot::new(&pos).push_text(&mut line, -42, 0.5);
        let line = String::from_utf8(line).unwrap();
        let mut parts = line.trim_end().split(';');
        assert_eq!(parts.next().unwrap(), pos.fen());
        assert_eq!(parts.next(), Some("-42"));
        assert_eq!(parts.next(), Some("0.5"));
    }

    #[test]
    fn bullet_record_is_from_the_side_to_move() {
        let pos = Position::from_fen("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1").unwrap();
        let record = Snapshot::new(&pos).bullet(30, 1.0);
        assert_eq!(i16::from_le_bytes([record[24], record[25]]), -30);
        assert_eq!(record[26], 0);
        // White won, so Black lost. Black's e8 king is on e4 after the
        // flip; the White king mirrors it.
        assert_eq!((record[27], record[28]), (4, 4));
        // The first occupied square is a8 in Black's orientation: their rook.
        assert_eq!(record[8] & 15, 3);
        assert_eq!(u64::from_le_bytes(record[0..8].try_into().unwrap()).count_ones(), 32);
    }

    #[test]
    fn san_openings_parse() {
        let tokens: Vec<String> = "e4 e5 Nf3 Nc6 Bb5 a6 Ba4 Nf6 O-O Be7".split(' ').map(str::to_string).collect();
        let moves = parse_opening(&tokens).expect("legal opening");
        assert_eq!(moves.len(), 10);
        let mut pos = Position::start();
        moves.iter().for_each(|&m| pos.make(m));
        assert_eq!(pos.fen(), "r1bqk2r/1pppbppp/p1n2n2/4p3/B3P3/5N2/PPPP1PPP/RNBQ1RK1 w kq - 4 6");
        let mut pos = Position::from_fen(START_FEN).unwrap();
        assert_eq!(find_san(&pos, "e4"), Some(Move::new(12, 28, Move::DOUBLE_PUSH)));
        pos.make(Move::new(12, 28, Move::DOUBLE_PUSH));
        assert!(find_san(&pos, "e4").is_none());
        assert!(find_san(&pos, "exd5").is_none());
    }

    #[test]
    fn book_samples_epd_and_pgn() {
        let dir = std::env::temp_dir();
        let epd = dir.join(format!("datagen-book-{}.epd", std::process::id()));
        let pgn = dir.join(format!("datagen-book-{}.pgn", std::process::id()));
        std::fs::write(
            &epd,
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1\n\nrnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2\n",
        )
        .unwrap();
        std::fs::write(&pgn, "[Event \"x\"]\n\n1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 4. Ba4 Nf6 1/2-1/2\n\n1. d4 d5 1-0\n")
            .unwrap();
        let mut rng = || 0u64;
        let epd_book = Book::open(&epd).unwrap();
        let mut file = None;
        let pos = epd_book.sample(&mut rng, &mut file).unwrap();
        assert_eq!(pos.fen(), "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
        let pgn_book = Book::open(&pgn).unwrap();
        let pos = pgn_book.sample(&mut rng, &mut file).unwrap();
        assert!(pos.fen().contains(" w KQkq") && pos.ply() == 8);
        std::fs::remove_file(epd).unwrap();
        std::fs::remove_file(pgn).unwrap();
    }

    #[test]
    fn seeded_games_are_deterministic() {
        let limits = Limits { nodes: Some(200), ..Limits::default() };
        let settings = Settings { min_ply: 2, max_score: Some(1000), binary: false };
        let play_seed = |seed: u64| {
            let mut state = seed;
            let mut random = move || {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state
            };
            let mut generator = Generator::new(Searcher::new(1), limits.clone(), settings, None, Vec::new());
            let positions = generator.play(&mut random);
            (positions, generator.out)
        };
        let first = play_seed(12345);
        let second = play_seed(12345);
        assert!(first.0 > 0);
        assert_eq!(first.1, second.1);
        let other = play_seed(54321);
        assert_ne!(first.1, other.1);
    }

    #[test]
    fn network_file_errors_are_clear() {
        let dir = std::env::temp_dir();
        let missing = dir.join(format!("datagen-missing-{}.bin", std::process::id()));
        let _ = std::fs::remove_file(&missing);
        let error = install_network(&missing).unwrap_err();
        assert!(error.contains("cannot read network"), "{error}");
        let bad = dir.join(format!("datagen-bad-{}.bin", std::process::id()));
        std::fs::write(&bad, b"not a network").unwrap();
        let error = install_network(&bad).unwrap_err();
        assert!(error.contains("cannot use network"), "{error}");
        std::fs::remove_file(bad).unwrap();
    }
}
