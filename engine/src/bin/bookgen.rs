//! Builds a CBK1 opening book from seed positions and the engine's own
//! bounded search.
//!
//!   bookgen --out FILE [--seeds FILE] [--random N] [--seed N]
//!           [--plies N] [--depth N] [--nodes N] [--movetime MS]
//!           [--max-entries N]
//!
//! Seeds are a PGN or EPD file (`--seeds`) and/or random legal openings
//! (`--random`). PGN and random opening moves are stored on the way to the
//! seed position; then the engine extends each line for `--plies` moves with
//! the given search limits. Every move is checked against the legal move list
//! before it is stored. Positions and moves are sorted, and the generator is
//! seeded from `--seed`, so the same inputs give the same book.

use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::path::Path;
use std::time::Instant;

use chess::bitboard::{BISHOP, KING, KNIGHT, PAWN, QUEEN, ROOK};
use chess::book::{Book, BookBuilder};
use chess::game::status;
use chess::movegen::legal_moves;
use chess::notation::move_to_uci;
use chess::position::{parse_square, Move, Position};
use chess::search::{Limits, Searcher};

const USAGE: &str = "usage: bookgen --out FILE [--seeds FILE] [--random N] [--seed N]
       [--plies N] [--depth N] [--nodes N] [--movetime MS] [--max-entries N]";
const DEFAULT_NODES: u64 = 10_000;
const DEFAULT_MAX_ENTRIES: usize = 4096;

#[derive(Clone, Debug)]
struct Config {
    out: String,
    seeds: Option<String>,
    random: usize,
    seed: u64,
    plies: usize,
    depth: Option<i32>,
    nodes: Option<u64>,
    movetime: Option<u64>,
    max_entries: usize,
}

impl Config {
    fn limits(&self) -> Limits {
        Limits { depth: self.depth, nodes: self.nodes, move_time: self.movetime.map(|ms| ms as f64), soft_time: None }
    }
}

fn value(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned()
}

fn number<T: std::str::FromStr>(args: &[String], name: &str) -> Result<Option<T>, String> {
    match value(args, name) {
        None => Ok(None),
        Some(text) => text.parse().map(Some).map_err(|_| format!("{name} expects a number, got '{text}'")),
    }
}

fn parse_args(args: &[String]) -> Result<Config, String> {
    let out = value(args, "--out").ok_or("--out is required")?;
    let seeds = value(args, "--seeds");
    let random = number::<usize>(args, "--random")?.unwrap_or(0);
    let seed = number::<u64>(args, "--seed")?.unwrap_or(1);
    let plies = number::<usize>(args, "--plies")?.unwrap_or(16);
    if plies == 0 {
        return Err("--plies must be at least 1".into());
    }
    let depth = number::<i32>(args, "--depth")?;
    if depth.is_some_and(|d| d < 1) {
        return Err("--depth must be at least 1".into());
    }
    let mut nodes = number::<u64>(args, "--nodes")?;
    if nodes == Some(0) {
        return Err("--nodes must be at least 1".into());
    }
    let movetime = number::<u64>(args, "--movetime")?;
    if movetime == Some(0) {
        return Err("--movetime must be at least 1".into());
    }
    if depth.is_none() && nodes.is_none() && movetime.is_none() {
        nodes = Some(DEFAULT_NODES);
    }
    let max_entries = number::<usize>(args, "--max-entries")?.unwrap_or(DEFAULT_MAX_ENTRIES);
    if max_entries == 0 {
        return Err("--max-entries must be at least 1".into());
    }
    if seeds.is_none() && random == 0 {
        return Err("give --seeds FILE or --random N".into());
    }
    Ok(Config { out, seeds, random, seed, plies, depth, nodes, movetime, max_entries })
}

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Rng {
        Rng(seed.max(1))
    }

    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
}

fn random_opening(rng: &mut Rng) -> Vec<Move> {
    let mut pos = Position::start();
    let plies = 4 + (rng.next() % 5) as usize;
    let mut moves = Vec::with_capacity(plies);
    for _ in 0..plies {
        let legal = legal_moves(&pos);
        if legal.is_empty() {
            break;
        }
        let chosen = legal.as_slice()[(rng.next() % legal.len() as u64) as usize];
        pos.make(chosen);
        moves.push(chosen);
    }
    moves
}

enum SeedFile {
    Lines(Vec<Vec<Move>>),
    Positions(Vec<Position>),
}

fn load_seed_file(path: &Path) -> Result<SeedFile, String> {
    let mut file = File::open(path).map_err(|e| format!("cannot open seed file {}: {e}", path.display()))?;
    let mut start = [0u8; 512];
    let n = file.read(&mut start).map_err(|e| format!("cannot read seed file {}: {e}", path.display()))?;
    let pgn = path.extension().is_some_and(|e| e.eq_ignore_ascii_case("pgn"))
        || start[..n].iter().find(|b| !b.is_ascii_whitespace()) == Some(&b'[');
    if pgn {
        Ok(SeedFile::Lines(load_pgn(path)?))
    } else {
        Ok(SeedFile::Positions(load_epd(path)?))
    }
}

fn load_epd(path: &Path) -> Result<Vec<Position>, String> {
    let file = File::open(path).map_err(|e| format!("cannot open seed file {}: {e}", path.display()))?;
    let reader = BufReader::new(file);
    let mut positions = Vec::new();
    for line in reader.lines() {
        let line = line.map_err(|e| format!("cannot read seed file {}: {e}", path.display()))?;
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with(';') {
            continue;
        }
        let fields: Vec<&str> = line.split_whitespace().take(6).collect();
        if fields.len() < 2 {
            continue;
        }
        if let Ok(pos) = Position::from_fen(&fields.join(" ")) {
            positions.push(pos);
        }
    }
    if positions.is_empty() {
        return Err(format!("no valid positions in seed file {}", path.display()));
    }
    Ok(positions)
}

fn is_pgn_result(token: &str) -> bool {
    matches!(token, "1-0" | "0-1" | "1/2-1/2" | "*")
}

fn load_pgn(path: &Path) -> Result<Vec<Vec<Move>>, String> {
    let file = File::open(path).map_err(|e| format!("cannot open seed file {}: {e}", path.display()))?;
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
        let line = line.map_err(|e| format!("cannot read seed file {}: {e}", path.display()))?;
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
        return Err(format!("no openings in PGN seed file {}", path.display()));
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
        'N' => Some(KNIGHT),
        'B' => Some(BISHOP),
        'R' => Some(ROOK),
        'Q' => Some(QUEEN),
        'K' => Some(KING),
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

fn extend_line_from_start(
    opening: &[Move],
    config: &Config,
    limits: &Limits,
    searcher: &mut Searcher,
    builder: &mut BookBuilder,
) -> Result<(), String> {
    let mut pos = Position::start();
    for &m in opening {
        let legal = legal_moves(&pos);
        if !legal.as_slice().contains(&m) {
            return Err(format!("seed move {} is illegal in {}", move_to_uci(m), pos.fen()));
        }
        if builder.len() >= config.max_entries {
            return Ok(());
        }
        if !builder.add(pos.hash, m, 1, 1) {
            return Ok(());
        }
        pos.make(m);
    }
    extend_line(pos, config, limits, searcher, builder)
}

fn extend_line(
    mut pos: Position,
    config: &Config,
    limits: &Limits,
    searcher: &mut Searcher,
    builder: &mut BookBuilder,
) -> Result<(), String> {
    for _ in 0..config.plies {
        if builder.len() >= config.max_entries || status(&pos).over {
            break;
        }
        let outcome = searcher.search_move(&mut pos, limits);
        let Some(chosen) = outcome.best else { break };
        let legal = legal_moves(&pos);
        if !legal.as_slice().contains(&chosen) {
            return Err(format!("engine chose illegal move {} in {}", move_to_uci(chosen), pos.fen()));
        }
        if !builder.add(pos.hash, chosen, 1, 1) {
            break;
        }
        pos.make(chosen);
    }
    Ok(())
}

fn run(config: &Config) -> Result<String, String> {
    let started = Instant::now();
    let limits = config.limits();
    let mut searcher = Searcher::new(16);
    let mut builder = BookBuilder::new(config.max_entries);
    let mut rng = Rng::new(config.seed);
    let mut lines = 0usize;

    if let Some(path) = &config.seeds {
        match load_seed_file(Path::new(path))? {
            SeedFile::Lines(openings) => {
                for opening in openings {
                    if builder.len() >= config.max_entries {
                        break;
                    }
                    extend_line_from_start(&opening, config, &limits, &mut searcher, &mut builder)?;
                    lines += 1;
                }
            }
            SeedFile::Positions(positions) => {
                for pos in positions {
                    if builder.len() >= config.max_entries {
                        break;
                    }
                    extend_line(pos, config, &limits, &mut searcher, &mut builder)?;
                    lines += 1;
                }
            }
        }
    }
    for _ in 0..config.random {
        if builder.len() >= config.max_entries {
            break;
        }
        let opening = random_opening(&mut rng);
        extend_line_from_start(&opening, config, &limits, &mut searcher, &mut builder)?;
        lines += 1;
    }
    if builder.is_empty() {
        return Err("no book moves were generated".into());
    }

    let book = builder.finish();
    let bytes = book.to_bytes();
    if let Err(error) = Book::from_bytes(&bytes) {
        return Err(format!("generated book failed validation: {error}"));
    }
    std::fs::write(&config.out, &bytes).map_err(|e| format!("cannot write {}: {e}", config.out))?;
    Ok(format!(
        "{} positions, {} moves from {} lines in {:.0} ms, written to {}",
        book.len(),
        book.move_count(),
        lines,
        started.elapsed().as_secs_f64() * 1000.0,
        config.out
    ))
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "--help" || a == "-h") {
        println!("{USAGE}");
        return;
    }
    let fail = |message: String| -> ! {
        eprintln!("bookgen: {message}\n{USAGE}");
        std::process::exit(2);
    };
    let config = parse_args(&args).unwrap_or_else(|e| fail(e));
    match run(&config) {
        Ok(summary) => println!("{summary}"),
        Err(error) => {
            eprintln!("bookgen: {error}");
            std::process::exit(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seeded_random_openings_are_legal_and_deterministic() {
        let mut first = Rng::new(42);
        let mut second = Rng::new(42);
        let opening = random_opening(&mut first);
        assert_eq!(opening, random_opening(&mut second));
        assert!((4..=8).contains(&opening.len()));
        let mut pos = Position::start();
        for m in opening {
            let legal = legal_moves(&pos);
            assert!(legal.as_slice().contains(&m));
            pos.make(m);
        }
    }

    #[test]
    fn seed_files_parse_pgn_and_epd() {
        let dir = std::env::temp_dir();
        let epd = dir.join(format!("bookgen-seeds-{}.epd", std::process::id()));
        let pgn = dir.join(format!("bookgen-seeds-{}.pgn", std::process::id()));
        std::fs::write(&epd, "# comment\nrnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1\n\nnot a fen\n")
            .unwrap();
        std::fs::write(&pgn, "[Event \"x\"]\n\n1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 4. Ba4 Nf6 1/2-1/2\n\n1. d4 d5 1-0\n")
            .unwrap();
        let SeedFile::Positions(positions) = load_seed_file(&epd).unwrap() else { panic!("expected EPD") };
        assert_eq!(positions.len(), 1);
        assert_eq!(positions[0].fen(), "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
        let SeedFile::Lines(openings) = load_seed_file(&pgn).unwrap() else { panic!("expected PGN") };
        assert_eq!(openings.len(), 2);
        assert_eq!(openings[0].len(), 8);
        assert_eq!(openings[1].len(), 2);
        std::fs::remove_file(epd).unwrap();
        std::fs::remove_file(pgn).unwrap();
    }

    #[test]
    fn builds_a_small_book_from_random_openings() {
        let out = std::env::temp_dir().join(format!("bookgen-smoke-{}.cbk", std::process::id()));
        let config = Config {
            out: out.to_string_lossy().into_owned(),
            seeds: None,
            random: 2,
            seed: 1,
            plies: 2,
            depth: None,
            nodes: Some(500),
            movetime: None,
            max_entries: 8,
        };
        let summary = run(&config).unwrap();
        assert!(summary.contains("positions"), "{summary}");
        let book = Book::load(&out).unwrap();
        assert!(!book.is_empty());
        assert!(book.len() <= 8);
        let start = Position::start();
        let chosen = book.probe(&start, 64, 0, &mut || 0).expect("a root move");
        assert!(legal_moves(&start).as_slice().contains(&chosen));
        std::fs::remove_file(out).unwrap();
    }
}
