//! A compact in-engine opening book: a sorted table from a position's
//! Zobrist hash to legal moves with weights and counts. The binary format is
//! described in `docs/opening-book.md`.
//!
//! Entries are sorted by key so a probe is one binary search. Every book move
//! is matched against the legal moves of the current position before it is
//! used, so a corrupt, stale or foreign entry is skipped and the engine
//! searches instead.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use crate::bitboard::{BISHOP, BLACK, KNIGHT, QUEEN, ROOK};
use crate::movegen::legal_moves;
use crate::position::{Move, Position};

pub const MAGIC: &[u8; 4] = b"CBK1";
pub const HEADER_BYTES: usize = 16;
pub const POSITION_BYTES: usize = 10;
pub const MOVE_BYTES: usize = 6;
/// No legal chess position has more moves than this.
pub const MAX_MOVES_PER_POSITION: usize = 218;

/// One move in a book position.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BookMove {
    /// From square (6 bits), to square (6 bits), promotion code (3 bits):
    /// 0 none, 1 knight, 2 bishop, 3 rook, 4 queen.
    pub raw: u16,
    /// Selection weight; zero disables the move.
    pub weight: u16,
    /// How many generated lines used the move.
    pub count: u16,
}

/// All book moves from one position.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BookPosition {
    pub key: u64,
    pub moves: Vec<BookMove>,
}

/// A loaded opening book, sorted by key with unique keys.
#[derive(Clone, Debug, Default)]
pub struct Book {
    positions: Vec<BookPosition>,
}

/// Encodes a legal move in the book's move format.
pub fn encode_move(m: Move) -> u16 {
    let promotion: u16 = match m.promotion() {
        None => 0,
        Some(KNIGHT) => 1,
        Some(BISHOP) => 2,
        Some(ROOK) => 3,
        Some(QUEEN) => 4,
        _ => 0,
    };
    m.from() as u16 | ((m.to() as u16) << 6) | (promotion << 12)
}

/// Decodes a book move into from, to and promotion code.
pub fn decode_move(raw: u16) -> Option<(usize, usize, u16)> {
    let promotion = raw >> 12;
    let from = (raw & 63) as usize;
    let to = ((raw >> 6) & 63) as usize;
    (promotion <= 4 && from != to).then_some((from, to, promotion))
}

fn valid_raw(raw: u16) -> bool {
    decode_move(raw).is_some()
}

/// The number of plies played before `pos` in a normal game, from its
/// fullmove counter and side to move.
pub fn book_ply(pos: &Position) -> usize {
    (pos.fullmove as usize - 1) * 2 + (pos.side == BLACK) as usize
}

impl Book {
    /// Builds a book from already-sorted positions, checking the invariants
    /// the binary format relies on.
    pub fn from_positions(positions: Vec<BookPosition>) -> Result<Book, String> {
        if positions.len() > u32::MAX as usize {
            return Err("too many positions for a book".into());
        }
        let mut previous: Option<u64> = None;
        let mut total_moves = 0usize;
        for position in &positions {
            if let Some(prev) = previous {
                if position.key <= prev {
                    return Err("book keys are not strictly increasing".into());
                }
            }
            previous = Some(position.key);
            if position.moves.is_empty() || position.moves.len() > MAX_MOVES_PER_POSITION {
                return Err("a book position needs between 1 and 218 moves".into());
            }
            for &m in &position.moves {
                if !valid_raw(m.raw) {
                    return Err(format!("invalid book move {:#06x}", m.raw));
                }
            }
            total_moves += position.moves.len();
        }
        if total_moves > u32::MAX as usize {
            return Err("too many moves for a book".into());
        }
        Ok(Book { positions })
    }

    pub fn load(path: &Path) -> Result<Book, String> {
        let bytes = fs::read(path).map_err(|e| e.to_string())?;
        Book::from_bytes(&bytes)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Book, String> {
        if bytes.len() < HEADER_BYTES {
            return Err("book is shorter than its header".into());
        }
        if &bytes[0..4] != MAGIC {
            return Err("not a CBK1 book".into());
        }
        let position_count = read_u32(bytes, 4) as usize;
        let move_count = read_u32(bytes, 8) as usize;
        let flags = read_u32(bytes, 12);
        if flags != 0 {
            return Err(format!("unsupported book flags {flags}"));
        }
        let expected = position_count
            .checked_mul(POSITION_BYTES)
            .and_then(|n| move_count.checked_mul(MOVE_BYTES).and_then(|m| n.checked_add(m)))
            .and_then(|n| HEADER_BYTES.checked_add(n))
            .ok_or("book size overflows")?;
        if bytes.len() != expected {
            return Err(format!("book has {} bytes, header expects {expected}", bytes.len()));
        }

        let mut cursor = HEADER_BYTES;
        let mut positions = Vec::with_capacity(position_count);
        let mut previous: Option<u64> = None;
        let mut total_moves = 0usize;
        for _ in 0..position_count {
            let key = read_u64(bytes, cursor);
            cursor += 8;
            let count = read_u16(bytes, cursor) as usize;
            cursor += 2;
            if count == 0 || count > MAX_MOVES_PER_POSITION {
                return Err(format!("bad move count {count} for key {key:016x}"));
            }
            if total_moves + count > move_count {
                return Err(format!("header says {move_count} moves, body has more"));
            }
            if let Some(prev) = previous {
                if key <= prev {
                    return Err("book keys are not strictly increasing".into());
                }
            }
            previous = Some(key);
            let mut moves = Vec::with_capacity(count);
            for _ in 0..count {
                let raw = read_u16(bytes, cursor);
                let weight = read_u16(bytes, cursor + 2);
                let used = read_u16(bytes, cursor + 4);
                cursor += MOVE_BYTES;
                if !valid_raw(raw) {
                    return Err(format!("invalid book move {raw:#06x} for key {key:016x}"));
                }
                moves.push(BookMove { raw, weight, count: used });
            }
            total_moves += moves.len();
            positions.push(BookPosition { key, moves });
        }
        if total_moves != move_count {
            return Err(format!("header says {move_count} moves, body has {total_moves}"));
        }
        Ok(Book { positions })
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let move_count: usize = self.positions.iter().map(|p| p.moves.len()).sum();
        let mut bytes =
            Vec::with_capacity(HEADER_BYTES + self.positions.len() * POSITION_BYTES + move_count * MOVE_BYTES);
        bytes.extend_from_slice(MAGIC);
        bytes.extend_from_slice(&(self.positions.len() as u32).to_le_bytes());
        bytes.extend_from_slice(&(move_count as u32).to_le_bytes());
        bytes.extend_from_slice(&0u32.to_le_bytes());
        for position in &self.positions {
            bytes.extend_from_slice(&position.key.to_le_bytes());
            bytes.extend_from_slice(&(position.moves.len() as u16).to_le_bytes());
            for m in &position.moves {
                bytes.extend_from_slice(&m.raw.to_le_bytes());
                bytes.extend_from_slice(&m.weight.to_le_bytes());
                bytes.extend_from_slice(&m.count.to_le_bytes());
            }
        }
        bytes
    }

    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        fs::write(path, self.to_bytes())
    }

    pub fn len(&self) -> usize {
        self.positions.len()
    }

    pub fn is_empty(&self) -> bool {
        self.positions.is_empty()
    }

    pub fn move_count(&self) -> usize {
        self.positions.iter().map(|p| p.moves.len()).sum()
    }

    pub fn positions(&self) -> &[BookPosition] {
        &self.positions
    }

    /// The moves stored for a position hash.
    pub fn lookup(&self, key: u64) -> Option<&[BookMove]> {
        self.positions.binary_search_by_key(&key, |p| p.key).ok().map(|i| self.positions[i].moves.as_slice())
    }

    /// Chooses a legal book move for `pos`, or `None` when out of book.
    ///
    /// `max_ply` is the deepest book ply allowed, counted from the start of
    /// a normal game. `random_percent` is the chance (0-100) of choosing a
    /// weighted random move instead of the highest-weighted one. Moves with
    /// zero weight, malformed encodings or moves that are not legal in `pos`
    /// are ignored.
    pub fn probe(
        &self,
        pos: &Position,
        max_ply: usize,
        random_percent: u8,
        random: &mut impl FnMut() -> u64,
    ) -> Option<Move> {
        if book_ply(pos) >= max_ply {
            return None;
        }
        let entries = self.lookup(pos.hash)?;
        let legal = legal_moves(pos);
        let legal = legal.as_slice();
        let candidates: Vec<(Move, BookMove)> = entries
            .iter()
            .filter(|m| m.weight > 0)
            .filter_map(|&entry| legal.iter().copied().find(|&m| encode_move(m) == entry.raw).map(|m| (m, entry)))
            .collect();
        if candidates.is_empty() {
            return None;
        }
        if random_percent > 0 && random() % 100 < random_percent as u64 {
            let total: u64 = candidates.iter().map(|(_, m)| m.weight as u64).sum();
            if total > 0 {
                let mut pick = random() % total;
                for (m, entry) in &candidates {
                    if pick < entry.weight as u64 {
                        return Some(*m);
                    }
                    pick -= entry.weight as u64;
                }
            }
        }
        candidates.iter().max_by_key(|(_, entry)| (entry.weight, entry.count, !entry.raw)).map(|(m, _)| *m)
    }
}

impl BookPosition {
    /// Builds a position entry from moves, merging duplicate moves and
    /// sorting moves by their encoded form.
    pub fn from_moves(key: u64, moves: impl IntoIterator<Item = BookMove>) -> BookPosition {
        let mut merged: BTreeMap<u16, (u32, u32)> = BTreeMap::new();
        for m in moves {
            let slot = merged.entry(m.raw).or_insert((0, 0));
            slot.0 = slot.0.saturating_add(m.weight as u32);
            slot.1 = slot.1.saturating_add(m.count as u32);
        }
        let moves = merged
            .into_iter()
            .map(|(raw, (weight, count))| BookMove {
                raw,
                weight: weight.min(u16::MAX as u32) as u16,
                count: count.min(u16::MAX as u32) as u16,
            })
            .collect();
        BookPosition { key, moves }
    }
}

/// Collects generated lines into a book, merging repeated positions/moves.
pub struct BookBuilder {
    positions: BTreeMap<u64, BTreeMap<u16, (u32, u32)>>,
    max_entries: usize,
}

impl BookBuilder {
    pub fn new(max_entries: usize) -> BookBuilder {
        BookBuilder { positions: BTreeMap::new(), max_entries }
    }

    pub fn len(&self) -> usize {
        self.positions.len()
    }

    pub fn is_empty(&self) -> bool {
        self.positions.is_empty()
    }

    /// Adds one occurrence of `m` from the position with hash `key`.
    /// Returns false when the position would exceed the entry cap or the
    /// move or weight is invalid.
    pub fn add(&mut self, key: u64, m: Move, weight: u32, count: u32) -> bool {
        let raw = encode_move(m);
        if weight == 0 || count == 0 || !valid_raw(raw) {
            return false;
        }
        if !self.positions.contains_key(&key) && self.positions.len() >= self.max_entries {
            return false;
        }
        let slot = self.positions.entry(key).or_default().entry(raw).or_insert((0, 0));
        slot.0 = slot.0.saturating_add(weight).min(u16::MAX as u32);
        slot.1 = slot.1.saturating_add(count).min(u16::MAX as u32);
        true
    }

    pub fn finish(self) -> Book {
        let positions = self
            .positions
            .into_iter()
            .map(|(key, moves)| BookPosition {
                key,
                moves: moves
                    .into_iter()
                    .map(|(raw, (weight, count))| BookMove { raw, weight: weight as u16, count: count as u16 })
                    .collect(),
            })
            .collect();
        Book { positions }
    }
}

fn read_u16(bytes: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([bytes[at], bytes[at + 1]])
}

fn read_u32(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
}

fn read_u64(bytes: &[u8], at: usize) -> u64 {
    u64::from_le_bytes([
        bytes[at],
        bytes[at + 1],
        bytes[at + 2],
        bytes[at + 3],
        bytes[at + 4],
        bytes[at + 5],
        bytes[at + 6],
        bytes[at + 7],
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::notation::find_move;

    fn start_book(moves: Vec<BookMove>) -> Book {
        let key = Position::start().hash;
        Book::from_positions(vec![BookPosition { key, moves }]).unwrap()
    }

    fn entry(raw: u16, weight: u16, count: u16) -> BookMove {
        BookMove { raw, weight, count }
    }

    type RawMove = (u16, u16, u16);
    type RawPosition<'a> = (u64, &'a [RawMove]);

    fn raw_book(positions: &[RawPosition<'_>]) -> Vec<u8> {
        let moves: usize = positions.iter().map(|(_, m)| m.len()).sum();
        let mut bytes = Vec::new();
        bytes.extend_from_slice(MAGIC);
        bytes.extend_from_slice(&(positions.len() as u32).to_le_bytes());
        bytes.extend_from_slice(&(moves as u32).to_le_bytes());
        bytes.extend_from_slice(&0u32.to_le_bytes());
        for &(key, moves) in positions {
            bytes.extend_from_slice(&key.to_le_bytes());
            bytes.extend_from_slice(&(moves.len() as u16).to_le_bytes());
            for &(raw, weight, count) in moves {
                bytes.extend_from_slice(&raw.to_le_bytes());
                bytes.extend_from_slice(&weight.to_le_bytes());
                bytes.extend_from_slice(&count.to_le_bytes());
            }
        }
        bytes
    }

    #[test]
    fn moves_encode_from_to_promotion_and_decode() {
        let mut pos = Position::start();
        let e4 = find_move(&pos, "e2e4").unwrap();
        let raw = encode_move(e4);
        assert_eq!(raw, 12 | (28 << 6));
        assert_eq!(decode_move(raw), Some((12, 28, 0)));

        let promo_fen = "8/P7/8/8/8/8/8/K6k w - - 0 1";
        pos = Position::from_fen(promo_fen).unwrap();
        for (text, code) in [("a7a8n", 1), ("a7a8b", 2), ("a7a8r", 3), ("a7a8q", 4)] {
            let m = find_move(&pos, text).unwrap();
            assert_eq!(encode_move(m) >> 12, code);
            assert_eq!(decode_move(encode_move(m)).unwrap().2, code);
        }

        let castle = Position::from_fen("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1").unwrap();
        let short = find_move(&castle, "e1g1").unwrap();
        assert_eq!(encode_move(short), 4 | (6 << 6));
        let ep = Position::from_fen("8/8/8/3pP3/8/8/8/K6k w - d6 0 1").unwrap();
        assert_eq!(encode_move(find_move(&ep, "e5d6").unwrap()), 36 | (43 << 6));

        assert!(decode_move(0).is_none());
        assert!(decode_move(12 | (12 << 6)).is_none());
        assert!(decode_move(12 | (28 << 6) | (5 << 12)).is_none());
        assert!(decode_move(12 | (28 << 6) | (8 << 12)).is_none());
    }

    #[test]
    fn file_format_round_trips_and_rejects_damage() {
        let key1 = 0x0102_0304_0506_0708u64;
        let key2 = 0xf0e0_d0c0_b0a0_9080u64;
        let book = Book::from_positions(vec![
            BookPosition { key: key1, moves: vec![entry(0x1234, 5, 2), entry(0x2345, 1, 1)] },
            BookPosition { key: key2, moves: vec![entry(0x3456, 9, 4)] },
        ])
        .unwrap();
        let bytes = book.to_bytes();
        assert_eq!(bytes.len(), HEADER_BYTES + 2 * POSITION_BYTES + 3 * MOVE_BYTES);
        let loaded = Book::from_bytes(&bytes).unwrap();
        assert_eq!(loaded.positions(), book.positions());
        assert_eq!(loaded.len(), 2);
        assert_eq!(loaded.move_count(), 3);

        let mut bad_magic = bytes.clone();
        bad_magic[0] = b'X';
        assert!(Book::from_bytes(&bad_magic).is_err());
        assert!(Book::from_bytes(&bytes[..HEADER_BYTES - 1]).is_err());
        assert!(Book::from_bytes(&bytes[..bytes.len() - 1]).is_err());
        let mut trailing = bytes.clone();
        trailing.push(0);
        assert!(Book::from_bytes(&trailing).is_err());
        let mut flags = bytes.clone();
        flags[12] = 1;
        assert!(Book::from_bytes(&flags).is_err());

        let unsorted = raw_book(&[(key2, &[(0x1234, 1, 1)]), (key1, &[(0x1234, 1, 1)])]);
        assert!(Book::from_bytes(&unsorted).is_err());
        let duplicate = raw_book(&[(key1, &[(0x1234, 1, 1)]), (key1, &[(0x1234, 1, 1)])]);
        assert!(Book::from_bytes(&duplicate).is_err());
        let no_moves = raw_book(&[(key1, &[])]);
        assert!(Book::from_bytes(&no_moves).is_err());
        let bad_move = raw_book(&[(key1, &[(0, 1, 1)])]);
        assert!(Book::from_bytes(&bad_move).is_err());
        let bad_promo = raw_book(&[(key1, &[(12 | (28 << 6) | (5 << 12), 1, 1)])]);
        assert!(Book::from_bytes(&bad_promo).is_err());
        let wrong_count = {
            let mut b = raw_book(&[(key1, &[(12 | (28 << 6), 1, 1)])]);
            b[8..12].copy_from_slice(&2u32.to_le_bytes());
            b
        };
        assert!(Book::from_bytes(&wrong_count).is_err());
        assert!(Book::from_positions(vec![
            BookPosition { key: key2, moves: vec![entry(0x1234, 1, 1)] },
            BookPosition { key: key1, moves: vec![entry(0x1234, 1, 1)] }
        ])
        .is_err());
    }

    #[test]
    fn selection_prefers_weight_then_count_then_move() {
        let pos = Position::start();
        let e4 = find_move(&pos, "e2e4").unwrap();
        let d4 = find_move(&pos, "d2d4").unwrap();
        let c4 = find_move(&pos, "c2c4").unwrap();
        let book = start_book(vec![entry(encode_move(e4), 2, 1), entry(encode_move(d4), 5, 1)]);
        assert_eq!(book.probe(&pos, 64, 0, &mut || 0), Some(d4));

        let tie = start_book(vec![entry(encode_move(e4), 3, 1), entry(encode_move(d4), 3, 1)]);
        let d4_low = encode_move(d4) < encode_move(e4);
        assert_eq!(tie.probe(&pos, 64, 0, &mut || 0), Some(if d4_low { d4 } else { e4 }));

        let counts = start_book(vec![entry(encode_move(e4), 3, 1), entry(encode_move(d4), 3, 8)]);
        assert_eq!(counts.probe(&pos, 64, 0, &mut || 0), Some(d4));

        let weighted = start_book(vec![entry(encode_move(e4), 1, 1), entry(encode_move(d4), 3, 1)]);
        let mut call = 0usize;
        let mut random = || {
            // Each probe draws one value for the 0-100 roll and one for the
            // weighted pick: 0, then 0, 1, 2, 3, 0, ...
            let value = if call.is_multiple_of(2) { 0 } else { ((call / 2) % 4) as u64 };
            call += 1;
            value
        };
        let mut chosen = Vec::new();
        for _ in 0..4 {
            chosen.push(weighted.probe(&pos, 64, 100, &mut random));
        }
        assert_eq!(chosen, vec![Some(e4), Some(d4), Some(d4), Some(d4)]);

        let disabled = start_book(vec![entry(encode_move(e4), 0, 10), entry(encode_move(d4), 1, 1)]);
        assert_eq!(disabled.probe(&pos, 64, 0, &mut || 0), Some(d4));
        let c_book = start_book(vec![entry(encode_move(c4), 0, 1)]);
        assert_eq!(c_book.probe(&pos, 64, 0, &mut || 0), None);
    }

    #[test]
    fn probe_filters_illegal_moves_and_misses_fall_back() {
        let mut pos = Position::start();
        let e4 = find_move(&pos, "e2e4").unwrap();
        let illegal = 12 | (36 << 6); // e2e5
        let illegal_book = start_book(vec![entry(illegal, 100, 1)]);
        assert_eq!(illegal_book.probe(&pos, 64, 0, &mut || 0), None);
        assert_eq!(illegal_book.probe(&pos, 64, 100, &mut || 0), None);

        let mixed = start_book(vec![entry(illegal, 100, 1), entry(encode_move(e4), 1, 1)]);
        assert_eq!(mixed.probe(&pos, 64, 0, &mut || 0), Some(e4));
        assert_eq!(mixed.probe(&pos, 64, 100, &mut || 0), Some(e4));

        // The book has no entry for the position after e2e4.
        pos.make(e4);
        assert_eq!(mixed.probe(&pos, 64, 0, &mut || 0), None);
        // Malformed raw moves are never chosen even if they somehow got in.
        let malformed = Book { positions: vec![BookPosition { key: pos.hash, moves: vec![entry(0, 5, 1)] }] };
        assert_eq!(malformed.probe(&pos, 64, 0, &mut || 0), None);
        // Depth limit applies from the start of the game.
        assert_eq!(mixed.probe(&Position::start(), 0, 0, &mut || 0), None);
        assert_eq!(mixed.probe(&Position::start(), 1, 0, &mut || 0), Some(e4));
        assert_eq!(mixed.probe(&pos, 1, 0, &mut || 0), None);
    }

    #[test]
    fn builder_merges_caps_and_produces_sorted_bytes() {
        let pos = Position::start();
        let e4 = find_move(&pos, "e2e4").unwrap();
        let d4 = find_move(&pos, "d2d4").unwrap();
        let mut builder = BookBuilder::new(2);
        assert!(builder.add(pos.hash, e4, 1, 1));
        assert!(builder.add(pos.hash, e4, 2, 2));
        assert!(builder.add(pos.hash, d4, 1, 1));
        let key2 = 7u64;
        let raw_e4 = encode_move(e4);
        assert!(builder.add(key2, e4, 1, 1));
        assert!(!builder.add(9, d4, 1, 1));
        assert!(!builder.add(pos.hash, e4, 0, 1));
        let book = builder.finish();
        assert_eq!(book.len(), 2);
        assert_eq!(book.move_count(), 3);
        let bytes = book.to_bytes();
        assert_eq!(Book::from_bytes(&bytes).unwrap().positions(), book.positions());
        let moves = book.lookup(pos.hash).unwrap();
        assert_eq!(moves.iter().find(|m| m.raw == raw_e4).unwrap().weight, 3);
        assert_eq!(moves.iter().find(|m| m.raw == raw_e4).unwrap().count, 3);

        let mut capped = BookBuilder::new(0);
        assert!(capped.is_empty());
        assert!(!capped.add(1, e4, 1, 1));
        assert!(capped.finish().is_empty());
    }

    #[test]
    fn book_loads_and_saves_a_file() {
        let path = std::env::temp_dir().join(format!("chess-book-{}.cbk", std::process::id()));
        let pos = Position::start();
        let e4 = find_move(&pos, "e2e4").unwrap();
        let mut builder = BookBuilder::new(10);
        assert!(builder.add(pos.hash, e4, 1, 1));
        let book = builder.finish();
        book.save(&path).unwrap();
        let loaded = Book::load(&path).unwrap();
        assert_eq!(loaded.lookup(pos.hash), book.lookup(pos.hash));
        let bad = std::env::temp_dir().join(format!("chess-bad-book-{}.cbk", std::process::id()));
        std::fs::write(&bad, b"nope").unwrap();
        assert!(Book::load(&bad).is_err());
        let _ = std::fs::remove_file(path);
        let _ = std::fs::remove_file(bad);
    }
}
