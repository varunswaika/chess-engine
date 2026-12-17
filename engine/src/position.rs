//! The board: where the pieces are, whose turn it is, and how a move
//! changes that. Moves are made and unmade in place; the undo stack doubles
//! as the game history used to detect repetition.

use crate::bitboard::*;
use crate::eval::{piece_square, PHASE_WEIGHT};
use crate::nnue::network;

pub const START_FEN: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

/// Value of `Position::ep` when no en passant capture is possible.
pub const NO_SQUARE: u8 = 64;

const WHITE_KINGSIDE: u8 = 1;
const WHITE_QUEENSIDE: u8 = 2;
const BLACK_KINGSIDE: u8 = 4;
const BLACK_QUEENSIDE: u8 = 8;

/// A move in 16 bits: from (6), to (6), kind (4).
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub struct Move(pub u16);

impl Move {
    pub const NONE: Move = Move(0);
    pub const QUIET: u16 = 0;
    pub const DOUBLE_PUSH: u16 = 1;
    pub const CASTLE_KING: u16 = 2;
    pub const CASTLE_QUEEN: u16 = 3;
    pub const CAPTURE: u16 = 4;
    pub const EN_PASSANT: u16 = 5;
    /// Promotion kinds are `PROMOTION + (piece - KNIGHT)`, plus `CAPTURE`.
    pub const PROMOTION: u16 = 8;

    #[inline]
    pub fn new(from: usize, to: usize, kind: u16) -> Move {
        Move(from as u16 | (to as u16) << 6 | kind << 12)
    }
    #[inline]
    pub fn from(self) -> usize {
        (self.0 & 63) as usize
    }
    #[inline]
    pub fn to(self) -> usize {
        (self.0 >> 6 & 63) as usize
    }
    #[inline]
    pub fn kind(self) -> u16 {
        self.0 >> 12
    }
    #[inline]
    pub fn is_capture(self) -> bool {
        self.kind() & Move::CAPTURE != 0
    }
    #[inline]
    pub fn is_castle(self) -> bool {
        matches!(self.kind(), Move::CASTLE_KING | Move::CASTLE_QUEEN)
    }
    /// The piece promoted to, if any.
    #[inline]
    pub fn promotion(self) -> Option<usize> {
        (self.kind() & Move::PROMOTION != 0).then(|| (self.kind() & 3) as usize + KNIGHT)
    }
    /// Neither a capture nor a promotion.
    #[inline]
    pub fn is_quiet(self) -> bool {
        self.kind() < Move::CAPTURE
    }
}

// Zobrist keys: one random number per (colour, piece, square), per castling
// state, per en passant file, and one for the side to move. A position's
// hash is the XOR of the keys that apply, so a move updates it in a few
// operations.
const fn splitmix(state: u64) -> u64 {
    let mut z = state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

const fn zobrist_keys() -> [u64; 793] {
    let mut keys = [0u64; 793];
    let mut i = 0;
    while i < keys.len() {
        keys[i] = splitmix((i as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15));
        i += 1;
    }
    keys
}

static ZOBRIST: [u64; 793] = zobrist_keys();

#[inline]
fn piece_key(colour: usize, piece: usize, sq: usize) -> u64 {
    ZOBRIST[(colour * 6 + piece) * 64 + sq]
}
#[inline]
fn castling_key(rights: u8) -> u64 {
    ZOBRIST[768 + rights as usize]
}
#[inline]
fn ep_key(sq: u8) -> u64 {
    ZOBRIST[784 + (sq & 7) as usize]
}
const SIDE_KEY: usize = 792;

/// Castling rights that survive a move touching each square.
const fn castling_masks() -> [u8; 64] {
    let mut masks = [15u8; 64];
    masks[0] = 15 & !WHITE_QUEENSIDE;
    masks[4] = 15 & !(WHITE_KINGSIDE | WHITE_QUEENSIDE);
    masks[7] = 15 & !WHITE_KINGSIDE;
    masks[56] = 15 & !BLACK_QUEENSIDE;
    masks[60] = 15 & !(BLACK_KINGSIDE | BLACK_QUEENSIDE);
    masks[63] = 15 & !BLACK_KINGSIDE;
    masks
}
const CASTLING_MASK: [u8; 64] = castling_masks();

/// Piece values for static exchange evaluation.
pub const SEE_VALUE: [i32; 7] = [100, 320, 330, 500, 900, 20000, 0];

#[derive(Clone)]
struct Undo {
    captured: u8,
    castling: u8,
    ep: u8,
    halfmove: u16,
    fullmove: u16,
    hash: u64,
    mg: i32,
    eg: i32,
    phase: i32,
}

#[derive(Clone)]
pub struct Position {
    /// Squares holding each piece type, both colours together.
    pub pieces: [u64; 6],
    /// Squares holding each colour's pieces.
    pub colours: [u64; 2],
    /// Piece type on each square, or `EMPTY`.
    pub board: [u8; 64],
    pub side: usize,
    pub castling: u8,
    /// En passant target square, recorded only when a pawn can capture
    /// there, so that repetition is counted the way the rules define it.
    pub ep: u8,
    pub halfmove: u16,
    pub fullmove: u16,
    pub hash: u64,
    /// Material and piece-square sums, White minus Black, kept up to date
    /// move by move for the evaluation.
    pub mg: i32,
    pub eg: i32,
    pub phase: i32,
    stack: Vec<Undo>,
    /// The network's first-layer sums, two halves for each position on the
    /// line being searched, kept flat; empty when no network is installed.
    accumulators: Vec<i16>,
    /// Set while a move is taken back: the accumulator is popped, not updated.
    undoing: bool,
}

impl Position {
    pub fn start() -> Position {
        Position::from_fen(START_FEN).expect("the start position is valid")
    }

    pub fn from_fen(fen: &str) -> Result<Position, String> {
        let fields: Vec<&str> = fen.split_whitespace().collect();
        if fields.len() < 2 {
            return Err("FEN needs at least a board and a side to move".into());
        }
        let mut pos = Position {
            pieces: [0; 6],
            colours: [0; 2],
            board: [EMPTY; 64],
            side: WHITE,
            castling: 0,
            ep: NO_SQUARE,
            halfmove: 0,
            fullmove: 1,
            hash: 0,
            mg: 0,
            eg: 0,
            phase: 0,
            stack: Vec::with_capacity(256),
            accumulators: network().map(|n| n.empty()).unwrap_or_default(),
            undoing: false,
        };

        let ranks: Vec<&str> = fields[0].split('/').collect();
        if ranks.len() != 8 {
            return Err("FEN board needs eight ranks".into());
        }
        for (i, rank) in ranks.iter().enumerate() {
            let mut file = 0;
            for c in rank.chars() {
                if let Some(skip) = c.to_digit(10) {
                    if !(1..=8).contains(&skip) {
                        return Err(format!("bad empty count '{c}' in FEN"));
                    }
                    file += skip as usize;
                } else {
                    let piece = "pnbrqk".find(c.to_ascii_lowercase()).ok_or(format!("bad piece '{c}' in FEN"))?;
                    if file > 7 {
                        return Err("FEN rank is too long".into());
                    }
                    let colour = if c.is_ascii_uppercase() { WHITE } else { BLACK };
                    pos.put(colour, piece, (7 - i) * 8 + file);
                    file += 1;
                }
            }
            if file != 8 {
                return Err("FEN rank does not have eight squares".into());
            }
        }
        for colour in [WHITE, BLACK] {
            if (pos.pieces[KING] & pos.colours[colour]).count_ones() != 1 {
                return Err("each side needs exactly one king".into());
            }
        }
        if pos.pieces[PAWN] & (RANK_1 | RANK_8) != 0 {
            return Err("pawns cannot stand on the first or last rank".into());
        }
        // Each side has at most the pieces of a real game: eight pawns, and
        // extra pieces only in place of pawns that were promoted. Move lists
        // hold 256 moves; the most known in a legal position is 218.
        for colour in [WHITE, BLACK] {
            let count = |piece: usize| (pos.pieces[piece] & pos.colours[colour]).count_ones() as i32;
            let promoted = (count(KNIGHT) - 2).max(0)
                + (count(BISHOP) - 2).max(0)
                + (count(ROOK) - 2).max(0)
                + (count(QUEEN) - 1).max(0);
            if count(PAWN) > 8 || promoted > 8 - count(PAWN) {
                return Err("more pieces than a game can have".into());
            }
        }

        pos.side = match fields[1] {
            "w" => WHITE,
            "b" => BLACK,
            _ => return Err("side to move must be 'w' or 'b'".into()),
        };
        for c in fields.get(2).unwrap_or(&"-").chars() {
            // A right is kept only if king and rook still stand at home.
            let (right, king, rook, colour) = match c {
                'K' => (WHITE_KINGSIDE, 4, 7, WHITE),
                'Q' => (WHITE_QUEENSIDE, 4, 0, WHITE),
                'k' => (BLACK_KINGSIDE, 60, 63, BLACK),
                'q' => (BLACK_QUEENSIDE, 60, 56, BLACK),
                '-' => continue,
                _ => return Err(format!("bad castling right '{c}' in FEN")),
            };
            let home = |sq: usize, piece: usize| pos.board[sq] == piece as u8 && pos.colours[colour] & bit(sq) != 0;
            if home(king, KING) && home(rook, ROOK) {
                pos.castling |= right;
            }
        }
        if let Some(&text) = fields.get(3) {
            if text != "-" {
                let sq = parse_square(text).ok_or("bad en passant square in FEN")?;
                let pushed = if pos.side == WHITE { sq.wrapping_sub(8) } else { sq + 8 };
                let rank_ok = sq / 8 == if pos.side == WHITE { 5 } else { 2 };
                let them = pos.side ^ 1;
                if rank_ok
                    && pos.board[sq] == EMPTY
                    && pos.pieces[PAWN] & pos.colours[them] & bit(pushed) != 0
                    && pos.ep_capture_legal(pos.side, sq)
                {
                    pos.ep = sq as u8;
                }
            }
        }
        // Counters are capped well below the u16 limit, so a long game from
        // such a FEN cannot wrap them.
        pos.halfmove = fields.get(4).and_then(|t| t.parse().ok()).unwrap_or(0).min(1000);
        pos.fullmove = fields.get(5).and_then(|t| t.parse().ok()).unwrap_or(1).clamp(1, 10000);

        pos.hash = pos.compute_hash();
        // The side that just moved cannot have left its king in check.
        let king = pos.king_square(pos.side ^ 1);
        if pos.attackers_to_colour(king, pos.occupied(), pos.side) != 0 {
            return Err("the side not to move is in check".into());
        }
        Ok(pos)
    }

    pub fn fen(&self) -> String {
        let mut out = String::new();
        for rank in (0..8).rev() {
            let mut empty = 0;
            for file in 0..8 {
                let sq = rank * 8 + file;
                if self.board[sq] == EMPTY {
                    empty += 1;
                    continue;
                }
                if empty > 0 {
                    out.push_str(&empty.to_string());
                    empty = 0;
                }
                let letter = b"pnbrqk"[self.board[sq] as usize] as char;
                out.push(if self.colours[WHITE] & bit(sq) != 0 { letter.to_ascii_uppercase() } else { letter });
            }
            if empty > 0 {
                out.push_str(&empty.to_string());
            }
            if rank > 0 {
                out.push('/');
            }
        }
        out.push_str(if self.side == WHITE { " w " } else { " b " });
        if self.castling == 0 {
            out.push('-');
        }
        for (right, letter) in
            [(WHITE_KINGSIDE, 'K'), (WHITE_QUEENSIDE, 'Q'), (BLACK_KINGSIDE, 'k'), (BLACK_QUEENSIDE, 'q')]
        {
            if self.castling & right != 0 {
                out.push(letter);
            }
        }
        let ep = if self.ep == NO_SQUARE { "-".to_string() } else { square_name(self.ep as usize) };
        out.push_str(&format!(" {ep} {} {}", self.halfmove, self.fullmove));
        out
    }

    /// The hash computed from scratch; `hash` must always equal it.
    pub fn compute_hash(&self) -> u64 {
        let mut hash = castling_key(self.castling);
        for colour in [WHITE, BLACK] {
            for sq in bits(self.colours[colour]) {
                hash ^= piece_key(colour, self.board[sq] as usize, sq);
            }
        }
        if self.ep != NO_SQUARE {
            hash ^= ep_key(self.ep);
        }
        if self.side == BLACK {
            hash ^= ZOBRIST[SIDE_KEY];
        }
        hash
    }

    #[inline]
    fn put(&mut self, colour: usize, piece: usize, sq: usize) {
        self.pieces[piece] |= bit(sq);
        self.colours[colour] |= bit(sq);
        self.board[sq] = piece as u8;
        // Taking a move back restores hash, sums and accumulators from the
        // undo record, so only the board needs changing here.
        if self.undoing {
            return;
        }
        self.hash ^= piece_key(colour, piece, sq);
        let (mg, eg) = piece_square(colour, piece, sq);
        self.mg += mg;
        self.eg += eg;
        self.phase += PHASE_WEIGHT[piece];
        if !self.accumulators.is_empty() {
            let network = network().expect("an accumulator needs an installed network");
            let top = self.accumulators.len() - 2 * network.hidden();
            network.add(&mut self.accumulators[top..], colour, piece, sq);
        }
    }

    #[inline]
    fn remove(&mut self, colour: usize, piece: usize, sq: usize) {
        self.pieces[piece] ^= bit(sq);
        self.colours[colour] ^= bit(sq);
        self.board[sq] = EMPTY;
        if self.undoing {
            return;
        }
        self.hash ^= piece_key(colour, piece, sq);
        let (mg, eg) = piece_square(colour, piece, sq);
        self.mg -= mg;
        self.eg -= eg;
        self.phase -= PHASE_WEIGHT[piece];
        if !self.accumulators.is_empty() {
            let network = network().expect("an accumulator needs an installed network");
            let top = self.accumulators.len() - 2 * network.hidden();
            network.remove(&mut self.accumulators[top..], colour, piece, sq);
        }
    }

    fn save(&mut self, captured: u8) {
        self.stack.push(Undo {
            captured,
            castling: self.castling,
            ep: self.ep,
            halfmove: self.halfmove,
            fullmove: self.fullmove,
            hash: self.hash,
            mg: self.mg,
            eg: self.eg,
            phase: self.phase,
        });
    }

    fn restore(&mut self) -> u8 {
        let undo = self.stack.pop().expect("a move to take back");
        self.castling = undo.castling;
        self.ep = undo.ep;
        self.halfmove = undo.halfmove;
        self.fullmove = undo.fullmove;
        self.hash = undo.hash;
        self.mg = undo.mg;
        self.eg = undo.eg;
        self.phase = undo.phase;
        undo.captured
    }

    /// The hash after playing `m`, or `None` when the move may set a new
    /// en passant square (a double pawn push, which `make` tests separately).
    #[inline]
    pub fn child_hash(&self, m: Move) -> Option<u64> {
        let kind = m.kind();
        if kind == Move::DOUBLE_PUSH {
            return None;
        }
        let (us, them) = (self.side, self.side ^ 1);
        let (from, to) = (m.from(), m.to());
        let piece = self.board[from] as usize;
        let captured_sq = if kind == Move::EN_PASSANT { to ^ 8 } else { to };
        let mut hash = self.hash;
        if self.ep != NO_SQUARE {
            hash ^= ep_key(self.ep);
        }
        if m.is_capture() {
            hash ^= piece_key(them, self.board[captured_sq] as usize, captured_sq);
        }
        hash ^= piece_key(us, piece, from);
        hash ^= piece_key(us, m.promotion().unwrap_or(piece), to);
        if kind == Move::CASTLE_KING {
            hash ^= piece_key(us, ROOK, to + 1) ^ piece_key(us, ROOK, to - 1);
        } else if kind == Move::CASTLE_QUEEN {
            hash ^= piece_key(us, ROOK, to - 2) ^ piece_key(us, ROOK, to + 1);
        }
        let rights = self.castling & CASTLING_MASK[from] & CASTLING_MASK[to];
        if rights != self.castling {
            hash ^= castling_key(self.castling) ^ castling_key(rights);
        }
        Some(hash ^ ZOBRIST[SIDE_KEY])
    }

    /// Plays a legal move.
    pub fn make(&mut self, m: Move) {
        let (us, them) = (self.side, self.side ^ 1);
        let (from, to, kind) = (m.from(), m.to(), m.kind());
        let piece = self.board[from] as usize;
        // An en passant capture takes the pawn beside the mover, not on `to`.
        let captured_sq = if kind == Move::EN_PASSANT { to ^ 8 } else { to };
        let captured = if m.is_capture() { self.board[captured_sq] } else { EMPTY };
        self.save(captured);
        if !self.accumulators.is_empty() {
            let stride = 2 * network().expect("an accumulator needs an installed network").hidden();
            let top = self.accumulators.len() - stride;
            self.accumulators.extend_from_within(top..);
        }

        if self.ep != NO_SQUARE {
            self.hash ^= ep_key(self.ep);
            self.ep = NO_SQUARE;
        }
        self.halfmove = self.halfmove.saturating_add(1);
        if kind <= Move::DOUBLE_PUSH {
            // A quiet move or pawn push: update board, hash, sums and
            // accumulator in one pass.
            let masks = bit(from) | bit(to);
            self.pieces[piece] ^= masks;
            self.colours[us] ^= masks;
            self.board[from] = EMPTY;
            self.board[to] = piece as u8;
            self.hash ^= piece_key(us, piece, from) ^ piece_key(us, piece, to);
            let (mg_from, eg_from) = piece_square(us, piece, from);
            let (mg_to, eg_to) = piece_square(us, piece, to);
            self.mg += mg_to - mg_from;
            self.eg += eg_to - eg_from;
            if !self.accumulators.is_empty() {
                let network = network().expect("an accumulator needs an installed network");
                let stride = 2 * network.hidden();
                let top = self.accumulators.len() - stride;
                network.swap(&mut self.accumulators[top..], us, piece, from, to);
            }
        } else if (kind == Move::CAPTURE || kind == Move::EN_PASSANT) && captured != EMPTY {
            // A capture without promotion: update both pieces, hash, sums,
            // phase and accumulator in one pass.
            let victim = captured as usize;
            self.pieces[victim] &= !bit(captured_sq);
            self.colours[them] &= !bit(captured_sq);
            let masks = bit(from) | bit(to);
            self.pieces[piece] ^= masks;
            self.colours[us] ^= masks;
            self.board[from] = EMPTY;
            self.board[to] = piece as u8;
            if captured_sq != to {
                self.board[captured_sq] = EMPTY;
            }
            self.hash ^= piece_key(them, victim, captured_sq) ^ piece_key(us, piece, from) ^ piece_key(us, piece, to);
            let (mg_cap, eg_cap) = piece_square(them, victim, captured_sq);
            let (mg_from, eg_from) = piece_square(us, piece, from);
            let (mg_to, eg_to) = piece_square(us, piece, to);
            self.mg += mg_to - mg_from - mg_cap;
            self.eg += eg_to - eg_from - eg_cap;
            self.phase -= PHASE_WEIGHT[victim];
            self.halfmove = 0;
            if !self.accumulators.is_empty() {
                let network = network().expect("an accumulator needs an installed network");
                let stride = 2 * network.hidden();
                let top = self.accumulators.len() - stride;
                network.capture(&mut self.accumulators[top..], us, piece, from, to, them, victim, captured_sq);
            }
        } else {
            if captured != EMPTY {
                self.remove(them, captured as usize, captured_sq);
                self.halfmove = 0;
            }
            self.remove(us, piece, from);
            self.put(us, m.promotion().unwrap_or(piece), to);
        }

        if piece == PAWN {
            self.halfmove = 0;
            if kind == Move::DOUBLE_PUSH {
                let passed = (from + to) / 2;
                if self.ep_capture_legal(them, passed) {
                    self.ep = passed as u8;
                    self.hash ^= ep_key(self.ep);
                }
            }
        } else if kind == Move::CASTLE_KING {
            self.remove(us, ROOK, to + 1);
            self.put(us, ROOK, to - 1);
        } else if kind == Move::CASTLE_QUEEN {
            self.remove(us, ROOK, to - 2);
            self.put(us, ROOK, to + 1);
        }

        let rights = self.castling & CASTLING_MASK[from] & CASTLING_MASK[to];
        if rights != self.castling {
            self.hash ^= castling_key(self.castling) ^ castling_key(rights);
            self.castling = rights;
        }
        self.side = them;
        self.hash ^= ZOBRIST[SIDE_KEY];
        if us == BLACK {
            self.fullmove = self.fullmove.saturating_add(1);
        }
    }

    /// Takes back the last move, which must be `m`.
    pub fn unmake(&mut self, m: Move) {
        self.undoing = true;
        if !self.accumulators.is_empty() {
            let stride = 2 * network().expect("an accumulator needs an installed network").hidden();
            let len = self.accumulators.len();
            self.accumulators.truncate(len - stride);
        }
        self.side ^= 1;
        let (us, them) = (self.side, self.side ^ 1);
        let (from, to, kind) = (m.from(), m.to(), m.kind());
        let piece = if m.promotion().is_some() { PAWN } else { self.board[to] as usize };
        self.remove(us, self.board[to] as usize, to);
        self.put(us, piece, from);
        if kind == Move::CASTLE_KING {
            self.remove(us, ROOK, to - 1);
            self.put(us, ROOK, to + 1);
        } else if kind == Move::CASTLE_QUEEN {
            self.remove(us, ROOK, to + 1);
            self.put(us, ROOK, to - 2);
        }
        let captured = self.restore();
        if captured != EMPTY {
            let captured_sq = if kind == Move::EN_PASSANT { to ^ 8 } else { to };
            // `restore` has already set hash and sums, so place it directly.
            self.pieces[captured as usize] |= bit(captured_sq);
            self.colours[them] |= bit(captured_sq);
            self.board[captured_sq] = captured;
        }
        self.undoing = false;
    }

    /// The network's current accumulator, White's half then Black's, if a
    /// network is installed and this position has one.
    pub fn accumulator(&self) -> Option<&[i16]> {
        let stride = 2 * network()?.hidden();
        let top = self.accumulators.len().checked_sub(stride)?;
        Some(&self.accumulators[top..])
    }

    /// The network's evaluation for the side to move, if one is installed.
    #[inline]
    pub fn network_eval(&self) -> Option<i32> {
        let network = network()?;
        self.network_eval_with(network)
    }

    #[inline]
    pub(crate) fn network_eval_with(&self, network: &crate::nnue::Network) -> Option<i32> {
        let stride = 2 * network.hidden();
        let top = self.accumulators.len().checked_sub(stride)?;
        Some(network.evaluate(&self.accumulators[top..], self.side))
    }

    /// Passes the turn. Only the search does this.
    pub fn make_null(&mut self) {
        self.save(EMPTY);
        if self.ep != NO_SQUARE {
            self.hash ^= ep_key(self.ep);
            self.ep = NO_SQUARE;
        }
        self.halfmove = self.halfmove.saturating_add(1);
        self.side ^= 1;
        self.hash ^= ZOBRIST[SIDE_KEY];
    }

    pub fn unmake_null(&mut self) {
        self.side ^= 1;
        self.restore();
    }

    /// How many earlier times this exact position has occurred, in the game
    /// or on the line being searched.
    pub fn repetitions(&self) -> usize {
        let n = self.stack.len();
        let limit = (self.halfmove as usize).min(n);
        (2..=limit).step_by(2).filter(|i| self.stack[n - i].hash == self.hash).count()
    }

    /// Whether this exact position has occurred earlier in the game or on
    /// the line being searched.
    #[inline]
    pub fn has_repetition(&self) -> bool {
        let n = self.stack.len();
        let limit = (self.halfmove as usize).min(n);
        if limit < 2 {
            return false;
        }
        self.stack[n - limit..].iter().rev().skip(1).step_by(2).any(|undo| undo.hash == self.hash)
    }

    /// Number of moves played since the position was set up.
    pub fn ply(&self) -> usize {
        self.stack.len()
    }

    /// Plies from the start of the game according to the fullmove counter
    /// and side to move, as Stockfish's game_ply.
    pub fn game_ply(&self) -> usize {
        (self.fullmove.saturating_sub(1) as usize) * 2 + self.side
    }

    /// True when the last move played captured a piece (including en passant).
    pub fn last_move_was_capture(&self) -> bool {
        self.stack.last().is_some_and(|undo| undo.captured != EMPTY)
    }

    #[inline]
    pub fn occupied(&self) -> u64 {
        self.colours[WHITE] | self.colours[BLACK]
    }

    #[inline]
    pub fn king_square(&self, colour: usize) -> usize {
        lsb(self.pieces[KING] & self.colours[colour])
    }

    /// Pieces of both colours that attack a square, given the occupancy.
    #[inline]
    pub fn attackers_to(&self, sq: usize, occupied: u64) -> u64 {
        let diagonal = self.pieces[BISHOP] | self.pieces[QUEEN];
        let straight = self.pieces[ROOK] | self.pieces[QUEEN];
        (pawn_attacks(BLACK, sq) & self.pieces[PAWN] & self.colours[WHITE])
            | (pawn_attacks(WHITE, sq) & self.pieces[PAWN] & self.colours[BLACK])
            | (knight_attacks(sq) & self.pieces[KNIGHT])
            | (king_attacks(sq) & self.pieces[KING])
            | (bishop_attacks(sq, occupied) & diagonal)
            | (rook_attacks(sq, occupied) & straight)
    }

    /// Pieces of `colour` that attack a square, given the occupancy.
    #[inline]
    pub fn attackers_to_colour(&self, sq: usize, occupied: u64, colour: usize) -> u64 {
        let ours = self.colours[colour];
        let diagonal = (self.pieces[BISHOP] | self.pieces[QUEEN]) & ours;
        let straight = (self.pieces[ROOK] | self.pieces[QUEEN]) & ours;
        (pawn_attacks(colour ^ 1, sq) & self.pieces[PAWN] & ours)
            | (knight_attacks(sq) & self.pieces[KNIGHT] & ours)
            | (king_attacks(sq) & self.pieces[KING] & ours)
            | (bishop_attacks(sq, occupied) & diagonal)
            | (rook_attacks(sq, occupied) & straight)
    }

    /// Enemy pieces giving check to the side to move.
    #[inline]
    pub fn checkers(&self) -> u64 {
        self.attackers_to_colour(self.king_square(self.side), self.occupied(), self.side ^ 1)
    }

    #[inline]
    pub fn in_check(&self) -> bool {
        self.checkers() != 0
    }

    /// True when playing `m` leaves the opponent in check. The move is not
    /// made, so this works for moves before make.
    pub fn gives_check(&self, m: Move) -> bool {
        let us = self.side;
        let them = us ^ 1;
        let (from, to) = (m.from(), m.to());
        let piece = self.board[from] as usize;
        if piece == EMPTY as usize {
            return false;
        }
        let enemy_king = self.king_square(them);
        let captured_sq = if m.kind() == Move::EN_PASSANT { to ^ 8 } else { to };
        let mut occupied = self.occupied() ^ bit(from);
        if m.is_capture() {
            occupied ^= bit(captured_sq);
        }
        occupied |= bit(to);
        let mut moved_mask = bit(from);
        if m.is_castle() {
            let (rook_from, rook_to) =
                if m.kind() == Move::CASTLE_KING { (to + 1, to - 1) } else { (to - 2, to + 1) };
            occupied ^= bit(rook_from) ^ bit(rook_to);
            moved_mask |= bit(rook_from);
            if rook_attacks(rook_to, occupied) & bit(enemy_king) != 0 {
                return true;
            }
        }
        let placed = m.promotion().unwrap_or(piece);
        let attacks = match placed {
            PAWN => pawn_attacks(us, to),
            KNIGHT => knight_attacks(to),
            BISHOP => bishop_attacks(to, occupied),
            ROOK => rook_attacks(to, occupied),
            QUEEN => bishop_attacks(to, occupied) | rook_attacks(to, occupied),
            KING => king_attacks(to),
            _ => 0,
        };
        if attacks & bit(enemy_king) != 0 {
            return true;
        }
        // A move can also uncover a check from a piece left behind.
        self.attackers_to_colour(enemy_king, occupied, us) & !moved_mask != 0
    }

    /// True when `capturer` has a legal en passant capture onto `ep`.
    fn ep_capture_legal(&self, capturer: usize, ep: usize) -> bool {
        let captured = ep ^ 8;
        let froms = pawn_attacks(capturer ^ 1, ep) & self.pieces[PAWN] & self.colours[capturer];
        if froms == 0 {
            return false;
        }
        let king = self.king_square(capturer);
        let occupied = self.occupied();
        bits(froms).any(|from| {
            let after = (occupied ^ bit(from) ^ bit(captured)) | bit(ep);
            self.attackers_to_colour(king, after, capturer ^ 1) & !bit(captured) == 0
        })
    }

    /// True when the side has something other than king and pawns.
    pub fn has_pieces(&self, colour: usize) -> bool {
        self.colours[colour] & !(self.pieces[PAWN] | self.pieces[KING]) != 0
    }

    /// Neither side can possibly give mate: bare kings, a single minor
    /// piece, or only bishops that all stand on one colour of square.
    pub fn insufficient_material(&self) -> bool {
        if self.pieces[PAWN] | self.pieces[ROOK] | self.pieces[QUEEN] != 0 {
            return false;
        }
        let minors = self.pieces[KNIGHT] | self.pieces[BISHOP];
        if minors.count_ones() <= 1 {
            return true;
        }
        const LIGHT: u64 = 0x55aa_55aa_55aa_55aa;
        let bishops = self.pieces[BISHOP];
        self.pieces[KNIGHT] == 0 && (bishops & LIGHT == 0 || bishops & !LIGHT == 0)
    }

    /// Static exchange evaluation: does playing `m` and then trading on its
    /// target square, each side always capturing with its cheapest piece,
    /// win at least `threshold` centipawns?
    pub fn see_at_least(&self, m: Move, threshold: i32) -> bool {
        if !matches!(m.kind(), Move::QUIET | Move::CAPTURE | Move::EN_PASSANT | Move::DOUBLE_PUSH) {
            return threshold <= 0;
        }
        let (from, to) = (m.from(), m.to());
        let en_passant = m.kind() == Move::EN_PASSANT;
        let victim_sq = if en_passant { to ^ 8 } else { to };
        let victim = if en_passant { SEE_VALUE[PAWN] } else { SEE_VALUE[self.board[victim_sq] as usize] };
        let swap = victim - threshold;
        if swap < 0 {
            return false;
        }
        let swap = SEE_VALUE[self.board[from] as usize] - swap;
        if swap <= 0 {
            return true;
        }
        self.see_after_swap(from, to, en_passant, swap)
    }

    /// Whether a capture is worth at least zero by static exchange
    /// evaluation, with the capture's squares already decoded.
    #[inline]
    pub fn see_capture_wins(&self, from: usize, to: usize, en_passant: bool) -> bool {
        let captured_sq = if en_passant { to ^ 8 } else { to };
        let victim = if en_passant { SEE_VALUE[PAWN] } else { SEE_VALUE[self.board[captured_sq] as usize] };
        let swap = SEE_VALUE[self.board[from] as usize] - victim;
        swap <= 0 || self.see_after_swap(from, to, en_passant, swap)
    }

    fn see_after_swap(&self, from: usize, to: usize, en_passant: bool, mut swap: i32) -> bool {
        let captured_sq = if en_passant { to ^ 8 } else { to };
        let mut occupied = (self.occupied() ^ bit(from) ^ if en_passant { bit(captured_sq) } else { 0 }) | bit(to);
        let mut attackers = self.attackers_to(to, occupied);
        let diagonal = self.pieces[BISHOP] | self.pieces[QUEEN];
        let straight = self.pieces[ROOK] | self.pieces[QUEEN];
        let mut side = self.side;
        let mut wins = true;
        loop {
            side ^= 1;
            attackers &= occupied;
            let ours = attackers & self.colours[side];
            if ours == 0 {
                break;
            }
            wins = !wins;
            let piece = if ours & self.pieces[PAWN] != 0 {
                PAWN
            } else if ours & self.pieces[KNIGHT] != 0 {
                KNIGHT
            } else if ours & self.pieces[BISHOP] != 0 {
                BISHOP
            } else if ours & self.pieces[ROOK] != 0 {
                ROOK
            } else if ours & self.pieces[QUEEN] != 0 {
                QUEEN
            } else {
                KING
            };
            if piece == KING {
                // The king may only capture if nothing can take it back.
                return if attackers & self.colours[side ^ 1] != 0 { !wins } else { wins };
            }
            swap = SEE_VALUE[piece] - swap;
            if swap < wins as i32 {
                break;
            }
            occupied ^= bit(lsb(ours & self.pieces[piece]));
            // Removing a piece may uncover a slider behind it.
            if piece == PAWN || piece == BISHOP || piece == QUEEN {
                attackers |= bishop_attacks(to, occupied) & diagonal;
            }
            if piece == ROOK || piece == QUEEN {
                attackers |= rook_attacks(to, occupied) & straight;
            }
        }
        wins
    }
}

pub fn square_name(sq: usize) -> String {
    format!("{}{}", (b'a' + (sq % 8) as u8) as char, sq / 8 + 1)
}

pub fn parse_square(text: &str) -> Option<usize> {
    let bytes = text.as_bytes();
    if bytes.len() != 2 || !(b'a'..=b'h').contains(&bytes[0]) || !(b'1'..=b'8').contains(&bytes[1]) {
        return None;
    }
    Some((bytes[1] - b'1') as usize * 8 + (bytes[0] - b'a') as usize)
}
