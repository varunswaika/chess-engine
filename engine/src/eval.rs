//! Static evaluation, in centipawns, from the side to move's point of view.
//!
//! Every term has a middlegame and an endgame value; the two are blended by
//! how much material is left ("tapered"). Material and piece-square tables
//! are kept up to date by `Position` as moves are made; the rest is computed
//! here from the bitboards.

use crate::bitboard::*;
use crate::position::Position;
use crate::weights::{ENDGAME, MATERIAL, MIDDLEGAME, WEIGHTS};

/// How much each piece counts towards the middlegame; 24 in total at the start.
pub const PHASE_WEIGHT: [i32; 6] = [0, 1, 1, 2, 4, 0];
pub const MAX_PHASE: i32 = 24;

/// Material plus square value of one piece, signed for its colour.
#[inline]
pub fn piece_square(colour: usize, piece: usize, sq: usize) -> (i32, i32) {
    if colour == WHITE {
        let i = sq ^ 56;
        (MATERIAL[piece].0 + MIDDLEGAME[piece][i], MATERIAL[piece].1 + ENDGAME[piece][i])
    } else {
        (-MATERIAL[piece].0 - MIDDLEGAME[piece][sq], -MATERIAL[piece].1 - ENDGAME[piece][sq])
    }
}

// The terms beyond material and squares. Each is a feature with a count
// (ours minus theirs) and a weight; `tune` fits the weights to game results.
pub const BISHOP_PAIR: usize = 0;
pub const DOUBLED_PAWN: usize = 1;
pub const ISOLATED_PAWN: usize = 2;
/// Seven features: a passed pawn by how far it has advanced (ranks moved).
pub const PASSED_PAWN: usize = 3;
pub const ROOK_OPEN_FILE: usize = 10;
pub const ROOK_HALF_OPEN_FILE: usize = 11;
/// Four features, knight to queen: per square of mobility beyond a typical count.
pub const MOBILITY: usize = 12;
/// Four features, knight to queen: squares attacked next to the enemy king.
pub const KING_ATTACK: usize = 16;
/// Our pawns on the squares in front of our king.
pub const KING_SHIELD: usize = 20;
/// Files at or beside our king that hold none of our pawns.
pub const KING_OPEN_FILE: usize = 21;
/// Enemy pieces (not pawns) attacked by our pawns.
pub const PAWN_THREAT: usize = 22;
/// Enemy rooks and queens attacked by our knights and bishops.
pub const MINOR_THREAT: usize = 23;
/// For each passed pawn: how much nearer our king is than theirs to the
/// square in front of it.
pub const PASSED_KING: usize = 24;
/// Passed pawns defended by a pawn.
pub const PASSED_PROTECTED: usize = 25;
/// Having the move.
pub const TEMPO: usize = 26;
/// Knights on the fourth to sixth rank, defended by a pawn, that no enemy
/// pawn attacks.
pub const OUTPOST: usize = 27;
/// Six features: a pawn defended by a pawn or standing beside a friendly
/// pawn on the same rank, by how far it has advanced.
pub const CONNECTED_PAWN: usize = 28;
/// Rooks on the enemy's second rank.
pub const ROOK_SEVENTH: usize = 34;
pub const FEATURES: usize = 35;

const TYPICAL_MOBILITY: [i32; 5] = [0, 4, 6, 7, 13];

const FILES: [u64; 8] = {
    let mut files = [0u64; 8];
    let mut f = 0;
    while f < 8 {
        files[f] = FILE_A << f;
        f += 1;
    }
    files
};

const WHITE_AHEAD: [u64; 8] = {
    let mut ranks = [0u64; 8];
    let mut r = 0;
    while r < 8 {
        ranks[r] = if r == 7 { 0 } else { !0u64 << ((r + 1) * 8) };
        r += 1;
    }
    ranks
};

const BLACK_AHEAD: [u64; 8] = {
    let mut ranks = [0u64; 8];
    let mut r = 0;
    while r < 8 {
        ranks[r] = if r == 0 { 0 } else { (1u64 << (r * 8)) - 1 };
        r += 1;
    }
    ranks
};

const BESIDE_SQUARES: [u64; 64] = {
    let mut table = [0u64; 64];
    let mut sq = 0;
    while sq < 64 {
        let b = 1u64 << sq;
        table[sq] = ((b & !FILE_A) >> 1) | ((b & !FILE_H) << 1);
        sq += 1;
    }
    table
};

const KING_DISTANCE: [u8; 64 * 64] = {
    let mut table = [0u8; 64 * 64];
    let mut a = 0;
    while a < 64 {
        let mut b = 0;
        while b < 64 {
            let (fa, fb) = (a & 7, b & 7);
            let file = if fa > fb { fa - fb } else { fb - fa };
            let (ra, rb) = (a >> 3, b >> 3);
            let rank = if ra > rb { ra - rb } else { rb - ra };
            table[a * 64 + b] = if file > rank { file as u8 } else { rank as u8 };
            b += 1;
        }
        a += 1;
    }
    table
};

#[inline(always)]
fn king_distance(a: usize, b: usize) -> i32 {
    KING_DISTANCE[(a << 6) | b] as i32
}

fn pawn_attack_set(colour: usize, pawns: u64) -> u64 {
    if colour == WHITE {
        (pawns & !FILE_A) << 7 | (pawns & !FILE_H) << 9
    } else {
        (pawns & !FILE_A) >> 9 | (pawns & !FILE_H) >> 7
    }
}

/// Everything beyond material and piece-square tables, for one colour:
/// calls `add(feature, count)` for each term that applies.
#[inline(always)]
pub fn terms(pos: &Position, us: usize, add: &mut impl FnMut(usize, i32)) {
    let them = us ^ 1;
    let ours = pos.colours[us];
    let occupied = pos.occupied();
    let our_pawns = pos.pieces[PAWN] & ours;
    let their_pawns = pos.pieces[PAWN] & pos.colours[them];

    let (our_king, enemy_king) = (pos.king_square(us), pos.king_square(them));
    let our_pawn_attacks = pawn_attack_set(us, our_pawns);
    let their_pawn_attacks = pawn_attack_set(them, their_pawns);
    if pos.side == us {
        add(TEMPO, 1);
    }
    let targets = pos.colours[them] & !pos.pieces[PAWN] & !pos.pieces[KING];
    add(PAWN_THREAT, (our_pawn_attacks & targets).count_ones() as i32);
    let outposts = our_pawn_attacks
        & !their_pawn_attacks
        & if us == WHITE { 0x0000_ffff_ff00_0000 } else { 0x0000_00ff_ffff_0000 };
    add(OUTPOST, (pos.pieces[KNIGHT] & ours & outposts).count_ones() as i32);
    let heavy = (pos.pieces[ROOK] | pos.pieces[QUEEN]) & pos.colours[them];

    for sq in bits(our_pawns) {
        let file = FILES[sq & 7];
        let beside = (file & !FILE_A) >> 1 | (file & !FILE_H) << 1;
        let rank = sq >> 3;
        let ahead = if us == WHITE { WHITE_AHEAD[rank] } else { BLACK_AHEAD[rank] };
        let defended = pawn_attacks(them, sq) & our_pawns;
        if our_pawns & file & ahead != 0 {
            add(DOUBLED_PAWN, 1);
        } else if their_pawns & (file | beside) & ahead == 0 {
            let progress = if us == WHITE { rank } else { 7 - rank };
            add(PASSED_PAWN + progress.min(6), 1);
            let stop = if us == WHITE { sq + 8 } else { sq - 8 };
            add(PASSED_KING, king_distance(enemy_king, stop) - king_distance(our_king, stop));
            if defended != 0 {
                add(PASSED_PROTECTED, 1);
            }
        }
        if our_pawns & beside == 0 {
            add(ISOLATED_PAWN, 1);
        }
        // A pawn is connected when another pawn defends it or stands beside
        // it on the same rank.
        if defended != 0 || our_pawns & BESIDE_SQUARES[sq] != 0 {
            let progress = if us == WHITE { rank.saturating_sub(1) } else { 6usize.saturating_sub(rank) };
            add(CONNECTED_PAWN + progress.min(5), 1);
        }
    }
    if (pos.pieces[BISHOP] & ours).count_ones() >= 2 {
        add(BISHOP_PAIR, 1);
    }
    let seventh = if us == WHITE { 6 } else { 1 };
    for sq in bits(pos.pieces[ROOK] & ours) {
        let file = FILES[sq & 7];
        if our_pawns & file == 0 {
            add(if their_pawns & file == 0 { ROOK_OPEN_FILE } else { ROOK_HALF_OPEN_FILE }, 1);
        }
        if sq >> 3 == seventh {
            add(ROOK_SEVENTH, 1);
        }
    }

    // King safety: the pawns in front of our king and the files open
    // towards it; attacks on the enemy king are counted with mobility below.
    let king = our_king;
    let ring = king_attacks(king) | bit(king);
    let king_rank = king >> 3;
    let (front, ahead) =
        if us == WHITE { (ring << 8, WHITE_AHEAD[king_rank]) } else { (ring >> 8, BLACK_AHEAD[king_rank]) };
    add(KING_SHIELD, (our_pawns & (ring | front) & ahead).count_ones() as i32);
    let first_file = (king & 7).saturating_sub(1);
    let last_file = ((king & 7) + 1).min(7);
    for file in first_file..=last_file {
        if our_pawns & FILES[file] == 0 {
            add(KING_OPEN_FILE, 1);
        }
    }
    let their_ring = king_attacks(enemy_king) | bit(enemy_king);

    // Mobility: squares each piece can go to that are not held by our own
    // pawns or king and not covered by an enemy pawn.
    let area = !(our_pawns | pos.pieces[KING] & ours | their_pawn_attacks);
    macro_rules! mobility {
        ($piece:expr, $attacks:expr, $minor:expr) => {
            for sq in bits(pos.pieces[$piece] & ours) {
                let attacks: u64 = $attacks(sq);
                add(MOBILITY + $piece - 1, (attacks & area).count_ones() as i32 - TYPICAL_MOBILITY[$piece]);
                if $minor && attacks & heavy != 0 {
                    add(MINOR_THREAT, (attacks & heavy).count_ones() as i32);
                }
                let near = (attacks & their_ring).count_ones() as i32;
                if near != 0 {
                    add(KING_ATTACK + $piece - 1, near);
                }
            }
        };
    }
    mobility!(KNIGHT, knight_attacks, true);
    mobility!(BISHOP, |sq| bishop_attacks(sq, occupied), true);
    mobility!(ROOK, |sq| rook_attacks(sq, occupied), false);
    mobility!(QUEEN, |sq| bishop_attacks(sq, occupied) | rook_attacks(sq, occupied), false);
}

/// The square colour: 0 for a1, h8 and the other even-parity squares.
#[inline]
fn square_colour(sq: usize) -> usize {
    ((sq & 7) + (sq >> 3)) & 1
}

/// Whether `side` has enough material to force mate on its own. Two knights
/// cannot; a rook, a queen, bishop and knight or two bishops on opposite
/// colours can.
fn has_mating_material(pos: &Position, side: usize) -> bool {
    let ours = pos.colours[side];
    if (pos.pieces[QUEEN] | pos.pieces[ROOK]) & ours != 0 {
        return true;
    }
    let bishops = pos.pieces[BISHOP] & ours;
    let knights = pos.pieces[KNIGHT] & ours;
    let (b, n) = (bishops.count_ones(), knights.count_ones());
    if (b >= 1 && n >= 1) || n >= 3 {
        return true;
    }
    const LIGHT: u64 = 0x55aa_55aa_55aa_55aa;
    b >= 2 && bishops & LIGHT != 0 && bishops & !LIGHT != 0
}

/// How much of the tapered score to keep, in percent. Zero for dead or
/// safely drawn endings, three quarters for drawish material, and less as
/// the fifty-move clock runs down. Symmetric for both colours.
#[inline]
pub fn scale_factor(pos: &Position) -> i32 {
    if pos.insufficient_material() {
        return 0;
    }
    let mut scale = 100;
    let pawns = pos.pieces[PAWN];
    if pawns == 0 {
        if pos.pieces[ROOK] | pos.pieces[QUEEN] == 0 {
            let minors = pos.pieces[KNIGHT] | pos.pieces[BISHOP];
            let white = minors & pos.colours[WHITE];
            let black = minors & pos.colours[BLACK];
            let (wm, bm) = (white.count_ones(), black.count_ones());
            // One minor piece each at most cannot force mate.
            if wm <= 1 && bm <= 1 {
                return 0;
            }
            // Two knights against a bare king cannot force mate either.
            let two_knights = |side: usize| {
                let ours = pos.colours[side];
                let knights = pos.pieces[KNIGHT] & ours;
                let bishops = pos.pieces[BISHOP] & ours;
                knights.count_ones() == 2 && bishops == 0
            };
            if (wm == 2 && bm == 0 && two_knights(WHITE)) || (bm == 2 && wm == 0 && two_knights(BLACK)) {
                return 0;
            }
        }
    } else {
        // Wrong-coloured bishop and a lone rook pawn, with the defending king
        // already on the promotion square (and the attacker having no other
        // pieces that could mate or cover the promotion square).
        if pawns & (pawns - 1) == 0 {
            for side in [WHITE, BLACK] {
                let our_pawn = pos.pieces[PAWN] & pos.colours[side];
                if our_pawn == 0 {
                    continue;
                }
                let opp = side ^ 1;
                if pos.colours[opp] & !pos.pieces[KING] != 0 {
                    continue;
                }
                if (pos.pieces[KNIGHT] | pos.pieces[ROOK] | pos.pieces[QUEEN]) & pos.colours[side] != 0 {
                    continue;
                }
                let bishops = pos.pieces[BISHOP] & pos.colours[side];
                if bishops == 0 {
                    continue;
                }
                let file = lsb(our_pawn) & 7;
                if file != 0 && file != 7 {
                    continue;
                }
                let promo = if side == WHITE { 56 + file } else { file };
                if pos.king_square(opp) != promo {
                    continue;
                }
                if bits(bishops).all(|b| square_colour(b) != square_colour(promo)) {
                    return 0;
                }
            }
        }
        // Opposite-coloured bishops with no other pieces: hard to convert.
        if pos.pieces[KNIGHT] | pos.pieces[QUEEN] == 0 {
            if pos.pieces[ROOK] == 0 {
                let white = pos.pieces[BISHOP] & pos.colours[WHITE];
                let black = pos.pieces[BISHOP] & pos.colours[BLACK];
                if white.count_ones() == 1
                    && black.count_ones() == 1
                    && square_colour(lsb(white)) != square_colour(lsb(black))
                {
                    scale = scale * 3 / 4;
                }
            } else if pos.pieces[BISHOP] == 0 {
                // Rook endings with a single extra pawn are famously drawish.
                let white = (pos.pieces[ROOK] & pos.colours[WHITE]).count_ones();
                let black = (pos.pieces[ROOK] & pos.colours[BLACK]).count_ones();
                if white == 1 && black == 1 {
                    let wp = (pawns & pos.colours[WHITE]).count_ones() as i32;
                    let bp = (pawns & pos.colours[BLACK]).count_ones() as i32;
                    if (wp - bp).abs() == 1 {
                        scale = scale * 3 / 4;
                    }
                }
            }
        }
    }
    // With the fifty-move clock past 40 moves, move a winning score towards
    // zero so progress is made before the draw claim.
    if pos.halfmove >= 80 {
        let remaining = 100 - pos.halfmove.min(100) as i32;
        scale = scale * remaining / 20;
    }
    scale
}

/// With a won ending and no pawns to push, what matters is driving the
/// losing king to the edge (or, with bishop and knight, to a corner the
/// bishop controls) and bringing the winning king up to it.
fn mop_up(pos: &Position, winner: usize) -> i32 {
    let (ours, theirs) = (pos.king_square(winner), pos.king_square(winner ^ 1));
    let (f, r) = ((theirs % 8) as i32, (theirs / 8) as i32);
    let apart = ((ours % 8) as i32 - f).abs() + ((ours / 8) as i32 - r).abs();
    let lone = pos.colours[winner ^ 1] & !pos.pieces[KING] == 0;
    let bishops = pos.pieces[BISHOP] & pos.colours[winner];
    let knights = pos.pieces[KNIGHT] & pos.colours[winner];
    let spread = if lone
        && bishops.count_ones() == 1
        && knights.count_ones() == 1
        && (pos.pieces[ROOK] | pos.pieces[QUEEN]) & pos.colours[winner] == 0
    {
        // Bishop and knight mate: the losing king belongs in a corner of the
        // bishop's own square colour.
        let colour = square_colour(lsb(bishops));
        let corners = if colour == 0 { [(0, 0), (7, 7)] } else { [(0, 7), (7, 0)] };
        let corner_distance = corners.iter().map(|&(cf, cr)| (cf - f).abs() + (cr - r).abs()).min().unwrap_or(7);
        10 * (7 - corner_distance)
    } else {
        let from_centre = (2 * f - 7).abs() / 2 + (2 * r - 7).abs() / 2;
        10 * from_centre
    };
    spread + 4 * (14 - apart)
}

/// The hand-written evaluation, in centipawns for the side to move.
#[inline(always)]
fn hand_eval_impl(pos: &Position) -> i32 {
    let (mut mg, mut eg) = (pos.mg, pos.eg);
    let mut counts = [0i32; FEATURES];
    terms(pos, WHITE, &mut |feature, count| counts[feature] += count);
    terms(pos, BLACK, &mut |feature, count| counts[feature] -= count);
    for (feature, &count) in counts.iter().enumerate() {
        mg += WEIGHTS[feature].0 * count;
        eg += WEIGHTS[feature].1 * count;
    }
    let phase = pos.phase.clamp(0, MAX_PHASE);
    let mut score = (mg * phase + eg * (MAX_PHASE - phase)) / MAX_PHASE;
    if pos.pieces[PAWN] == 0 && score.abs() >= 300 {
        let winner = if score > 0 { WHITE } else { BLACK };
        if has_mating_material(pos, winner) {
            score += if winner == WHITE { mop_up(pos, winner) } else { -mop_up(pos, winner) };
        }
    }
    score = score * scale_factor(pos) / 100;
    if pos.side == WHITE {
        score
    } else {
        -score
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn has_popcnt() -> bool {
    static POPCNT: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| is_x86_feature_detected!("popcnt"));
    *POPCNT
}

/// Popcount is used heavily in the mobility and threat terms; x86-64 binaries
/// default to a baseline without POPCNT, so run the scalar evaluation with
/// hardware popcount when the CPU supports it, as Stockfish's runtime SIMD
/// dispatch does for its NNUE code.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "popcnt")]
#[allow(unsafe_code)]
unsafe fn hand_eval_popcnt(pos: &Position) -> i32 {
    hand_eval_impl(pos)
}

/// The hand-written evaluation, in centipawns for the side to move.
#[allow(unsafe_code)]
pub fn hand_eval(pos: &Position) -> i32 {
    #[cfg(target_arch = "x86_64")]
    if has_popcnt() {
        // SAFETY: POPCNT was detected at runtime.
        return unsafe { hand_eval_popcnt(pos) };
    }
    hand_eval_impl(pos)
}

/// The evaluation in centipawns for the side to move. A network replaces
/// the hand-written evaluation, adds a residual correction to it, or blends
/// with it, as its file says; without one the hand-written evaluation is
/// used. See `nnue::Mode`.
pub fn evaluate(pos: &Position) -> i32 {
    if pos.insufficient_material() {
        return 0;
    }
    if let Some(network_score) = pos.network_eval() {
        let network = crate::nnue::network().expect("a network score needs an installed network");
        if network.mode == crate::nnue::Mode::Replace {
            return network_score;
        }
        return network.combine(network_score, hand_eval(pos));
    }
    hand_eval(pos)
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;
    use crate::position::Position;

    #[test]
    #[allow(unsafe_code)]
    fn popcnt_hand_eval_matches_scalar() {
        if !has_popcnt() {
            return;
        }
        for fen in [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
            "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 2 3",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "4k3/1P6/8/8/8/8/8/4K3 w - - 0 1",
        ] {
            let pos = Position::from_fen(fen).unwrap();
            let expected = hand_eval_impl(&pos);
            // SAFETY: POPCNT was detected above.
            assert_eq!(unsafe { hand_eval_popcnt(&pos) }, expected, "{fen}");
            assert_eq!(hand_eval(&pos), expected, "{fen}");
        }
    }
}
