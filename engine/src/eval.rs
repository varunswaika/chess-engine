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

fn pawn_attack_set(colour: usize, pawns: u64) -> u64 {
    if colour == WHITE {
        (pawns & !FILE_A) << 7 | (pawns & !FILE_H) << 9
    } else {
        (pawns & !FILE_A) >> 9 | (pawns & !FILE_H) >> 7
    }
}

/// Everything beyond material and piece-square tables, for one colour:
/// calls `add(feature, count)` for each term that applies.
#[inline]
pub fn terms(pos: &Position, us: usize, add: &mut impl FnMut(usize, i32)) {
    let them = us ^ 1;
    let ours = pos.colours[us];
    let occupied = pos.occupied();
    let our_pawns = pos.pieces[PAWN] & ours;
    let their_pawns = pos.pieces[PAWN] & pos.colours[them];

    let distance = |a: usize, b: usize| ((a & 7).abs_diff(b & 7)).max((a / 8).abs_diff(b / 8)) as i32;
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
        let file = FILE_A << (sq & 7);
        let beside = (file & !FILE_A) >> 1 | (file & !FILE_H) << 1;
        let rank = sq / 8;
        let ahead = if us == WHITE { (!0u64 << 8) << (rank * 8) } else { (1u64 << (rank * 8)) - 1 };
        if our_pawns & file & ahead != 0 {
            add(DOUBLED_PAWN, 1);
        } else if their_pawns & (file | beside) & ahead == 0 {
            let progress = if us == WHITE { rank } else { 7 - rank };
            add(PASSED_PAWN + progress.min(6), 1);
            let stop = if us == WHITE { sq + 8 } else { sq - 8 };
            add(PASSED_KING, distance(enemy_king, stop) - distance(our_king, stop));
            if pawn_attacks(them, sq) & our_pawns != 0 {
                add(PASSED_PROTECTED, 1);
            }
        }
        if our_pawns & beside == 0 {
            add(ISOLATED_PAWN, 1);
        }
        // A pawn is connected when another pawn defends it or stands beside
        // it on the same rank.
        let same_rank_beside = ((bit(sq) & !FILE_A) >> 1) | ((bit(sq) & !FILE_H) << 1);
        if our_pawns & (pawn_attacks(them, sq) | same_rank_beside) != 0 {
            let progress = if us == WHITE { rank.saturating_sub(1) } else { 6usize.saturating_sub(rank) };
            add(CONNECTED_PAWN + progress.min(5), 1);
        }
    }
    if (pos.pieces[BISHOP] & ours).count_ones() >= 2 {
        add(BISHOP_PAIR, 1);
    }
    let seventh = if us == WHITE { 6 } else { 1 };
    for sq in bits(pos.pieces[ROOK] & ours) {
        let file = FILE_A << (sq & 7);
        if our_pawns & file == 0 {
            add(if their_pawns & file == 0 { ROOK_OPEN_FILE } else { ROOK_HALF_OPEN_FILE }, 1);
        }
        if sq / 8 == seventh {
            add(ROOK_SEVENTH, 1);
        }
    }

    // King safety: the pawns in front of our king and the files open
    // towards it; attacks on the enemy king are counted with mobility below.
    let king = pos.king_square(us);
    let ring = king_attacks(king) | bit(king);
    let (front, ahead) = if us == WHITE {
        (ring << 8, (!0u64 << 8).checked_shl(king as u32 / 8 * 8).unwrap_or(0))
    } else {
        (ring >> 8, (1u64 << (king / 8 * 8)) - 1)
    };
    add(KING_SHIELD, (our_pawns & (ring | front) & ahead).count_ones() as i32);
    for file in (king & 7).saturating_sub(1)..=((king & 7) + 1).min(7) {
        if our_pawns & (FILE_A << file) == 0 {
            add(KING_OPEN_FILE, 1);
        }
    }
    let their_king = pos.king_square(them);
    let their_ring = king_attacks(their_king) | bit(their_king);

    // Mobility: squares each piece can go to that are not held by our own
    // pawns or king and not covered by an enemy pawn.
    let area = !(our_pawns | pos.pieces[KING] & ours | their_pawn_attacks);
    for (piece, &typical) in TYPICAL_MOBILITY.iter().enumerate().skip(KNIGHT) {
        for sq in bits(pos.pieces[piece] & ours) {
            let attacks = match piece {
                KNIGHT => knight_attacks(sq),
                BISHOP => bishop_attacks(sq, occupied),
                ROOK => rook_attacks(sq, occupied),
                _ => bishop_attacks(sq, occupied) | rook_attacks(sq, occupied),
            };
            add(MOBILITY + piece - 1, (attacks & area).count_ones() as i32 - typical);
            if piece <= BISHOP && attacks & heavy != 0 {
                add(MINOR_THREAT, (attacks & heavy).count_ones() as i32);
            }
            let near = (attacks & their_ring).count_ones() as i32;
            if near != 0 {
                add(KING_ATTACK + piece - 1, near);
            }
        }
    }
}

/// With a won ending and no pawns to push, what matters is driving the
/// losing king to the edge and bringing the winning king up to it.
fn mop_up(pos: &Position, winner: usize) -> i32 {
    let (ours, theirs) = (pos.king_square(winner), pos.king_square(winner ^ 1));
    let (f, r) = ((theirs % 8) as i32, (theirs / 8) as i32);
    let from_centre = (2 * f - 7).abs() / 2 + (2 * r - 7).abs() / 2;
    let apart = ((ours % 8) as i32 - f).abs() + ((ours / 8) as i32 - r).abs();
    10 * from_centre + 4 * (14 - apart)
}

pub fn evaluate(pos: &Position) -> i32 {
    if let Some(score) = pos.network_eval() {
        return score;
    }
    let (mut mg, mut eg) = (pos.mg, pos.eg);
    terms(pos, WHITE, &mut |feature, count| {
        mg += WEIGHTS[feature].0 * count;
        eg += WEIGHTS[feature].1 * count;
    });
    terms(pos, BLACK, &mut |feature, count| {
        mg -= WEIGHTS[feature].0 * count;
        eg -= WEIGHTS[feature].1 * count;
    });
    let phase = pos.phase.min(MAX_PHASE);
    let mut score = (mg * phase + eg * (MAX_PHASE - phase)) / MAX_PHASE;
    if pos.pieces[PAWN] == 0 && score.abs() >= 300 {
        let winner = if score > 0 { WHITE } else { BLACK };
        score += if winner == WHITE { mop_up(pos, winner) } else { -mop_up(pos, winner) };
    }
    if pos.side == WHITE {
        score
    } else {
        -score
    }
}
