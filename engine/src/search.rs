//! The search: iterative deepening over a principal-variation alpha-beta
//! search with a transposition table and a quiescence search at the leaves.
//! Each pruning and reduction idea here was kept because it won a self-play
//! match against the version without it; STRENGTH.md has the numbers.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use crate::bitboard::*;
use crate::clock::now_ms;
use crate::eval::evaluate;
use crate::movegen::{generate, MoveList};
use crate::position::{Move, Position};
use crate::tt::{Table, EXACT, LOWER, UPPER};

pub const MATE: i32 = 32000;
pub const MAX_PLY: usize = 128;
/// Scores beyond this are "mate in n", not material.
pub const MATE_BOUND: i32 = MATE - 2 * MAX_PLY as i32;

const TT_MOVE_SCORE: i32 = 1 << 30;
const CAPTURE_SCORE: i32 = 1 << 28;
const KILLER_SCORE: i32 = 1 << 26;
const HISTORY_MAX: i32 = 1 << 14;
/// Correction history: entries per side, and the fixed-point scale and
/// limit of each entry (a correction of at most 64 centipawns).
const CORRECTION_SIZE: usize = 1 << 14;
const CORRECTION_GRAIN: i32 = 256;
const CORRECTION_MAX: i32 = 64 * CORRECTION_GRAIN;

#[derive(Clone, Debug, Default)]
pub struct Limits {
    /// Stop after this many plies of iterative deepening.
    pub depth: Option<i32>,
    /// Stop after this many nodes.
    pub nodes: Option<u64>,
    /// Hard limit in milliseconds: the search is cut off here.
    pub move_time: Option<f64>,
    /// Soft limit in milliseconds: about how long the move should take.
    pub soft_time: Option<f64>,
}

/// What is known after a finished iteration.
#[derive(Clone, Debug, Default)]
pub struct Info {
    pub depth: i32,
    /// Centipawns for the side to move, or a mate score near `MATE`.
    pub score: i32,
    pub nodes: u64,
    pub time: f64,
    pub pv: Vec<Move>,
}

pub struct Outcome {
    /// `None` only when the side to move has no legal move.
    pub best: Option<Move>,
    pub info: Info,
}

pub struct Searcher {
    /// Set from another thread to end the search early.
    pub stop: Arc<AtomicBool>,
    tt: Table,
    /// Quiet history by side, from and to (butterfly).
    history: Vec<i32>,
    /// Quiet history by side, moved piece and target square (piece-to).
    piece_history: Vec<i32>,
    /// Capture history by side, moved piece, target square and captured piece.
    capture_history: Vec<i32>,
    /// How far the search's results have recently been from the static
    /// evaluation, by side to move and pawn structure.
    correction: Vec<i32>,
    killers: [[Move; 2]; MAX_PLY],
    /// The reply that last refuted each (piece, target square) move.
    counters: [[Move; 64]; 12],
    /// Piece and target of the move played at each ply, for `counters`.
    played: [usize; MAX_PLY],
    /// Continuation history: how often a quiet (piece, target) move caused a
    /// cutoff after a given (piece, target) move one ply back, then two.
    continuation: [Vec<i32>; 2],
    evals: [i32; MAX_PLY],
    pv: Vec<[Move; MAX_PLY]>,
    pv_len: [usize; MAX_PLY],
    reductions: Vec<i32>,
    nodes: u64,
    node_limit: u64,
    deadline: f64,
    aborted: bool,
    can_abort: bool,
    root_move: Move,
    root_score: i32,
}

const NO_COUNTER: usize = usize::MAX;
/// (colour, piece, target square) combinations, the encoding of `played`.
const PIECE_TO: usize = 12 * 64;

impl Searcher {
    pub fn new(hash_megabytes: usize) -> Searcher {
        let mut reductions = vec![0; 64 * 64];
        for depth in 1..64 {
            for count in 1..64 {
                reductions[depth * 64 + count] = (0.8 + (depth as f64).ln() * (count as f64).ln() / 2.4) as i32;
            }
        }
        Searcher {
            stop: Arc::new(AtomicBool::new(false)),
            tt: Table::new(hash_megabytes),
            history: vec![0; 2 * 64 * 64],
            piece_history: vec![0; 2 * 6 * 64],
            capture_history: vec![0; 2 * 6 * 64 * 6],
            correction: vec![0; 2 * CORRECTION_SIZE],
            killers: [[Move::NONE; 2]; MAX_PLY],
            counters: [[Move::NONE; 64]; 12],
            played: [NO_COUNTER; MAX_PLY],
            continuation: [vec![0; PIECE_TO * PIECE_TO], vec![0; PIECE_TO * PIECE_TO]],
            evals: [0; MAX_PLY],
            pv: vec![[Move::NONE; MAX_PLY]; MAX_PLY],
            pv_len: [0; MAX_PLY],
            reductions,
            nodes: 0,
            node_limit: u64::MAX,
            deadline: f64::INFINITY,
            aborted: false,
            can_abort: false,
            root_move: Move::NONE,
            root_score: 0,
        }
    }

    pub fn resize(&mut self, hash_megabytes: usize) {
        self.tt = Table::new(hash_megabytes);
    }

    /// Forgets everything learned in earlier searches.
    pub fn clear(&mut self) {
        self.tt.clear();
        self.history.fill(0);
        self.piece_history.fill(0);
        self.capture_history.fill(0);
        self.correction.fill(0);
        self.counters = [[Move::NONE; 64]; 12];
        self.continuation.iter_mut().for_each(|c| c.fill(0));
    }

    /// Finds the best move for the side to move. `on_info` is called after
    /// each finished iteration.
    pub fn search(&mut self, pos: &mut Position, limits: &Limits, on_info: &mut dyn FnMut(&Info)) -> Outcome {
        let start = now_ms();
        self.deadline = limits.move_time.map_or(f64::INFINITY, |t| start + t);
        self.node_limit = limits.nodes.unwrap_or(u64::MAX);
        self.nodes = 0;
        self.aborted = false;
        self.can_abort = false;
        self.killers = [[Move::NONE; 2]; MAX_PLY];
        self.played = [NO_COUNTER; MAX_PLY];
        self.history.iter_mut().for_each(|h| *h /= 2);
        self.piece_history.iter_mut().for_each(|h| *h /= 2);

        let mut root = MoveList::new();
        generate(pos, &mut root, false);
        let mut info = Info::default();
        let Some(&first) = root.as_slice().first() else {
            info.score = if pos.in_check() { -MATE } else { 0 };
            return Outcome { best: None, info };
        };
        let mut best = first;
        let mut stable = 0;

        let max_depth = limits.depth.unwrap_or(MAX_PLY as i32 - 1).clamp(1, MAX_PLY as i32 - 1);
        for depth in 1..=max_depth {
            let score = self.search_root(pos, depth, info.score);
            // An interrupted iteration still counts if it finished at least
            // one move: the previous best move is searched first, so
            // anything that replaced it was proven better.
            let previous = best;
            if self.root_move != Move::NONE {
                best = self.root_move;
                info.score = if self.aborted { self.root_score } else { score };
            }
            if self.aborted {
                break;
            }
            stable = if best == previous { stable + 1 } else { 0 };
            info.depth = depth;
            info.nodes = self.nodes;
            info.time = now_ms() - start;
            info.pv = self.pv[0][..self.pv_len[0]].to_vec();
            on_info(&info);
            // The first iteration always completes, so there is always a move.
            self.can_abort = true;

            if score.abs() >= MATE_BOUND && depth >= MATE - score.abs() {
                break;
            }
            if let Some(soft) = limits.soft_time {
                // Spend less on a move that has stayed best for several
                // iterations, more on one that has just changed.
                let scale = [1.6, 1.25, 1.0, 0.85, 0.7][stable.min(4)];
                if root.len() == 1 || info.time >= soft * scale {
                    break;
                }
            }
        }
        info.nodes = self.nodes;
        info.time = now_ms() - start;
        Outcome { best: Some(best), info }
    }

    /// One iteration. From depth 5 the window is a narrow band around the
    /// previous score, widened and searched again when the score falls
    /// outside it.
    fn search_root(&mut self, pos: &mut Position, depth: i32, previous: i32) -> i32 {
        self.root_move = Move::NONE;
        if depth < 5 || previous.abs() >= MATE_BOUND {
            return self.negamax(pos, depth, -MATE, MATE, 0, false, false);
        }
        let mut margin = 25;
        let (mut alpha, mut beta) = (previous - margin, previous + margin);
        loop {
            let score = self.negamax(pos, depth, alpha, beta, 0, false, false);
            if self.aborted {
                return score;
            }
            margin *= 2;
            if score <= alpha {
                beta = (alpha + beta) / 2;
                alpha = if margin > 800 { -MATE } else { score - margin };
            } else if score >= beta {
                beta = if margin > 800 { MATE } else { score + margin };
            } else {
                return score;
            }
        }
    }

    fn check_limits(&mut self) {
        if self.can_abort
            && (self.nodes >= self.node_limit || self.stop.load(Ordering::Relaxed) || now_ms() >= self.deadline)
        {
            self.aborted = true;
        }
    }

    /// The correction history slot of a position: its side to move and a
    /// hash of where each side's pawns stand.
    #[inline]
    fn correction_index(&self, pos: &Position) -> usize {
        let white = pos.pieces[PAWN] & pos.colours[WHITE];
        let black = pos.pieces[PAWN] & pos.colours[BLACK];
        let key = white.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ black.wrapping_mul(0xc2b2_ae3d_27d4_eb4f);
        pos.side * CORRECTION_SIZE + (key >> (64 - CORRECTION_SIZE.ilog2())) as usize
    }

    /// The static evaluation moved by what the correction history has learnt.
    #[inline]
    fn corrected(&self, eval: i32, index: usize) -> i32 {
        (eval + self.correction[index] / CORRECTION_GRAIN).clamp(-MATE_BOUND + 1, MATE_BOUND - 1)
    }

    #[inline]
    fn history_index(side: usize, m: Move) -> usize {
        (side * 64 + m.from()) * 64 + m.to()
    }

    #[inline]
    fn piece_history_index(side: usize, piece: usize, to: usize) -> usize {
        (side * 6 + piece) * 64 + to
    }

    /// The captured piece type for capture history. On an en passant or
    /// promotion square the target is empty, which reads as a pawn.
    #[inline]
    fn captured_piece(pos: &Position, m: Move) -> usize {
        pos.board[m.to()] as usize % 6
    }

    #[inline]
    fn capture_history_index(side: usize, pos: &Position, m: Move) -> usize {
        let piece = pos.board[m.from()] as usize;
        let victim = Self::captured_piece(pos, m);
        ((side * 6 + piece) * 64 + m.to()) * 6 + victim
    }

    /// The continuation history slots of a quiet move at this ply, one and
    /// two plies after the moves that led here (`None` after a null move or
    /// near the root).
    #[inline]
    fn continuation_slots(&self, pos: &Position, m: Move, ply: usize) -> [Option<usize>; 2] {
        let piece_to = (pos.side * 6 + pos.board[m.from()] as usize) * 64 + m.to();
        let previous = |back: usize| ply.checked_sub(back).map(|p| self.played[p]).filter(|&i| i != NO_COUNTER);
        let one = previous(1);
        // A null move one ply back breaks the link to the move before it.
        let two = if one.is_some() { previous(2) } else { None };
        [one, two].map(|i| i.map(|i| i * PIECE_TO + piece_to))
    }

    /// History and continuation history together: the order of quiet moves.
    #[inline]
    fn quiet_score(&self, pos: &Position, m: Move, ply: usize) -> i32 {
        let side = pos.side;
        let piece = pos.board[m.from()] as usize;
        let slots = self.continuation_slots(pos, m, ply);
        let mut score = 2 * self.history[Self::history_index(side, m)]
            + self.piece_history[Self::piece_history_index(side, piece, m.to())];
        if let Some(slot) = slots[0] {
            score += 2 * self.continuation[0][slot];
        }
        if let Some(slot) = slots[1] {
            score += self.continuation[1][slot];
        }
        score
    }

    #[allow(clippy::too_many_arguments)]
    fn negamax(
        &mut self,
        pos: &mut Position,
        mut depth: i32,
        mut alpha: i32,
        mut beta: i32,
        ply: usize,
        allow_null: bool,
        // A zero-window node expected to fail high.
        cut_node: bool,
    ) -> i32 {
        let root = ply == 0;
        let pv_node = beta - alpha > 1;
        self.pv_len[ply] = 0;

        if !root {
            // A position seen before on this line, or in the game, is scored
            // as a draw at once. Waiting for the third occurrence would only
            // make the search see the same thing later.
            if pos.repetitions() > 0 || pos.insufficient_material() {
                return 0;
            }
            if pos.halfmove >= 100 {
                // Checkmate on the hundredth half-move still wins.
                let mut list = MoveList::new();
                generate(pos, &mut list, false);
                return if pos.in_check() && list.is_empty() { -MATE + ply as i32 } else { 0 };
            }
            if ply >= MAX_PLY - 1 {
                return evaluate(pos);
            }
            // No line from here can beat a mate already found nearer the root.
            alpha = alpha.max(-MATE + ply as i32);
            beta = beta.min(MATE - ply as i32 - 1);
            if alpha >= beta {
                return alpha;
            }
        }

        let in_check = pos.in_check();
        if in_check {
            depth += 1;
        }
        if depth <= 0 {
            return self.quiesce(pos, alpha, beta, ply);
        }

        self.nodes += 1;
        if self.nodes & 1023 == 0 {
            self.check_limits();
        }
        if self.aborted {
            return 0;
        }

        let entry = self.tt.probe(pos.hash);
        let mut tt_move = Move::NONE;
        if let Some(entry) = entry {
            tt_move = entry.best;
            if !pv_node && entry.depth as i32 >= depth {
                // Mate scores are stored relative to the node, not the root.
                let mut score = entry.score as i32;
                if score >= MATE_BOUND {
                    score -= ply as i32;
                } else if score <= -MATE_BOUND {
                    score += ply as i32;
                }
                if entry.bound == EXACT
                    || (entry.bound == LOWER && score >= beta)
                    || (entry.bound == UPPER && score <= alpha)
                {
                    return score;
                }
            }
        }

        let raw_eval = match entry {
            _ if in_check => -MATE,
            Some(entry) => entry.eval as i32,
            None => evaluate(pos),
        };
        let correction_index = self.correction_index(pos);
        let static_eval = if in_check { raw_eval } else { self.corrected(raw_eval, correction_index) };
        self.evals[ply] = static_eval;
        // Is the position getting better for the side to move? If not,
        // late moves deserve less attention.
        let improving = !in_check && ply >= 2 && static_eval > self.evals[ply - 2];
        // For pruning, a table score is a better guess than the evaluation
        // when its bound points the same way.
        let static_eval = match entry {
            Some(entry) if !in_check && (entry.score as i32).abs() < MATE_BOUND => {
                let score = entry.score as i32;
                let fits = match entry.bound {
                    LOWER => score > static_eval,
                    UPPER => score < static_eval,
                    _ => true,
                };
                if fits {
                    score
                } else {
                    static_eval
                }
            }
            _ => static_eval,
        };

        if !pv_node && !in_check {
            // Reverse futility: so far ahead that a shallow search cannot
            // be expected to bring the score back under beta.
            if depth <= 7 && beta.abs() < MATE_BOUND && static_eval - 80 * (depth - improving as i32) >= beta {
                return static_eval;
            }
            // Null move: if passing the turn still leaves us at or above
            // beta, a real move will too. Unsafe in pawn endings (zugzwang).
            if allow_null && depth >= 3 && static_eval >= beta && pos.has_pieces(pos.side) {
                let reduction = 3 + depth / 4 + ((static_eval - beta) / 200).min(3);
                pos.make_null();
                self.played[ply] = NO_COUNTER;
                let score = -self.negamax(pos, depth - 1 - reduction, -beta, -beta + 1, ply + 1, false, !cut_node);
                pos.unmake_null();
                if self.aborted {
                    return 0;
                }
                if score >= beta && score < MATE_BOUND {
                    return score;
                }
            }
        }
        // With no move from the table, ordering is poor and a full-depth
        // search is expensive: look a little less deep.
        if depth >= 4 && tt_move == Move::NONE && !in_check {
            depth -= 1;
        }

        let mut list = MoveList::new();
        generate(pos, &mut list, false);
        if list.is_empty() {
            return if in_check { -MATE + ply as i32 } else { 0 };
        }
        let mut scores = [0i32; 256];
        self.score_moves(pos, &list, &mut scores, tt_move, ply);

        let side = pos.side;
        let original_alpha = alpha;
        let mut best = -MATE;
        let mut best_move = Move::NONE;
        let mut searched = 0;
        let mut skip_quiets = false;
        let mut quiets = [Move::NONE; 64];
        let mut quiet_count = 0;
        let mut captures = [Move::NONE; 64];
        let mut capture_count = 0;

        for i in 0..list.len() {
            let m = pick_next(list.as_mut_slice(), &mut scores, i);
            let quiet = m.is_quiet();
            if quiet && skip_quiets {
                continue;
            }

            if !root && depth <= 6 && best > -MATE_BOUND {
                if quiet && !in_check {
                    // Late move pruning: after enough quiet moves have
                    // failed at low depth, the rest will too.
                    if searched >= (3 + depth * depth) / (2 - improving as i32) {
                        skip_quiets = true;
                        continue;
                    }
                    // Futility: too far below alpha for a quiet move to help.
                    if static_eval + 120 + 90 * depth <= alpha {
                        skip_quiets = true;
                        continue;
                    }
                }
                // Moves that lose material on the spot.
                let threshold = if quiet { -60 * depth } else { -30 * depth * depth };
                if !pos.see_at_least(m, threshold) {
                    continue;
                }
            }

            let moved = pos.board[m.from()] as usize;
            pos.make(m);
            self.played[ply] = (side * 6 + moved) * 64 + m.to();
            let mut score;
            if searched == 0 {
                score = -self.negamax(pos, depth - 1, -beta, -alpha, ply + 1, true, !pv_node && !cut_node);
            } else {
                // Later moves are expected to fail low: search them with a
                // zero window, and quiet ones far down the list to a reduced
                // depth. Only a surprise is searched again properly.
                let mut reduction = 0;
                if depth >= 3 && searched >= 2 && quiet && !in_check && !pos.in_check() {
                    // More for late moves at high depth; less in the main
                    // line, for killers, and for moves with a good record.
                    reduction = self.reductions[depth.min(63) as usize * 64 + searched.min(63) as usize];
                    reduction -= pv_node as i32;
                    reduction += !improving as i32;
                    reduction -= self.history[Self::history_index(side, m)] / (HISTORY_MAX / 2);
                    reduction -= (scores[i] >= KILLER_SCORE - 1) as i32;
                    // Where a cutoff is expected, a late quiet move is
                    // unlikely to be the one that gives it.
                    reduction += cut_node as i32;
                    reduction = reduction.clamp(0, depth - 2);
                }
                score = -self.negamax(pos, depth - 1 - reduction, -alpha - 1, -alpha, ply + 1, true, true);
                if score > alpha && reduction > 0 {
                    score = -self.negamax(pos, depth - 1, -alpha - 1, -alpha, ply + 1, true, !cut_node);
                }
                if score > alpha && score < beta {
                    score = -self.negamax(pos, depth - 1, -beta, -alpha, ply + 1, true, false);
                }
            }
            pos.unmake(m);
            searched += 1;
            if self.aborted {
                return 0;
            }

            if score > best {
                best = score;
                best_move = m;
                if score > alpha {
                    alpha = score;
                    if root {
                        self.root_move = m;
                        self.root_score = score;
                    }
                    if pv_node {
                        let (head, tail) = self.pv.split_at_mut(ply + 1);
                        let length = self.pv_len[ply + 1].min(MAX_PLY - 1);
                        head[ply][0] = m;
                        head[ply][1..=length].copy_from_slice(&tail[0][..length]);
                        self.pv_len[ply] = length + 1;
                    }
                    if alpha >= beta {
                        if quiet {
                            self.reward_quiet(pos, m, depth, ply, &quiets[..quiet_count]);
                        }
                        self.reward_capture(pos, (!quiet).then_some(m), depth, &captures[..capture_count]);
                        break;
                    }
                }
            }
            if quiet {
                if quiet_count < quiets.len() {
                    quiets[quiet_count] = m;
                    quiet_count += 1;
                }
            } else if capture_count < captures.len() {
                captures[capture_count] = m;
                capture_count += 1;
            }
        }

        let mut stored = best;
        if stored >= MATE_BOUND {
            stored += ply as i32;
        } else if stored <= -MATE_BOUND {
            stored -= ply as i32;
        }
        let bound = if best <= original_alpha {
            UPPER
        } else if best >= beta {
            LOWER
        } else {
            EXACT
        };
        // A move that failed low was not shown to be good; do not let it
        // displace a move the table already trusts.
        let table_move = if bound == UPPER { Move::NONE } else { best_move };
        let eval = if in_check { 0 } else { raw_eval };
        self.tt.store(pos.hash, table_move, stored, eval, depth, bound);

        // Learn how far the evaluation was from the result, when the result
        // is about the position itself (not a capture) and its bound says
        // which way the error lies.
        let corrected = self.evals[ply];
        if !in_check
            && (best_move == Move::NONE || best_move.is_quiet())
            && best.abs() < MATE_BOUND
            && !(bound == LOWER && best <= corrected)
            && !(bound == UPPER && best >= corrected)
        {
            let target = ((best - raw_eval) * CORRECTION_GRAIN).clamp(-CORRECTION_MAX, CORRECTION_MAX);
            let weight = (depth + 1).min(16);
            let c = &mut self.correction[correction_index];
            *c = (*c * (256 - weight) + target * weight) / 256;
        }
        best
    }

    /// Plays out captures until the position is quiet, so the evaluation is
    /// never taken in the middle of an exchange.
    fn quiesce(&mut self, pos: &mut Position, mut alpha: i32, beta: i32, ply: usize) -> i32 {
        self.nodes += 1;
        if self.nodes & 1023 == 0 {
            self.check_limits();
        }
        if self.aborted {
            return 0;
        }
        if ply >= MAX_PLY - 1 {
            return evaluate(pos);
        }

        // In check there is no "standing pat": every evasion must be tried.
        let in_check = pos.in_check();
        let mut best = -MATE + ply as i32;
        if !in_check {
            best = self.corrected(evaluate(pos), self.correction_index(pos));
            if best >= beta {
                return best;
            }
            alpha = alpha.max(best);
        }

        let mut list = MoveList::new();
        generate(pos, &mut list, !in_check);
        let mut scores = [0i32; 256];
        self.score_moves(pos, &list, &mut scores, Move::NONE, ply);
        for i in 0..list.len() {
            let m = pick_next(list.as_mut_slice(), &mut scores, i);
            // A capture that loses material will not rescue the position.
            if !in_check && !pos.see_at_least(m, 0) {
                continue;
            }
            pos.make(m);
            let score = -self.quiesce(pos, -beta, -alpha, ply + 1);
            pos.unmake(m);
            if self.aborted {
                return 0;
            }
            if score > best {
                best = score;
                if score > alpha {
                    alpha = score;
                    if alpha >= beta {
                        break;
                    }
                }
            }
        }
        best
    }

    /// Ordering: the table move, then captures that do not lose material by
    /// most valuable victim, least valuable attacker and capture history, the
    /// killer moves of this ply, the usual reply to the opponent's last move,
    /// quiet moves by how often they have caused cutoffs (alone and after the
    /// last two moves played), and last the losing captures.
    fn score_moves(&self, pos: &Position, list: &MoveList, scores: &mut [i32; 256], tt_move: Move, ply: usize) {
        let killers = self.killers[ply];
        let counter = match ply.checked_sub(1).map(|p| self.played[p]) {
            Some(index) if index != NO_COUNTER => self.counters[index / 64][index % 64],
            _ => Move::NONE,
        };
        for (i, &m) in list.as_slice().iter().enumerate() {
            scores[i] = if m == tt_move {
                TT_MOVE_SCORE
            } else if !m.is_quiet() {
                // An en passant victim is not on the target square.
                let victim = if m.is_capture() { (pos.board[m.to()] as usize % 6) as i32 + 1 } else { 0 };
                let gain = victim * 8 - pos.board[m.from()] as i32 + if m.promotion() == Some(QUEEN) { 64 } else { 0 };
                let history = self.capture_history[Self::capture_history_index(pos.side, pos, m)];
                let score = gain * 1024 + history / 16;
                if !pos.see_at_least(m, 0) {
                    score - CAPTURE_SCORE
                } else {
                    score + CAPTURE_SCORE
                }
            } else if m == killers[0] {
                KILLER_SCORE + 1
            } else if m == killers[1] {
                KILLER_SCORE
            } else if m == counter {
                KILLER_SCORE - 1
            } else {
                self.quiet_score(pos, m, ply)
            };
        }
    }

    /// A quiet move caused a cutoff: remember it, and mark down the quiet
    /// moves that were tried before it and did not.
    fn reward_quiet(&mut self, pos: &Position, m: Move, depth: i32, ply: usize, failed: &[Move]) {
        let side = pos.side;
        if self.killers[ply][0] != m {
            self.killers[ply][1] = self.killers[ply][0];
            self.killers[ply][0] = m;
        }
        if let Some(index) = ply.checked_sub(1).map(|p| self.played[p]).filter(|&i| i != NO_COUNTER) {
            self.counters[index / 64][index % 64] = m;
        }
        let bonus = Self::history_bonus(depth);
        let update = |this: &mut Self, m: Move, bonus: i32| {
            let piece = pos.board[m.from()] as usize;
            let slots = this.continuation_slots(pos, m, ply);
            gravity(&mut this.history[Self::history_index(side, m)], bonus);
            gravity(&mut this.piece_history[Self::piece_history_index(side, piece, m.to())], bonus);
            for (table, slot) in this.continuation.iter_mut().zip(slots) {
                if let Some(slot) = slot {
                    gravity(&mut table[slot], bonus);
                }
            }
        };
        update(self, m, bonus);
        for &other in failed {
            update(self, other, -bonus);
        }
    }

    /// A node failed high: reward the capture that did it (if any), and mark
    /// down the captures that were tried before it and did not.
    fn reward_capture(&mut self, pos: &Position, best: Option<Move>, depth: i32, failed: &[Move]) {
        let side = pos.side;
        let bonus = Self::history_bonus(depth);
        if let Some(m) = best {
            let index = Self::capture_history_index(side, pos, m);
            gravity(&mut self.capture_history[index], bonus);
        }
        for &other in failed {
            let index = Self::capture_history_index(side, pos, other);
            gravity(&mut self.capture_history[index], -bonus);
        }
    }

    /// Large enough that a few cutoffs move a score a long way.
    #[inline]
    fn history_bonus(depth: i32) -> i32 {
        (32 * depth * depth).min(2400)
    }
}

/// History gravity: move `h` towards the bonus, more slowly near the limit.
/// The update shrinks as the value nears its limit, so scores stay bounded
/// and recent results count most.
#[inline]
fn gravity(h: &mut i32, bonus: i32) {
    let bonus = bonus.clamp(-HISTORY_MAX, HISTORY_MAX);
    *h = (*h + bonus - *h * bonus.abs() / HISTORY_MAX).clamp(-HISTORY_MAX, HISTORY_MAX);
}

/// Selection sort step: bring the best remaining move to position `i`.
#[inline]
fn pick_next(moves: &mut [Move], scores: &mut [i32; 256], i: usize) -> Move {
    let mut best = i;
    for j in i + 1..moves.len() {
        if scores[j] > scores[best] {
            best = j;
        }
    }
    moves.swap(i, best);
    scores.swap(i, best);
    moves[i]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::notation::find_move;

    #[test]
    fn gravity_keeps_scores_bounded() {
        let mut h = 0;
        for _ in 0..100 {
            gravity(&mut h, 2400);
            assert!(h.abs() <= HISTORY_MAX);
        }
        assert_eq!(h, HISTORY_MAX);
        for _ in 0..100 {
            gravity(&mut h, -2400);
            assert!(h.abs() <= HISTORY_MAX);
        }
        assert!(h < -HISTORY_MAX / 2);
        gravity(&mut h, HISTORY_MAX * 4);
        assert_eq!(h, HISTORY_MAX);
    }

    #[test]
    fn quiet_history_uses_side_piece_from_and_to() {
        let pos = Position::start();
        let m = Move::new(12, 28, Move::DOUBLE_PUSH);
        let base = Searcher::new(1).quiet_score(&pos, m, 0);
        let mut searcher = Searcher::new(1);
        let butterfly = Searcher::history_index(pos.side, m);
        let piece = Searcher::piece_history_index(pos.side, PAWN, m.to());
        searcher.history[butterfly] = 100;
        searcher.piece_history[piece] = 50;
        assert_eq!(searcher.quiet_score(&pos, m, 0), base + 2 * 100 + 50);
        assert_ne!(butterfly, Searcher::history_index(pos.side ^ 1, m));
        assert_ne!(piece, Searcher::piece_history_index(pos.side, KNIGHT, m.to()));
    }

    #[test]
    fn continuation_history_links_one_and_two_plies_back_but_not_across_null() {
        let mut searcher = Searcher::new(1);
        let pos = Position::start();
        let m = Move::new(12, 28, Move::DOUBLE_PUSH);
        let piece_to = (pos.side * 6 + PAWN) * 64 + m.to();
        searcher.played[0] = 600;
        searcher.played[1] = 500;
        assert_eq!(
            searcher.continuation_slots(&pos, m, 2),
            [Some(500 * PIECE_TO + piece_to), Some(600 * PIECE_TO + piece_to)]
        );
        assert_eq!(searcher.continuation_slots(&pos, m, 1), [Some(600 * PIECE_TO + piece_to), None]);
        searcher.played[1] = NO_COUNTER;
        assert_eq!(searcher.continuation_slots(&pos, m, 2), [None, None]);
    }

    #[test]
    fn capture_history_is_indexed_by_side_piece_target_and_victim() {
        let pos = Position::from_fen("4k3/8/8/1p1p4/8/2N5/8/4K3 w - - 0 1").unwrap();
        let m = find_move(&pos, "c3d5").unwrap();
        let index = Searcher::capture_history_index(pos.side, &pos, m);
        assert_eq!(Searcher::captured_piece(&pos, m), PAWN);
        assert_ne!(index, Searcher::capture_history_index(pos.side ^ 1, &pos, m));
        let other_to = find_move(&pos, "c3b5").unwrap();
        assert_ne!(index, Searcher::capture_history_index(pos.side, &pos, other_to));
        let queen_pos = Position::from_fen("4k3/8/8/1p1q4/8/2N5/8/4K3 w - - 0 1").unwrap();
        let queen = find_move(&queen_pos, "c3d5").unwrap();
        assert_eq!(Searcher::captured_piece(&queen_pos, queen), QUEEN);
        assert_ne!(index, Searcher::capture_history_index(queen_pos.side, &queen_pos, queen));
    }

    #[test]
    fn capture_history_updates_rewards_and_capture_order() {
        let pos = Position::from_fen("4k3/8/8/1p1p4/8/2N5/8/4K3 w - - 0 1").unwrap();
        let good = find_move(&pos, "c3d5").unwrap();
        let bad = find_move(&pos, "c3b5").unwrap();
        let mut searcher = Searcher::new(1);
        searcher.reward_capture(&pos, Some(good), 6, &[bad]);
        assert!(searcher.capture_history[Searcher::capture_history_index(pos.side, &pos, good)] > 0);
        assert!(searcher.capture_history[Searcher::capture_history_index(pos.side, &pos, bad)] < 0);

        let list = crate::movegen::legal_moves(&pos);
        let mut scores = [0i32; 256];
        searcher.score_moves(&pos, &list, &mut scores, Move::NONE, 0);
        let score = |target: Move| {
            let i = list.as_slice().iter().position(|&m| m == target).unwrap();
            scores[i]
        };
        assert!(score(good) > score(bad));
    }

    #[test]
    fn tt_move_then_killer_then_countermove_then_quiet() {
        let pos = Position::start();
        let list = crate::movegen::legal_moves(&pos);
        let moves: Vec<Move> = list.as_slice().to_vec();
        let quiets: Vec<Move> = moves.iter().copied().filter(|m| m.is_quiet()).take(3).collect();
        let (tt, killer, counter) = (quiets[0], quiets[1], quiets[2]);
        let mut searcher = Searcher::new(1);
        searcher.killers[1][0] = killer;
        let previous = (pos.side * 6 + PAWN) * 64 + 12;
        searcher.played[0] = previous;
        searcher.counters[previous / 64][previous % 64] = counter;
        let mut scores = [0i32; 256];
        searcher.score_moves(&pos, &list, &mut scores, tt, 1);
        assert_eq!(scores[list.as_slice().iter().position(|&m| m == tt).unwrap()], TT_MOVE_SCORE);
        searcher.score_moves(&pos, &list, &mut scores, Move::NONE, 1);
        let score = |target: Move| scores[list.as_slice().iter().position(|&m| m == target).unwrap()];
        assert_eq!(score(killer), KILLER_SCORE + 1);
        assert_eq!(score(counter), KILLER_SCORE - 1);
        assert!(score(killer) > score(counter));
        assert!(score(counter) > score(quiets[0]));
    }
}
