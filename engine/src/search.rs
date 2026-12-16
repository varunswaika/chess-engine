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
/// Late move pruning move counts by depth, non-improving then improving:
/// Ethereal's fitted 2.0767 + 0.3743 d^2 and 3.8733 + 0.7124 d^2.
const LMP_COUNTS: [[i32; 9]; 2] = [[0, 2, 3, 5, 8, 11, 15, 20, 26], [0, 4, 6, 10, 15, 21, 29, 38, 49]];
const LMP_MAX_DEPTH: i32 = 8;
const SEE_MAX_DEPTH: i32 = 10;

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
    history: Vec<i32>,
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
    /// Base late-move reduction by depth and one-based move number:
    /// quiet moves use Ethereal's logarithmic table, captures a smaller one.
    reductions: Vec<i32>,
    noisy_reductions: Vec<i32>,
    /// While nonzero, null move pruning is disabled below this ply for the
    /// verification search, for side `null_min_side`.
    null_min_ply: usize,
    null_min_side: usize,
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
        let mut noisy_reductions = vec![0; 64 * 64];
        for depth in 1..64 {
            for count in 1..64 {
                let logs = (depth as f64).ln() * (count as f64).ln();
                reductions[depth * 64 + count] = (0.7844 + logs / 2.4696) as i32;
                noisy_reductions[depth * 64 + count] = (0.20 + logs / 3.35) as i32;
            }
        }
        Searcher {
            stop: Arc::new(AtomicBool::new(false)),
            tt: Table::new(hash_megabytes),
            history: vec![0; 2 * 64 * 64],
            correction: vec![0; 2 * CORRECTION_SIZE],
            killers: [[Move::NONE; 2]; MAX_PLY],
            counters: [[Move::NONE; 64]; 12],
            played: [NO_COUNTER; MAX_PLY],
            continuation: [vec![0; PIECE_TO * PIECE_TO], vec![0; PIECE_TO * PIECE_TO]],
            evals: [0; MAX_PLY],
            pv: vec![[Move::NONE; MAX_PLY]; MAX_PLY],
            pv_len: [0; MAX_PLY],
            reductions,
            noisy_reductions,
            null_min_ply: 0,
            null_min_side: 2,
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
        self.null_min_ply = 0;
        self.null_min_side = 2;
        self.killers = [[Move::NONE; 2]; MAX_PLY];
        self.history.iter_mut().for_each(|h| *h /= 2);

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

    /// The continuation history slots of a quiet move at this ply, one and
    /// two plies after the moves that led here (`None` after a null move or
    /// near the root).
    #[inline]
    fn continuation_slots(&self, pos: &Position, m: Move, ply: usize) -> [Option<usize>; 2] {
        let piece_to = (pos.side * 6 + pos.board[m.from()] as usize) * 64 + m.to();
        [1, 2].map(|back| {
            ply.checked_sub(back).map(|p| self.played[p]).filter(|&i| i != NO_COUNTER).map(|i| i * PIECE_TO + piece_to)
        })
    }

    /// History and continuation history together: the order of quiet moves.
    #[inline]
    fn quiet_score(&self, pos: &Position, m: Move, ply: usize) -> i32 {
        let mut score = self.history[Self::history_index(pos.side, m)];
        for (table, slot) in self.continuation.iter().zip(self.continuation_slots(pos, m, ply)) {
            if let Some(slot) = slot {
                score += table[slot];
            }
        }
        score
    }

    /// Late move reduction in plies for a move at `depth` with one-based move
    /// number `count`. Quiet moves use the logarithmic quiet table (Ethereal);
    /// captures use a smaller noisy table (Weiss). Adjustments follow Ethereal
    /// and Stockfish: PV nodes, killers and good history reduce less; cut
    /// nodes, non-improving positions, a capture table move and losing
    /// captures reduce more.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn late_move_reduction(
        &self,
        depth: i32,
        count: i32,
        quiet: bool,
        pv_node: bool,
        cut_node: bool,
        improving: bool,
        history_score: i32,
        killer: bool,
        tt_capture: bool,
        bad_see: bool,
    ) -> i32 {
        let index = depth.min(63) as usize * 64 + count.min(63) as usize;
        let table = if quiet { &self.reductions } else { &self.noisy_reductions };
        let mut reduction = table[index];
        if pv_node {
            reduction -= 1;
        }
        if !improving {
            reduction += 1;
        }
        if cut_node {
            reduction += 2;
        }
        if quiet {
            reduction -= history_score / HISTORY_MAX;
            reduction -= killer as i32;
            if tt_capture {
                reduction += 1;
            }
        } else if bad_see {
            reduction += 1;
        }
        reduction.clamp(0, (depth - 2).max(0))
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
            if depth <= 8 && beta.abs() < MATE_BOUND {
                let margin = 80 * (depth - improving as i32).max(0);
                if static_eval - margin >= beta {
                    // Blend the score toward beta instead of returning the
                    // full static evaluation (Stockfish).
                    return (322 * static_eval + 702 * beta) / 1024;
                }
            }
            // Null move: if passing the turn still leaves us at or above
            // beta, a real move will too. Unsafe in pawn endings (zugzwang).
            let null_allowed = allow_null && (ply >= self.null_min_ply || pos.side != self.null_min_side) && depth >= 3;
            if null_allowed && static_eval >= beta && pos.has_pieces(pos.side) {
                let reduction = 3 + depth / 4 + ((static_eval - beta) / 200).min(3);
                pos.make_null();
                self.played[ply] = NO_COUNTER;
                let score = -self.negamax(pos, depth - 1 - reduction, -beta, -beta + 1, ply + 1, false, !cut_node);
                pos.unmake_null();
                if self.aborted {
                    return 0;
                }
                if score >= beta && score < MATE_BOUND {
                    if self.null_min_ply != 0 || depth < 14 {
                        return score;
                    }
                    // Verification search at high depth (Stockfish): check the
                    // cutoff again with null moves disabled near the root of
                    // the verified subtree.
                    let reduced_depth = (depth - 1 - reduction).max(0);
                    self.null_min_ply = ply + (3 * reduced_depth as usize) / 4 + 1;
                    self.null_min_side = pos.side;
                    let verified = self.negamax(pos, reduced_depth, beta - 1, beta, ply, false, false);
                    self.null_min_ply = 0;
                    self.null_min_side = 2;
                    if self.aborted {
                        return 0;
                    }
                    if verified >= beta {
                        return score;
                    }
                }
            }
        }
        // With no move from the table, ordering is poor and a full-depth
        // search is expensive: look a little less deep. PV and cut nodes are
        // reduced by two plies, as in Stockfish; other nodes keep one ply.
        if tt_move == Move::NONE && !in_check {
            if (pv_node && depth >= 3) || (cut_node && depth >= 8) {
                depth -= 2;
            } else if depth >= 4 {
                depth -= 1;
            }
        }

        let mut list = MoveList::new();
        generate(pos, &mut list, false);
        if list.is_empty() {
            return if in_check { -MATE + ply as i32 } else { 0 };
        }
        let mut scores = [0i32; 256];
        self.score_moves(pos, &list, &mut scores, tt_move, ply);

        let side = pos.side;
        let tt_capture = tt_move != Move::NONE && !tt_move.is_quiet();
        let original_alpha = alpha;
        let mut best = -MATE;
        let mut best_move = Move::NONE;
        let mut searched = 0;
        let mut skip_quiets = false;
        let mut quiets = [Move::NONE; 64];
        let mut quiet_count = 0;

        for i in 0..list.len() {
            let m = pick_next(list.as_mut_slice(), &mut scores, i);
            let quiet = m.is_quiet();
            if quiet && skip_quiets {
                continue;
            }

            let quiet_history = if quiet { self.quiet_score(pos, m, ply) } else { 0 };
            let killer = quiet && scores[i] >= KILLER_SCORE - 1;

            if !root && best > -MATE_BOUND && alpha.abs() < MATE_BOUND {
                if quiet
                    && !in_check
                    && depth <= LMP_MAX_DEPTH
                    && searched + 1 >= LMP_COUNTS[improving as usize][depth as usize]
                {
                    // Late move pruning: after enough quiet moves have
                    // failed, the rest will too (Ethereal's counts, depth 8).
                    skip_quiets = true;
                    continue;
                }
                if quiet && !in_check {
                    // Futility at the predicted reduced depth (Stockfish).
                    let lmr = self.late_move_reduction(
                        depth,
                        searched + 1,
                        true,
                        pv_node,
                        cut_node,
                        improving,
                        quiet_history,
                        killer,
                        tt_capture,
                        false,
                    );
                    let lmr_depth = (depth - 1 - lmr).max(0);
                    if lmr_depth < 12 && static_eval + 112 + 138 * lmr_depth <= alpha {
                        skip_quiets = true;
                        continue;
                    }
                }
                if depth <= SEE_MAX_DEPTH {
                    // Moves that lose material on the spot (Ethereal margins).
                    let threshold = if quiet { -64 * depth } else { -20 * depth * depth };
                    if !pos.see_at_least(m, threshold) {
                        continue;
                    }
                }
            }

            let moved = pos.board[m.from()] as usize;
            let bad_see = !quiet
                && depth >= 2
                && searched >= 1
                && !in_check
                && m.promotion().is_none()
                && !pos.see_at_least(m, 0);
            pos.make(m);
            self.played[ply] = (side * 6 + moved) * 64 + m.to();
            let gives_check = pos.in_check();
            let mut score;
            if searched == 0 {
                score = -self.negamax(pos, depth - 1, -beta, -alpha, ply + 1, true, !pv_node && !cut_node);
            } else {
                // Later moves are expected to fail low: search them with a
                // zero window, and late quiet or losing moves to a reduced
                // depth. Only a surprise is searched again properly.
                let mut reduction = 0;
                if depth >= 2 && searched >= 1 && !in_check && !gives_check && m.promotion().is_none() {
                    reduction = self.late_move_reduction(
                        depth,
                        searched + 1,
                        quiet,
                        pv_node,
                        cut_node,
                        improving,
                        quiet_history,
                        killer,
                        tt_capture,
                        bad_see,
                    );
                }
                score = -self.negamax(pos, depth - 1 - reduction, -alpha - 1, -alpha, ply + 1, true, true);
                if score > alpha && reduction > 0 {
                    // Re-search depth from the reduced result, as in Stockfish
                    // and Ethereal: a clear fail-high searches one ply deeper,
                    // a marginal one one ply shallower.
                    let full = depth - 1;
                    let reduced = full - reduction;
                    let mut re_depth = full;
                    if score > best + 64 + 11 * (full - reduced) {
                        re_depth += 1;
                    } else if score < best + full {
                        re_depth -= 1;
                    }
                    re_depth = re_depth.clamp(reduced, full + 1).max(1);
                    if re_depth > reduced {
                        score = -self.negamax(pos, re_depth, -alpha - 1, -alpha, ply + 1, true, !cut_node);
                    }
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
                        break;
                    }
                }
            }
            if quiet && quiet_count < quiets.len() {
                quiets[quiet_count] = m;
                quiet_count += 1;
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
    /// most valuable victim and least valuable attacker, the killer moves of
    /// this ply, the usual reply to the opponent's last move, quiet moves by
    /// how often they have caused cutoffs (alone and after the last two moves
    /// played), and last the losing captures.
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
                if !pos.see_at_least(m, 0) {
                    gain - CAPTURE_SCORE
                } else {
                    gain + CAPTURE_SCORE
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
        // Large enough that a few cutoffs move a score a long way.
        let bonus = (32 * depth * depth).min(2400);
        // The update shrinks as the value nears its limit, so scores stay
        // bounded and recent results count most.
        let gravity = |h: &mut i32, bonus: i32| *h += bonus - *h * bonus.abs() / HISTORY_MAX;
        let mut update = |m: Move, bonus: i32| {
            let slots = self.continuation_slots(pos, m, ply);
            gravity(&mut self.history[Self::history_index(side, m)], bonus);
            for (table, slot) in self.continuation.iter_mut().zip(slots) {
                if let Some(slot) = slot {
                    gravity(&mut table[slot], bonus);
                }
            }
        };
        update(m, bonus);
        for &other in failed {
            update(other, -bonus);
        }
    }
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

    #[test]
    fn reductions_grow_and_stay_in_range() {
        let s = Searcher::new(1);
        for depth in [3, 6, 12, 24] {
            for count in [2, 8, 20] {
                let r = s.late_move_reduction(depth, count, true, false, false, true, 0, false, false, false);
                assert!((1..=depth - 2).contains(&r), "depth {depth}, count {count}: {r}");
                let deeper = s.late_move_reduction(depth + 2, count, true, false, false, true, 0, false, false, false);
                assert!(deeper >= r);
            }
        }
        assert_eq!(s.late_move_reduction(2, 20, true, false, false, false, 0, false, true, false), 0);
        let quiet_pv = s.late_move_reduction(8, 8, true, true, false, true, 0, false, false, false);
        let quiet_cut = s.late_move_reduction(8, 8, true, false, true, true, 0, false, false, false);
        assert!(quiet_cut > quiet_pv);
        let good_history = s.late_move_reduction(8, 8, true, false, false, true, HISTORY_MAX, false, false, false);
        let bad_history = s.late_move_reduction(8, 8, true, false, false, true, -HISTORY_MAX, false, false, false);
        assert!(good_history < bad_history);
        let noisy = s.late_move_reduction(8, 8, false, false, false, true, 0, false, false, false);
        let noisy_bad = s.late_move_reduction(8, 8, false, false, false, true, 0, false, false, true);
        assert!(noisy_bad > noisy);
    }

    #[test]
    fn late_move_pruning_counts_grow_with_depth() {
        for depth in 1..=LMP_MAX_DEPTH as usize {
            assert!(LMP_COUNTS[0][depth] > LMP_COUNTS[0][depth - 1]);
            assert!(LMP_COUNTS[1][depth] > LMP_COUNTS[1][depth - 1]);
            assert!(LMP_COUNTS[1][depth] >= LMP_COUNTS[0][depth]);
        }
    }
}
