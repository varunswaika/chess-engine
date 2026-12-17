//! The search: iterative deepening over a principal-variation alpha-beta
//! search with a transposition table and a quiescence search at the leaves.
//! Each pruning and reduction idea here was kept because it won a self-play
//! match against the version without it; STRENGTH.md has the numbers.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;

use crate::bitboard::*;
use crate::clock::now_ms;
use crate::eval::evaluate;
use crate::movegen::{generate, MoveList};
use crate::position::{Move, Position, SEE_VALUE};
use crate::tablebase::Tablebases;
use crate::tt::{Entry, Table, EXACT, LOWER, UPPER};

pub const MATE: i32 = 32000;
pub const MAX_PLY: usize = 128;
/// Largest UCI `Threads` option value: the main thread plus 63 helpers.
pub const MAX_THREADS: usize = 64;
/// Scores beyond this are "mate in n", not material.
pub const MATE_BOUND: i32 = MATE - 2 * MAX_PLY as i32;
/// Marks a ply with no static evaluation because it is in check or near the root.
const NO_EVAL: i32 = MATE;

const TT_MOVE_SCORE: i32 = 1 << 30;
const CAPTURE_SCORE: i32 = 1 << 28;
const KILLER_SCORE: i32 = 1 << 26;
const HISTORY_MAX: i32 = 1 << 14;
/// Scores at or beyond this are treated as decisive, not as evaluations.
const KNOWN_WIN: i32 = 10000;
/// ProbCut: a capture probe must beat beta by this margin (- the improving
/// bonus) in a search four plies shorter. Stockfish 16 uses 168 and 61.
const PROBCUT_MIN_DEPTH: i32 = 4;
const PROBCUT_REDUCTION: i32 = 4;
const PROBCUT_MARGIN: i32 = 168;
const PROBCUT_IMPROVING: i32 = 61;
/// Razoring: when the static evaluation is this far below alpha (plus a
/// term per depth squared), check with quiescence whether it can fail low.
/// Stockfish 16 values, in centipawns.
const RAZOR_BASE: i32 = 456;
const RAZOR_DEPTH: i32 = 252;
/// Correction history: entries per side, and the fixed-point scale and
/// limit of each entry (a correction of at most 64 centipawns).
const CORRECTION_SIZE: usize = 1 << 14;
const CORRECTION_GRAIN: i32 = 256;
const CORRECTION_MAX: i32 = 64 * CORRECTION_GRAIN;
/// Relative weights of pawn, minor-piece and non-pawn corrections, after
/// Stockfish 19's correction_value weights.
const CORRECTION_PAWN_WEIGHT: i32 = 15341;
const CORRECTION_MINOR_WEIGHT: i32 = 10569;
const CORRECTION_NONPAWN_WEIGHT: i32 = 12906;
const CORRECTION_WEIGHT_SUM: i32 =
    CORRECTION_PAWN_WEIGHT + CORRECTION_MINOR_WEIGHT + 2 * CORRECTION_NONPAWN_WEIGHT;

#[derive(Clone, Copy)]
struct CorrectionIndices {
    pawn: usize,
    minor: usize,
    nonpawn: [usize; 2],
}
/// Delta-pruning margin in quiescence: a capture that cannot add this much
/// over the static evaluation cannot raise alpha.
const QS_DELTA_MARGIN: i32 = 200;
/// No delta pruning in the late endgame, where material sacrifices can be
/// about reaching a won endgame or a draw (Chess Programming Wiki).
const QS_DELTA_MIN_PHASE: i32 = 4;
/// Above this halfmove count, do not take a non-PV table cutoff: a stored
/// score may rely on the fifty-move rule not being close (Stockfish 19).
const TT_RULE50_LIMIT: u16 = 96;
/// SEE pruning slack in quiescence, per phase unit, capped at 72 centipawns
/// (Stockfish uses 74 to 95 for captures).
const QS_SEE_SLACK_PER_PHASE: i32 = 3;
const QS_SEE_SLACK_MAX: i32 = 72;
/// After this many non-special captures, further ones are left out of
/// quiescence unless they recapture, promote or give check (Stockfish 19).
const QS_MOVE_COUNT: i32 = 2;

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
    tt: Arc<Table>,
    /// Configured Lazy SMP workers, including the main worker.
    threads: usize,
    /// Worker index: zero for the main worker and single-thread searches.
    thread_id: usize,
    /// Tie-break seed for helper move ordering; zero keeps the first best.
    tie_seed: u64,
    /// Set for helpers when the main search finishes.
    smp_abort: Option<Arc<AtomicBool>>,
    /// Shared helper node total for the current multi-threaded search.
    smp_nodes: Option<Arc<AtomicU64>>,
    /// Helper nodes already added to `smp_nodes`.
    flushed_nodes: u64,
    /// Idle helpers kept between searches, sharing this searcher's table.
    helper_pool: Vec<Box<Searcher>>,
    /// Quiet history by side, from and to (butterfly).
    history: Vec<i16>,
    /// Quiet history by side, moved piece and target square (piece-to).
    piece_history: Vec<i16>,
    /// Quiet history by pawn structure, moved piece and target square.
    pawn_history: Vec<i16>,
    /// Capture history by side, moved piece, target square and captured piece.
    capture_history: Vec<i16>,
    /// How far the search's results have recently been from the static
    /// evaluation, by side to move and pawn structure, minor-piece placement
    /// and each side's non-pawn placement.
    correction: Vec<i32>,
    minor_correction: Vec<i32>,
    nonpawn_correction: [Vec<i32>; 2],
    killers: [[Move; 2]; MAX_PLY],
    /// The reply that last refuted each (piece, target square) move.
    counters: [[Move; 64]; 12],
    /// Piece and target of the move played at each ply, for `counters`.
    played: [usize; MAX_PLY],
    /// Full move played at each ply, for rewarding a prior move that caused
    /// a fail low.
    played_move: [Move; MAX_PLY],
    /// Continuation history: how often a quiet (piece, target) move caused a
    /// cutoff after a given (piece, target) move one, two, four and six plies back.
    continuation: [Vec<i16>; CONTINUATION_PLIES],
    /// Static evaluation at each ply; a check carries the last one forward.
    evals: [i32; MAX_PLY],
    pv: Vec<[Move; MAX_PLY]>,
    pv_len: [usize; MAX_PLY],
    reductions: Vec<i32>,
    /// One move list and score array per ply, reused so that no node
    /// zeroes them.
    moves: Vec<MoveList>,
    scores: Vec<[i32; 256]>,
    nodes: u64,
    node_limit: u64,
    deadline: f64,
    aborted: bool,
    can_abort: bool,
    root_move: Move,
    root_score: i32,
    /// The best move so far at the root, searched first regardless of the
    /// transposition table entry.
    root_best: Move,
    /// Nodes spent on the best root move in the current iteration.
    root_move_nodes: u64,
    /// A move left out of the current search subtree (singular probe).
    excluded: Move,
    /// Depth of the last finished iteration, and of the current one.
    completed_depth: i32,
    iteration_depth: i32,
    /// Double extensions on the path to each ply, to stop search explosion.
    double_extensions: [i32; MAX_PLY],
    /// Loaded endgame tables; empty unless a path is set.
    tablebases: Tablebases,
    /// When non-empty, only these legal moves are searched at the root.
    root_filter: MoveList,
    /// Last completed score of the previous timed search, and its final time
    /// reduction, carried between moves as in Stockfish's time manager.
    previous_score: Option<i32>,
    previous_time_reduction: f64,
}

struct SignalOnDrop<'a>(&'a AtomicBool);

impl Drop for SignalOnDrop<'_> {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

const NO_COUNTER: usize = usize::MAX;
/// (colour, piece, target square) combinations, the encoding of `played`.
const PIECE_TO: usize = 12 * 64;
/// Pawn-structure history buckets: 4096 times (colour, piece, target).
const PAWN_HISTORY_BITS: u32 = 12;
const PAWN_HISTORY_SIZE: usize = 1 << PAWN_HISTORY_BITS;
/// Plies back for continuation history: one, two, four and six, as in
/// Stockfish 16.
const CONTINUATION_BACKS: [usize; 4] = [1, 2, 4, 6];
const CONTINUATION_PLIES: usize = 4;

/// Stockfish 16's singular-extension depth guard: 4, or 3 once the last
/// completed iteration passed depth 22, and 6 on a PV node whose table
/// entry came from a PV.
fn singular_depth_ok(depth: i32, completed_depth: i32, pv_node: bool, tt_pv: bool) -> bool {
    depth >= 4 - (completed_depth > 22) as i32 + 2 * (pv_node && tt_pv) as i32
}

/// Stockfish 16's singular margin: 1.28 * depth, raised to 2.3 * depth on
/// a non-PV node whose table entry was searched on a PV.
fn singular_margin(depth: i32, tt_pv: bool, pv_node: bool) -> i32 {
    (82 + 65 * (tt_pv && !pv_node) as i32) * depth / 64
}

#[derive(Debug, PartialEq, Eq)]
enum SingularOutcome {
    /// All other moves were at least as good: cut the subtree.
    Cut,
    /// Change the depth of the table move by this many plies.
    Extend(i32),
}

/// Decides what a completed singular probe means for the table move.
fn singular_outcome(
    value: i32,
    tt_value: i32,
    singular_beta: i32,
    alpha: i32,
    beta: i32,
    pv_node: bool,
) -> SingularOutcome {
    if value < singular_beta {
        SingularOutcome::Extend(1)
    } else if singular_beta >= beta {
        SingularOutcome::Cut
    } else if tt_value >= beta {
        SingularOutcome::Extend(-2 - (!pv_node) as i32)
    } else if tt_value <= value || tt_value <= alpha {
        SingularOutcome::Extend(-1)
    } else {
        SingularOutcome::Extend(0)
    }
}

/// A second ply of extension is only for non-PV nodes, when the alternatives
/// were far worse and the path has not collected too many already.
fn double_extension_allowed(value: i32, singular_beta: i32, pv_node: bool, double_extensions: i32) -> bool {
    !pv_node && value < singular_beta - 21 && double_extensions <= 11
}

impl Searcher {
    pub fn new(hash_megabytes: usize) -> Searcher {
        let tt = Arc::new(Table::new(hash_megabytes));
        let stop = Arc::new(AtomicBool::new(false));
        Self::with_shared(tt, stop)
    }

    fn with_shared(tt: Arc<Table>, stop: Arc<AtomicBool>) -> Searcher {
        let mut reductions = vec![0; 64 * 64];
        for depth in 1..64 {
            for count in 1..64 {
                reductions[depth * 64 + count] = (0.8 + (depth as f64).ln() * (count as f64).ln() / 2.4) as i32;
            }
        }
        Searcher {
            stop,
            tt,
            threads: 1,
            thread_id: 0,
            tie_seed: 0,
            smp_abort: None,
            smp_nodes: None,
            flushed_nodes: 0,
            helper_pool: Vec::new(),
            history: crate::pages::large_vec(2 * 64 * 64, 0),
            piece_history: crate::pages::large_vec(2 * 6 * 64, 0),
            pawn_history: crate::pages::large_vec(PAWN_HISTORY_SIZE * PIECE_TO, 0),
            capture_history: crate::pages::large_vec(2 * 6 * 64 * 6, 0),
            correction: crate::pages::large_vec(2 * CORRECTION_SIZE, 0),
            minor_correction: crate::pages::large_vec(2 * CORRECTION_SIZE, 0),
            nonpawn_correction: [
                crate::pages::large_vec(2 * CORRECTION_SIZE, 0),
                crate::pages::large_vec(2 * CORRECTION_SIZE, 0),
            ],
            killers: [[Move::NONE; 2]; MAX_PLY],
            counters: [[Move::NONE; 64]; 12],
            played: [NO_COUNTER; MAX_PLY],
            played_move: [Move::NONE; MAX_PLY],
            continuation: std::array::from_fn(|_| crate::pages::large_vec(PIECE_TO * PIECE_TO, 0)),
            evals: [NO_EVAL; MAX_PLY],
            pv: vec![[Move::NONE; MAX_PLY]; MAX_PLY],
            pv_len: [0; MAX_PLY],
            reductions,
            moves: (0..2 * MAX_PLY).map(|_| MoveList::new()).collect(),
            scores: vec![[0i32; 256]; 2 * MAX_PLY],
            nodes: 0,
            node_limit: u64::MAX,
            deadline: f64::INFINITY,
            aborted: false,
            can_abort: false,
            root_move: Move::NONE,
            root_score: 0,
            root_best: Move::NONE,
            root_move_nodes: 0,
            excluded: Move::NONE,
            completed_depth: 0,
            iteration_depth: 0,
            double_extensions: [0; MAX_PLY],
            tablebases: Tablebases::default(),
            root_filter: MoveList::new(),
            previous_score: None,
            previous_time_reduction: 1.0,
        }
    }

    /// Number of Lazy SMP workers for the next search.
    pub fn threads(&self) -> usize {
        self.threads
    }

    /// Sets the Lazy SMP workers (clamped to 1..=MAX_THREADS). Helpers share
    /// this searcher's transposition table and stop flag.
    pub fn set_threads(&mut self, threads: usize) {
        let threads = threads.clamp(1, MAX_THREADS);
        self.threads = threads;
        self.helper_pool.truncate(threads - 1);
        self.tt.set_shared(threads > 1);
    }

    fn ensure_helpers(&mut self, count: usize) {
        self.helper_pool.truncate(count);
        while self.helper_pool.len() < count {
            let helper = Self::with_shared(Arc::clone(&self.tt), Arc::clone(&self.stop));
            self.helper_pool.push(Box::new(helper));
        }
    }

    pub fn resize(&mut self, hash_megabytes: usize) {
        self.tt = Arc::new(Table::new(hash_megabytes));
        self.tt.set_shared(self.threads > 1);
        for helper in &mut self.helper_pool {
            helper.tt = Arc::clone(&self.tt);
            helper.stop = Arc::clone(&self.stop);
        }
    }

    /// Load or clear the Syzygy tablebases.
    pub fn set_syzygy_path(&mut self, path: &str) -> Result<String, String> {
        self.tablebases.set_path(path)
    }

    pub fn set_syzygy_limit(&mut self, limit: usize) {
        self.tablebases.set_limit(limit);
    }

    pub fn set_syzygy_rule50(&mut self, on: bool) {
        self.tablebases.set_rule50(on);
    }

    /// Forgets everything learned in earlier searches.
    pub fn clear(&mut self) {
        self.tt.clear();
        self.clear_local();
        for helper in &mut self.helper_pool {
            helper.tt = Arc::clone(&self.tt);
            helper.stop = Arc::clone(&self.stop);
            helper.clear_local();
        }
    }

    fn clear_local(&mut self) {
        self.history.fill(0);
        self.piece_history.fill(0);
        self.pawn_history.fill(0);
        self.capture_history.fill(0);
        self.correction.fill(0);
        self.minor_correction.fill(0);
        self.nonpawn_correction.iter_mut().for_each(|c| c.fill(0));
        self.counters = [[Move::NONE; 64]; 12];
        self.continuation.iter_mut().for_each(|c| c.fill(0));
        self.evals.fill(NO_EVAL);
        self.root_best = Move::NONE;
        self.previous_score = None;
        self.previous_time_reduction = 1.0;
        self.flushed_nodes = 0;
    }

    /// Finds the best move for the side to move. `on_info` is called after
    /// each finished iteration.
    pub fn search(&mut self, pos: &mut Position, limits: &Limits, on_info: &mut dyn FnMut(&Info)) -> Outcome {
        self.search_inner(pos, limits, Some(on_info))
    }

    /// Finds the best move and score without copying the line or calling
    /// `on_info`. For self-play and data generation.
    pub fn search_move(&mut self, pos: &mut Position, limits: &Limits) -> Outcome {
        self.search_inner(pos, limits, None)
    }

    fn search_inner(&mut self, pos: &mut Position, limits: &Limits, on_info: Option<&mut dyn FnMut(&Info)>) -> Outcome {
        if self.threads <= 1 {
            self.search_local(pos, limits, on_info, true)
        } else {
            self.search_smp(pos, limits, on_info)
        }
    }

    /// Runs Lazy SMP workers on the same root, sharing the table and stop
    /// flag. Helpers use their own histories, start at offset depths and
    /// break score ties differently; the main worker reports info and result.
    fn search_smp(&mut self, pos: &mut Position, limits: &Limits, on_info: Option<&mut dyn FnMut(&Info)>) -> Outcome {
        let start = now_ms();
        let helper_count = self.threads.saturating_sub(1);
        self.ensure_helpers(helper_count);
        self.tt.set_shared(true);
        self.tt.new_search();
        let abort = Arc::new(AtomicBool::new(false));
        let abort_on_drop = SignalOnDrop(&abort);
        let helper_nodes = Arc::new(AtomicU64::new(0));
        let tt = Arc::clone(&self.tt);
        let stop = Arc::clone(&self.stop);
        // Helpers have no depth limit: they keep deepening until the main
        // worker finishes or the time and stop limits fire, filling the table
        // ahead of the main worker as in Lazy SMP.
        let helper_limits = Limits { depth: None, nodes: None, move_time: limits.move_time, soft_time: None };
        let root_pos = pos.clone();
        let mut helpers = std::mem::take(&mut self.helper_pool);
        self.smp_nodes = Some(Arc::clone(&helper_nodes));
        let (mut outcome, returned) = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(helpers.len());
            for (index, mut helper) in helpers.drain(..).enumerate() {
                let abort = Arc::clone(&abort);
                let helper_nodes = Arc::clone(&helper_nodes);
                let tt = Arc::clone(&tt);
                let stop = Arc::clone(&stop);
                let limits = helper_limits.clone();
                let mut helper_pos = root_pos.clone();
                let id = index + 1;
                handles.push(scope.spawn(move || {
                    helper.thread_id = id;
                    helper.tie_seed = id as u64;
                    helper.tt = tt;
                    helper.stop = stop;
                    helper.smp_abort = Some(abort);
                    helper.smp_nodes = Some(helper_nodes);
                    helper.flushed_nodes = 0;
                    helper.previous_score = None;
                    helper.previous_time_reduction = 1.0;
                    helper.helper_pool.clear();
                    helper.search_local(&mut helper_pos, &limits, None, false);
                    helper.flush_smp_nodes();
                    helper.smp_abort = None;
                    helper.smp_nodes = None;
                    helper.thread_id = 0;
                    helper.tie_seed = 0;
                    helper
                }));
            }
            let outcome = self.search_local(pos, limits, on_info, false);
            abort.store(true, Ordering::Relaxed);
            drop(abort_on_drop);
            let mut returned = Vec::with_capacity(handles.len());
            for handle in handles {
                if let Ok(helper) = handle.join() {
                    returned.push(helper);
                }
            }
            (outcome, returned)
        });
        self.smp_nodes = None;
        self.helper_pool = returned;
        outcome.info.nodes = self.nodes + helper_nodes.load(Ordering::Relaxed);
        outcome.info.time = now_ms() - start;
        outcome
    }

    fn flush_smp_nodes(&mut self) {
        if self.thread_id == 0 {
            return;
        }
        if let Some(shared) = &self.smp_nodes {
            let delta = self.nodes.saturating_sub(self.flushed_nodes);
            if delta > 0 {
                shared.fetch_add(delta, Ordering::Relaxed);
                self.flushed_nodes = self.nodes;
            }
        }
    }

    fn reported_nodes(&self) -> u64 {
        if self.thread_id == 0 {
            self.nodes + self.smp_nodes.as_ref().map_or(0, |nodes| nodes.load(Ordering::Relaxed))
        } else {
            self.nodes
        }
    }

    fn search_local(
        &mut self,
        pos: &mut Position,
        limits: &Limits,
        mut on_info: Option<&mut dyn FnMut(&Info)>,
        new_search: bool,
    ) -> Outcome {
        let start = now_ms();
        self.deadline = limits.move_time.map_or(f64::INFINITY, |t| start + t);
        self.node_limit = limits.nodes.unwrap_or(u64::MAX);
        self.nodes = 0;
        self.aborted = false;
        self.can_abort = false;
        self.excluded = Move::NONE;
        self.completed_depth = 0;
        self.iteration_depth = 0;
        self.double_extensions.fill(0);
        self.root_move = Move::NONE;
        self.root_score = 0;
        self.root_move_nodes = 0;
        self.killers = [[Move::NONE; 2]; MAX_PLY];
        self.played = [NO_COUNTER; MAX_PLY];
        self.played_move = [Move::NONE; MAX_PLY];
        self.evals.fill(NO_EVAL);
        self.history.iter_mut().for_each(|h| *h /= 2);
        self.piece_history.iter_mut().for_each(|h| *h /= 2);
        if new_search {
            self.tt.new_search();
        }
        self.root_best = self.tt.probe(pos.hash).map_or(Move::NONE, |entry| entry.best);
        self.root_filter.clear();

        let mut root = MoveList::new();
        generate(pos, &mut root, false);
        let mut info = Info::default();
        let Some(&first) = root.as_slice().first() else {
            info.score = if pos.in_check() { -MATE } else { 0 };
            return Outcome { best: None, info };
        };
        if pos.insufficient_material() || pos.halfmove >= 100 || pos.repetitions() >= 2 {
            info.score = 0;
            return Outcome { best: Some(first), info };
        }
        let mut tb_score: Option<i32> = None;
        if let Some(probe) = self.tablebases.root_probe(pos, root.as_slice()) {
            let ranks: Vec<i32> = probe.moves.iter().map(|m| m.rank).collect();
            let mut index = 0;
            root.retain(|_| {
                let keep = ranks[index] == probe.best_rank;
                index += 1;
                keep
            });
            tb_score = Some(probe.best_score);
            self.root_filter = root;
        }
        let mut best = root.as_slice()[0];
        let mut recent_scores = [0i32; 4];
        let mut recent_count = 0usize;
        let mut last_change_depth = 0;
        let mut total_changes = 0.0;
        let mut time_reduction = self.previous_time_reduction;
        let mut last_completed_score = None;
        let hard_time = limits.move_time.unwrap_or(f64::INFINITY);

        let max_depth = limits.depth.unwrap_or(MAX_PLY as i32 - 1).clamp(1, MAX_PLY as i32 - 1);
        // Helpers start at offset depths, clamped to the requested limit.
        let first_depth = if self.thread_id == 0 { 1 } else { (1 + (self.thread_id % 3) as i32).min(max_depth) };
        for depth in first_depth..=max_depth {
            self.iteration_depth = depth;
            let nodes_before = self.nodes;
            if depth > 1 {
                total_changes *= 0.5;
            }
            let score = self.search_root(pos, depth, info.score);
            // An interrupted iteration still counts if it finished at least
            // one move: the previous best move is searched first, so
            // anything that replaced it was proven better.
            let previous = best;
            if self.root_move != Move::NONE {
                best = self.root_move;
                info.score = if self.aborted { self.root_score } else { score };
            }
            self.root_best = best;
            if self.aborted {
                let pv = &self.pv[0][..self.pv_len[0]];
                if pv.first() == Some(&best) {
                    info.pv = pv.to_vec();
                } else if info.pv.first() != Some(&best) {
                    info.pv = vec![best];
                }
                break;
            }
            self.completed_depth = depth;
            if depth > 1 && best != previous {
                total_changes += 1.0;
                last_change_depth = depth;
            }
            last_completed_score = Some(score);
            info.depth = depth;
            info.nodes = self.reported_nodes();
            info.time = now_ms() - start;
            if let Some(on_info) = on_info.as_deref_mut() {
                info.pv = self.pv[0][..self.pv_len[0]].to_vec();
                let score = info.score;
                if let Some(tb_score) = tb_score {
                    info.score = tb_score;
                }
                on_info(&info);
                info.score = score;
            }
            // The first iteration always completes, so there is always a move.
            self.can_abort = true;

            if score.abs() >= MATE_BOUND && depth >= MATE - score.abs() {
                break;
            }
            if info.time >= hard_time {
                break;
            }
            if let Some(soft) = limits.soft_time {
                // Stockfish 19's dynamic soft limit: a move that has stayed
                // best for many iterations gets less time, a recent change,
                // several changes, or a falling score gets more, smoothed
                // with the previous move's time reduction.
                let iteration_nodes = (self.nodes - nodes_before).max(1) as f64;
                let best_share = (self.root_move_nodes as f64 / iteration_nodes).clamp(0.0, 1.0);
                let old_score = if recent_count >= recent_scores.len() {
                    recent_scores[recent_scores.len() - 1]
                } else {
                    self.previous_score.unwrap_or(score)
                };
                let (scale, next_reduction) = soft_time_scale(
                    self.previous_time_reduction,
                    depth - last_change_depth,
                    total_changes,
                    score,
                    self.previous_score.unwrap_or(score),
                    old_score,
                    best_share,
                );
                time_reduction = next_reduction;
                let target = (soft * scale).min(hard_time * 0.95);
                if root.len() == 1 || info.time >= target {
                    break;
                }
            }
            recent_scores.rotate_right(1);
            recent_scores[0] = score;
            recent_count = (recent_count + 1).min(recent_scores.len());
        }
        if limits.soft_time.is_some() {
            if let Some(score) = last_completed_score.filter(|score| score.abs() < MATE_BOUND) {
                self.previous_score = Some(score);
            }
            self.previous_time_reduction = time_reduction;
        }
        if let Some(tb_score) = tb_score {
            info.score = tb_score;
        }
        info.nodes = self.reported_nodes();
        info.time = now_ms() - start;
        Outcome { best: Some(best), info }
    }

    /// One iteration. From depth 5 the window is a band around the
    /// previous score, widened and searched again when the score falls
    /// outside it. The failing bound moves and the width doubles; on a fail
    /// high alpha also rises to the bottom of the wider window, as in
    /// Stockfish. Both bounds stay within the mate range.
    fn search_root(&mut self, pos: &mut Position, depth: i32, previous: i32) -> i32 {
        self.root_move = Move::NONE;
        self.root_move_nodes = 0;
        if depth < 5 || previous.abs() >= MATE_BOUND {
            let score = self.negamax(pos, depth, -MATE, MATE, 0, false, false);
            if self.root_move != Move::NONE {
                self.root_best = self.root_move;
            }
            return score;
        }
        let mut delta = 25;
        let mut alpha = (previous - delta).max(-MATE);
        let mut beta = (previous + delta).min(MATE);
        let mut proven = (Move::NONE, 0);
        loop {
            self.root_move = Move::NONE;
            let score = self.negamax(pos, depth, alpha, beta, 0, false, false);
            if self.root_move != Move::NONE {
                self.root_best = self.root_move;
                proven = (self.root_move, self.root_score);
            }
            if self.aborted {
                if self.root_move == Move::NONE && proven.0 != Move::NONE {
                    self.root_move = proven.0;
                    self.root_score = proven.1;
                }
                return score;
            }
            if score <= alpha {
                beta = (alpha + beta) / 2;
                delta = (delta * 2).min(MATE);
                alpha = (score - delta).max(-MATE);
            } else if score >= beta {
                alpha = alpha.max(beta - delta);
                delta = (delta * 2).min(MATE);
                beta = (score + delta).min(MATE);
            } else {
                return score;
            }
        }
    }

    /// A score for a drawn or rule-terminal position, or `None` to search on.
    /// A position seen before on this line, or in the game, is scored as a
    /// draw at once; waiting for the third occurrence would only make the
    /// search see the same thing later. Checkmate on the hundredth half-move
    /// still wins.
    #[inline]
    fn terminal_score(pos: &Position, ply: usize) -> Option<i32> {
        if (pos.halfmove >= 4 && pos.has_repetition()) || pos.insufficient_material() {
            return Some(0);
        }
        if pos.halfmove >= 100 {
            let mut list = MoveList::new();
            generate(pos, &mut list, false);
            return Some(if pos.in_check() && list.is_empty() { -MATE + ply as i32 } else { 0 });
        }
        None
    }

    fn check_limits(&mut self) {
        // The hard time limit applies from the first iteration; node and
        // stop limits wait until there is a completed move to return.
        let time_up = now_ms() >= self.deadline;
        if self.thread_id == 0 {
            if time_up || (self.can_abort && (self.nodes >= self.node_limit || self.stop.load(Ordering::Relaxed))) {
                self.aborted = true;
            }
            return;
        }
        // Helpers have no result to report, so they stop at once on any signal.
        self.flush_smp_nodes();
        let stopped = self.stop.load(Ordering::Relaxed)
            || self.smp_abort.as_ref().is_some_and(|abort| abort.load(Ordering::Relaxed));
        if time_up || stopped || self.nodes >= self.node_limit {
            self.aborted = true;
        }
    }

    /// A hash of where both sides' pawns stand.
    #[inline]
    fn pawn_key(pos: &Position) -> u64 {
        let white = pos.pieces[PAWN] & pos.colours[WHITE];
        let black = pos.pieces[PAWN] & pos.colours[BLACK];
        white.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ black.wrapping_mul(0xc2b2_ae3d_27d4_eb4f)
    }

    #[inline]
    fn correction_bucket(key: u64) -> usize {
        (key >> (64 - CORRECTION_SIZE.ilog2())) as usize
    }

    #[inline]
    fn placement_key(white: u64, black: u64) -> u64 {
        white.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ black.wrapping_mul(0xc2b2_ae3d_27d4_eb4f)
    }

    /// The correction history slots of a position: its side to move and
    /// hashes of its pawn structure, minor pieces and each colour's non-pawns.
    #[inline]
    fn correction_indices(&self, pos: &Position, pawn_key: u64) -> CorrectionIndices {
        let minors = pos.pieces[KNIGHT] | pos.pieces[BISHOP];
        let minor_key =
            Self::placement_key(minors & pos.colours[WHITE], minors & pos.colours[BLACK]);
        let white_nonpawn = pos.colours[WHITE] & !pos.pieces[PAWN];
        let black_nonpawn = pos.colours[BLACK] & !pos.pieces[PAWN];
        let side = pos.side * CORRECTION_SIZE;
        CorrectionIndices {
            pawn: side + Self::correction_bucket(pawn_key),
            minor: side + Self::correction_bucket(minor_key),
            nonpawn: [
                side + Self::correction_bucket(Self::placement_key(white_nonpawn, 0)),
                side + Self::correction_bucket(Self::placement_key(black_nonpawn, 0)),
            ],
        }
    }

    /// Hints the CPU to fetch the four correction-history entries used by
    /// this node's static evaluation.
    #[inline]
    #[allow(unsafe_code)]
    fn prefetch_corrections(&self, indices: CorrectionIndices) {
        #[cfg(target_arch = "x86_64")]
        {
            use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
            // SAFETY: all four indices are within their tables; prefetch is
            // only a cache hint and does not fault.
            unsafe {
                _mm_prefetch(self.correction.as_ptr().add(indices.pawn).cast::<i8>(), _MM_HINT_T0);
                _mm_prefetch(self.minor_correction.as_ptr().add(indices.minor).cast::<i8>(), _MM_HINT_T0);
                _mm_prefetch(self.nonpawn_correction[0].as_ptr().add(indices.nonpawn[0]).cast::<i8>(), _MM_HINT_T0);
                _mm_prefetch(self.nonpawn_correction[1].as_ptr().add(indices.nonpawn[1]).cast::<i8>(), _MM_HINT_T0);
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = indices;
    }

    #[inline]
    fn pawn_history_index(pawn_key: u64, pos: &Position, m: Move) -> usize {
        let piece_to = (pos.side * 6 + pos.board[m.from()] as usize) * 64 + m.to();
        (pawn_key >> (64 - PAWN_HISTORY_BITS)) as usize * PIECE_TO + piece_to
    }

    /// Move one observation towards the search result in all four histories.
    #[inline]
    fn update_corrections(&mut self, indices: CorrectionIndices, target: i32, weight: i32) {
        let update = |c: &mut i32| {
            *c = (*c * (256 - weight) + target * weight) / 256;
        };
        update(&mut self.correction[indices.pawn]);
        update(&mut self.minor_correction[indices.minor]);
        update(&mut self.nonpawn_correction[0][indices.nonpawn[0]]);
        update(&mut self.nonpawn_correction[1][indices.nonpawn[1]]);
    }

    /// The static evaluation moved by what the correction histories have learnt.
    #[inline]
    fn corrected(&self, eval: i32, indices: CorrectionIndices) -> i32 {
        let sum = CORRECTION_PAWN_WEIGHT * self.correction[indices.pawn]
            + CORRECTION_MINOR_WEIGHT * self.minor_correction[indices.minor]
            + CORRECTION_NONPAWN_WEIGHT
                * (self.nonpawn_correction[0][indices.nonpawn[0]]
                    + self.nonpawn_correction[1][indices.nonpawn[1]]);
        (eval + sum / (CORRECTION_WEIGHT_SUM * CORRECTION_GRAIN))
            .clamp(-MATE_BOUND + 1, MATE_BOUND - 1)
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

    /// The continuation history slots of a quiet move at this ply, one, two,
    /// four and six plies after the moves that led here (`None` after a null
    /// move or near the root).
    #[inline]
    fn continuation_slots(&self, pos: &Position, m: Move, ply: usize) -> [Option<usize>; CONTINUATION_PLIES] {
        let piece_to = (pos.side * 6 + pos.board[m.from()] as usize) * 64 + m.to();
        continuation_slots_of(&self.played, ply, piece_to)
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
        let excluded = self.excluded;
        self.excluded = Move::NONE;
        // An excluded-move singular probe runs at this ply while the parent node still owns its move list; give it a second bank of slots.
        let slot = if excluded == Move::NONE { ply } else { MAX_PLY + ply };
        self.pv_len[ply] = 0;

        if !root {
            if let Some(score) = Self::terminal_score(pos, ply) {
                return score;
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
            return self.quiesce_in(pos, alpha, beta, ply, Some(in_check));
        }

        self.nodes += 1;
        if self.nodes >= self.node_limit || self.nodes & 1023 == 0 {
            self.check_limits();
        }
        if self.aborted {
            return 0;
        }

        let entry = self.tt.probe(pos.hash);
        let mut tt_move = Move::NONE;
        let mut tt_value = 0;
        let mut tt_value_valid = false;
        let mut tt_bound = 0;
        let mut tt_depth = 0;
        if let Some(entry) = entry {
            tt_move = entry.best;
            tt_bound = entry.bound();
            tt_depth = entry.depth as i32;
            // Mate scores are stored relative to the node, not the root.
            let score = score_from_tt(entry.score as i32, ply, pos.halfmove as usize);
            tt_value = score;
            tt_value_valid = true;
            if excluded == Move::NONE
                && !pv_node
                && pos.halfmove < TT_RULE50_LIMIT
                && entry.depth as i32 >= depth
                && (entry.bound() == EXACT
                    || (entry.bound() == LOWER && score >= beta)
                    || (entry.bound() == UPPER && score <= alpha))
            {
                return score;
            }
        }
        let tt_pv = pv_node || entry.is_some_and(|e| e.is_pv());
        if root && self.root_best != Move::NONE {
            // The previous best is always searched first, so a cutoff or an
            // interrupted iteration can only replace it with a better move.
            tt_move = self.root_best;
        }

        let pawn_key = Self::pawn_key(pos);
        let correction_indices = self.correction_indices(pos, pawn_key);
        self.prefetch_corrections(correction_indices);
        let raw_eval = match entry {
            _ if in_check => -MATE,
            Some(entry) => entry.eval as i32,
            None => evaluate(pos),
        };
        let static_eval = if in_check { raw_eval } else { self.corrected(raw_eval, correction_indices) };
        // Is the position getting better for the side to move? If not,
        // late moves deserve less attention.
        let improving = record_eval(&mut self.evals, ply, static_eval, in_check);
        // For pruning, a table score is a better guess than the evaluation
        // when its bound points the same way.
        let static_eval = match entry {
            Some(entry) if !in_check && (entry.score as i32).abs() < MATE_BOUND => {
                let score = entry.score as i32;
                let fits = match entry.bound() {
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
            if excluded == Move::NONE {
                // Razoring: far below alpha, verify with quiescence that even
                // captures cannot reach it before failing low.
                let razor = RAZOR_BASE + RAZOR_DEPTH * depth * depth;
                if alpha.abs() < MATE_BOUND - razor && static_eval < alpha - razor {
                    let value = self.quiesce_in(pos, alpha - 1, alpha, ply, Some(false));
                    if self.aborted {
                        return 0;
                    }
                    if value < alpha && value.abs() < MATE_BOUND {
                        // A position with no legal move is stalemate, not a loss.
                        let mut moves = MoveList::new();
                        generate(pos, &mut moves, false);
                        if moves.is_empty() {
                            return 0;
                        }
                        return value;
                    }
                }
            }
            // Reverse futility: so far ahead that a shallow search cannot
            // be expected to bring the score back under beta.
            if depth <= 7 && beta.abs() < MATE_BOUND && static_eval - 80 * (depth - improving as i32) >= beta {
                return static_eval;
            }
            // Null move: if passing the turn still leaves us at or above
            // beta, a real move will too. Unsafe in pawn endings (zugzwang).
            if allow_null && excluded == Move::NONE && depth >= 3 && static_eval >= beta && pos.has_pieces(pos.side) {
                let reduction = 3 + depth / 4 + ((static_eval - beta) / 200).min(3);
                pos.make_null();
                self.played[ply] = NO_COUNTER;
                self.played_move[ply] = Move::NONE;
                let score = -self.negamax(pos, depth - 1 - reduction, -beta, -beta + 1, ply + 1, false, !cut_node);
                pos.unmake_null();
                if self.aborted {
                    return 0;
                }
                if score >= beta && score < MATE_BOUND {
                    return score;
                }
            }
            // ProbCut: a good capture that still beats beta with a margin
            // in a shorter search probably beats beta at full depth too.
            if excluded == Move::NONE && depth >= PROBCUT_MIN_DEPTH {
                if let Some(score) =
                    self.probcut(pos, depth, beta, ply, entry, raw_eval, static_eval, improving, cut_node)
                {
                    return score;
                }
                if self.aborted {
                    return 0;
                }
            }
        }
        // With no move from the table, ordering is poor and a full-depth
        // search is expensive: look a little less deep. Not at the root,
        // where the move list gives the order.
        if !root && depth >= 4 && tt_move == Move::NONE && !in_check {
            depth -= 1;
        }

        self.moves[slot].clear();
        generate(pos, &mut self.moves[slot], false);
        if root && !self.root_filter.is_empty() {
            let allowed = self.root_filter;
            self.moves[slot].retain(|m| allowed.as_slice().contains(&m));
        }
        let list_len = self.moves[slot].len();
        if list_len == 0 {
            return if in_check { -MATE + ply as i32 } else { 0 };
        }
        let quiet_bases = QuietBases::new(pos, ply, pawn_key, &self.played);
        {
            let counter = if ply == 0 { Move::NONE } else { counter_move(self.played[ply - 1], &self.counters) };
            score_moves(
                pos,
                &self.moves[slot],
                &mut self.scores[slot],
                tt_move,
                ply,
                self.killers[ply],
                counter,
                quiet_bases,
                &self.history,
                &self.piece_history,
                &self.pawn_history,
                &self.capture_history,
                &self.continuation,
                self.root_best,
            );
        }

        let side = pos.side;
        let tt_capture = !tt_move.is_quiet();
        let tt_is_pv = entry.is_some_and(|e| e.is_pv());
        let original_alpha = alpha;
        let mut best = -MATE;
        let mut best_move = Move::NONE;
        let mut searched = 0;
        let mut skip_quiets = false;
        let mut quiets = [Move::NONE; 64];
        let mut quiet_count = 0;
        let mut captures = [Move::NONE; 64];
        let mut capture_count = 0;
        let mut singular_quiet_lmr = false;
        let seed = self.tie_seed;

        for i in 0..list_len {
            let m = pick_next_maybe(self.moves[slot].as_mut_slice(), &mut self.scores[slot], i, seed, ply);
            if m == excluded {
                continue;
            }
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
                // Moves that lose material on the spot. A capture already
                // classified as winning by score_moves passed SEE >= 0 and so
                // also passes this negative threshold.
                let threshold = if quiet { -60 * depth } else { -30 * depth * depth };
                if (quiet || !is_winning_capture_score(self.scores[slot][i]))
                    && !pos.see_at_least(m, threshold)
                {
                    continue;
                }
            }

            let mut extension = 0;
            let mut new_depth = depth - 1;
            if !root
                && ply < self.iteration_depth as usize * 2
                && m == tt_move
                && excluded == Move::NONE
                && tt_value_valid
                && tt_value.abs() < KNOWN_WIN
                && matches!(tt_bound, EXACT | LOWER)
                && tt_depth >= depth - 3
                && singular_depth_ok(depth, self.completed_depth, pv_node, tt_is_pv)
            {
                let singular_beta = tt_value - singular_margin(depth, tt_pv, pv_node);
                let singular_depth = (depth - 1) / 2;
                let saved_eval = self.evals[ply];
                let saved_pv_len = self.pv_len[ply];
                self.excluded = m;
                let value = self.negamax(pos, singular_depth, singular_beta - 1, singular_beta, ply, false, cut_node);
                self.excluded = Move::NONE;
                self.evals[ply] = saved_eval;
                self.pv_len[ply] = saved_pv_len;
                if self.aborted {
                    return 0;
                }
                match singular_outcome(value, tt_value, singular_beta, alpha, beta, pv_node) {
                    SingularOutcome::Cut => return singular_beta,
                    SingularOutcome::Extend(ext) => {
                        extension = ext;
                        if extension > 0 {
                            singular_quiet_lmr = !tt_capture;
                            if double_extension_allowed(value, singular_beta, pv_node, self.double_extensions[ply]) {
                                extension = 2;
                                if depth < 13 {
                                    depth += 1;
                                }
                            }
                        }
                    }
                }
            }
            new_depth += extension;
            self.double_extensions[ply + 1] = self.double_extensions[ply] + (extension == 2) as i32;

            let moved = pos.board[m.from()] as usize;
            let root_nodes_before = self.nodes;
            if let Some(hash) = pos.child_hash(m) {
                self.tt.prefetch(hash);
            }
            let quiet_history = if quiet && searched >= 2 && depth >= 3 && !in_check {
                let quiet = QuietScorer::with_bases(
                    quiet_bases,
                    &self.history,
                    &self.piece_history,
                    &self.pawn_history,
                    &self.continuation,
                );
                quiet.score(pos, m)
            } else {
                0
            };
            pos.make(m);
            self.played[ply] = (side * 6 + moved) * 64 + m.to();
            self.played_move[ply] = m;
            let mut score;
            if searched == 0 {
                score = -self.negamax(pos, new_depth, -beta, -alpha, ply + 1, true, !pv_node && !cut_node);
            } else {
                // Later moves are expected to fail low: search them with a
                // zero window, and late quiet or losing moves to a reduced
                // depth. Only a surprise is searched again properly.
                let mut reduction = 0;
                if depth >= 3 && searched >= 2 && quiet && !in_check && !pos.in_check() {
                    let killer = self.scores[slot][i] >= KILLER_SCORE - 1;
                    reduction = self.late_move_reduction(
                        depth,
                        searched as i32,
                        pv_node,
                        cut_node,
                        improving,
                        quiet_history,
                        killer,
                        singular_quiet_lmr,
                    );
                }
                score = -self.negamax(pos, new_depth - reduction, -alpha - 1, -alpha, ply + 1, true, true);
                if score > alpha && reduction > 0 {
                    score = -self.negamax(pos, new_depth, -alpha - 1, -alpha, ply + 1, true, !cut_node);
                }
                if score > alpha && score < beta {
                    score = -self.negamax(pos, new_depth, -beta, -alpha, ply + 1, true, false);
                }
            }
            let root_nodes_used = self.nodes - root_nodes_before;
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
                        self.root_move_nodes = root_nodes_used;
                    }
                    if pv_node {
                        let (head, tail) = self.pv.split_at_mut(ply + 1);
                        let length = self.pv_len[ply + 1].min(MAX_PLY - 1);
                        head[ply][0] = m;
                        head[ply][1..=length].copy_from_slice(&tail[0][..length]);
                        self.pv_len[ply] = length + 1;
                    }
                    if alpha >= beta {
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

        // Update move-ordering histories at every node whose best move beat
        // alpha, not only on beta cutoffs (Stockfish update_all_stats), and
        // reward the move that caused a fail low when no move did.
        if best > original_alpha && best_move != Move::NONE {
            let cutoff = best >= beta;
            if best_move.is_quiet() {
                if cutoff {
                    self.reward_quiet(pos, best_move, depth, ply, &quiets[..quiet_count]);
                } else {
                    self.update_quiet_histories(pos, best_move, depth, ply, &quiets[..quiet_count]);
                }
                self.reward_capture(pos, None, depth, &captures[..capture_count]);
            } else {
                self.reward_capture(pos, Some(best_move), depth, &captures[..capture_count]);
            }
        } else if excluded == Move::NONE && !root {
            self.reward_prior_fail_low(pos, depth, ply);
        }
        if best_move == Move::NONE && excluded != Move::NONE {
            best = alpha;
        }
        let stored = score_to_tt(best, ply);
        let bound = if best <= original_alpha {
            UPPER
        } else if best >= beta {
            LOWER
        } else {
            EXACT
        };
        // An excluded-move probe looks only at alternatives; it must not
        // replace the table entry for the full position.
        if excluded == Move::NONE {
            // A move that failed low was not shown to be good; do not let it
            // displace a move the table already trusts.
            let table_move = if bound == UPPER { Move::NONE } else { best_move };
            let eval = if in_check { 0 } else { raw_eval };
            self.tt.store(pos.hash, table_move, stored, eval, depth, bound, tt_pv);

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
                self.update_corrections(correction_indices, target, weight);
            }
        }
        best
    }

    /// Reduction in plies for a late quiet move. The base grows with depth
    /// and move count; good combined quiet history, killers and a singular
    /// quiet table move reduce it, while cut nodes and non-improving
    /// positions increase it.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn late_move_reduction(
        &self,
        depth: i32,
        count: i32,
        pv_node: bool,
        cut_node: bool,
        improving: bool,
        quiet_history: i32,
        killer: bool,
        singular_quiet: bool,
    ) -> i32 {
        let mut reduction = self.reductions[depth.min(63) as usize * 64 + count.min(63) as usize];
        reduction -= pv_node as i32;
        reduction += !improving as i32;
        // quiet_score weighs many history terms, each bounded by HISTORY_MAX.
        reduction -= (quiet_history / (HISTORY_MAX * 4)).clamp(-2, 2);
        reduction -= killer as i32;
        reduction -= singular_quiet as i32;
        reduction += cut_node as i32;
        reduction.clamp(0, depth - 2)
    }

    /// ProbCut: search captures and queen promotions with a null window
    /// above beta, first in quiescence and then four plies shorter than
    /// this node. A probe that holds returns a score mapped back into the
    /// node's window; anything else is left to the normal search.
    #[allow(clippy::too_many_arguments)]
    fn probcut(
        &mut self,
        pos: &mut Position,
        depth: i32,
        beta: i32,
        ply: usize,
        entry: Option<Entry>,
        raw_eval: i32,
        static_eval: i32,
        improving: bool,
        cut_node: bool,
    ) -> Option<i32> {
        let margin = PROBCUT_MARGIN - PROBCUT_IMPROVING * improving as i32;
        if beta.abs() >= MATE_BOUND - margin {
            return None;
        }
        let threshold = beta + margin;
        // A recent table result below the threshold says the probe will
        // not cut.
        if let Some(entry) = entry {
            if entry.depth as i32 >= depth - 3
                && score_from_tt(entry.score as i32, ply, pos.halfmove as usize) < threshold
            {
                return None;
            }
        }
        let probe_depth = depth - PROBCUT_REDUCTION;
        let mut list = MoveList::new();
        generate(pos, &mut list, true);
        if list.is_empty() {
            return None;
        }
        let mut scores = [0i32; 256];
        let tt_move = entry.map_or(Move::NONE, |e| e.best);
        score_captures(pos, &list, &mut scores, tt_move, &self.capture_history);
        // A probe should be able to gain the margin over the static
        // evaluation by material alone.
        let see_margin = threshold - static_eval;
        let seed = self.tie_seed;
        for i in 0..list.len() {
            let m = pick_next_maybe(list.as_mut_slice(), &mut scores, i, seed, ply);
            // SEE does not model promotions; probe them like captures.
            if m.promotion().is_none() && !pos.see_at_least(m, see_margin) {
                continue;
            }
            let side = pos.side;
            let moved = pos.board[m.from()] as usize;
            if let Some(hash) = pos.child_hash(m) {
                self.tt.prefetch(hash);
            }
            pos.make(m);
            self.played[ply] = (side * 6 + moved) * 64 + m.to();
            let mut value = -self.quiesce_in(pos, -threshold, -threshold + 1, ply + 1, None);
            if self.aborted {
                pos.unmake(m);
                return None;
            }
            if value >= threshold && probe_depth > 0 {
                value = -self.negamax(pos, probe_depth, -threshold, -threshold + 1, ply + 1, true, !cut_node);
            }
            pos.unmake(m);
            if self.aborted {
                return None;
            }
            if value >= threshold && value < MATE_BOUND {
                let score = value - margin;
                self.tt.store(pos.hash, m, score, raw_eval, probe_depth + 1, LOWER, false);
                return Some(score);
            }
        }
        None
    }

    /// Plays out captures until the position is quiet, so the evaluation is
    /// never taken in the middle of an exchange. In check every legal evasion
    /// is searched and there is no standing pat.
    #[cfg(test)]
    #[inline(always)]
    fn quiesce(&mut self, pos: &mut Position, alpha: i32, beta: i32, ply: usize) -> i32 {
        self.quiesce_in(pos, alpha, beta, ply, None)
    }

    fn quiesce_in(
        &mut self,
        pos: &mut Position,
        mut alpha: i32,
        mut beta: i32,
        ply: usize,
        known_in_check: Option<bool>,
    ) -> i32 {
        self.nodes += 1;
        if self.nodes >= self.node_limit || self.nodes & 1023 == 0 {
            self.check_limits();
        }
        if self.aborted {
            return 0;
        }
        if ply >= MAX_PLY - 1 {
            return evaluate(pos);
        }
        if let Some(score) = Self::terminal_score(pos, ply) {
            return score;
        }
        alpha = alpha.max(-MATE + ply as i32);
        beta = beta.min(MATE - ply as i32 - 1);
        if alpha >= beta {
            return alpha;
        }

        let pv_node = beta - alpha > 1;
        let entry = self.tt.probe(pos.hash);
        let tt_move = entry.map_or(Move::NONE, |e| e.best);
        if let Some(entry) = entry {
            // Every entry was searched at least as deep as a quiescence node.
            let score = score_from_tt(entry.score as i32, ply, pos.halfmove as usize);
            if !pv_node
                && (entry.bound() == EXACT
                    || (entry.bound() == LOWER && score >= beta)
                    || (entry.bound() == UPPER && score <= alpha))
            {
                return score;
            }
        }
        let in_check = known_in_check.unwrap_or_else(|| pos.in_check());
        let pawn_key = Self::pawn_key(pos);

        // In check there is no "standing pat": every evasion must be tried.
        let correction_indices = if in_check {
            None
        } else {
            let indices = self.correction_indices(pos, pawn_key);
            self.prefetch_corrections(indices);
            Some(indices)
        };
        let raw_eval = if in_check {
            0
        } else {
            match entry {
                Some(entry) => entry.eval as i32,
                None => evaluate(pos),
            }
        };
        let mut best = -MATE + ply as i32;
        let mut stand_pat = 0;
        if let Some(correction_indices) = correction_indices {
            stand_pat = self.corrected(raw_eval, correction_indices);
            best = stand_pat;
            if let Some(entry) = entry {
                let score = score_from_tt(entry.score as i32, ply, pos.halfmove as usize);
                if score.abs() < MATE_BOUND {
                    let fits = match entry.bound() {
                        LOWER => score > best,
                        UPPER => score < best,
                        _ => true,
                    };
                    if fits {
                        best = score;
                    }
                }
            }
            if best >= beta {
                let stored = score_to_tt(best, ply);
                self.tt.store(pos.hash, Move::NONE, stored, raw_eval, 0, LOWER, false);
                return best;
            }
            alpha = alpha.max(best);
            // No single capture and promotion can bridge this gap.
            let max_gain = SEE_VALUE[QUEEN] + SEE_VALUE[QUEEN] - SEE_VALUE[PAWN] + QS_DELTA_MARGIN;
            if pos.phase > QS_DELTA_MIN_PHASE && stand_pat + max_gain < alpha {
                return best;
            }
        }

        self.moves[ply].clear();
        generate(pos, &mut self.moves[ply], !in_check);
        let list_len = self.moves[ply].len();
        if !in_check && list_len == 0 && Self::stalemate(pos) {
            return 0;
        }
        if in_check {
            let counter = if ply == 0 { Move::NONE } else { counter_move(self.played[ply - 1], &self.counters) };
            let bases = QuietBases::new(pos, ply, pawn_key, &self.played);
            score_moves(
                pos,
                &self.moves[ply],
                &mut self.scores[ply],
                tt_move,
                ply,
                self.killers[ply],
                counter,
                bases,
                &self.history,
                &self.piece_history,
                &self.pawn_history,
                &self.capture_history,
                &self.continuation,
                Move::NONE,
            );
        } else {
            score_captures(pos, &self.moves[ply], &mut self.scores[ply], tt_move, &self.capture_history);
        }
        let see_threshold = -(pos.phase.clamp(0, 24) * QS_SEE_SLACK_PER_PHASE).min(QS_SEE_SLACK_MAX);
        let delta_enabled = !in_check && pos.phase > QS_DELTA_MIN_PHASE;
        let previous_to = (ply > 0 && self.played[ply - 1] != NO_COUNTER).then(|| self.played[ply - 1] % 64);
        let mut best_move = Move::NONE;
        let mut tried = 0;
        let prune_quiet = delta_enabled && best > -MATE_BOUND && alpha.abs() < MATE_BOUND;
        let seed = self.tie_seed;
        for i in 0..list_len {
            let m = pick_next_maybe(self.moves[ply].as_mut_slice(), &mut self.scores[ply], i, seed, ply);
            if !in_check {
                tried += 1;
                // A capture that cannot raise alpha even with its victim and
                // a promotion bonus, or that loses material by SEE, is skipped.
                let gain = Self::capture_gain(pos, m);
                let recapture = previous_to == Some(m.to());
                if delta_enabled && !recapture && stand_pat + QS_DELTA_MARGIN + gain <= alpha {
                    continue;
                }
                if prune_quiet
                    && !recapture
                    && m.promotion().is_none()
                    && tried > QS_MOVE_COUNT
                    && !pos.gives_check(m)
                {
                    continue;
                }
                if !is_winning_capture_score(self.scores[ply][i])
                    && !pos.see_at_least(m, see_threshold)
                {
                    continue;
                }
            }
            let side = pos.side;
            let moved = pos.board[m.from()] as usize;
            if let Some(hash) = pos.child_hash(m) {
                self.tt.prefetch(hash);
            }
            pos.make(m);
            self.played[ply] = (side * 6 + moved) * 64 + m.to();
            self.played_move[ply] = m;
            let score = -self.quiesce_in(pos, -beta, -alpha, ply + 1, None);
            pos.unmake(m);
            if self.aborted {
                return 0;
            }
            if score > best {
                best = score;
                if score > alpha {
                    alpha = score;
                    best_move = m;
                    if alpha >= beta {
                        break;
                    }
                }
            }
        }
        let bound = if best >= beta { LOWER } else { UPPER };
        let stored = score_to_tt(best, ply);
        let eval = if in_check { 0 } else { raw_eval };
        self.tt.store(pos.hash, best_move, stored, eval, 0, bound, false);
        best
    }

    /// Material a capture (or queen promotion in the capture list) can gain
    /// at most, in centipawns, before any recapture.
    #[inline]
    fn capture_gain(pos: &Position, m: Move) -> i32 {
        let victim = if m.kind() == Move::EN_PASSANT { PAWN } else { pos.board[m.to()] as usize };
        let mut gain = SEE_VALUE[victim];
        if let Some(promoted) = m.promotion() {
            gain += SEE_VALUE[promoted] - SEE_VALUE[PAWN];
        }
        gain
    }

    /// Stalemate test for quiet nodes with no capture and only king and pawns
    /// left: the cheap cases where standing pat is not sound.
    fn stalemate(pos: &Position) -> bool {
        if pos.has_pieces(pos.side) {
            return false;
        }
        let pawns = pos.pieces[PAWN] & pos.colours[pos.side];
        let push = if pos.side == WHITE { pawns << 8 } else { pawns >> 8 };
        if push & !pos.occupied() != 0 {
            return false;
        }
        let mut moves = MoveList::new();
        generate(pos, &mut moves, false);
        moves.is_empty()
    }

    /// A quiet move caused a cutoff: remember it, and mark down the quiet
    /// moves that were tried before it and did not.
    fn reward_quiet(&mut self, pos: &Position, m: Move, depth: i32, ply: usize, failed: &[Move]) {
        if self.killers[ply][0] != m {
            self.killers[ply][1] = self.killers[ply][0];
            self.killers[ply][0] = m;
        }
        if let Some(index) = ply.checked_sub(1).map(|p| self.played[p]).filter(|&i| i != NO_COUNTER) {
            self.counters[index / 64][index % 64] = m;
        }
        self.update_quiet_histories(pos, m, depth, ply, failed);
    }

    /// Reward the best quiet move and penalise the other quiet moves tried.
    fn update_quiet_histories(&mut self, pos: &Position, m: Move, depth: i32, ply: usize, failed: &[Move]) {
        let side = pos.side;
        let bonus = Self::history_bonus(depth);
        let pawn_key = Self::pawn_key(pos);
        let update = |this: &mut Self, m: Move, bonus: i32| {
            let piece = pos.board[m.from()] as usize;
            let slots = this.continuation_slots(pos, m, ply);
            gravity16(&mut this.history[Self::history_index(side, m)], bonus);
            gravity16(&mut this.piece_history[Self::piece_history_index(side, piece, m.to())], bonus);
            gravity16(&mut this.pawn_history[Self::pawn_history_index(pawn_key, pos, m)], bonus);
            for (table, slot) in this.continuation.iter_mut().zip(slots) {
                if let Some(slot) = slot {
                    gravity16(&mut table[slot], bonus);
                }
            }
        };
        update(self, m, bonus);
        for &other in failed {
            if other != m {
                update(self, other, -bonus);
            }
        }
    }

    /// A node failed to raise alpha: the quiet move played to reach it was
    /// probably good, so reward its histories as Stockfish does.
    fn reward_prior_fail_low(&mut self, pos: &Position, depth: i32, ply: usize) {
        if depth < 4 || ply == 0 || pos.last_move_was_capture() {
            return;
        }
        let index = self.played[ply - 1];
        if index == NO_COUNTER {
            return;
        }
        let m = self.played_move[ply - 1];
        if m == Move::NONE {
            return;
        }
        let side = index / (6 * 64);
        let piece = (index / 64) % 6;
        let to = index % 64;
        let bonus = (Self::history_bonus(depth) / 2).max(1);
        let pawn_key = Self::pawn_key(pos);
        gravity16(&mut self.history[Self::history_index(side, m)], bonus);
        gravity16(&mut self.piece_history[Self::piece_history_index(side, piece, to)], bonus);
        let pawn_slot = (pawn_key >> (64 - PAWN_HISTORY_BITS)) as usize * PIECE_TO + index;
        gravity16(&mut self.pawn_history[pawn_slot], bonus);
        let slots = continuation_slots_of(&self.played, ply - 1, index);
        for (table, slot) in self.continuation.iter_mut().zip(slots) {
            if let Some(slot) = slot {
                gravity16(&mut table[slot], bonus);
            }
        }
    }

    /// A node failed high: reward the capture that did it (if any), and mark
    /// down the captures that were tried before it and did not.
    fn reward_capture(&mut self, pos: &Position, best: Option<Move>, depth: i32, failed: &[Move]) {
        let side = pos.side;
        let bonus = Self::history_bonus(depth);
        if let Some(m) = best {
            let index = Self::capture_history_index(side, pos, m);
            gravity16(&mut self.capture_history[index], bonus);
        }
        for &other in failed {
            if Some(other) == best {
                continue;
            }
            let index = Self::capture_history_index(side, pos, other);
            gravity16(&mut self.capture_history[index], -bonus);
        }
    }

    /// Large enough that a few cutoffs move a score a long way.
    #[inline]
    fn history_bonus(depth: i32) -> i32 {
        (32 * depth * depth).min(2400)
    }
}

/// Records this ply's static evaluation and returns whether the side to move
/// has improved since its last evaluation out of check. A node in check
/// carries the last evaluation of the same side forward, so a later comparison
/// looks past any run of checks, not only one.
#[inline]
fn record_eval(evals: &mut [i32; MAX_PLY], ply: usize, eval: i32, in_check: bool) -> bool {
    if in_check {
        evals[ply] = if ply >= 2 { evals[ply - 2] } else { NO_EVAL };
        return false;
    }
    evals[ply] = eval;
    ply >= 2 && evals[ply - 2] != NO_EVAL && eval > evals[ply - 2]
}

/// The counter move of the move that led to this position.
#[inline]
fn counter_move(index: usize, counters: &[[Move; 64]; 12]) -> Move {
    if index == NO_COUNTER {
        Move::NONE
    } else {
        counters[index / 64][index % 64]
    }
}

/// The node-constant parts of quiet move scoring.
#[derive(Clone, Copy)]
struct QuietBases {
    side: usize,
    side_base: usize,
    pawn_base: usize,
    continuation_bases: [usize; CONTINUATION_PLIES],
}

const NO_CONTINUATION: usize = usize::MAX;

impl QuietBases {
    #[inline]
    fn new(pos: &Position, ply: usize, pawn_key: u64, played: &[usize; MAX_PLY]) -> QuietBases {
        let side = pos.side;
        let side_base = side * 6 * 64;
        let mut continuation_bases = [NO_CONTINUATION; CONTINUATION_PLIES];
        // Plies 1, 2, 4, 6, stopping at the root or a null move.
        if ply >= 1 && played[ply - 1] != NO_COUNTER {
            continuation_bases[0] = played[ply - 1] * PIECE_TO + side_base;
            if ply >= 2 && played[ply - 2] != NO_COUNTER {
                continuation_bases[1] = played[ply - 2] * PIECE_TO + side_base;
                if ply >= 4 && played[ply - 3] != NO_COUNTER && played[ply - 4] != NO_COUNTER {
                    continuation_bases[2] = played[ply - 4] * PIECE_TO + side_base;
                    if ply >= 6 && played[ply - 5] != NO_COUNTER && played[ply - 6] != NO_COUNTER {
                        continuation_bases[3] = played[ply - 6] * PIECE_TO + side_base;
                    }
                }
            }
        }
        QuietBases {
            side,
            side_base,
            pawn_base: (pawn_key >> (64 - PAWN_HISTORY_BITS)) as usize * PIECE_TO + side_base,
            continuation_bases,
        }
    }
}

struct QuietScorer<'a> {
    bases: QuietBases,
    history: &'a [i16],
    piece_history: &'a [i16],
    pawn_history: &'a [i16],
    continuation: &'a [Vec<i16>; CONTINUATION_PLIES],
}

impl<'a> QuietScorer<'a> {
    #[inline]
    fn with_bases(
        bases: QuietBases,
        history: &'a [i16],
        piece_history: &'a [i16],
        pawn_history: &'a [i16],
        continuation: &'a [Vec<i16>; CONTINUATION_PLIES],
    ) -> QuietScorer<'a> {
        QuietScorer { bases, history, piece_history, pawn_history, continuation }
    }

    /// History, piece-to, pawn-structure and continuation history together.
    #[inline(always)]
    #[allow(unsafe_code)]
    fn score(&self, pos: &Position, m: Move) -> i32 {
        let side = self.bases.side;
        let piece = pos.board[m.from()] as usize;
        let to = m.to();
        debug_assert!(side < 2 && piece < 6 && to < 64);
        let piece_to = piece * 64 + to;
        // SAFETY: a legal move starts on a piece square, and every history
        // table has one entry for each (side, piece, square) combination.
        let history_index = (side * 64 + m.from()) * 64 + to;
        let piece_index = self.bases.side_base + piece_to;
        let pawn_index = self.bases.pawn_base + piece_to;
        debug_assert!(history_index < self.history.len() && piece_index < self.piece_history.len());
        debug_assert!(pawn_index < self.pawn_history.len());
        let mut score = 2 * unsafe { *self.history.get_unchecked(history_index) } as i32
            + unsafe { *self.piece_history.get_unchecked(piece_index) } as i32
            + 2 * unsafe { *self.pawn_history.get_unchecked(pawn_index) } as i32;
        let base = self.bases.continuation_bases[0];
        if base != NO_CONTINUATION {
            let index = base + piece_to;
            debug_assert!(index < PIECE_TO * PIECE_TO);
            score += 2 * unsafe { *self.continuation[0].get_unchecked(index) } as i32;
            let base = self.bases.continuation_bases[1];
            if base != NO_CONTINUATION {
                let index = base + piece_to;
                debug_assert!(index < PIECE_TO * PIECE_TO);
                score += unsafe { *self.continuation[1].get_unchecked(index) } as i32;
                let base = self.bases.continuation_bases[2];
                if base != NO_CONTINUATION {
                    let index = base + piece_to;
                    debug_assert!(index < PIECE_TO * PIECE_TO);
                    score += unsafe { *self.continuation[2].get_unchecked(index) } as i32;
                    let base = self.bases.continuation_bases[3];
                    if base != NO_CONTINUATION {
                        let index = base + piece_to;
                        debug_assert!(index < PIECE_TO * PIECE_TO);
                        score += unsafe { *self.continuation[3].get_unchecked(index) } as i32;
                    }
                }
            }
        }
        score
    }
}

/// History, piece-to, pawn-structure and continuation history together: the
/// order of quiet moves.
#[cfg(test)]
#[inline]
#[allow(clippy::too_many_arguments)]
fn quiet_score(
    pos: &Position,
    m: Move,
    ply: usize,
    history: &[i16],
    piece_history: &[i16],
    pawn_history: &[i16],
    pawn_key: u64,
    continuation: &[Vec<i16>; CONTINUATION_PLIES],
    played: &[usize; MAX_PLY],
) -> i32 {
    let bases = QuietBases::new(pos, ply, pawn_key, played);
    QuietScorer::with_bases(bases, history, piece_history, pawn_history, continuation).score(pos, m)
}

/// The continuation slots at plies `CONTINUATION_BACKS`; a null move or the
/// root stops the chain.
#[inline]
fn continuation_slots_of(
    played: &[usize; MAX_PLY],
    ply: usize,
    piece_to: usize,
) -> [Option<usize>; CONTINUATION_PLIES] {
    let mut valid_back = 0;
    for back in 1..=CONTINUATION_BACKS[CONTINUATION_PLIES - 1] {
        if back > ply || played[ply - back] == NO_COUNTER {
            break;
        }
        valid_back = back;
    }
    let mut slots = [None; CONTINUATION_PLIES];
    for (i, &back) in CONTINUATION_BACKS.iter().enumerate() {
        if back > valid_back {
            break;
        }
        slots[i] = Some(played[ply - back] * PIECE_TO + piece_to);
    }
    slots
}

/// Ordering: the table move (and the root best move first), then captures
/// that do not lose material by most valuable victim, least valuable attacker
/// and capture history, the killer moves of this ply, the usual reply to the
/// opponent's last move, quiet moves by how often they have caused cutoffs
/// (alone and after the last two moves played), and last the losing captures.
#[allow(clippy::too_many_arguments)]
#[allow(unsafe_code)]
fn score_moves(
    pos: &Position,
    list: &MoveList,
    scores: &mut [i32; 256],
    tt_move: Move,
    ply: usize,
    killers: [Move; 2],
    counter: Move,
    bases: QuietBases,
    history: &[i16],
    piece_history: &[i16],
    pawn_history: &[i16],
    capture_history: &[i16],
    continuation: &[Vec<i16>; CONTINUATION_PLIES],
    root_best: Move,
) {
    let quiet = QuietScorer::with_bases(bases, history, piece_history, pawn_history, continuation);
    let root_best = if ply == 0 { root_best } else { Move::NONE };
    for (slot, &m) in scores.iter_mut().zip(list.as_slice()) {
        let kind = m.kind();
        *slot = if m == root_best {
            TT_MOVE_SCORE + 1
        } else if m == tt_move {
            TT_MOVE_SCORE
        } else if kind >= Move::CAPTURE {
            capture_score(pos, m, kind, capture_history)
        } else if m == killers[0] {
            KILLER_SCORE + 1
        } else if m == killers[1] {
            KILLER_SCORE
        } else if m == counter {
            KILLER_SCORE - 1
        } else {
            quiet.score(pos, m)
        };
    }
}

/// Scores a capture-like move for ordering: material gain and capture
/// history above or below the winning-capture range by SEE.
#[inline(always)]
#[allow(unsafe_code)]
fn capture_score(pos: &Position, m: Move, kind: u16, capture_history: &[i16]) -> i32 {
    let from = m.from();
    let to = m.to();
    let piece = pos.board[from] as usize;
    let target = pos.board[to] as usize;
    // An en passant victim is not on the target square.
    let captured = if kind == Move::EN_PASSANT { PAWN } else { target };
    let victim = if captured == EMPTY as usize { 0 } else { captured as i32 + 1 };
    let gain = victim * 8 - piece as i32 + if m.promotion() == Some(QUEEN) { 64 } else { 0 };
    debug_assert!(pos.side < 2 && piece < 6 && to < 64);
    let capture_index = ((pos.side * 6 + piece) * 64 + to) * 6 + target % 6;
    // SAFETY: legal moves start on a piece square; the table has one entry
    // for every (side, piece, target, victim type).
    debug_assert!(capture_index < capture_history.len());
    let history = unsafe { *capture_history.get_unchecked(capture_index) } as i32;
    let score = gain * 1024 + history / 16;
    let capture = kind == Move::CAPTURE || kind == Move::EN_PASSANT;
    if !capture || pos.see_capture_wins(from, to, kind == Move::EN_PASSANT) {
        score + CAPTURE_SCORE
    } else {
        score - CAPTURE_SCORE
    }
}

/// Scores a list of captures and queen promotions (no quiets) for ordering.
#[inline]
fn score_captures(pos: &Position, list: &MoveList, scores: &mut [i32; 256], tt_move: Move, capture_history: &[i16]) {
    for (slot, &m) in scores.iter_mut().zip(list.as_slice()) {
        *slot = if m == tt_move { TT_MOVE_SCORE } else { capture_score(pos, m, m.kind(), capture_history) };
    }
}

/// History gravity: move `h` towards the bonus, more slowly near the limit.
/// The update shrinks as the value nears its limit, so scores stay bounded
/// and recent results count most.
#[inline]
fn gravity_value(h: i32, bonus: i32) -> i32 {
    let bonus = bonus.clamp(-HISTORY_MAX, HISTORY_MAX);
    (h + bonus - h * bonus.abs() / HISTORY_MAX).clamp(-HISTORY_MAX, HISTORY_MAX)
}

#[inline]
fn gravity16(h: &mut i16, bonus: i32) {
    *h = gravity_value(*h as i32, bonus) as i16;
}

/// Linearly interpolate with clamping, as Stockfish's helper does.
#[inline]
fn interpolate(x: f64, x0: f64, x1: f64, y0: f64, y1: f64) -> f64 {
    if x <= x0 {
        y0
    } else if x >= x1 {
        y1
    } else {
        y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    }
}

/// Time reduction from the number of iterations since the best move last
/// changed (Stockfish 19's table and clamps).
#[inline]
fn time_reduction_for(span: i32) -> f64 {
    interpolate(span as f64, 4.96, 18.79, 0.639, 1.712).clamp(0.629, 1.544)
}

/// Multiplier for the soft time limit and the time reduction to carry to the
/// next move, following Stockfish 19's falling evaluation, best-move
/// stability, change count, smoothing and effort-share terms.
#[allow(clippy::too_many_arguments)]
fn soft_time_scale(
    previous_time_reduction: f64,
    iterations_since_change: i32,
    total_best_changes: f64,
    score: i32,
    previous_score: i32,
    old_score: i32,
    best_node_share: f64,
) -> (f64, f64) {
    let time_reduction = time_reduction_for(iterations_since_change);
    let reduction = (1.468 + previous_time_reduction) / (2.284 * time_reduction);
    let falling = (11.48
        + 2.30 * (previous_score - score) as f64
        + 1.1 * (old_score - score) as f64)
        / 100.0;
    let falling = falling.clamp(0.576, 1.728);
    let instability = 1.077 + 2.229 * total_best_changes;
    let node_share = 1.0 + (0.5 - best_node_share).max(0.0);
    (falling * reduction * instability * node_share, time_reduction)
}

/// Mate scores are stored relative to the node, not the root.
#[inline]
fn score_to_tt(score: i32, ply: usize) -> i32 {
    if score >= MATE_BOUND {
        score + ply as i32
    } else if score <= -MATE_BOUND {
        score - ply as i32
    } else {
        score
    }
}

/// Mate scores from the table, adjusted to the root and downgraded when they
/// cannot be reached before the fifty-move draw.
#[inline]
fn score_from_tt(score: i32, ply: usize, halfmove: usize) -> i32 {
    let remaining = 100 - halfmove.min(100) as i32;
    if score >= MATE_BOUND {
        if MATE - score > remaining {
            MATE_BOUND - 1
        } else {
            score - ply as i32
        }
    } else if score <= -MATE_BOUND {
        if MATE + score > remaining {
            -MATE_BOUND + 1
        } else {
            score + ply as i32
        }
    } else {
        score
    }
}

/// True when score_moves marked this capture as winning by SEE (the
/// CAPTURE_SCORE offset added on top of the MVV-LVA and history score).
#[inline]
fn is_winning_capture_score(score: i32) -> bool {
    (CAPTURE_SCORE..2 * CAPTURE_SCORE).contains(&score)
}

/// Selection sort step: bring the best remaining move to position `i`.
#[inline]
#[allow(unsafe_code)]
fn pick_next(moves: &mut [Move], scores: &mut [i32; 256], i: usize) -> Move {
    let len = moves.len();
    debug_assert!(len <= 256 && i < len);
    let mut best = i;
    // SAFETY: `i < len <= 256`, so the remaining slices and pointers are in
    // bounds and the move list has at least `len` entries.
    let mut best_score = unsafe { *scores.as_ptr().add(i) };
    let rest = unsafe { std::slice::from_raw_parts(scores.as_ptr().add(i + 1), len - i - 1) };
    for (offset, &score) in rest.iter().enumerate() {
        if score > best_score {
            best = i + 1 + offset;
            best_score = score;
        }
    }
    if best != i {
        unsafe {
            let moves_ptr = moves.as_mut_ptr();
            let scores_ptr = scores.as_mut_ptr();
            std::ptr::swap(moves_ptr.add(i), moves_ptr.add(best));
            std::ptr::swap(scores_ptr.add(i), scores_ptr.add(best));
        }
    }
    unsafe { *moves.as_ptr().add(i) }
}

/// A deterministic tie-break key for helper move ordering, varied by thread.
#[inline]
fn tie_key(m: Move, seed: u64, ply: usize) -> u64 {
    let x = (m.0 as u64)
        .wrapping_add(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15))
        .wrapping_add((ply as u64).wrapping_mul(0xd1b5_4a32_d192_ed03));
    let x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^ (x >> 27)
}

/// Selection sort step that breaks equal scores with a thread seed.
#[inline]
fn pick_next_seeded(moves: &mut [Move], scores: &mut [i32; 256], i: usize, seed: u64, ply: usize) -> Move {
    let len = moves.len();
    let mut best = i;
    let mut best_score = scores[i];
    let mut best_tie = tie_key(moves[i], seed, ply);
    for (offset, &score) in scores[i + 1..len].iter().enumerate() {
        let j = i + 1 + offset;
        if score > best_score {
            best = j;
            best_score = score;
            best_tie = tie_key(moves[j], seed, ply);
        } else if score == best_score {
            let tie = tie_key(moves[j], seed, ply);
            if tie > best_tie {
                best = j;
                best_tie = tie;
            }
        }
    }
    if best != i {
        moves.swap(i, best);
        scores.swap(i, best);
    }
    moves[i]
}

#[inline]
fn pick_next_maybe(moves: &mut [Move], scores: &mut [i32; 256], i: usize, seed: u64, ply: usize) -> Move {
    if seed == 0 {
        pick_next(moves, scores, i)
    } else {
        pick_next_seeded(moves, scores, i, seed, ply)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::movegen::legal_moves;
    use crate::notation::find_move;
    use crate::tablebase::{RawMove, Wdl, TB_WIN_SCORE};

    fn quiesce(fen: &str) -> i32 {
        let mut pos = Position::from_fen(fen).expect("a valid FEN");
        Searcher::new(1).quiesce(&mut pos, -MATE, MATE, 1)
    }

    #[test]
    fn quiescence_scores_checkmate_and_draws_by_the_rules() {
        assert_eq!(quiesce("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1"), -MATE + 1);
        assert_eq!(quiesce("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1"), 0);
        assert_eq!(quiesce("4k3/8/8/8/8/8/8/4K3 w - - 0 1"), 0);
        assert_eq!(quiesce("8/8/8/4k3/8/8/8/KR6 w - - 100 80"), 0);
        // Checkmate on the hundredth half-move still wins.
        assert_eq!(quiesce("7k/6Q1/6K1/8/8/8/8/8 b - - 100 80"), -MATE + 1);

        let mut pos = Position::start();
        for text in "g1f3 g8f6 f3g1 f6g8 g1f3 g8f6 f3g1 f6g8".split_whitespace() {
            let m = crate::notation::find_move(&pos, text).expect("a legal move");
            pos.make(m);
        }
        assert_eq!(Searcher::new(1).quiesce(&mut pos, -MATE, MATE, 1), 0);
    }

    #[test]
    fn winning_capture_score_distinguishes_see_buckets() {
        assert!(is_winning_capture_score(CAPTURE_SCORE));
        assert!(is_winning_capture_score(CAPTURE_SCORE + 100_000));
        assert!(!is_winning_capture_score(CAPTURE_SCORE - 1));
        assert!(!is_winning_capture_score(-CAPTURE_SCORE + 100_000));
        assert!(!is_winning_capture_score(TT_MOVE_SCORE));
        assert!(!is_winning_capture_score(KILLER_SCORE));
    }

    #[test]
    fn pick_next_moves_the_best_remaining_move_into_place() {
        let moves = [Move::new(0, 1, 0), Move::new(0, 2, 0), Move::new(0, 3, 0)];
        let mut list = moves;
        let mut scores = [0i32; 256];
        scores[0] = 5;
        scores[1] = 9;
        scores[2] = 9;
        assert_eq!(pick_next(&mut list, &mut scores, 0), moves[1]);
        assert_eq!(pick_next(&mut list, &mut scores, 1), moves[2]);
        assert_eq!(pick_next(&mut list, &mut scores, 2), moves[0]);
    }

    #[test]
    fn gravity_keeps_scores_bounded() {
        let mut h: i16 = 0;
        for _ in 0..100 {
            gravity16(&mut h, 2400);
            assert!(h.abs() <= HISTORY_MAX as i16);
        }
        assert_eq!(h, HISTORY_MAX as i16);
        for _ in 0..100 {
            gravity16(&mut h, -2400);
            assert!(h.abs() <= HISTORY_MAX as i16);
        }
        assert!(h < -(HISTORY_MAX as i16) / 2);
        gravity16(&mut h, HISTORY_MAX * 4);
        assert_eq!(h, HISTORY_MAX as i16);
        gravity16(&mut h, -HISTORY_MAX * 4);
        assert_eq!(h, -(HISTORY_MAX as i16));
    }

    #[test]
    fn correction_history_tracks_pawn_minor_and_nonpawn_placement() {
        let pos = Position::from_fen("r3k3/8/8/8/8/8/4P3/4K1N1 w - - 0 1").unwrap();
        let black = Position::from_fen("r3k3/8/8/8/8/8/4P3/4K1N1 b - - 0 1").unwrap();
        let knight = Position::from_fen("r3k3/8/8/8/8/8/4P3/4K2N w - - 0 1").unwrap();
        let pawn = Position::from_fen("r3k3/8/8/8/8/4P3/8/4K1N1 w - - 0 1").unwrap();
        let mut searcher = Searcher::new(1);
        let key = Searcher::pawn_key(&pos);
        let idx = searcher.correction_indices(&pos, key);
        let idx_knight = searcher.correction_indices(&knight, key);
        let idx_pawn = searcher.correction_indices(&pawn, Searcher::pawn_key(&pawn));
        let idx_black = searcher.correction_indices(&black, key);
        assert_eq!(idx.pawn, idx_knight.pawn);
        assert_ne!(idx.minor, idx_knight.minor);
        assert_ne!(idx.nonpawn[0], idx_knight.nonpawn[0]);
        assert_eq!(idx.nonpawn[1], idx_knight.nonpawn[1]);
        assert_ne!(idx.pawn, idx_pawn.pawn);
        assert_ne!(idx.pawn, idx_black.pawn);
        assert_ne!(idx.minor, idx_black.minor);
        assert_ne!(idx.nonpawn[0], idx_black.nonpawn[0]);

        let values = [10, 20, 30, 40];
        searcher.correction[idx.pawn] = values[0] * CORRECTION_GRAIN;
        searcher.minor_correction[idx.minor] = values[1] * CORRECTION_GRAIN;
        searcher.nonpawn_correction[0][idx.nonpawn[0]] = values[2] * CORRECTION_GRAIN;
        searcher.nonpawn_correction[1][idx.nonpawn[1]] = values[3] * CORRECTION_GRAIN;
        let expected = 100
            + (CORRECTION_PAWN_WEIGHT * values[0]
                + CORRECTION_MINOR_WEIGHT * values[1]
                + CORRECTION_NONPAWN_WEIGHT * (values[2] + values[3]))
                / CORRECTION_WEIGHT_SUM;
        assert_eq!(searcher.corrected(100, idx), expected);

        searcher.update_corrections(idx, 64 * CORRECTION_GRAIN, 16);
        assert!(searcher.correction[idx.pawn] > values[0] * CORRECTION_GRAIN);
        assert!(searcher.minor_correction[idx.minor] > values[1] * CORRECTION_GRAIN);
        assert!(searcher.nonpawn_correction[0][idx.nonpawn[0]] > values[2] * CORRECTION_GRAIN);
        assert!(searcher.nonpawn_correction[1][idx.nonpawn[1]] > values[3] * CORRECTION_GRAIN);
        searcher.clear();
        assert_eq!(searcher.corrected(100, idx), 100);
    }

    #[test]
    fn fail_low_rewards_the_prior_quiet_move_but_not_a_capture() {
        let mut pos = Position::from_fen("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1").unwrap();
        let m = find_move(&pos, "e2e4").unwrap();
        pos.make(m);
        let mut searcher = Searcher::new(1);
        searcher.played[0] = WHITE * 6 * 64 + PAWN * 64 + m.to();
        searcher.played_move[0] = m;
        searcher.reward_prior_fail_low(&pos, 6, 1);
        assert!(searcher.history[Searcher::history_index(WHITE, m)] > 0);
        assert!(searcher.piece_history[Searcher::piece_history_index(WHITE, PAWN, m.to())] > 0);

        let mut cap_pos = Position::from_fen("4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1").unwrap();
        let capture = find_move(&cap_pos, "e4d5").unwrap();
        cap_pos.make(capture);
        let mut searcher = Searcher::new(1);
        searcher.played[0] = WHITE * 6 * 64 + PAWN * 64 + capture.to();
        searcher.played_move[0] = capture;
        searcher.reward_prior_fail_low(&cap_pos, 6, 1);
        assert_eq!(searcher.history[Searcher::history_index(WHITE, capture)], 0);
    }

    #[test]
    fn quiet_history_uses_side_piece_from_and_to() {
        let pos = Position::start();
        let m = Move::new(12, 28, Move::DOUBLE_PUSH);
        let mut searcher = Searcher::new(1);
        let pawn_key = Searcher::pawn_key(&pos);
        let score = |s: &Searcher| {
            quiet_score(
                &pos,
                m,
                0,
                &s.history,
                &s.piece_history,
                &s.pawn_history,
                pawn_key,
                &s.continuation,
                &s.played,
            )
        };
        let base = score(&searcher);
        let butterfly = Searcher::history_index(pos.side, m);
        let piece = Searcher::piece_history_index(pos.side, PAWN, m.to());
        let pawn = Searcher::pawn_history_index(pawn_key, &pos, m);
        searcher.history[butterfly] = 100;
        searcher.piece_history[piece] = 50;
        searcher.pawn_history[pawn] = 25;
        assert_eq!(score(&searcher), base + 2 * 100 + 50 + 2 * 25);
        assert_ne!(butterfly, Searcher::history_index(pos.side ^ 1, m));
        assert_ne!(piece, Searcher::piece_history_index(pos.side, KNIGHT, m.to()));
    }

    #[test]
    fn pawn_history_is_keyed_by_pawn_structure_and_updated_by_quiet_rewards() {
        let pos = Position::from_fen("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1").unwrap();
        let other = Position::from_fen("4k3/8/8/8/8/8/3P4/4K3 w - - 0 1").unwrap();
        let key = Searcher::pawn_key(&pos);
        assert_ne!(key, Searcher::pawn_key(&other));
        let good = find_move(&pos, "e2e3").unwrap();
        let bad = find_move(&pos, "e2e4").unwrap();
        let mut searcher = Searcher::new(1);
        let good_index = Searcher::pawn_history_index(key, &pos, good);
        let bad_index = Searcher::pawn_history_index(key, &pos, bad);
        assert_ne!(good_index, bad_index);
        assert_ne!(good_index, Searcher::pawn_history_index(Searcher::pawn_key(&other), &other, good));
        searcher.reward_quiet(&pos, good, 6, 0, &[bad]);
        assert!(searcher.pawn_history[good_index] > 0);
        assert!(searcher.pawn_history[bad_index] < 0);
        searcher.clear();
        assert!(searcher.pawn_history.iter().all(|&h| h == 0));
    }

    #[test]
    fn continuation_history_links_six_plies_and_stops_at_null() {
        let mut searcher = Searcher::new(1);
        let pos = Position::start();
        let m = Move::new(12, 28, Move::DOUBLE_PUSH);
        let piece_to = (pos.side * 6 + PAWN) * 64 + m.to();
        for back in 0..6 {
            searcher.played[back] = 500 + back;
        }
        let slots = searcher.continuation_slots(&pos, m, 6);
        for (i, back) in CONTINUATION_BACKS.iter().enumerate() {
            assert_eq!(slots[i], Some((506 - *back) * PIECE_TO + piece_to));
        }
        assert_eq!(searcher.continuation_slots(&pos, m, 1)[0], Some(500 * PIECE_TO + piece_to));
        assert!(searcher.continuation_slots(&pos, m, 1)[1..].iter().all(|s| s.is_none()));
        searcher.played[2] = NO_COUNTER;
        let slots = searcher.continuation_slots(&pos, m, 6);
        assert!(slots[..2].iter().all(|s| s.is_some()));
        assert!(slots[2..].iter().all(|s| s.is_none()));
    }

    #[test]
    fn quiet_reward_updates_all_continuation_tables() {
        let mut searcher = Searcher::new(1);
        let pos = Position::start();
        let m = Move::new(12, 28, Move::DOUBLE_PUSH);
        for back in 0..6 {
            searcher.played[back] = 100 + back;
        }
        let slots = searcher.continuation_slots(&pos, m, 6);
        searcher.reward_quiet(&pos, m, 6, 6, &[]);
        for (table, slot) in searcher.continuation.iter().zip(slots) {
            let slot = slot.expect("a continuation slot");
            assert!(table[slot] > 0);
        }
    }

    #[test]
    fn soft_time_scale_follows_stockfish_factors() {
        let base = soft_time_scale(1.0, 8, 0.0, 20, 20, 20, 0.5);
        // More changes, a falling score, or a recent best-move change spend more.
        assert!(soft_time_scale(1.0, 8, 1.0, 20, 20, 20, 0.5).0 > base.0);
        assert!(soft_time_scale(1.0, 8, 0.0, -60, 20, 20, 0.5).0 > base.0);
        assert!(soft_time_scale(1.0, 1, 0.0, 20, 20, 20, 0.5).0 > base.0);
        // A rising score or a best move using less than half the nodes stays
        // at the floor / gets a share bonus.
        assert!(soft_time_scale(1.0, 8, 0.0, 120, 20, 20, 0.5).0 <= base.0);
        assert!(soft_time_scale(1.0, 8, 0.0, 20, 20, 20, 0.1).0 > base.0);
        // Smoothing raises the scale when the previous reduction was high.
        assert!(soft_time_scale(1.3, 8, 0.0, 20, 20, 20, 0.5).0 > base.0);
        let (_, r) = base;
        assert!((0.629..=1.544).contains(&r));
        assert!(time_reduction_for(0) < time_reduction_for(12));
        assert_eq!(time_reduction_for(100), 1.544);
        assert_eq!(time_reduction_for(-5), 0.639);
        let low = soft_time_scale(1.0, 8, 0.0, -1000, 0, 0, 0.5).0;
        let high = soft_time_scale(1.0, 8, 0.0, 1000, 0, 0, 0.5).0;
        assert!(low > high);
        assert!(low.is_finite() && high.is_finite());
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
        let pawn_key = Searcher::pawn_key(&pos);
        let bases = QuietBases::new(&pos, 0, pawn_key, &searcher.played);
        score_moves(
            &pos,
            &list,
            &mut scores,
            Move::NONE,
            0,
            [Move::NONE; 2],
            Move::NONE,
            bases,
            &searcher.history,
            &searcher.piece_history,
            &searcher.pawn_history,
            &searcher.capture_history,
            &searcher.continuation,
            Move::NONE,
        );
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
        let pawn_key = Searcher::pawn_key(&pos);
        let bases = QuietBases::new(&pos, 1, pawn_key, &searcher.played);
        score_moves(
            &pos,
            &list,
            &mut scores,
            tt,
            1,
            searcher.killers[1],
            counter,
            bases,
            &searcher.history,
            &searcher.piece_history,
            &searcher.pawn_history,
            &searcher.capture_history,
            &searcher.continuation,
            Move::NONE,
        );
        assert_eq!(scores[list.as_slice().iter().position(|&m| m == tt).unwrap()], TT_MOVE_SCORE);
        score_moves(
            &pos,
            &list,
            &mut scores,
            Move::NONE,
            1,
            searcher.killers[1],
            counter,
            bases,
            &searcher.history,
            &searcher.piece_history,
            &searcher.pawn_history,
            &searcher.capture_history,
            &searcher.continuation,
            Move::NONE,
        );
        let score = |target: Move| scores[list.as_slice().iter().position(|&m| m == target).unwrap()];
        assert_eq!(score(killer), KILLER_SCORE + 1);
        assert_eq!(score(counter), KILLER_SCORE - 1);
        assert!(score(killer) > score(counter));
        assert!(score(counter) > score(quiets[0]));
    }

    #[test]
    fn mate_scores_round_trip_through_the_table() {
        assert_eq!(score_to_tt(MATE - 3, 2), MATE - 1);
        assert_eq!(score_from_tt(MATE - 1, 2, 0), MATE - 3);
        assert_eq!(score_to_tt(-MATE + 5, 4), -MATE + 1);
        assert_eq!(score_from_tt(-MATE + 1, 4, 0), -MATE + 5);
        for ply in 0..MAX_PLY {
            for score in [0, 300, -300, MATE_BOUND - 1, -MATE_BOUND + 1, MATE - 1, -MATE + 1] {
                assert_eq!(score_from_tt(score_to_tt(score, ply), ply, 0), score);
            }
        }
    }

    #[test]
    fn table_mate_scores_respect_the_fifty_move_counter() {
        // Stored scores are relative to the node; 100 - halfmove plies remain.
        assert_eq!(score_from_tt(MATE - 10, 3, 90), MATE - 13);
        assert_eq!(score_from_tt(MATE - 11, 3, 90), MATE_BOUND - 1);
        assert_eq!(score_from_tt(-MATE + 10, 3, 90), -MATE + 13);
        assert_eq!(score_from_tt(-MATE + 11, 3, 90), -MATE_BOUND + 1);
        assert_eq!(score_from_tt(MATE - 1, 5, 99), MATE - 6);
        assert_eq!(score_from_tt(MATE - 2, 5, 99), MATE_BOUND - 1);
        assert_eq!(score_from_tt(250, 5, 99), 250);
        assert!(TT_RULE50_LIMIT < 100);
    }

    #[test]
    fn singular_depth_follows_the_stockfish_guard() {
        assert!(singular_depth_ok(4, 12, false, false));
        assert!(!singular_depth_ok(3, 12, false, true));
        assert!(singular_depth_ok(3, 23, false, false));
        assert!(singular_depth_ok(6, 12, true, true));
        assert!(!singular_depth_ok(5, 12, true, true));
        assert!(singular_depth_ok(4, 12, false, true));
        assert!(singular_depth_ok(4, 12, true, false));
    }

    #[test]
    fn singular_margin_scales_with_depth_and_tt_pv() {
        assert_eq!(singular_margin(8, false, false), 10);
        assert_eq!(singular_margin(8, true, true), 10);
        assert_eq!(singular_margin(8, true, false), 18);
        assert_eq!(singular_margin(16, true, false), 36);
        assert_eq!(singular_margin(4, false, true), 5);
    }

    #[test]
    fn singular_outcome_covers_extension_cut_and_negative_extensions() {
        let (alpha, beta) = (100, 200);
        // Alternatives below singularBeta: extend one ply.
        assert_eq!(singular_outcome(149, 160, 150, alpha, beta, false), SingularOutcome::Extend(1));
        // Alternatives reached singularBeta and it is at least beta: multi-cut.
        assert_eq!(singular_outcome(200, 260, 200, alpha, beta, false), SingularOutcome::Cut);
        // Table move assumed to fail high over beta: reduce two or three plies.
        assert_eq!(singular_outcome(250, 210, 190, alpha, beta, true), SingularOutcome::Extend(-2));
        assert_eq!(singular_outcome(250, 210, 190, alpha, beta, false), SingularOutcome::Extend(-3));
        // Table move is no better than the alternatives: reduce one ply.
        assert_eq!(singular_outcome(150, 140, 130, alpha, beta, false), SingularOutcome::Extend(-1));
        // Table move is at most alpha: reduce one ply.
        assert_eq!(singular_outcome(95, 100, 90, alpha, beta, false), SingularOutcome::Extend(-1));
        // No condition met: search at normal depth.
        assert_eq!(singular_outcome(150, 160, 130, alpha, beta, false), SingularOutcome::Extend(0));
    }

    #[test]
    fn double_extension_needs_a_clear_gap_and_a_healthy_node() {
        assert!(double_extension_allowed(100, 130, false, 11));
        assert!(!double_extension_allowed(109, 130, false, 11));
        assert!(!double_extension_allowed(100, 130, true, 11));
        assert!(!double_extension_allowed(100, 130, false, 12));
    }

    #[test]
    fn late_move_reduction_uses_combined_history_and_context() {
        let searcher = Searcher::new(1);
        let base = |history, pv, cut, improving, killer, singular| {
            searcher.late_move_reduction(8, 10, pv, cut, improving, history, killer, singular)
        };
        let normal = base(0, false, false, true, false, false);
        assert!(base(HISTORY_MAX * 6, false, false, true, false, false) < normal);
        assert!(base(-HISTORY_MAX * 6, false, false, true, false, false) > normal);
        assert!(base(0, true, false, true, false, false) < normal);
        assert!(base(0, false, true, true, false, false) > normal);
        assert!(base(0, false, false, false, false, false) > normal);
        assert!(base(0, false, false, true, true, false) < normal);
        assert!(base(0, false, false, true, false, true) < normal);
        for depth in 2..=20 {
            for count in 2..=30 {
                let r = searcher.late_move_reduction(depth, count, false, false, true, 0, false, false);
                assert!((0..=depth - 2).contains(&r), "depth {depth}, count {count}: {r}");
            }
        }
    }

    #[test]
    fn a_missing_table_move_does_not_shallow_the_root() {
        let mut pos = Position::from_fen("4k3/8/8/8/8/8/8/4K3 w - - 0 1").unwrap();
        let mut searcher = Searcher::new(1);
        searcher.search_root(&mut pos, 4, 0);
        let entry = searcher.tt.probe(pos.hash).expect("root entry");
        assert_eq!(entry.depth, 4);
        assert_ne!(entry.best, Move::NONE);
    }

    #[test]
    fn the_previous_root_best_is_searched_first() {
        let mut pos = Position::from_fen("4k3/8/8/8/8/8/8/4K3 w - - 0 1").unwrap();
        let list = legal_moves(&pos);
        let chosen = list.as_slice()[list.len() - 1];
        let mut searcher = Searcher::new(1);
        searcher.root_best = chosen;
        searcher.search_root(&mut pos, 4, 0);
        let entry = searcher.tt.probe(pos.hash).expect("root entry");
        assert_eq!(entry.best, chosen);
    }

    #[test]
    fn improving_compares_with_the_last_evaluation_out_of_check() {
        let mut evals = [NO_EVAL; MAX_PLY];
        assert!(!record_eval(&mut evals, 0, 20, false));
        assert!(record_eval(&mut evals, 2, 40, false));
        assert!(!record_eval(&mut evals, 2, 10, false));

        // Two plies back was a check: compare with four plies back.
        let mut evals = [NO_EVAL; MAX_PLY];
        record_eval(&mut evals, 0, 30, false);
        assert!(!record_eval(&mut evals, 2, 0, true));
        assert_eq!(evals[2], 30);
        assert!(record_eval(&mut evals, 4, 50, false));
        assert!(!record_eval(&mut evals, 4, 20, false));

        // Checks two and four plies back still look back to the last
        // evaluation out of check.
        let mut evals = [NO_EVAL; MAX_PLY];
        record_eval(&mut evals, 0, 30, false);
        record_eval(&mut evals, 2, 0, true);
        record_eval(&mut evals, 4, 0, true);
        assert!(record_eval(&mut evals, 6, 50, false));
        assert!(!record_eval(&mut evals, 6, 20, false));

        // Near the root a missing evaluation is not mistaken for improvement.
        let mut evals = [NO_EVAL; MAX_PLY];
        assert!(!record_eval(&mut evals, 0, 0, true));
        assert_eq!(evals[0], NO_EVAL);
        assert!(!record_eval(&mut evals, 2, 50, false));
        assert!(!record_eval(&mut evals, 1, 0, true));
        assert_eq!(evals[1], NO_EVAL);
        assert!(!record_eval(&mut evals, 3, 50, false));
    }

    #[test]
    fn tablebase_root_filtering_keeps_only_the_best_rank_and_its_score() {
        let mut pos = Position::from_fen("7k/8/8/8/8/8/8/KR6 w - - 0 1").unwrap();
        let legal = legal_moves(&pos);
        assert!(legal.len() > 2);
        let chosen = legal.as_slice()[0];
        let entries: Vec<(Move, RawMove)> = legal
            .as_slice()
            .iter()
            .map(|&m| {
                let raw =
                    if m == chosen { RawMove { wdl: Wdl::Win, dtz: 5 } } else { RawMove { wdl: Wdl::Draw, dtz: 0 } };
                (m, raw)
            })
            .collect();
        let mut searcher = Searcher::new(4);
        searcher.tablebases.set_mock(&pos, &entries, true);
        let outcome = searcher.search_move(&mut pos, &Limits { depth: Some(1), ..Limits::default() });
        assert_eq!(outcome.best, Some(chosen));
        assert_eq!(outcome.info.score, TB_WIN_SCORE);
        let pos2 = Position::from_fen("7k/8/8/8/8/8/8/KR6 w - - 0 1").unwrap();
        let probe = searcher.tablebases.root_probe(&pos2, legal.as_slice()).unwrap();
        assert_eq!(probe.best_moves().collect::<Vec<_>>(), vec![chosen]);
    }

    #[test]
    fn tablebase_scores_cursed_wins_and_toggles_the_fifty_move_rule() {
        let pos = Position::from_fen("7k/8/8/8/8/8/8/KR6 w - - 90 1").unwrap();
        let legal = legal_moves(&pos);
        let entries: Vec<(Move, RawMove)> =
            legal.as_slice().iter().map(|&m| (m, RawMove { wdl: Wdl::CursedWin, dtz: 15 })).collect();
        let mut tables = Tablebases::default();
        tables.set_mock(&pos, &entries, true);
        let probe = tables.root_probe(&pos, legal.as_slice()).unwrap();
        assert_eq!(probe.best_score, 2);
        tables.set_rule50(false);
        assert!(!tables.use_rule50());
        let probe = tables.root_probe(&pos, legal.as_slice()).unwrap();
        assert_eq!(probe.best_score, TB_WIN_SCORE);

        // With no DTZ table, WDL ranks decide.
        tables.set_mock(&pos, &entries, false);
        let probe = tables.root_probe(&pos, legal.as_slice()).unwrap();
        assert_eq!(probe.best_score, TB_WIN_SCORE);
        tables.set_rule50(true);
        let probe = tables.root_probe(&pos, legal.as_slice()).unwrap();
        assert_eq!(probe.best_score, 2);

        // A limit of zero or a position with casting rights disables probing.
        tables.set_limit(0);
        assert!(tables.root_probe(&pos, legal.as_slice()).is_none());
        tables.set_limit(7);
        let castle = Position::from_fen("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1").unwrap();
        let castle_moves = legal_moves(&castle);
        assert!(tables.root_probe(&castle, castle_moves.as_slice()).is_none());
    }

    #[test]
    fn tablebase_probe_fails_closed_on_an_incomplete_move_list() {
        let pos = Position::from_fen("7k/8/8/8/8/8/8/KR6 w - - 0 1").unwrap();
        let legal = legal_moves(&pos);
        let mut tables = Tablebases::default();
        let only_one = [(legal.as_slice()[0], RawMove { wdl: Wdl::Win, dtz: 1 })];
        tables.set_mock(&pos, &only_one, true);
        assert!(tables.root_probe(&pos, legal.as_slice()).is_none());
        let entries: Vec<(Move, RawMove)> =
            legal.as_slice().iter().map(|&m| (m, RawMove { wdl: Wdl::Draw, dtz: 0 })).collect();
        tables.set_mock(&pos, &entries, true);
        assert!(tables.root_probe(&pos, legal.as_slice()).is_some());
        let other = Position::from_fen("4k3/8/8/8/8/8/8/4K2R w K - 0 1").unwrap();
        assert!(tables.root_probe(&other, legal_moves(&other).as_slice()).is_none());
    }
}
