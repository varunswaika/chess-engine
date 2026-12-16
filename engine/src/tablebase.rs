//! Optional Syzygy endgame tablebase support.
//!
//! Probing happens once at the root: moves with the best WDL/DTZ rank are
//! kept and the normal search chooses among them. The fifty-move rule is
//! respected unless `Syzygy50MoveRule` is switched off. The feature is off
//! by default; `SyzygyPath` still parses and reports that support is absent.

#[cfg(any(feature = "syzygy", test))]
use std::cmp::Ordering;

#[cfg(any(feature = "syzygy", test))]
use crate::movegen::{generate, MoveList};
use crate::position::{Move, Position};

/// Twice the largest DTZ value the tables can store (Stockfish's `MAX_DTZ`).
pub const MAX_DTZ: i32 = 1 << 18;
/// Score shown for a secure tablebase win or loss. Below mate scores, above
/// ordinary evaluations.
pub const TB_WIN_SCORE: i32 = 16000;

/// The five Syzygy Win-Draw-Loss values from the side to move's view.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Wdl {
    Loss,
    BlessedLoss,
    Draw,
    CursedWin,
    Win,
}

impl Wdl {
    pub fn negate(self) -> Wdl {
        match self {
            Wdl::Loss => Wdl::Win,
            Wdl::BlessedLoss => Wdl::CursedWin,
            Wdl::Draw => Wdl::Draw,
            Wdl::CursedWin => Wdl::BlessedLoss,
            Wdl::Win => Wdl::Loss,
        }
    }

    /// Treat a win or loss that only draws under the fifty-move rule as a
    /// real win or loss.
    pub fn without_50_move_rule(self) -> Wdl {
        match self {
            Wdl::CursedWin => Wdl::Win,
            Wdl::BlessedLoss => Wdl::Loss,
            other => other,
        }
    }
}

/// One root move's tablebase value, aligned with the legal move list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RawMove {
    pub wdl: Wdl,
    /// Signed distance in plies to the next zeroing move, or 0 for a draw.
    pub dtz: i32,
}

/// A ranked root move.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RootMove {
    pub mv: Move,
    pub wdl: Wdl,
    pub dtz: i32,
    pub rank: i32,
    pub score: i32,
}

/// The tablebase verdict for every legal root move.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RootProbe {
    pub moves: Vec<RootMove>,
    pub best_rank: i32,
    pub best_score: i32,
}

impl RootProbe {
    pub fn best_moves(&self) -> impl Iterator<Item = Move> + '_ {
        self.moves.iter().filter(|m| m.rank == self.best_rank).map(|m| m.mv)
    }
}

/// A terminal result the engine can see immediately after a move, from the
/// root side's point of view. Checkmate outranks the fifty-move draw rule.
#[cfg(any(feature = "syzygy", test))]
pub(crate) fn immediate_after(pos: &Position, m: Move) -> Option<RawMove> {
    let mut child = pos.clone();
    child.make(m);
    let mut moves = MoveList::new();
    generate(&child, &mut moves, false);
    if moves.is_empty() {
        return Some(if child.in_check() {
            RawMove { wdl: Wdl::Win, dtz: 1 }
        } else {
            RawMove { wdl: Wdl::Draw, dtz: 0 }
        });
    }
    if child.insufficient_material() || child.halfmove >= 100 || (child.halfmove >= 4 && child.repetitions() > 0) {
        return Some(RawMove { wdl: Wdl::Draw, dtz: 0 });
    }
    None
}

/// Rank a move by signed DTZ and the fifty-move counter. The order follows
/// Stockfish's root probe: all secure wins rank equally so the search picks a
/// natural winning move; cursed wins rank above draws but below secure wins;
/// blessed losses rank below draws but above secure losses, with longer
/// resistance preferred.
#[cfg(any(feature = "syzygy", test))]
fn dtz_rank(dtz: i32, cnt50: i32, repeated: bool, use_rule50: bool) -> i32 {
    if !use_rule50 {
        return match dtz.cmp(&0) {
            Ordering::Greater => MAX_DTZ,
            Ordering::Less => -MAX_DTZ,
            Ordering::Equal => 0,
        };
    }
    if dtz > 0 {
        if dtz + cnt50 <= 99 && !repeated {
            MAX_DTZ
        } else {
            MAX_DTZ / 2 - (dtz + cnt50)
        }
    } else if dtz < 0 {
        if -dtz * 2 + cnt50 < 100 {
            -MAX_DTZ
        } else {
            -MAX_DTZ / 2 + (-dtz + cnt50)
        }
    } else {
        0
    }
}

/// Rank moves from the WDL tables alone, when no DTZ table is available.
#[cfg(any(feature = "syzygy", test))]
fn wdl_rank(wdl: Wdl) -> i32 {
    match wdl {
        Wdl::Loss => -MAX_DTZ,
        Wdl::BlessedLoss => -MAX_DTZ + 101,
        Wdl::Draw => 0,
        Wdl::CursedWin => MAX_DTZ - 101,
        Wdl::Win => MAX_DTZ,
    }
}

/// The score reported for a move. Secure wins and losses get a decisive
/// score; cursed wins and blessed losses get two centipawns; draws zero.
#[cfg(any(feature = "syzygy", test))]
fn score_for(wdl: Wdl, rank: i32, use_rule50: bool, dtz_available: bool) -> i32 {
    if !dtz_available {
        return match wdl {
            Wdl::Win => TB_WIN_SCORE,
            Wdl::CursedWin => 2,
            Wdl::Draw => 0,
            Wdl::BlessedLoss => -2,
            Wdl::Loss => -TB_WIN_SCORE,
        };
    }
    let bound = if use_rule50 { MAX_DTZ / 2 - 100 } else { 1 };
    if rank >= bound {
        TB_WIN_SCORE
    } else if rank > 0 {
        2
    } else if rank == 0 {
        0
    } else if rank > -bound {
        -2
    } else {
        -TB_WIN_SCORE
    }
}

#[cfg(any(feature = "syzygy", test))]
fn build_root_probe(
    pos: &Position,
    legal: &[Move],
    mut raw: Vec<RawMove>,
    dtz_available: bool,
    use_rule50: bool,
) -> Option<RootProbe> {
    if raw.len() != legal.len() {
        return None;
    }
    for (i, &m) in legal.iter().enumerate() {
        if let Some(immediate) = immediate_after(pos, m) {
            raw[i] = immediate;
        }
    }
    let cnt50 = pos.halfmove as i32;
    let repeated = pos.repetitions() > 0;
    let mut moves = Vec::with_capacity(legal.len());
    let mut best_rank = i32::MIN;
    for (&mv, raw) in legal.iter().zip(raw) {
        let wdl = if use_rule50 { raw.wdl } else { raw.wdl.without_50_move_rule() };
        let rank = if dtz_available { dtz_rank(raw.dtz, cnt50, repeated, use_rule50) } else { wdl_rank(wdl) };
        let score = score_for(wdl, rank, use_rule50, dtz_available);
        best_rank = best_rank.max(rank);
        moves.push(RootMove { mv, wdl, dtz: raw.dtz, rank, score });
    }
    let best_score = moves.iter().find(|m| m.rank == best_rank).map_or(0, |m| m.score);
    Some(RootProbe { moves, best_rank, best_score })
}

#[cfg(test)]
#[derive(Clone)]
struct MockProbe {
    hash: u64,
    entries: Vec<(Move, RawMove)>,
    dtz_available: bool,
}

/// Configuration and loaded tables. Empty and harmless without the `syzygy`
/// feature.
pub struct Tablebases {
    #[cfg(feature = "syzygy")]
    inner: Option<crate::syzygy::Loaded>,
    limit: usize,
    use_rule50: bool,
    #[cfg(test)]
    mock: Option<MockProbe>,
}

impl Default for Tablebases {
    fn default() -> Self {
        Tablebases {
            #[cfg(feature = "syzygy")]
            inner: None,
            limit: 7,
            use_rule50: true,
            #[cfg(test)]
            mock: None,
        }
    }
}

impl Tablebases {
    /// Set the colon-separated tablebase directories, or empty/`<empty>` to
    /// disable probing. The old tables are dropped before new ones load.
    pub fn set_path(&mut self, value: &str) -> Result<String, String> {
        let trimmed = value.trim();
        if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("<empty>") {
            #[cfg(feature = "syzygy")]
            {
                self.inner = None;
            }
            return Ok("syzygy tablebases disabled".into());
        }
        #[cfg(not(feature = "syzygy"))]
        {
            Err("tablebase support not built (build with --features syzygy)".into())
        }
        #[cfg(feature = "syzygy")]
        {
            self.inner = None;
            let paths = crate::syzygy::split_paths(trimmed);
            if paths.is_empty() {
                return Err("syzygy path has no directories".into());
            }
            let info = crate::syzygy::validate_paths(&paths)?;
            let loaded = crate::syzygy::Loaded::load(&paths.join(":"), &info)?;
            let max_pieces = info.max_pieces;
            let mode = if info.all_dtz { "WDL+DTZ" } else { "WDL only" };
            self.inner = Some(loaded);
            Ok(format!("syzygy tables loaded up to {max_pieces} pieces ({mode})"))
        }
    }

    /// Maximum number of pieces to probe; 0 switches probing off.
    pub fn set_limit(&mut self, limit: usize) {
        self.limit = limit.min(7);
    }

    pub fn limit(&self) -> usize {
        self.limit
    }

    /// Whether the fifty-move rule is applied to tablebase results.
    pub fn set_rule50(&mut self, on: bool) {
        self.use_rule50 = on;
    }

    pub fn use_rule50(&self) -> bool {
        self.use_rule50
    }

    /// Probe the legal root moves. Returns `None` when tables are off, the
    /// position has too many pieces or castling rights, or any probe fails.
    pub fn root_probe(&self, pos: &Position, legal: &[Move]) -> Option<RootProbe> {
        if self.limit == 0 || legal.is_empty() || pos.castling != 0 {
            return None;
        }
        #[cfg(test)]
        if let Some(probe) = self.mock_probe(pos, legal) {
            return Some(probe);
        }
        #[cfg(feature = "syzygy")]
        {
            let loaded = self.inner.as_ref()?;
            let pieces = pos.occupied().count_ones() as usize;
            if pieces > loaded.max_pieces.min(self.limit) {
                return None;
            }
            let (raw, dtz_available) = loaded.probe(pos, legal)?;
            build_root_probe(pos, legal, raw, dtz_available, self.use_rule50)
        }
        #[cfg(not(feature = "syzygy"))]
        {
            None
        }
    }

    #[cfg(test)]
    pub(crate) fn set_mock(&mut self, pos: &Position, entries: &[(Move, RawMove)], dtz_available: bool) {
        self.mock = Some(MockProbe { hash: pos.hash, entries: entries.to_vec(), dtz_available });
    }

    #[cfg(test)]
    fn mock_probe(&self, pos: &Position, legal: &[Move]) -> Option<RootProbe> {
        let mock = self.mock.as_ref()?;
        if mock.hash != pos.hash {
            return None;
        }
        let mut raw = Vec::with_capacity(legal.len());
        for &m in legal {
            let (_, value) = mock.entries.iter().find(|(mv, _)| *mv == m)?;
            raw.push(*value);
        }
        build_root_probe(pos, legal, raw, mock.dtz_available, self.use_rule50)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn secure_wins_rank_equally_and_cursed_wins_sit_below_them() {
        assert_eq!(dtz_rank(5, 0, false, true), MAX_DTZ);
        assert_eq!(dtz_rank(40, 0, false, true), MAX_DTZ);
        assert_eq!(dtz_rank(5, 0, true, true), MAX_DTZ / 2 - 5);
        assert_eq!(dtz_rank(15, 99, false, true), MAX_DTZ / 2 - 114);
        assert!(dtz_rank(15, 99, false, true) > 0);
        assert!(dtz_rank(15, 99, false, true) > dtz_rank(-15, 99, false, true));
        assert_eq!(dtz_rank(0, 0, false, true), 0);
        assert_eq!(dtz_rank(-15, 0, false, true), -MAX_DTZ);
        assert_eq!(dtz_rank(-60, 0, false, true), -MAX_DTZ / 2 + 60);
    }

    #[test]
    fn fifty_move_rule_off_treats_all_wins_and_losses_alike() {
        assert_eq!(dtz_rank(15, 99, false, false), MAX_DTZ);
        assert_eq!(dtz_rank(15, 99, true, false), MAX_DTZ);
        assert_eq!(dtz_rank(-15, 99, false, false), -MAX_DTZ);
        assert_eq!(dtz_rank(0, 99, false, false), 0);
    }

    #[test]
    fn scores_follow_rank_bands_and_wdl_values() {
        assert_eq!(score_for(Wdl::Win, MAX_DTZ, true, true), TB_WIN_SCORE);
        assert_eq!(score_for(Wdl::Win, MAX_DTZ, false, true), TB_WIN_SCORE);
        assert_eq!(score_for(Wdl::CursedWin, dtz_rank(15, 99, false, true), true, true), 2);
        assert_eq!(score_for(Wdl::Draw, 0, true, true), 0);
        assert_eq!(score_for(Wdl::BlessedLoss, dtz_rank(-15, 99, false, true), true, true), -2);
        assert_eq!(score_for(Wdl::Loss, -MAX_DTZ, true, true), -TB_WIN_SCORE);
        assert_eq!(score_for(Wdl::Win, wdl_rank(Wdl::Win), true, false), TB_WIN_SCORE);
        assert_eq!(score_for(Wdl::CursedWin, wdl_rank(Wdl::CursedWin), true, false), 2);
        assert_eq!(score_for(Wdl::BlessedLoss, wdl_rank(Wdl::BlessedLoss), true, false), -2);
        assert_eq!(score_for(Wdl::Loss, wdl_rank(Wdl::Loss), true, false), -TB_WIN_SCORE);
        assert_eq!(wdl_rank(Wdl::CursedWin), MAX_DTZ - 101);
        assert_eq!(wdl_rank(Wdl::BlessedLoss), -MAX_DTZ + 101);
    }

    #[test]
    fn wdl_negation_and_fifty_move_collapse_cover_all_values() {
        assert_eq!(Wdl::CursedWin.without_50_move_rule(), Wdl::Win);
        assert_eq!(Wdl::BlessedLoss.without_50_move_rule(), Wdl::Loss);
        assert_eq!(Wdl::Draw.without_50_move_rule(), Wdl::Draw);
        assert_eq!(Wdl::Win.without_50_move_rule(), Wdl::Win);
        assert_eq!(Wdl::Loss.without_50_move_rule(), Wdl::Loss);
        for value in [Wdl::Loss, Wdl::BlessedLoss, Wdl::Draw, Wdl::CursedWin, Wdl::Win] {
            assert_eq!(value.negate().negate(), value);
        }
        assert_eq!(Wdl::Win.negate(), Wdl::Loss);
        assert_eq!(Wdl::CursedWin.negate(), Wdl::BlessedLoss);
    }
}
