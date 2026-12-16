//! Syzygy probing through `pyrrhic-rs`, behind the `syzygy` feature.
//!
//! `pyrrhic-rs` reports success for an empty path because its file-existence
//! test returns -1/1 while the caller checks for 0, so the path is validated
//! here first and the piece count is taken from the file names.

use std::collections::HashSet;
use std::fs::File;
use std::io::Read;
use std::path::Path;

use pyrrhic_rs::{Color, DtzProbeValue, EngineAdapter, Piece, TableBases as Pyrrhic, WdlProbeResult};

use crate::bitboard::{self, BISHOP, BLACK, KING, KNIGHT, PAWN, QUEEN, ROOK, WHITE};
use crate::position::{Move, Position, NO_SQUARE};
use crate::tablebase::{immediate_after, RawMove, Wdl};

const WDL_MAGIC: [u8; 4] = [0x71, 0xe8, 0x23, 0x5d]; // 0x5d23e871 little-endian
const DTZ_MAGIC: [u8; 4] = [0xd7, 0x66, 0x0c, 0xa5]; // 0xa50c66d7 little-endian

#[derive(Clone)]
pub struct Adapter;

impl EngineAdapter for Adapter {
    fn pawn_attacks(color: Color, square: u64) -> u64 {
        let colour = match color {
            Color::White => WHITE,
            Color::Black => BLACK,
        };
        bitboard::pawn_attacks(colour, square as usize)
    }

    fn knight_attacks(square: u64) -> u64 {
        bitboard::knight_attacks(square as usize)
    }

    fn bishop_attacks(square: u64, occupied: u64) -> u64 {
        bitboard::bishop_attacks(square as usize, occupied)
    }

    fn rook_attacks(square: u64, occupied: u64) -> u64 {
        bitboard::rook_attacks(square as usize, occupied)
    }

    fn queen_attacks(square: u64, occupied: u64) -> u64 {
        bitboard::bishop_attacks(square as usize, occupied) | bitboard::rook_attacks(square as usize, occupied)
    }

    fn king_attacks(square: u64) -> u64 {
        bitboard::king_attacks(square as usize)
    }
}

pub fn split_paths(value: &str) -> Vec<String> {
    #[cfg(windows)]
    let parts = value.split(';');
    #[cfg(not(windows))]
    let parts = value.split(':');
    parts.filter(|part| !part.is_empty()).map(str::to_string).collect()
}

fn pieces_from_name(stem: &str) -> Option<usize> {
    let (left, right) = stem.split_once('v')?;
    let valid = |side: &str| !side.is_empty() && side.starts_with('K') && side.chars().all(|c| "KQRBNP".contains(c));
    if !valid(left) || !valid(right) {
        return None;
    }
    Some(left.chars().count() + right.chars().count())
}

fn readable_table(path: &Path, magic: &[u8; 4]) -> bool {
    let Ok(mut file) = File::open(path) else { return false };
    let Ok(metadata) = file.metadata() else { return false };
    if metadata.len() < 16 || metadata.len() & 63 != 16 {
        return false;
    }
    let mut head = [0u8; 4];
    file.read_exact(&mut head).is_ok() && head == *magic
}

/// What the directories contain: the largest WDL piece count, and whether
/// every WDL table also has its DTZ file (so root DTZ probing can run).
pub struct PathInfo {
    pub max_pieces: usize,
    pub all_dtz: bool,
}

/// Check the directories hold at least one readable WDL table and return the
/// piece count and DTZ coverage.
pub fn validate_paths(paths: &[String]) -> Result<PathInfo, String> {
    let mut wdl = HashSet::new();
    let mut dtz = HashSet::new();
    let mut max_pieces = 0usize;
    for dir in paths {
        let entries =
            std::fs::read_dir(dir).map_err(|error| format!("cannot read tablebase directory {dir}: {error}"))?;
        for entry in entries.flatten() {
            let path = entry.path();
            let extension = path.extension().and_then(|x| x.to_str());
            if extension != Some("rtbw") && extension != Some("rtbz") {
                continue;
            }
            let Some(stem) = path.file_stem().and_then(|x| x.to_str()) else { continue };
            let Some(pieces) = pieces_from_name(stem) else { continue };
            if extension == Some("rtbw") {
                if readable_table(&path, &WDL_MAGIC) {
                    wdl.insert(stem.to_string());
                    max_pieces = max_pieces.max(pieces);
                }
            } else if readable_table(&path, &DTZ_MAGIC) {
                dtz.insert(stem.to_string());
            }
        }
    }
    if wdl.is_empty() {
        return Err("no readable Syzygy WDL tables found".into());
    }
    let all_dtz = wdl.iter().all(|stem| dtz.contains(stem));
    Ok(PathInfo { max_pieces, all_dtz })
}

fn wdl_from(value: WdlProbeResult) -> Wdl {
    match value {
        WdlProbeResult::Loss => Wdl::Loss,
        WdlProbeResult::BlessedLoss => Wdl::BlessedLoss,
        WdlProbeResult::Draw => Wdl::Draw,
        WdlProbeResult::CursedWin => Wdl::CursedWin,
        WdlProbeResult::Win => Wdl::Win,
    }
}

fn pyrrhic_args(pos: &Position) -> (u64, u64, u64, u64, u64, u64, u64, u64, u32, bool) {
    (
        pos.colours[WHITE],
        pos.colours[BLACK],
        pos.pieces[KING],
        pos.pieces[QUEEN],
        pos.pieces[ROOK],
        pos.pieces[BISHOP],
        pos.pieces[KNIGHT],
        pos.pieces[PAWN],
        if pos.ep == NO_SQUARE { 0 } else { pos.ep as u32 },
        pos.side == WHITE,
    )
}

pub struct Loaded {
    tb: Pyrrhic<Adapter>,
    pub max_pieces: usize,
    all_dtz: bool,
}

impl Loaded {
    pub fn load(path: &str, info: &PathInfo) -> Result<Self, String> {
        let tb = Pyrrhic::<Adapter>::new(path).map_err(|error| format!("{error:?}"))?;
        Ok(Loaded { tb, max_pieces: info.max_pieces, all_dtz: info.all_dtz })
    }

    /// Probe DTZ at the root when every table has its DTZ file, otherwise
    /// rank by WDL. The returned flag says whether DTZ was used.
    ///
    /// DTZ is deliberately skipped for partial or WDL-only sets: in
    /// `pyrrhic-rs` 0.2.0 a failed table-open clears the material's hash
    /// entry, which would also break the WDL fallback.
    pub fn probe(&self, pos: &Position, legal: &[Move]) -> Option<(Vec<RawMove>, bool)> {
        if self.all_dtz {
            if let Some(moves) = self.probe_dtz(pos, legal) {
                return Some((moves, true));
            }
        }
        self.probe_wdl(pos, legal).map(|moves| (moves, false))
    }

    fn probe_dtz(&self, pos: &Position, legal: &[Move]) -> Option<Vec<RawMove>> {
        let (white, black, kings, queens, rooks, bishops, knights, pawns, ep, turn) = pyrrhic_args(pos);
        let result = self
            .tb
            .probe_root(white, black, kings, queens, rooks, bishops, knights, pawns, pos.halfmove as u32, ep, turn)
            .ok()?;
        let mut found: Vec<Option<RawMove>> = vec![None; legal.len()];
        for item in &result.moves[..result.num_moves] {
            let DtzProbeValue::DtzResult(dtz) = *item else { return None };
            let promotion = match dtz.promotion {
                Piece::Pawn => None,
                Piece::Knight => Some(KNIGHT),
                Piece::Bishop => Some(BISHOP),
                Piece::Rook => Some(ROOK),
                Piece::Queen => Some(QUEEN),
                Piece::King => return None,
            };
            let index = legal.iter().enumerate().position(|(i, m)| {
                found[i].is_none()
                    && m.from() == dtz.from_square as usize
                    && m.to() == dtz.to_square as usize
                    && m.promotion() == promotion
            })?;
            let wdl = wdl_from(dtz.wdl);
            let dtz = match wdl {
                Wdl::Loss | Wdl::BlessedLoss => -(dtz.dtz as i32),
                _ => dtz.dtz as i32,
            };
            found[index] = Some(RawMove { wdl, dtz });
        }
        found.into_iter().collect()
    }

    fn probe_wdl(&self, pos: &Position, legal: &[Move]) -> Option<Vec<RawMove>> {
        let mut out = Vec::with_capacity(legal.len());
        for &m in legal {
            if let Some(immediate) = immediate_after(pos, m) {
                out.push(immediate);
                continue;
            }
            let mut child = pos.clone();
            child.make(m);
            let (white, black, kings, queens, rooks, bishops, knights, pawns, ep, turn) = pyrrhic_args(&child);
            let result =
                self.tb.probe_wdl(white, black, kings, queens, rooks, bishops, knights, pawns, ep, turn).ok()?;
            let wdl = wdl_from(result).negate();
            let dtz = match wdl {
                Wdl::Win => 1,
                Wdl::Loss => -1,
                _ => 0,
            };
            out.push(RawMove { wdl, dtz });
        }
        Some(out)
    }
}
