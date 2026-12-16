#![cfg(feature = "syzygy")]
//! Real 3-man table tests, using the tiny redistributable fixtures in
//! `tests/data/syzygy-3`.

use std::sync::Mutex;

use chess::bitboard::QUEEN;
use chess::movegen::legal_moves;
use chess::notation::{find_move, move_to_uci};
use chess::position::Position;
use chess::search::{Limits, Searcher};
use chess::tablebase::{Tablebases, Wdl, TB_WIN_SCORE};

// pyrrhic-rs has process-global table state, so table tests run one at a time.
static TB_LOCK: Mutex<()> = Mutex::new(());

fn fixture() -> String {
    format!("{}/tests/data/syzygy-3", env!("CARGO_MANIFEST_DIR"))
}

struct TempDir(std::path::PathBuf);

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn three_man_tables_rank_root_moves_and_drop_blunders() {
    let _guard = TB_LOCK.lock().unwrap_or_else(|error| error.into_inner());
    let mut tables = Tablebases::default();
    let message = tables.set_path(&fixture()).unwrap();
    assert!(message.contains("up to 3 pieces"), "{message}");
    let pos = Position::from_fen("4k3/8/8/8/8/8/8/3QK3 w - - 0 1").unwrap();
    let legal = legal_moves(&pos);
    let probe = tables.root_probe(&pos, legal.as_slice()).expect("a tablebase probe");
    assert_eq!(probe.best_score, TB_WIN_SCORE);
    assert_eq!(probe.moves.len(), legal.len());
    let best: Vec<String> = probe.best_moves().map(move_to_uci).collect();
    assert!(!best.is_empty());
    assert!(!best.iter().any(|m| m == "d1d7" || m == "d1d8"), "{best:?}");
    assert!(probe.moves.iter().any(|m| m.wdl == Wdl::Draw));
    drop(tables);

    // Reloading works because the old tables are dropped first.
    let mut tables = Tablebases::default();
    let two_dirs = format!("{}:{}", fixture(), fixture());
    assert!(tables.set_path(&two_dirs).unwrap().contains("up to 3 pieces"));
    drop(tables);
}

#[test]
fn searcher_filters_root_moves_and_reports_the_tb_score() {
    let _guard = TB_LOCK.lock().unwrap_or_else(|error| error.into_inner());
    let mut searcher = Searcher::new(4);
    let message = searcher.set_syzygy_path(&fixture()).unwrap();
    assert!(message.contains("syzygy"), "{message}");
    let mut pos = Position::from_fen("4k3/8/8/8/8/8/8/3QK3 w - - 0 1").unwrap();
    let forbidden = [find_move(&pos, "d1d7").unwrap(), find_move(&pos, "d1d8").unwrap()];
    let outcome = searcher.search_move(&mut pos, &Limits { depth: Some(1), ..Limits::default() });
    let best = outcome.best.expect("a legal move");
    assert!(!forbidden.contains(&best), "{}", move_to_uci(best));
    assert_eq!(outcome.info.score, TB_WIN_SCORE);
}

#[test]
fn halfmove_clock_and_the_fifty_move_switch_change_scores() {
    let _guard = TB_LOCK.lock().unwrap_or_else(|error| error.into_inner());
    let pos = Position::from_fen("4k3/8/8/8/8/8/8/3QK3 w - - 90 1").unwrap();
    let legal = legal_moves(&pos);
    let mut tables = Tablebases::default();
    tables.set_path(&fixture()).unwrap();
    let probe = tables.root_probe(&pos, legal.as_slice()).expect("a tablebase probe");
    assert_eq!(probe.best_score, 2);
    tables.set_rule50(false);
    assert!(!tables.use_rule50());
    let probe = tables.root_probe(&pos, legal.as_slice()).expect("a tablebase probe");
    assert_eq!(probe.best_score, TB_WIN_SCORE);
    tables.set_rule50(true);
    tables.set_limit(2);
    assert!(tables.root_probe(&pos, legal.as_slice()).is_none());
    tables.set_limit(0);
    assert!(tables.root_probe(&pos, legal.as_slice()).is_none());
    tables.set_limit(3);
    assert!(tables.root_probe(&pos, legal.as_slice()).is_some());
}

#[test]
fn wdl_only_tables_fall_back_to_wdl_ranking() {
    let _guard = TB_LOCK.lock().unwrap_or_else(|error| error.into_inner());
    let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    let dir = std::env::temp_dir().join(format!("chess-syzygy-wdl-{}-{stamp}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let temp = TempDir(dir.clone());
    for entry in std::fs::read_dir(fixture()).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().and_then(|x| x.to_str()) == Some("rtbw") {
            std::fs::copy(&path, dir.join(path.file_name().unwrap())).unwrap();
        }
    }
    let mut tables = Tablebases::default();
    assert!(tables.set_path(dir.to_str().unwrap()).unwrap().contains("up to 3 pieces"));
    let pos = Position::from_fen("4k3/8/8/8/8/8/8/3QK3 w - - 0 1").unwrap();
    let legal = legal_moves(&pos);
    let probe = tables.root_probe(&pos, legal.as_slice()).expect("a WDL probe");
    assert_eq!(probe.best_score, TB_WIN_SCORE);
    let best: Vec<String> = probe.best_moves().map(move_to_uci).collect();
    assert!(!best.iter().any(|m| m == "d1d7" || m == "d1d8"), "{best:?}");
    drop(tables);
    drop(temp);
}

#[test]
fn promotion_moves_are_matched_to_the_legal_list() {
    let _guard = TB_LOCK.lock().unwrap_or_else(|error| error.into_inner());
    let pos = Position::from_fen("7k/1P6/8/8/8/8/8/K7 w - - 0 1").unwrap();
    let legal = legal_moves(&pos);
    let mut tables = Tablebases::default();
    tables.set_path(&fixture()).unwrap();
    let probe = tables.root_probe(&pos, legal.as_slice()).expect("a promotion probe");
    assert_eq!(probe.moves.len(), legal.len());
    assert!(probe.moves.iter().filter(|m| m.mv.promotion().is_some()).count() >= 4);
    assert!(probe.best_moves().any(|m| m.promotion() == Some(QUEEN)), "{:?}", probe.moves);
}

#[test]
fn tiny_synthetic_files_are_rejected_without_breaking_search() {
    let _guard = TB_LOCK.lock().unwrap_or_else(|error| error.into_inner());
    let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    let dir = std::env::temp_dir().join(format!("chess-syzygy-fake-{}-{stamp}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let temp = TempDir(dir.clone());
    std::fs::write(dir.join("KQvK.rtbw"), b"tiny synthetic mock table data").unwrap();
    let mut tables = Tablebases::default();
    assert!(tables.set_path("").unwrap().contains("disabled"));
    assert!(tables.set_path("<empty>").unwrap().contains("disabled"));
    let error = tables.set_path(dir.to_str().unwrap()).unwrap_err();
    assert!(error.contains("no readable"), "{error}");
    let mut pos = Position::from_fen("4k3/8/8/8/8/8/8/3QK3 w - - 0 1").unwrap();
    let legal = legal_moves(&pos);
    assert!(tables.root_probe(&pos, legal.as_slice()).is_none());
    let outcome = Searcher::new(4).search_move(&mut pos, &Limits { depth: Some(1), ..Limits::default() });
    assert!(outcome.best.is_some());
    drop(tables);
    drop(temp);
}
