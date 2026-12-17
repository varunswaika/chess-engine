//! The transposition table: results of earlier searches, grouped in
//! cache-line buckets of four entries each. A probe checks the keys of all
//! entries in the bucket; a store replaces the shallowest, oldest entry,
//! keeps a known best move, and ages entries once per search.
//!
//! Entries are stored as atomic words so several search threads can share one
//! table without data races. Single-thread searches refresh the age of a
//! probe hit and need no write lock; multi-thread probes are read-only and
//! stores claim a bucket with a try-lock.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU8, Ordering};

use crate::position::Move;

pub const EXACT: u8 = 1;
/// The real score is at least the stored one (a beta cutoff).
pub const LOWER: u8 = 2;
/// The real score is at most the stored one (no move raised alpha).
pub const UPPER: u8 = 3;

/// Entries in a bucket: one 64-byte cache line.
pub const BUCKET_SIZE: usize = 4;

/// Five bits of generation, two of bound, one principal-variation flag.
const GENERATION_BITS: u8 = 5;
const GENERATION_MASK: u8 = (1 << GENERATION_BITS) - 1;
const BOUND_SHIFT: u8 = GENERATION_BITS;
const PV_BIT: u8 = 1 << 7;
/// Replacement value: one search generation costs eight plies of depth.
const AGE_PENALTY: i32 = 8;
/// A principal-variation entry is worth two plies of depth.
const PV_BONUS: i32 = 2;
/// A new result has to be within this many plies to replace the same position.
const SAME_KEY_SLACK: i32 = 3;

#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct Entry {
    key: u32,
    pub best: Move,
    pub score: i16,
    pub eval: i16,
    pub depth: u8,
    meta: u8,
    _pad: [u8; 4],
}

impl Entry {
    #[inline]
    pub fn bound(self) -> u8 {
        (self.meta >> BOUND_SHIFT) & 3
    }

    #[inline]
    pub fn is_pv(self) -> bool {
        self.meta & PV_BIT != 0
    }

    #[inline]
    fn generation(self) -> u8 {
        self.meta & GENERATION_MASK
    }

    #[inline]
    fn is_empty(self) -> bool {
        self.bound() == 0
    }

    #[inline]
    fn relative_age(self, generation: u8) -> i32 {
        ((generation.wrapping_sub(self.generation())) & GENERATION_MASK) as i32
    }

    #[inline]
    fn value(self, generation: u8) -> i32 {
        self.depth as i32 - AGE_PENALTY * self.relative_age(generation) + PV_BONUS * self.is_pv() as i32
    }

    #[allow(clippy::too_many_arguments)]
    fn new(key: u32, best: Move, score: i16, eval: i16, depth: u8, bound: u8, pv: bool, generation: u8) -> Entry {
        let meta = generation | (bound << BOUND_SHIFT) | if pv { PV_BIT } else { 0 };
        Entry { key, best, score, eval, depth, meta, _pad: [0; 4] }
    }
}

/// One bucket entry as four atomic 32-bit words. The size matches `Entry`.
struct AtomicEntry {
    key: AtomicU32,
    best: AtomicU32,
    score_eval: AtomicU32,
    info: AtomicU32,
}

#[inline]
const fn pack_score_eval(score: i16, eval: i16) -> u32 {
    (score as u16 as u32) | ((eval as u16 as u32) << 16)
}

#[inline]
const fn pack_info(depth: u8, meta: u8) -> u32 {
    depth as u32 | ((meta as u32) << 8)
}

impl AtomicEntry {
    const fn new() -> Self {
        AtomicEntry {
            key: AtomicU32::new(0),
            best: AtomicU32::new(0),
            score_eval: AtomicU32::new(0),
            info: AtomicU32::new(0),
        }
    }

    #[inline]
    fn read(&self, key: u32, info: u32) -> Entry {
        let score_eval = self.score_eval.load(Ordering::Relaxed);
        Entry {
            key,
            best: Move(self.best.load(Ordering::Relaxed) as u16),
            score: score_eval as u16 as i16,
            eval: (score_eval >> 16) as u16 as i16,
            depth: info as u8,
            meta: (info >> 8) as u8,
            _pad: [0; 4],
        }
    }

    /// Writes a complete entry. The bound is cleared first and published last,
    /// and the high half of `info` is a write counter, so a shared-mode probe
    /// can tell if the fields changed while it read them.
    #[inline]
    fn write(&self, entry: Entry) {
        let old = self.info.load(Ordering::Relaxed);
        let version = old.wrapping_add(0x0001_0000) & 0xffff_0000;
        self.info.store(0, Ordering::Relaxed);
        self.key.store(entry.key, Ordering::Relaxed);
        self.best.store(entry.best.0 as u32, Ordering::Relaxed);
        self.score_eval.store(pack_score_eval(entry.score, entry.eval), Ordering::Relaxed);
        self.info.store(pack_info(entry.depth, entry.meta) | version, Ordering::Release);
    }

    #[inline]
    fn clear(&self) {
        // The bound marks the slot occupied; other fields are ignored until
        // a store overwrites the whole entry.
        self.info.store(0, Ordering::Relaxed);
    }

    #[inline]
    fn snapshot(&self) -> Entry {
        let key = self.key.load(Ordering::Relaxed);
        let info = self.info.load(Ordering::Acquire);
        self.read(key, info)
    }
}

#[repr(align(64))]
struct Bucket {
    entries: [AtomicEntry; BUCKET_SIZE],
}

impl Bucket {
    fn new() -> Bucket {
        Bucket { entries: std::array::from_fn(|_| AtomicEntry::new()) }
    }
}

struct BucketLock<'a>(&'a AtomicBool);

impl Drop for BucketLock<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

pub struct Table {
    buckets: Vec<Bucket>,
    /// One try-lock byte per bucket, used only by writers in shared mode.
    locks: Vec<AtomicBool>,
    generation: AtomicU8,
    shared: AtomicBool,
}

impl Table {
    pub fn new(megabytes: usize) -> Table {
        let wanted = megabytes.max(1) * 1024 * 1024 / std::mem::size_of::<Bucket>();
        // The largest power of two that fits, so a mask picks the bucket.
        let buckets = 1usize << wanted.ilog2();
        Table {
            buckets: crate::pages::large_vec_with(buckets, Bucket::new),
            locks: (0..buckets).map(|_| AtomicBool::new(false)).collect(),
            generation: AtomicU8::new(0),
            shared: AtomicBool::new(false),
        }
    }

    pub fn clear(&self) {
        for bucket in &self.buckets {
            for entry in &bucket.entries {
                entry.clear();
            }
        }
        self.generation.store(0, Ordering::Relaxed);
    }

    /// Starts a new search; entries from earlier searches become one older.
    pub fn new_search(&self) {
        let next = (self.generation.load(Ordering::Relaxed) + 1) & GENERATION_MASK;
        self.generation.store(next, Ordering::Relaxed);
    }

    /// Multi-thread mode makes probes read-only and writers take a bucket
    /// try-lock. Off by default, which keeps the single-thread probe refresh
    /// and exact search behaviour.
    pub fn set_shared(&self, shared: bool) {
        self.shared.store(shared, Ordering::Relaxed);
    }

    #[inline]
    fn bucket_index(&self, hash: u64) -> usize {
        hash as usize & (self.buckets.len() - 1)
    }

    #[inline]
    fn key(hash: u64) -> u32 {
        (hash >> 32) as u32
    }

    /// Hint the CPU to fetch the bucket for `hash` into cache.
    #[inline]
    #[allow(unsafe_code)]
    pub fn prefetch(&self, hash: u64) {
        #[cfg(target_arch = "x86_64")]
        {
            // SAFETY: the index is masked into the bucket array, and
            // _mm_prefetch does not read memory or fault.
            let ptr = self.buckets.as_ptr().wrapping_add(self.bucket_index(hash)).cast::<i8>();
            unsafe {
                use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
                _mm_prefetch(ptr, _MM_HINT_T0);
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = hash;
    }

    fn try_lock(&self, index: usize) -> Option<BucketLock<'_>> {
        let lock = &self.locks[index];
        // Poll before the read-modify-write so a contended bucket is not
        // repeatedly claimed exclusive just to fail.
        if lock.load(Ordering::Relaxed) {
            return None;
        }
        lock.compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed).ok()?;
        Some(BucketLock(lock))
    }

    #[inline]
    pub fn probe(&self, hash: u64) -> Option<Entry> {
        let index = self.bucket_index(hash);
        let key = Self::key(hash);
        let generation = self.generation.load(Ordering::Relaxed);
        let shared = self.shared.load(Ordering::Relaxed);
        for entry in &self.buckets[index].entries {
            // Compare the key first so probes that miss the bucket's other
            // entries do not touch their metadata.
            if entry.key.load(Ordering::Relaxed) != key {
                continue;
            }
            let info = entry.info.load(Ordering::Acquire);
            let meta = (info >> 8) as u8;
            if (meta >> BOUND_SHIFT) & 3 == 0 {
                continue;
            }
            if shared {
                let found = entry.read(key, info);
                // Accept only if no writer changed the slot during the read.
                if entry.info.load(Ordering::Acquire) == info && entry.key.load(Ordering::Relaxed) == key {
                    return Some(found);
                }
            } else {
                // A hit in this search is still useful: refresh its age.
                let mut found = entry.read(key, info);
                found.meta = (meta & !GENERATION_MASK) | generation;
                entry.info.store(pack_info(found.depth, found.meta), Ordering::Relaxed);
                return Some(found);
            }
        }
        None
    }

    #[allow(clippy::too_many_arguments)]
    pub fn store(&self, hash: u64, best: Move, score: i32, eval: i32, depth: i32, bound: u8, pv: bool) {
        let index = self.bucket_index(hash);
        let shared = self.shared.load(Ordering::Relaxed);
        let _guard = if shared {
            match self.try_lock(index) {
                Some(guard) => Some(guard),
                None => return,
            }
        } else {
            None
        };
        let key = Self::key(hash);
        let generation = self.generation.load(Ordering::Relaxed);
        let bucket = &self.buckets[index];
        let (score, eval) = (score as i16, eval as i16);
        let depth8 = depth.clamp(0, u8::MAX as i32) as u8;
        let entries: [Entry; BUCKET_SIZE] = std::array::from_fn(|i| bucket.entries[i].snapshot());

        if let Some(slot) = entries.iter().position(|e| e.key == key && !e.is_empty()) {
            let old = entries[slot];
            // Keep a known best move when the new search found none.
            let best = if best == Move::NONE { old.best } else { best };
            if bound == EXACT || depth + PV_BONUS * pv as i32 + SAME_KEY_SLACK >= old.depth as i32 {
                bucket.entries[slot].write(Entry::new(key, best, score, eval, depth8, bound, pv, generation));
            } else if old.best == Move::NONE && best != Move::NONE {
                bucket.entries[slot].best.store(best.0 as u32, Ordering::Relaxed);
            }
            return;
        }

        let slot = if let Some(slot) = entries.iter().position(|e| e.is_empty()) {
            slot
        } else {
            let mut victim = 0;
            let mut lowest = entries[0].value(generation);
            for (i, entry) in entries.iter().enumerate().skip(1) {
                let value = entry.value(generation);
                if value < lowest {
                    lowest = value;
                    victim = i;
                }
            }
            victim
        };
        bucket.entries[slot].write(Entry::new(key, best, score, eval, depth8, bound, pv, generation));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::position::Move;

    const MB: usize = 1024 * 1024;

    fn hash(bucket: usize, key: u32) -> u64 {
        ((key as u64) << 32) | bucket as u64
    }

    fn mv(from: usize, to: usize) -> Move {
        Move::new(from, to, Move::QUIET)
    }

    #[test]
    fn table_is_sized_in_cache_line_buckets() {
        assert_eq!(std::mem::size_of::<Bucket>(), 64);
        assert_eq!(std::mem::size_of::<Entry>(), 16);
        assert_eq!(std::mem::size_of::<AtomicEntry>(), 16);
        let table = Table::new(1);
        assert_eq!(table.buckets.len() * std::mem::size_of::<Bucket>(), MB);
        assert!(table.buckets.len().is_power_of_two());
        assert_eq!(Table::new(2).buckets.len(), 2 * table.buckets.len());
        assert_eq!(Table::new(0).buckets.len(), table.buckets.len());
        assert!(Table::new(3).buckets.len() * std::mem::size_of::<Bucket>() <= 3 * MB);
        assert!(Table::new(3).buckets.len().is_power_of_two());
    }

    #[test]
    fn stores_and_verifies_the_key_in_the_bucket() {
        let table = Table::new(1);
        let best = mv(4, 12);
        table.store(hash(7, 0xdead_beef), best, 42, 17, 6, LOWER, false);
        let entry = table.probe(hash(7, 0xdead_beef)).unwrap();
        assert_eq!(entry.best, best);
        assert_eq!(entry.score, 42);
        assert_eq!(entry.eval, 17);
        assert_eq!(entry.depth, 6);
        assert_eq!(entry.bound(), LOWER);
        assert!(!entry.is_pv());
        assert!(table.probe(hash(7, 0xdead_beee)).is_none());
        assert!(table.probe(hash(8, 0xdead_beef)).is_none());
        table.clear();
        assert!(table.probe(hash(7, 0xdead_beef)).is_none());
    }

    #[test]
    fn shared_table_keeps_entries_through_store_probe_and_clear() {
        let table = Table::new(1);
        table.set_shared(true);
        let best = mv(4, 12);
        table.store(hash(9, 0x1234_5678), best, -12, 34, 7, EXACT, true);
        let entry = table.probe(hash(9, 0x1234_5678)).unwrap();
        assert_eq!((entry.best, entry.score, entry.eval, entry.depth), (best, -12, 34, 7));
        assert_eq!((entry.bound(), entry.is_pv()), (EXACT, true));
        table.clear();
        assert!(table.probe(hash(9, 0x1234_5678)).is_none());
    }

    #[test]
    fn replaces_the_shallowest_entry_in_a_full_bucket() {
        let table = Table::new(1);
        for (i, depth) in [1, 4, 2, 3].into_iter().enumerate() {
            table.store(hash(10, 100 + i as u32), mv(i, 0), 0, 0, depth, EXACT, false);
        }
        table.store(hash(10, 104), mv(4, 0), 0, 0, 0, EXACT, false);
        assert!(table.probe(hash(10, 100)).is_none());
        for key in 101..=104 {
            assert!(table.probe(hash(10, key)).is_some());
        }
    }

    #[test]
    fn newer_entries_are_kept_over_older_deeper_ones() {
        let table = Table::new(1);
        table.store(hash(3, 1), mv(0, 0), 0, 0, 6, EXACT, false);
        table.new_search();
        for key in 2..=4 {
            table.store(hash(3, key), mv(0, 0), 0, 0, 1, EXACT, false);
        }
        // Bucket full: key 1 has value 6 - 8 = -2, keys 2..4 value 1.
        table.store(hash(3, 5), mv(0, 0), 0, 0, 0, EXACT, false);
        assert!(table.probe(hash(3, 1)).is_none());
        for key in 2..=5 {
            assert!(table.probe(hash(3, key)).is_some());
        }
    }

    #[test]
    fn a_hit_refreshes_an_entry_for_replacement() {
        let table = Table::new(1);
        table.store(hash(5, 1), mv(0, 0), 0, 0, 5, EXACT, false);
        table.new_search();
        for key in 2..=4 {
            table.store(hash(5, key), mv(0, 0), 0, 0, 4, EXACT, false);
        }
        // Without the hit key 1 would be worth 5 - 8 = -3 and be replaced.
        assert!(table.probe(hash(5, 1)).is_some());
        table.store(hash(5, 5), mv(0, 0), 0, 0, 0, EXACT, false);
        assert!(table.probe(hash(5, 1)).is_some());
        assert!(table.probe(hash(5, 2)).is_none());
    }

    #[test]
    fn upper_bound_keeps_the_old_best_move() {
        let table = Table::new(1);
        let h = hash(1, 77);
        let best = mv(12, 28);
        table.store(h, best, 60, 10, 6, LOWER, true);
        table.store(h, Move::NONE, 20, 10, 6, UPPER, false);
        let entry = table.probe(h).unwrap();
        assert_eq!(entry.best, best);
        assert_eq!((entry.score, entry.depth, entry.bound(), entry.is_pv()), (20, 6, UPPER, false));

        // A different position never inherits it.
        table.store(hash(1, 78), Move::NONE, 0, 0, 1, UPPER, false);
        let other = table.probe(hash(1, 78)).unwrap();
        assert_eq!(other.best, Move::NONE);
    }

    #[test]
    fn same_position_keeps_the_deeper_result_unless_the_new_one_is_exact_or_deeper() {
        let table = Table::new(1);
        let h = hash(2, 9);
        table.store(h, mv(1, 2), 50, 20, 8, LOWER, false);
        table.store(h, mv(3, 4), -10, 20, 4, UPPER, false);
        let entry = table.probe(h).unwrap();
        assert_eq!((entry.score, entry.depth, entry.bound(), entry.best), (50, 8, LOWER, mv(1, 2)));

        // A principal-variation result gets its bonus against the old depth.
        table.store(h, mv(5, 6), 55, 20, 6, LOWER, true);
        let entry = table.probe(h).unwrap();
        assert_eq!((entry.score, entry.depth, entry.is_pv(), entry.best), (55, 6, true, mv(5, 6)));

        table.store(h, mv(7, 8), 12, 20, 1, EXACT, false);
        let entry = table.probe(h).unwrap();
        assert_eq!((entry.score, entry.depth, entry.bound(), entry.best), (12, 1, EXACT, mv(7, 8)));
    }

    #[test]
    fn generation_wraps_at_its_five_bits() {
        let table = Table::new(1);
        table.generation.store(GENERATION_MASK, Ordering::Relaxed);
        table.new_search();
        assert_eq!(table.generation.load(Ordering::Relaxed), 0);
        let oldest = Entry::new(0, Move::NONE, 0, 0, 4, EXACT, false, GENERATION_MASK);
        let newest = Entry::new(0, Move::NONE, 0, 0, 4, EXACT, false, 0);
        assert_eq!(oldest.relative_age(0), 1);
        assert_eq!(newest.relative_age(GENERATION_MASK), GENERATION_MASK as i32);
    }
}
