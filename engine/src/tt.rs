//! The transposition table: results of earlier searches, grouped in
//! cache-line buckets of four entries each. A probe checks the keys of all
//! entries in the bucket; a store replaces the shallowest, oldest entry,
//! keeps a known best move, and ages entries once per search.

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

#[derive(Clone, Copy, Default)]
#[repr(align(64))]
struct Bucket {
    entries: [Entry; BUCKET_SIZE],
}

pub struct Table {
    buckets: Vec<Bucket>,
    generation: u8,
}

impl Table {
    pub fn new(megabytes: usize) -> Table {
        let wanted = megabytes.max(1) * 1024 * 1024 / std::mem::size_of::<Bucket>();
        // The largest power of two that fits, so a mask picks the bucket.
        let buckets = 1usize << wanted.ilog2();
        Table { buckets: crate::pages::large_vec(buckets, Bucket::default()), generation: 0 }
    }

    pub fn clear(&mut self) {
        self.buckets.fill(Bucket::default());
        self.generation = 0;
    }

    /// Starts a new search; entries from earlier searches become one older.
    pub fn new_search(&mut self) {
        self.generation = (self.generation + 1) & GENERATION_MASK;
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

    #[inline]
    pub fn probe(&mut self, hash: u64) -> Option<Entry> {
        let index = self.bucket_index(hash);
        let key = Self::key(hash);
        let generation = self.generation;
        for entry in &mut self.buckets[index].entries {
            // Compare the key first so probes that miss the bucket's other
            // entries do not touch their metadata.
            if entry.key == key && !entry.is_empty() {
                // A hit in this search is still useful: refresh its age.
                entry.meta = (entry.meta & !GENERATION_MASK) | generation;
                return Some(*entry);
            }
        }
        None
    }

    #[allow(clippy::too_many_arguments)]
    pub fn store(&mut self, hash: u64, best: Move, score: i32, eval: i32, depth: i32, bound: u8, pv: bool) {
        let index = self.bucket_index(hash);
        let key = Self::key(hash);
        let generation = self.generation;
        let bucket = &mut self.buckets[index];
        let (score, eval) = (score as i16, eval as i16);
        let depth8 = depth.clamp(0, u8::MAX as i32) as u8;

        if let Some(slot) = bucket.entries.iter().position(|e| e.key == key && !e.is_empty()) {
            let old = bucket.entries[slot];
            // Keep a known best move when the new search found none.
            let best = if best == Move::NONE { old.best } else { best };
            if bound == EXACT || depth + PV_BONUS * pv as i32 + SAME_KEY_SLACK >= old.depth as i32 {
                bucket.entries[slot] = Entry::new(key, best, score, eval, depth8, bound, pv, generation);
            } else if old.best == Move::NONE && best != Move::NONE {
                bucket.entries[slot].best = best;
            }
            return;
        }

        let slot = if let Some(slot) = bucket.entries.iter().position(|e| e.is_empty()) {
            slot
        } else {
            let mut victim = 0;
            let mut lowest = bucket.entries[0].value(generation);
            for (i, entry) in bucket.entries.iter().enumerate().skip(1) {
                let value = entry.value(generation);
                if value < lowest {
                    lowest = value;
                    victim = i;
                }
            }
            victim
        };
        bucket.entries[slot] = Entry::new(key, best, score, eval, depth8, bound, pv, generation);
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
        let mut table = Table::new(1);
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
    fn replaces_the_shallowest_entry_in_a_full_bucket() {
        let mut table = Table::new(1);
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
        let mut table = Table::new(1);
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
        let mut table = Table::new(1);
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
        let mut table = Table::new(1);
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
        let mut table = Table::new(1);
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
        let mut table = Table::new(1);
        table.generation = GENERATION_MASK;
        table.new_search();
        assert_eq!(table.generation, 0);
        let oldest = Entry::new(0, Move::NONE, 0, 0, 4, EXACT, false, GENERATION_MASK);
        let newest = Entry::new(0, Move::NONE, 0, 0, 4, EXACT, false, 0);
        assert_eq!(oldest.relative_age(0), 1);
        assert_eq!(newest.relative_age(GENERATION_MASK), GENERATION_MASK as i32);
    }
}
