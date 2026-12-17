//! A small efficiently updatable neural network evaluation (NNUE), after
//! Yu Nasu's design in its simplest modern form: 768 inputs (colour, piece
//! and square, seen from each side) feed one hidden layer of `HIDDEN`
//! clipped linear units per side, and the two halves, the side to move's
//! first, feed one output.
//!
//! The first layer is a sum of one weight column per piece on the board,
//! so a move changes it by a few column additions; `Position` keeps those
//! sums (the accumulator) up to date. Weights are integers: the first
//! layer is scaled by `QA`, the output layer by `QB`.
//!
//! A file stores its own hidden width, from 1 to `HIDDEN` units. `HIDDEN`
//! is the largest supported width (512) and what `train` writes; 64-, 128-
//! and 256-unit files from earlier builds have the same layout and still
//! load. A plain network (`CNN1`) replaces the hand-written evaluation. Its
//! layout, little-endian, is: magic `CNN1`, hidden width (i32), scale (i32),
//! feature weights (`INPUTS * hidden` i16), feature bias (`hidden` i16),
//! output weights (`2 * hidden` i16), output bias (i32).
//!
//! The common widths 64, 128, 256 and 512 have compile-time fixed loops and,
//! on x86_64 with runtime AVX2 detection, AVX2 kernels with an exact scalar
//! fallback. The integer dot products and accumulator updates are the same
//! arithmetic in every path (after Stockfish's NNUE SIMD layers and runtime
//! dispatch: `src/nnue/layers/affine_transform.h` and
//! `src/nnue/nnue_feature_transformer.h` in
//! <https://github.com/official-stockfish/Stockfish/tree/sf_19>).
//!
//! A hybrid network (`CRES`) adds two header words after the scale: a mode
//! (0 replaces, 1 adds a residual correction to the hand-written
//! evaluation, 2 blends the two) and alpha in thousandths (i32, 0 to
//! 1000). The weights follow as in `CNN1`. For mode 1 the score is
//! `hand + alpha * network / 1000`; for mode 2 it is
//! `((1000 - alpha) * hand + alpha * network) / 1000`. Both use centipawns
//! and truncate towards zero. A residual network learns the logit
//! correction to the hand-written evaluation rather than replacing it
//! (residual learning, after He et al., 2016); a blended one averages two
//! predictors, which reduces squared error when they disagree (Krogh and
//! Vedelsby, 1995; Wolpert, 1992).
//!
//! The 768-input feature set needs no king-bucket refresh. HalfKP's
//! king-relative inputs would be about 64 times larger and would need a
//! new file format and a full refresh whenever a king moves.
//!
//! The network is optional. Without one installed the engine uses the
//! hand-written evaluation, and nothing here costs anything.

#![allow(unsafe_code)] // runtime AVX2 kernels below have exact scalar fallbacks

#[cfg(target_arch = "x86_64")]
use std::sync::LazyLock;
use std::sync::OnceLock;

use crate::bitboard::WHITE;
use crate::search::MATE_BOUND;

pub const INPUTS: usize = 768;
/// Largest supported hidden width, and the width `train` writes.
pub const HIDDEN: usize = 512;
pub const QA: i32 = 255;
pub const QB: i32 = 64;
const MAGIC: &[u8; 4] = b"CNN1";
const HYBRID_MAGIC: &[u8; 4] = b"CRES";

/// How a network combines with the hand-written evaluation.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mode {
    /// The network's score replaces the hand-written evaluation.
    Replace,
    /// `hand + alpha * network / 1000`, with the network trained on the
    /// logit correction to the hand-written evaluation.
    Residual,
    /// `((1000 - alpha) * hand + alpha * network) / 1000`.
    Blend,
}

impl Mode {
    fn code(self) -> i32 {
        match self {
            Mode::Replace => 0,
            Mode::Residual => 1,
            Mode::Blend => 2,
        }
    }
}

pub struct Network {
    /// `INPUTS` columns of `hidden()` weights.
    pub feature_weights: Vec<i16>,
    /// The first `hidden()` entries are used.
    pub feature_bias: [i16; HIDDEN],
    /// The side to move's half, then the other side's; the first
    /// `2 * hidden()` entries are used.
    pub output_weights: [i16; 2 * HIDDEN],
    pub output_bias: i32,
    /// Centipawns per unit of output.
    pub scale: i32,
    pub mode: Mode,
    /// Alpha in thousandths; 1000 for a plain `CNN1` network.
    pub alpha_milli: i32,
}

static NETWORK: OnceLock<Network> = OnceLock::new();

/// The installed network, if any.
#[inline]
pub fn network() -> Option<&'static Network> {
    NETWORK.get()
}

/// Installs a network for the rest of the process. Positions created
/// afterwards carry accumulators and are evaluated by it.
pub fn install(bytes: &[u8]) -> Result<(), String> {
    let network = Network::from_bytes(bytes)?;
    NETWORK.set(network).map_err(|_| "a network is already installed".to_string())
}

/// The input a piece switches on, as seen by `perspective`.
#[inline]
pub fn feature(perspective: usize, colour: usize, piece: usize, sq: usize) -> usize {
    let sq = if perspective == WHITE { sq } else { sq ^ 56 };
    ((colour ^ perspective) * 6 + piece) * 64 + sq
}

impl Network {
    /// Hidden width stored in the file, or `feature_weights.len() / INPUTS`
    /// for a network built in memory.
    #[inline]
    pub fn hidden(&self) -> usize {
        self.feature_weights.len() / INPUTS
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Network, String> {
        if bytes.len() < 12 || (&bytes[..4] != MAGIC && &bytes[..4] != HYBRID_MAGIC) {
            return Err(format!("not a network file for this engine ({} bytes)", bytes.len()));
        }
        let int = |at: usize| i32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]);
        let (header, mode, alpha_milli) = if &bytes[..4] == MAGIC {
            (12usize, Mode::Replace, 1000)
        } else {
            if bytes.len() < 20 {
                return Err(format!("hybrid network file is too short ({} bytes)", bytes.len()));
            }
            let mode = match int(12) {
                0 => Mode::Replace,
                1 => Mode::Residual,
                2 => Mode::Blend,
                other => return Err(format!("unknown network mode {other}")),
            };
            let alpha_milli = int(16);
            if !(0..=1000).contains(&alpha_milli) {
                return Err(format!("network alpha {alpha_milli} is outside 0 to 1000"));
            }
            (20usize, mode, alpha_milli)
        };
        let raw_hidden = int(4);
        if raw_hidden <= 0 || raw_hidden as usize > HIDDEN {
            return Err(format!("the network has {raw_hidden} hidden units, the engine supports 1 to {HIDDEN}"));
        }
        let hidden = raw_hidden as usize;
        let expected = header + 2 * (INPUTS * hidden + hidden + 2 * hidden) + 4;
        if bytes.len() != expected {
            return Err(format!(
                "network file has {} bytes, expected {expected} for {hidden} hidden units",
                bytes.len()
            ));
        }
        let mut words = bytes[header..expected - 4].as_chunks::<2>().0.iter().map(|b| i16::from_le_bytes(*b));
        let feature_weights: Vec<i16> = words.by_ref().take(INPUTS * hidden).collect();
        let mut feature_bias = [0; HIDDEN];
        feature_bias[..hidden].iter_mut().for_each(|b| *b = words.next().unwrap_or(0));
        let mut output_weights = [0; 2 * HIDDEN];
        output_weights[..2 * hidden].iter_mut().for_each(|w| *w = words.next().unwrap_or(0));
        Ok(Network {
            feature_weights,
            feature_bias,
            output_weights,
            output_bias: int(expected - 4),
            scale: int(8),
            mode,
            alpha_milli,
        })
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let hidden = self.hidden();
        assert!((1..=HIDDEN).contains(&hidden), "hidden width {hidden} is out of range");
        assert!((0..=1000).contains(&self.alpha_milli), "alpha {} is out of range", self.alpha_milli);
        let plain = self.mode == Mode::Replace && self.alpha_milli == 1000;
        let header = if plain { 12 } else { 20 };
        let mut bytes = Vec::with_capacity(header + 2 * (self.feature_weights.len() + 3 * hidden) + 4);
        bytes.extend_from_slice(if plain { MAGIC } else { HYBRID_MAGIC });
        bytes.extend((hidden as i32).to_le_bytes());
        bytes.extend(self.scale.to_le_bytes());
        if !plain {
            bytes.extend(self.mode.code().to_le_bytes());
            bytes.extend(self.alpha_milli.to_le_bytes());
        }
        let words =
            self.feature_weights.iter().chain(&self.feature_bias[..hidden]).chain(&self.output_weights[..2 * hidden]);
        words.for_each(|w| bytes.extend(w.to_le_bytes()));
        bytes.extend(self.output_bias.to_le_bytes());
        bytes
    }

    /// The accumulator of an empty board, White's half then Black's.
    pub fn empty(&self) -> Vec<i16> {
        let hidden = self.hidden();
        let mut accumulator = Vec::with_capacity(2 * hidden);
        accumulator.extend_from_slice(&self.feature_bias[..hidden]);
        accumulator.extend_from_slice(&self.feature_bias[..hidden]);
        accumulator
    }

    #[inline]
    fn update_half<const H: usize>(accumulator: &mut [i16; H], weights: &[i16; H], add: bool) {
        if add {
            for i in 0..H {
                accumulator[i] = accumulator[i].wrapping_add(weights[i]);
            }
        } else {
            for i in 0..H {
                accumulator[i] = accumulator[i].wrapping_sub(weights[i]);
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[inline]
    fn has_avx2() -> bool {
        static AVX2: LazyLock<bool> = LazyLock::new(|| is_x86_feature_detected!("avx2"));
        *AVX2
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn update_pair_avx2<const H: usize>(
        first: &mut [i16],
        w0: &[i16],
        second: &mut [i16],
        w1: &[i16],
        add: bool,
    ) {
        use std::arch::x86_64::*;
        let first_ptr = first.as_mut_ptr();
        let second_ptr = second.as_mut_ptr();
        let w0_ptr = w0.as_ptr();
        let w1_ptr = w1.as_ptr();
        macro_rules! run {
            ($op:ident) => {
                for (ap, wp) in [(first_ptr, w0_ptr), (second_ptr, w1_ptr)] {
                    let mut i = 0;
                    while i < H {
                        let a = _mm256_loadu_si256(ap.add(i) as *const __m256i);
                        let w = _mm256_loadu_si256(wp.add(i) as *const __m256i);
                        _mm256_storeu_si256(ap.add(i) as *mut __m256i, $op(a, w));
                        i += 16;
                    }
                }
            };
        }
        if add {
            run!(_mm256_add_epi16);
        } else {
            run!(_mm256_sub_epi16);
        }
    }

    #[inline]
    fn update_scalar_width<const H: usize>(
        &self,
        accumulator: &mut [i16],
        colour: usize,
        piece: usize,
        sq: usize,
        add: bool,
    ) {
        let (first, second) = accumulator.split_at_mut(H);
        let second = &mut second[..H];
        let f0 = feature(0, colour, piece, sq) * H;
        let f1 = feature(1, colour, piece, sq) * H;
        let first: &mut [i16; H] = first.try_into().expect("accumulator width");
        let second: &mut [i16; H] = second.try_into().expect("accumulator width");
        let w0: &[i16; H] = (&self.feature_weights[f0..f0 + H]).try_into().expect("weight width");
        let w1: &[i16; H] = (&self.feature_weights[f1..f1 + H]).try_into().expect("weight width");
        Self::update_half::<H>(first, w0, add);
        Self::update_half::<H>(second, w1, add);
    }

    #[inline]
    fn update_width<const H: usize>(&self, accumulator: &mut [i16], colour: usize, piece: usize, sq: usize, add: bool) {
        #[cfg(target_arch = "x86_64")]
        if Self::has_avx2() {
            let (first, second) = accumulator.split_at_mut(H);
            let second = &mut second[..H];
            let f0 = feature(0, colour, piece, sq) * H;
            let f1 = feature(1, colour, piece, sq) * H;
            let w0 = &self.feature_weights[f0..f0 + H];
            let w1 = &self.feature_weights[f1..f1 + H];
            // SAFETY: H is a multiple of 16, slices have H elements and AVX2
            // was detected at runtime.
            unsafe {
                Self::update_pair_avx2::<H>(first, w0, second, w1, add);
            }
            return;
        }
        self.update_scalar_width::<H>(accumulator, colour, piece, sq, add);
    }

    fn update_generic(&self, accumulator: &mut [i16], colour: usize, piece: usize, sq: usize, add: bool) {
        let hidden = self.hidden();
        for perspective in 0..2 {
            let at = feature(perspective, colour, piece, sq) * hidden;
            let weights = &self.feature_weights[at..at + hidden];
            let half = &mut accumulator[perspective * hidden..(perspective + 1) * hidden];
            if add {
                for (a, w) in half.iter_mut().zip(weights) {
                    *a = a.wrapping_add(*w);
                }
            } else {
                for (a, w) in half.iter_mut().zip(weights) {
                    *a = a.wrapping_sub(*w);
                }
            }
        }
    }

    #[inline]
    fn swap_scalar_width<const H: usize>(
        &self,
        accumulator: &mut [i16],
        colour: usize,
        piece: usize,
        from: usize,
        to: usize,
    ) {
        let (first, second) = accumulator.split_at_mut(H);
        let second = &mut second[..H];
        let f0a = feature(0, colour, piece, from) * H;
        let f0b = feature(0, colour, piece, to) * H;
        let f1a = feature(1, colour, piece, from) * H;
        let f1b = feature(1, colour, piece, to) * H;
        let first: &mut [i16; H] = first.try_into().expect("accumulator width");
        let second: &mut [i16; H] = second.try_into().expect("accumulator width");
        let wa: &[i16; H] = (&self.feature_weights[f0a..f0a + H]).try_into().expect("weight width");
        let wb: &[i16; H] = (&self.feature_weights[f0b..f0b + H]).try_into().expect("weight width");
        let wc: &[i16; H] = (&self.feature_weights[f1a..f1a + H]).try_into().expect("weight width");
        let wd: &[i16; H] = (&self.feature_weights[f1b..f1b + H]).try_into().expect("weight width");
        for i in 0..H {
            first[i] = first[i].wrapping_sub(wa[i]).wrapping_add(wb[i]);
            second[i] = second[i].wrapping_sub(wc[i]).wrapping_add(wd[i]);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn swap_pair_avx2<const H: usize>(
        first: &mut [i16],
        from0: &[i16],
        to0: &[i16],
        second: &mut [i16],
        from1: &[i16],
        to1: &[i16],
    ) {
        use std::arch::x86_64::*;
        let first_ptr = first.as_mut_ptr();
        let second_ptr = second.as_mut_ptr();
        let f0_ptr = from0.as_ptr();
        let t0_ptr = to0.as_ptr();
        let f1_ptr = from1.as_ptr();
        let t1_ptr = to1.as_ptr();
        macro_rules! run {
            ($ap:expr, $fp:expr, $tp:expr) => {
                let mut i = 0;
                while i < H {
                    let a = _mm256_loadu_si256($ap.add(i) as *const __m256i);
                    let f = _mm256_loadu_si256($fp.add(i) as *const __m256i);
                    let t = _mm256_loadu_si256($tp.add(i) as *const __m256i);
                    _mm256_storeu_si256($ap.add(i) as *mut __m256i, _mm256_add_epi16(_mm256_sub_epi16(a, f), t));
                    i += 16;
                }
            };
        }
        run!(first_ptr, f0_ptr, t0_ptr);
        run!(second_ptr, f1_ptr, t1_ptr);
    }

    #[inline]
    fn swap_width<const H: usize>(&self, accumulator: &mut [i16], colour: usize, piece: usize, from: usize, to: usize) {
        #[cfg(target_arch = "x86_64")]
        if Self::has_avx2() {
            let (first, second) = accumulator.split_at_mut(H);
            let second = &mut second[..H];
            let f0a = feature(0, colour, piece, from) * H;
            let f0b = feature(0, colour, piece, to) * H;
            let f1a = feature(1, colour, piece, from) * H;
            let f1b = feature(1, colour, piece, to) * H;
            let from0 = &self.feature_weights[f0a..f0a + H];
            let to0 = &self.feature_weights[f0b..f0b + H];
            let from1 = &self.feature_weights[f1a..f1a + H];
            let to1 = &self.feature_weights[f1b..f1b + H];
            // SAFETY: H is a multiple of 16, slices have H elements and AVX2
            // was detected at runtime.
            unsafe {
                Self::swap_pair_avx2::<H>(first, from0, to0, second, from1, to1);
            }
            return;
        }
        self.swap_scalar_width::<H>(accumulator, colour, piece, from, to);
    }

    fn swap_generic(&self, accumulator: &mut [i16], colour: usize, piece: usize, from: usize, to: usize) {
        let hidden = self.hidden();
        for perspective in 0..2 {
            let a = feature(perspective, colour, piece, from) * hidden;
            let b = feature(perspective, colour, piece, to) * hidden;
            let half = &mut accumulator[perspective * hidden..(perspective + 1) * hidden];
            for i in 0..hidden {
                half[i] = half[i].wrapping_sub(self.feature_weights[a + i]).wrapping_add(self.feature_weights[b + i]);
            }
        }
    }

    /// Moves a piece in the accumulator without touching the source square's
    /// intermediate state: subtract its weight column and add the target's.
    #[inline]
    pub fn swap(&self, accumulator: &mut [i16], colour: usize, piece: usize, from: usize, to: usize) {
        match self.hidden() {
            64 => self.swap_width::<64>(accumulator, colour, piece, from, to),
            128 => self.swap_width::<128>(accumulator, colour, piece, from, to),
            256 => self.swap_width::<256>(accumulator, colour, piece, from, to),
            512 => self.swap_width::<512>(accumulator, colour, piece, from, to),
            _ => self.swap_generic(accumulator, colour, piece, from, to),
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn capture_scalar_width<const H: usize>(
        &self,
        accumulator: &mut [i16],
        colour: usize,
        piece: usize,
        from: usize,
        to: usize,
        victim_colour: usize,
        victim_piece: usize,
        victim_sq: usize,
    ) {
        let (first, second) = accumulator.split_at_mut(H);
        let second = &mut second[..H];
        let f0a = feature(0, colour, piece, from) * H;
        let f0b = feature(0, colour, piece, to) * H;
        let f0c = feature(0, victim_colour, victim_piece, victim_sq) * H;
        let f1a = feature(1, colour, piece, from) * H;
        let f1b = feature(1, colour, piece, to) * H;
        let f1c = feature(1, victim_colour, victim_piece, victim_sq) * H;
        let first: &mut [i16; H] = first.try_into().expect("accumulator width");
        let second: &mut [i16; H] = second.try_into().expect("accumulator width");
        let from0: &[i16; H] = (&self.feature_weights[f0a..f0a + H]).try_into().expect("weight width");
        let to0: &[i16; H] = (&self.feature_weights[f0b..f0b + H]).try_into().expect("weight width");
        let cap0: &[i16; H] = (&self.feature_weights[f0c..f0c + H]).try_into().expect("weight width");
        let from1: &[i16; H] = (&self.feature_weights[f1a..f1a + H]).try_into().expect("weight width");
        let to1: &[i16; H] = (&self.feature_weights[f1b..f1b + H]).try_into().expect("weight width");
        let cap1: &[i16; H] = (&self.feature_weights[f1c..f1c + H]).try_into().expect("weight width");
        for i in 0..H {
            first[i] = first[i].wrapping_sub(cap0[i]).wrapping_sub(from0[i]).wrapping_add(to0[i]);
            second[i] = second[i].wrapping_sub(cap1[i]).wrapping_sub(from1[i]).wrapping_add(to1[i]);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn capture_pair_avx2<const H: usize>(
        first: &mut [i16],
        from0: &[i16],
        to0: &[i16],
        cap0: &[i16],
        second: &mut [i16],
        from1: &[i16],
        to1: &[i16],
        cap1: &[i16],
    ) {
        use std::arch::x86_64::*;
        let first_ptr = first.as_mut_ptr();
        let second_ptr = second.as_mut_ptr();
        macro_rules! run {
            ($ap:expr, $fp:expr, $tp:expr, $cp:expr) => {
                let mut i = 0;
                while i < H {
                    let a = _mm256_loadu_si256($ap.add(i) as *const __m256i);
                    let f = _mm256_loadu_si256($fp.add(i) as *const __m256i);
                    let t = _mm256_loadu_si256($tp.add(i) as *const __m256i);
                    let c = _mm256_loadu_si256($cp.add(i) as *const __m256i);
                    let r = _mm256_add_epi16(_mm256_sub_epi16(_mm256_sub_epi16(a, c), f), t);
                    _mm256_storeu_si256($ap.add(i) as *mut __m256i, r);
                    i += 16;
                }
            };
        }
        run!(first_ptr, from0.as_ptr(), to0.as_ptr(), cap0.as_ptr());
        run!(second_ptr, from1.as_ptr(), to1.as_ptr(), cap1.as_ptr());
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn capture_width<const H: usize>(
        &self,
        accumulator: &mut [i16],
        colour: usize,
        piece: usize,
        from: usize,
        to: usize,
        victim_colour: usize,
        victim_piece: usize,
        victim_sq: usize,
    ) {
        #[cfg(target_arch = "x86_64")]
        if Self::has_avx2() {
            let (first, second) = accumulator.split_at_mut(H);
            let second = &mut second[..H];
            let f0a = feature(0, colour, piece, from) * H;
            let f0b = feature(0, colour, piece, to) * H;
            let f0c = feature(0, victim_colour, victim_piece, victim_sq) * H;
            let f1a = feature(1, colour, piece, from) * H;
            let f1b = feature(1, colour, piece, to) * H;
            let f1c = feature(1, victim_colour, victim_piece, victim_sq) * H;
            let from0 = &self.feature_weights[f0a..f0a + H];
            let to0 = &self.feature_weights[f0b..f0b + H];
            let cap0 = &self.feature_weights[f0c..f0c + H];
            let from1 = &self.feature_weights[f1a..f1a + H];
            let to1 = &self.feature_weights[f1b..f1b + H];
            let cap1 = &self.feature_weights[f1c..f1c + H];
            // SAFETY: H is a multiple of 16, slices have H elements and AVX2
            // was detected at runtime.
            unsafe {
                Self::capture_pair_avx2::<H>(first, from0, to0, cap0, second, from1, to1, cap1);
            }
            return;
        }
        self.capture_scalar_width::<H>(accumulator, colour, piece, from, to, victim_colour, victim_piece, victim_sq);
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn capture_generic(
        &self,
        accumulator: &mut [i16],
        colour: usize,
        piece: usize,
        from: usize,
        to: usize,
        victim_colour: usize,
        victim_piece: usize,
        victim_sq: usize,
    ) {
        let hidden = self.hidden();
        for perspective in 0..2 {
            let a = feature(perspective, colour, piece, from) * hidden;
            let b = feature(perspective, colour, piece, to) * hidden;
            let c = feature(perspective, victim_colour, victim_piece, victim_sq) * hidden;
            let half = &mut accumulator[perspective * hidden..(perspective + 1) * hidden];
            for i in 0..hidden {
                half[i] = half[i]
                    .wrapping_sub(self.feature_weights[c + i])
                    .wrapping_sub(self.feature_weights[a + i])
                    .wrapping_add(self.feature_weights[b + i]);
            }
        }
    }

    /// Updates the accumulator for a capture: removes the captured piece,
    /// moves the capturing piece, all in one pass.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn capture(
        &self,
        accumulator: &mut [i16],
        colour: usize,
        piece: usize,
        from: usize,
        to: usize,
        victim_colour: usize,
        victim_piece: usize,
        victim_sq: usize,
    ) {
        match self.hidden() {
            64 => {
                self.capture_width::<64>(accumulator, colour, piece, from, to, victim_colour, victim_piece, victim_sq)
            }
            128 => {
                self.capture_width::<128>(accumulator, colour, piece, from, to, victim_colour, victim_piece, victim_sq)
            }
            256 => {
                self.capture_width::<256>(accumulator, colour, piece, from, to, victim_colour, victim_piece, victim_sq)
            }
            512 => {
                self.capture_width::<512>(accumulator, colour, piece, from, to, victim_colour, victim_piece, victim_sq)
            }
            _ => self.capture_generic(accumulator, colour, piece, from, to, victim_colour, victim_piece, victim_sq),
        }
    }

    #[inline]
    pub fn add(&self, accumulator: &mut [i16], colour: usize, piece: usize, sq: usize) {
        match self.hidden() {
            64 => self.update_width::<64>(accumulator, colour, piece, sq, true),
            128 => self.update_width::<128>(accumulator, colour, piece, sq, true),
            256 => self.update_width::<256>(accumulator, colour, piece, sq, true),
            512 => self.update_width::<512>(accumulator, colour, piece, sq, true),
            _ => self.update_generic(accumulator, colour, piece, sq, true),
        }
    }

    #[inline]
    pub fn remove(&self, accumulator: &mut [i16], colour: usize, piece: usize, sq: usize) {
        match self.hidden() {
            64 => self.update_width::<64>(accumulator, colour, piece, sq, false),
            128 => self.update_width::<128>(accumulator, colour, piece, sq, false),
            256 => self.update_width::<256>(accumulator, colour, piece, sq, false),
            512 => self.update_width::<512>(accumulator, colour, piece, sq, false),
            _ => self.update_generic(accumulator, colour, piece, sq, false),
        }
    }

    /// Dot product of one accumulator half with its output weights, fixed at
    /// compile-time width for the common widths. Widths up to 256 fit in an
    /// i32 partial; 512 is accumulated in i64 to stay exact.
    #[inline]
    fn dot_scalar<const H: usize>(values: &[i16; H], weights: &[i16; H]) -> i64 {
        if H <= 256 {
            let mut partial = 0i32;
            for i in 0..H {
                partial += (values[i] as i32).clamp(0, QA) * weights[i] as i32;
            }
            partial as i64
        } else {
            let mut total = 0i64;
            for i in 0..H {
                total += ((values[i] as i32).clamp(0, QA) * weights[i] as i32) as i64;
            }
            total
        }
    }

    #[inline]
    fn output_sum_scalar<const H: usize>(&self, accumulator: &[i16], side: usize) -> i64 {
        let (first, second) = if side == WHITE {
            (&accumulator[..H], &accumulator[H..2 * H])
        } else {
            (&accumulator[H..2 * H], &accumulator[..H])
        };
        let first: &[i16; H] = first.try_into().expect("accumulator width");
        let second: &[i16; H] = second.try_into().expect("accumulator width");
        let w0: &[i16; H] = (&self.output_weights[..H]).try_into().expect("output weight width");
        let w1: &[i16; H] = (&self.output_weights[H..2 * H]).try_into().expect("output weight width");
        Self::dot_scalar(first, w0) + Self::dot_scalar(second, w1)
    }

    fn output_sum_generic(&self, accumulator: &[i16], side: usize, hidden: usize) -> i64 {
        let weights = &self.output_weights[..2 * hidden];
        let mut sum = 0i64;
        for (perspective, weights) in [side, side ^ 1].into_iter().zip(weights.chunks_exact(hidden)) {
            let half = &accumulator[perspective * hidden..(perspective + 1) * hidden];
            let mut partial = 0i64;
            for (a, w) in half.iter().zip(weights) {
                partial += ((*a as i32).clamp(0, QA) * *w as i32) as i64;
            }
            sum += partial;
        }
        sum
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn dot_avx2<const H: usize>(values: &[i16; H], weights: &[i16; H]) -> i64 {
        use std::arch::x86_64::*;
        debug_assert_eq!(H % 16, 0);
        let zero = _mm256_setzero_si256();
        let qa = _mm256_set1_epi16(QA as i16);
        let mut acc = _mm256_setzero_si256();
        let values = values.as_ptr();
        let weights = weights.as_ptr();
        let mut i = 0;
        while i < H {
            let v = _mm256_loadu_si256(values.add(i) as *const __m256i);
            let w = _mm256_loadu_si256(weights.add(i) as *const __m256i);
            let clipped = _mm256_min_epi16(_mm256_max_epi16(v, zero), qa);
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(clipped, w));
            i += 16;
        }
        let mut lanes = [0i32; 8];
        _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, acc);
        let mut sum = 0i64;
        for &lane in &lanes {
            sum += lane as i64;
        }
        sum
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn evaluate_avx2<const H: usize>(&self, accumulator: &[i16], side: usize) -> i32 {
        let (first, second) = if side == WHITE {
            (&accumulator[..H], &accumulator[H..2 * H])
        } else {
            (&accumulator[H..2 * H], &accumulator[..H])
        };
        let first: &[i16; H] = first.try_into().expect("accumulator width");
        let second: &[i16; H] = second.try_into().expect("accumulator width");
        let w0: &[i16; H] = (&self.output_weights[..H]).try_into().expect("output weight width");
        let w1: &[i16; H] = (&self.output_weights[H..2 * H]).try_into().expect("output weight width");
        let sum = Self::dot_avx2(first, w0) + Self::dot_avx2(second, w1);
        self.finish_score(sum)
    }

    /// Centipawns from the integer output sum before scaling, clamped to the
    /// non-mate range.
    #[inline]
    fn finish_score(&self, sum: i64) -> i32 {
        // The sum is at most 2 * 512 * 255 * 32767 (8.56e9), which fits i64.
        // With an extreme i32 scale the product can exceed i64, but saturation
        // occurs only far past the clamp bound and keeps the same sign.
        let product = sum.saturating_add(self.output_bias as i64).saturating_mul(self.scale as i64);
        let score = product / (QA * QB) as i64;
        let bound = MATE_BOUND as i64 - 1;
        score.clamp(-bound, bound) as i32
    }

    /// The scalar width-specialized or generic path, exposed for parity tests.
    fn evaluate_scalar_width(&self, accumulator: &[i16], side: usize, hidden: usize) -> i32 {
        let sum = match hidden {
            64 => self.output_sum_scalar::<64>(accumulator, side),
            128 => self.output_sum_scalar::<128>(accumulator, side),
            256 => self.output_sum_scalar::<256>(accumulator, side),
            512 => self.output_sum_scalar::<512>(accumulator, side),
            _ => self.output_sum_generic(accumulator, side, hidden),
        };
        self.finish_score(sum)
    }

    #[cfg(target_arch = "x86_64")]
    fn evaluate_avx2_dispatch(&self, accumulator: &[i16], side: usize, hidden: usize) -> Option<i32> {
        if !Self::has_avx2() {
            return None;
        }
        Some(match hidden {
            64 => unsafe { self.evaluate_avx2::<64>(accumulator, side) },
            128 => unsafe { self.evaluate_avx2::<128>(accumulator, side) },
            256 => unsafe { self.evaluate_avx2::<256>(accumulator, side) },
            512 => unsafe { self.evaluate_avx2::<512>(accumulator, side) },
            _ => return None,
        })
    }

    /// Centipawns for the side to move.
    #[inline]
    pub fn evaluate(&self, accumulator: &[i16], side: usize) -> i32 {
        let hidden = self.hidden();
        #[cfg(target_arch = "x86_64")]
        if let Some(score) = self.evaluate_avx2_dispatch(accumulator, side, hidden) {
            return score;
        }
        self.evaluate_scalar_width(accumulator, side, hidden)
    }

    /// Combines the network's score with the hand-written score in
    /// centipawns, for the side to move.
    #[inline]
    pub fn combine(&self, network: i32, hand: i32) -> i32 {
        match (self.mode, self.alpha_milli) {
            (Mode::Replace, _) | (Mode::Residual, 0) | (Mode::Blend, 1000) => network,
            (Mode::Residual, 1000) => (hand as i64 + network as i64) as i32,
            (Mode::Blend, 0) => hand,
            (Mode::Residual, alpha) => (hand as i64 + (network as i64 * alpha as i64) / 1000) as i32,
            (Mode::Blend, alpha) => {
                ((((1000 - alpha) as i64) * hand as i64 + alpha as i64 * network as i64) / 1000) as i32
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitboard::{BISHOP, BLACK, KING, KNIGHT, PAWN, QUEEN, ROOK, WHITE};

    fn next(seed: &mut u64) -> u64 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        *seed
    }

    fn test_network(hidden: usize, seed: u64) -> Network {
        let mut rng = seed;
        let feature_weights =
            (0..INPUTS * hidden).map(|i| (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) as i16).collect();
        let mut feature_bias = [0i16; HIDDEN];
        for b in &mut feature_bias[..hidden] {
            *b = next(&mut rng) as i16;
        }
        let mut output_weights = [0i16; 2 * HIDDEN];
        for w in &mut output_weights[..2 * hidden] {
            *w = next(&mut rng) as i16;
        }
        Network {
            feature_weights,
            feature_bias,
            output_weights,
            output_bias: -1_234_567,
            scale: 270,
            mode: Mode::Residual,
            alpha_milli: 1000,
        }
    }

    fn reference_combine(mode: Mode, alpha_milli: i32, network: i32, hand: i32) -> i32 {
        let alpha = alpha_milli as i128;
        let (network, hand) = (network as i128, hand as i128);
        match mode {
            Mode::Replace => network as i32,
            Mode::Residual => (hand + network * alpha / 1000) as i32,
            Mode::Blend => (((1000 - alpha) * hand + alpha * network) / 1000) as i32,
        }
    }

    #[test]
    fn width_paths_match_for_all_widths_sides_and_modes() {
        for hidden in [64usize, 128, 256, 512] {
            let mut net = test_network(hidden, 0x2545_f491_4f6c_dd1d ^ hidden as u64);
            let mut rng = 0x1234_5678_9abc_def0u64;
            let accumulator: Vec<i16> = (0..2 * hidden).map(|_| next(&mut rng) as i16).collect();
            for side in [WHITE, BLACK] {
                let generic = net.finish_score(net.output_sum_generic(&accumulator, side, hidden));
                let scalar = net.evaluate_scalar_width(&accumulator, side, hidden);
                let dispatched = net.evaluate(&accumulator, side);
                assert_eq!(generic, scalar, "generic vs scalar H={hidden} side={side}");
                assert_eq!(dispatched, scalar, "dispatched vs scalar H={hidden} side={side}");
                #[cfg(target_arch = "x86_64")]
                if Network::has_avx2() {
                    let simd = net.evaluate_avx2_dispatch(&accumulator, side, hidden).expect("AVX2 width");
                    assert_eq!(simd, scalar, "AVX2 vs scalar H={hidden} side={side}");
                }
                for (mode, alpha_milli) in
                    [(Mode::Replace, 1000), (Mode::Residual, 1000), (Mode::Residual, 600), (Mode::Blend, 500)]
                {
                    net.mode = mode;
                    net.alpha_milli = alpha_milli;
                    let hand = (next(&mut rng) as i32) % 2000;
                    let expected = reference_combine(mode, alpha_milli, scalar, hand);
                    assert_eq!(net.combine(scalar, hand), expected, "combine scalar {mode:?} H={hidden}");
                    assert_eq!(net.combine(dispatched, hand), expected, "combine dispatched {mode:?} H={hidden}");
                }
            }
        }
    }

    #[test]
    fn extreme_weights_at_each_width_match_wide_reference() {
        for hidden in [64usize, 128, 256, 512] {
            let mut net = test_network(hidden, hidden as u64);
            for w in &mut net.output_weights[..2 * hidden] {
                *w = i16::MAX;
            }
            net.output_bias = i32::MAX;
            net.scale = i32::MAX;
            let accumulator = vec![QA as i16; 2 * hidden];
            for side in [WHITE, BLACK] {
                let mut sum = 0i128;
                let weights = &net.output_weights[..2 * hidden];
                for (i, perspective) in [side, side ^ 1].into_iter().enumerate() {
                    let half = &accumulator[perspective * hidden..(perspective + 1) * hidden];
                    let w = &weights[i * hidden..(i + 1) * hidden];
                    sum += half.iter().zip(w).map(|(&a, &w)| (a as i32).clamp(0, QA) as i128 * w as i128).sum::<i128>();
                }
                let wide = ((sum + net.output_bias as i128) * net.scale as i128 / (QA * QB) as i128)
                    .clamp(-(MATE_BOUND as i128 - 1), MATE_BOUND as i128 - 1) as i32;
                assert_eq!(net.evaluate(&accumulator, side), wide, "extreme H={hidden} side={side}");
                #[cfg(target_arch = "x86_64")]
                if Network::has_avx2() {
                    assert_eq!(net.evaluate_avx2_dispatch(&accumulator, side, hidden), Some(wide));
                }
            }
        }
    }

    fn naive_update(net: &Network, accumulator: &mut [i16], colour: usize, piece: usize, sq: usize, add: bool) {
        let hidden = net.hidden();
        for perspective in 0..2 {
            let at = feature(perspective, colour, piece, sq) * hidden;
            let weights = &net.feature_weights[at..at + hidden];
            let half = &mut accumulator[perspective * hidden..(perspective + 1) * hidden];
            for (a, w) in half.iter_mut().zip(weights) {
                *a = if add { a.wrapping_add(*w) } else { a.wrapping_sub(*w) };
            }
        }
    }

    #[test]
    fn accumulator_scalar_and_dispatched_paths_match_naive() {
        for hidden in [64usize, 128, 256, 512] {
            let net = test_network(hidden, 0xdead_beef_cafe_f00d ^ hidden as u64);
            let mut rng = 0x0f0f_1234_5678_9abc_u64;
            let base: Vec<i16> = (0..2 * hidden).map(|_| next(&mut rng) as i16).collect();
            let mut expected = base.clone();
            let mut scalar = base.clone();
            let mut dispatched = base.clone();
            let actions = [
                (WHITE, PAWN, 12, true),
                (BLACK, KNIGHT, 42, true),
                (WHITE, QUEEN, 3, true),
                (BLACK, BISHOP, 60, false),
                (WHITE, ROOK, 7, false),
                (BLACK, KING, 59, false),
            ];
            for &(colour, piece, sq, add) in &actions {
                naive_update(&net, &mut expected, colour, piece, sq, add);
                match hidden {
                    64 => net.update_scalar_width::<64>(&mut scalar, colour, piece, sq, add),
                    128 => net.update_scalar_width::<128>(&mut scalar, colour, piece, sq, add),
                    256 => net.update_scalar_width::<256>(&mut scalar, colour, piece, sq, add),
                    512 => net.update_scalar_width::<512>(&mut scalar, colour, piece, sq, add),
                    _ => unreachable!(),
                }
                if add {
                    net.add(&mut dispatched, colour, piece, sq);
                } else {
                    net.remove(&mut dispatched, colour, piece, sq);
                }
                assert_eq!(scalar, expected, "scalar accumulator H={hidden} add={add}");
                assert_eq!(dispatched, expected, "dispatched accumulator H={hidden} add={add}");
            }
        }
    }

    #[test]
    fn fused_swap_and_capture_match_separate_updates() {
        for hidden in [64usize, 128, 256, 512, 100] {
            let net = test_network(hidden, 0x1234_5678_9abc_def0 ^ hidden as u64);
            let mut rng = 0x0f0f_1234_5678_9abc_u64;
            let base: Vec<i16> = (0..2 * hidden).map(|_| next(&mut rng) as i16).collect();
            let (colour, piece, from, to) = (WHITE, KNIGHT, 12, 28);
            let (victim_colour, victim_piece, victim_sq) = (BLACK, BISHOP, 28);

            let mut expected = base.clone();
            naive_update(&net, &mut expected, colour, piece, from, false);
            naive_update(&net, &mut expected, colour, piece, to, true);
            let mut dispatched = base.clone();
            net.swap(&mut dispatched, colour, piece, from, to);
            assert_eq!(dispatched, expected, "dispatched swap H={hidden}");
            if matches!(hidden, 64 | 128 | 256 | 512) {
                let mut scalar = base.clone();
                match hidden {
                    64 => net.swap_scalar_width::<64>(&mut scalar, colour, piece, from, to),
                    128 => net.swap_scalar_width::<128>(&mut scalar, colour, piece, from, to),
                    256 => net.swap_scalar_width::<256>(&mut scalar, colour, piece, from, to),
                    512 => net.swap_scalar_width::<512>(&mut scalar, colour, piece, from, to),
                    _ => unreachable!(),
                }
                assert_eq!(scalar, expected, "scalar swap H={hidden}");
            }

            let mut expected = base.clone();
            naive_update(&net, &mut expected, victim_colour, victim_piece, victim_sq, false);
            naive_update(&net, &mut expected, colour, piece, from, false);
            naive_update(&net, &mut expected, colour, piece, to, true);
            let mut dispatched = base.clone();
            net.capture(&mut dispatched, colour, piece, from, to, victim_colour, victim_piece, victim_sq);
            assert_eq!(dispatched, expected, "dispatched capture H={hidden}");
            if matches!(hidden, 64 | 128 | 256 | 512) {
                let mut scalar = base.clone();
                match hidden {
                    64 => net.capture_scalar_width::<64>(
                        &mut scalar,
                        colour,
                        piece,
                        from,
                        to,
                        victim_colour,
                        victim_piece,
                        victim_sq,
                    ),
                    128 => net.capture_scalar_width::<128>(
                        &mut scalar,
                        colour,
                        piece,
                        from,
                        to,
                        victim_colour,
                        victim_piece,
                        victim_sq,
                    ),
                    256 => net.capture_scalar_width::<256>(
                        &mut scalar,
                        colour,
                        piece,
                        from,
                        to,
                        victim_colour,
                        victim_piece,
                        victim_sq,
                    ),
                    512 => net.capture_scalar_width::<512>(
                        &mut scalar,
                        colour,
                        piece,
                        from,
                        to,
                        victim_colour,
                        victim_piece,
                        victim_sq,
                    ),
                    _ => unreachable!(),
                }
                assert_eq!(scalar, expected, "scalar capture H={hidden}");
            }
        }
    }
}
