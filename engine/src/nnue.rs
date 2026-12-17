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
//! is the largest supported width and what `train` writes; 64-unit files
//! from earlier builds have the same layout and still load. A plain
//! network (`CNN1`) replaces the hand-written evaluation. Its layout,
//! little-endian, is: magic `CNN1`, hidden width (i32), scale (i32),
//! feature weights (`INPUTS * hidden` i16), feature bias (`hidden` i16),
//! output weights (`2 * hidden` i16), output bias (i32).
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

use std::sync::OnceLock;

use crate::bitboard::WHITE;
use crate::search::MATE_BOUND;

pub const INPUTS: usize = 768;
/// Largest supported hidden width, and the width `train` writes.
pub const HIDDEN: usize = 256;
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
    fn update_64(accumulator: &mut [i16], weights: &[i16], add: bool) {
        let half: &mut [i16; 64] = (&mut accumulator[..64]).try_into().expect("accumulator width");
        let weights: &[i16; 64] = (&weights[..64]).try_into().expect("weight width");
        if add {
            for i in 0..64 {
                half[i] = half[i].wrapping_add(weights[i]);
            }
        } else {
            for i in 0..64 {
                half[i] = half[i].wrapping_sub(weights[i]);
            }
        }
    }

    #[inline]
    pub fn add(&self, accumulator: &mut [i16], colour: usize, piece: usize, sq: usize) {
        let hidden = self.hidden();
        if hidden == 64 {
            for perspective in 0..2 {
                let at = feature(perspective, colour, piece, sq) * 64;
                Self::update_64(
                    &mut accumulator[perspective * 64..(perspective + 1) * 64],
                    &self.feature_weights[at..at + 64],
                    true,
                );
            }
            return;
        }
        for perspective in 0..2 {
            let at = feature(perspective, colour, piece, sq) * hidden;
            let weights = &self.feature_weights[at..at + hidden];
            let half = &mut accumulator[perspective * hidden..(perspective + 1) * hidden];
            for (a, w) in half.iter_mut().zip(weights) {
                *a = a.wrapping_add(*w);
            }
        }
    }

    #[inline]
    pub fn remove(&self, accumulator: &mut [i16], colour: usize, piece: usize, sq: usize) {
        let hidden = self.hidden();
        if hidden == 64 {
            for perspective in 0..2 {
                let at = feature(perspective, colour, piece, sq) * 64;
                Self::update_64(
                    &mut accumulator[perspective * 64..(perspective + 1) * 64],
                    &self.feature_weights[at..at + 64],
                    false,
                );
            }
            return;
        }
        for perspective in 0..2 {
            let at = feature(perspective, colour, piece, sq) * hidden;
            let weights = &self.feature_weights[at..at + hidden];
            let half = &mut accumulator[perspective * hidden..(perspective + 1) * hidden];
            for (a, w) in half.iter_mut().zip(weights) {
                *a = a.wrapping_sub(*w);
            }
        }
    }

    /// Dot product of one accumulator half with its output weights, fixed at
    /// a compile-time width when the common width 64 is used.
    #[inline]
    fn dot<const H: usize>(values: &[i16], weights: &[i16]) -> i32 {
        let values: &[i16; H] = values[..H].try_into().expect("output slice width");
        let weights: &[i16; H] = weights[..H].try_into().expect("output slice width");
        let mut sum = 0i32;
        for i in 0..H {
            sum += (values[i] as i32).clamp(0, QA) * weights[i] as i32;
        }
        sum
    }

    /// Centipawns for the side to move.
    #[inline]
    pub fn evaluate(&self, accumulator: &[i16], side: usize) -> i32 {
        let hidden = self.hidden();
        let mut sum = 0i64;
        if hidden == 64 {
            let (first, second) = if side == WHITE {
                (&accumulator[..64], &accumulator[64..128])
            } else {
                (&accumulator[64..128], &accumulator[..64])
            };
            let first = Self::dot::<64>(first, &self.output_weights[..64]);
            let second = Self::dot::<64>(second, &self.output_weights[64..128]);
            sum = first as i64 + second as i64;
        } else {
            let weights = &self.output_weights[..2 * hidden];
            for (perspective, weights) in [side, side ^ 1].into_iter().zip(weights.chunks_exact(hidden)) {
                let half = &accumulator[perspective * hidden..(perspective + 1) * hidden];
                let mut partial = 0i32;
                for (a, w) in half.iter().zip(weights) {
                    partial += (*a as i32).clamp(0, QA) * *w as i32;
                }
                sum += partial as i64;
            }
        }
        // 64-bit is enough: the sum is at most 2 * 256 * 255 * 32767 and
        // with any i32 scale the product stays inside i64 (saturation only
        // matters for impossible wider networks, where the result still
        // clamps to the same bound).
        let product = sum.saturating_add(self.output_bias as i64).saturating_mul(self.scale as i64);
        let score = product / (QA * QB) as i64;
        let bound = MATE_BOUND as i64 - 1;
        score.clamp(-bound, bound) as i32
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
