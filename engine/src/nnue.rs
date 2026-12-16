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
//! from earlier builds have the same layout and still load. The layout,
//! little-endian, is: magic `CNN1`, hidden width (i32), scale (i32),
//! feature weights (`INPUTS * hidden` i16), feature bias (`hidden` i16),
//! output weights (`2 * hidden` i16), output bias (i32).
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
        if bytes.len() < 12 || &bytes[..4] != MAGIC {
            return Err(format!("not a network file for this engine ({} bytes)", bytes.len()));
        }
        let int = |at: usize| i32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]);
        let raw_hidden = int(4);
        if raw_hidden <= 0 || raw_hidden as usize > HIDDEN {
            return Err(format!("the network has {raw_hidden} hidden units, the engine supports 1 to {HIDDEN}"));
        }
        let hidden = raw_hidden as usize;
        let expected = 12 + 2 * (INPUTS * hidden + hidden + 2 * hidden) + 4;
        if bytes.len() != expected {
            return Err(format!(
                "network file has {} bytes, expected {expected} for {hidden} hidden units",
                bytes.len()
            ));
        }
        let mut words = bytes[12..expected - 4].as_chunks::<2>().0.iter().map(|b| i16::from_le_bytes(*b));
        let feature_weights: Vec<i16> = words.by_ref().take(INPUTS * hidden).collect();
        let mut feature_bias = [0; HIDDEN];
        feature_bias[..hidden].iter_mut().for_each(|b| *b = words.next().unwrap_or(0));
        let mut output_weights = [0; 2 * HIDDEN];
        output_weights[..2 * hidden].iter_mut().for_each(|w| *w = words.next().unwrap_or(0));
        Ok(Network { feature_weights, feature_bias, output_weights, output_bias: int(expected - 4), scale: int(8) })
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let hidden = self.hidden();
        assert!((1..=HIDDEN).contains(&hidden), "hidden width {hidden} is out of range");
        let mut bytes = Vec::with_capacity(12 + 2 * (self.feature_weights.len() + 3 * hidden) + 4);
        bytes.extend(MAGIC);
        bytes.extend((hidden as i32).to_le_bytes());
        bytes.extend(self.scale.to_le_bytes());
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
    pub fn add(&self, accumulator: &mut [i16], colour: usize, piece: usize, sq: usize) {
        let hidden = self.hidden();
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
        for perspective in 0..2 {
            let at = feature(perspective, colour, piece, sq) * hidden;
            let weights = &self.feature_weights[at..at + hidden];
            let half = &mut accumulator[perspective * hidden..(perspective + 1) * hidden];
            for (a, w) in half.iter_mut().zip(weights) {
                *a = a.wrapping_sub(*w);
            }
        }
    }

    /// Centipawns for the side to move.
    #[inline]
    pub fn evaluate(&self, accumulator: &[i16], side: usize) -> i32 {
        let hidden = self.hidden();
        let mut sum = 0i128;
        let weights = &self.output_weights[..2 * hidden];
        for (perspective, weights) in [side, side ^ 1].into_iter().zip(weights.chunks_exact(hidden)) {
            let half = &accumulator[perspective * hidden..(perspective + 1) * hidden];
            for (a, w) in half.iter().zip(weights) {
                sum += (*a as i32).clamp(0, QA) as i128 * *w as i128;
            }
        }
        let score = (sum + self.output_bias as i128) * self.scale as i128 / (QA * QB) as i128;
        let bound = MATE_BOUND as i128 - 1;
        score.clamp(-bound, bound) as i32
    }
}
