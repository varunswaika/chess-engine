//! Trains the network of `nnue.rs` on what `datagen` writes.
//!
//!   train --data FILE [FILE ...] --out net.bin [--hidden 64] [--epochs 30]
//!         [--rate 0.001] [--scale 400] [--lambda 0.5] [--threads 4] [--batch 4096]
//!         [--valid 0.05] [--checkpoint FILE] [--schedule cosine] [--seed N]
//!
//! Files ending in `.bin` are read as 32-byte bulletformat records, which
//! `datagen --binary` writes; other files are read as `FEN;score;result`
//! lines (`score` White-relative, result White's). Both give the same sample:
//! for each position the target is the side-to-move win chance
//! `lambda * result + (1 - lambda) * sigmoid(score / scale)`;
//! the loss is the squared error between that and `sigmoid(output)`. Weights
//! train in f32 with Adam (beta1 0.9, beta2 0.999), cosine learning-rate decay,
//! and clipping of the first layer to the range that fits the quantised
//! accumulator. The quantised file is written with the header layout of
//! `nnue.rs` (MAGIC, hidden width, scale, i16 weights, i32 output bias).
//! `--hidden` supports 64, 128 and 256; inference must read the width from
//! the header.
//!
//! Positions are packed into 32 bytes. Feature work is sparse: each side's
//! hidden layer is the sum of one row per piece, and the backward pass adds
//! a vector into the rows of the active features. A small persistent worker
//! pool splits each mini-batch; the main thread averages the gradients and
//! applies Adam, with no per-batch allocations or thread spawns. The AVX2
//! path is selected at runtime.
//!
//! Sources for the objective, optimiser and quantisation choices:
//! - Nasu (2018), NNUE: https://github.com/ynasu87/nnue/blob/master/docs/nnue.pdf
//! - Stockfish NNUE docs: https://official-stockfish.github.io/docs/nnue-pytorch-wiki/docs/nnue.html
//! - Stockfish WDL model: https://github.com/official-stockfish/WDL_model
//! - bullet docs: https://github.com/jw1912/bullet/tree/main/docs
//! - bullet save/quantise docs: https://github.com/jw1912/bullet/blob/main/docs/4-saved-networks.md
//! - Adam: https://arxiv.org/abs/1412.6980

use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read};
use std::ops::{Deref, DerefMut};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

use chess::bitboard::{bit, BLACK, WHITE};
use chess::nnue::{INPUTS, QA, QB};

const MAX_PIECES: usize = 32;
const MAX_CHUNKS: usize = 256 / 8;
const MAGIC: &[u8; 4] = b"CNN1";
/// First-layer weights and bias stay inside this range so `32 * 1.98 * QA`
/// fits in i16 and the quantised accumulator cannot overflow.
const CLIP: f32 = 1.98;
const EVAL_CAP: usize = 50_000;

/// A position packed into 32 bytes: occupied squares, then for each of them
/// in square order a nibble with its colour and piece (colour * 6 + piece).
struct Sample {
    occupied: u64,
    pieces: [u8; 16],
    target: f32,
    side: u8,
}

const _: () = assert!(std::mem::size_of::<Sample>() == 32);

/// Feature index of `code * 64 + sq` as seen by Black (flipped colours and
/// ranks). White's view is the raw index itself.
const fn black_view_table() -> [u16; 768] {
    let mut table = [0u16; 768];
    let mut code = 0;
    while code < 12 {
        let colour = code / 6;
        let piece = code % 6;
        let base = ((colour ^ 1) * 6 + piece) * 64;
        let mut sq = 0;
        while sq < 64 {
            table[code * 64 + sq] = (base + (sq ^ 56)) as u16;
            sq += 1;
        }
        code += 1;
    }
    table
}

static BLACK_VIEW: [u16; 768] = black_view_table();

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Rng {
        Rng(seed.max(1))
    }

    #[inline]
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    #[inline]
    fn uniform(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32 - 0.5
    }
}

/// A f32 buffer whose slice starts on a 64-byte boundary, so every
/// `H`-float row and every AVX2 load is aligned.
struct AlignedF32 {
    data: Vec<f32>,
    offset: usize,
    len: usize,
}

impl AlignedF32 {
    fn zeros(len: usize) -> AlignedF32 {
        // Up to 15 floats of padding lets any 4-byte-aligned Vec be aligned.
        let data = vec![0.0f32; len + 16];
        let misalign = data.as_ptr() as usize % 64;
        let offset = if misalign == 0 { 0 } else { (64 - misalign) / 4 };
        debug_assert!(offset + len <= data.len());
        AlignedF32 { data, offset, len }
    }

    fn as_slice(&self) -> &[f32] {
        &self.data[self.offset..self.offset + self.len]
    }

    fn as_mut_slice(&mut self) -> &mut [f32] {
        let (offset, len) = (self.offset, self.len);
        &mut self.data[offset..offset + len]
    }
}

impl Deref for AlignedF32 {
    type Target = [f32];
    fn deref(&self) -> &[f32] {
        self.as_slice()
    }
}

impl DerefMut for AlignedF32 {
    fn deref_mut(&mut self) -> &mut [f32] {
        self.as_mut_slice()
    }
}

/// Parses one `FEN;score;result` line into a packed sample and its blended
/// side-to-move target. Avoids constructing a full `Position`.
fn parse_line(line: &[u8], lambda: f32, scale: f32) -> Option<Sample> {
    let mut end = line.len();
    while end > 0 && matches!(line[end - 1], b'\n' | b'\r' | b' ' | b'\t') {
        end -= 1;
    }
    if end == 0 {
        return None;
    }
    let line = &line[..end];
    let first = line.iter().position(|&b| b == b';')?;
    let second = first + 1 + line[first + 1..].iter().position(|&b| b == b';')?;
    let fen = &line[..first];
    let score = std::str::from_utf8(&line[first + 1..second]).ok()?.parse::<f32>().ok()?;
    let result = std::str::from_utf8(&line[second + 1..]).ok()?.parse::<f32>().ok()?;

    let mut board = [0xFFu8; 64];
    let mut occupied = 0u64;
    let mut count = 0usize;
    let mut rank = 7i32;
    let mut file = 0usize;
    let mut i = 0usize;
    let mut side = None;
    while i < fen.len() {
        let b = fen[i];
        if b == b' ' {
            if rank != 0 || file != 8 || i + 1 >= fen.len() {
                return None;
            }
            side = match fen[i + 1] {
                b'w' => Some(WHITE),
                b'b' => Some(BLACK),
                _ => return None,
            };
            break;
        }
        if b == b'/' {
            if file != 8 || rank == 0 {
                return None;
            }
            rank -= 1;
            file = 0;
            i += 1;
            continue;
        }
        if (b'1'..=b'8').contains(&b) {
            file += (b - b'0') as usize;
            if file > 8 {
                return None;
            }
            i += 1;
            continue;
        }
        let piece = match b.to_ascii_lowercase() {
            b'p' => 0,
            b'n' => 1,
            b'b' => 2,
            b'r' => 3,
            b'q' => 4,
            b'k' => 5,
            _ => return None,
        };
        if file >= 8 || rank < 0 || count >= MAX_PIECES {
            return None;
        }
        let colour = if b.is_ascii_uppercase() { WHITE } else { BLACK };
        let sq = rank as usize * 8 + file;
        occupied |= bit(sq);
        board[sq] = (colour * 6 + piece) as u8;
        count += 1;
        file += 1;
        i += 1;
    }
    let side = side?;

    let mut pieces = [0u8; 16];
    let mut occ = occupied;
    let mut n = 0usize;
    while occ != 0 {
        let sq = occ.trailing_zeros() as usize;
        occ &= occ - 1;
        let code = board[sq];
        pieces[n / 2] |= code << (4 * (n % 2));
        n += 1;
    }

    // The file is from White's side; the network sees the side to move's.
    let (score, result) = if side == WHITE { (score, result) } else { (-score, 1.0 - result) };
    let target = lambda * result + (1.0 - lambda) * sigmoid(score / scale);
    Some(Sample { occupied, pieces, target, side: side as u8 })
}

/// One 32-byte bulletformat record, from the side to move's point of view:
/// the board is already turned so the side to move is White, so the sample
/// is stored with `side = WHITE` and the same 768 feature inputs.
fn bullet_sample(record: &[u8; 32], lambda: f32, scale: f32) -> Option<Sample> {
    let occupied = u64::from_le_bytes(record[0..8].try_into().ok()?);
    if occupied.count_ones() > MAX_PIECES as u32 || record[26] > 2 {
        return None;
    }
    let mut pieces = [0u8; 16];
    for i in 0..occupied.count_ones() as usize {
        let nibble = (record[8 + i / 2] >> (4 * (i % 2))) & 15;
        let piece = (nibble & 7) as usize;
        if piece >= 6 {
            return None;
        }
        let colour = ((nibble >> 3) & 1) as usize;
        pieces[i / 2] |= ((colour * 6 + piece) as u8) << (4 * (i % 2));
    }
    let score = i16::from_le_bytes([record[24], record[25]]) as f32;
    let result = record[26] as f32 / 2.0;
    let target = lambda * result + (1.0 - lambda) * sigmoid(score / scale);
    Some(Sample { occupied, pieces, target, side: WHITE as u8 })
}

fn is_binary(path: &str) -> bool {
    path.to_ascii_lowercase().ends_with(".bin")
}

#[allow(clippy::too_many_arguments)]
fn push_sample(
    sample: Sample,
    samples: &mut Vec<Sample>,
    train_order: &mut Vec<u32>,
    valid_indices: &mut Vec<u32>,
    rng: &mut Rng,
    valid: f32,
    valid_threshold: f64,
) {
    let idx = samples.len();
    if idx >= u32::MAX as usize {
        panic!("too many positions");
    }
    samples.push(sample);
    if valid > 0.0 && ((rng.next() >> 11) as f64) < valid_threshold {
        valid_indices.push(idx as u32);
    } else {
        train_order.push(idx as u32);
    }
}

#[allow(clippy::too_many_arguments)]
fn read_binary_file(
    path: &str,
    lambda: f32,
    scale: f32,
    valid: f32,
    valid_threshold: f64,
    rng: &mut Rng,
    samples: &mut Vec<Sample>,
    train_order: &mut Vec<u32>,
    valid_indices: &mut Vec<u32>,
    skipped: &mut usize,
) {
    let file = File::open(path).unwrap_or_else(|e| panic!("cannot read {path}: {e}"));
    let mut reader = BufReader::with_capacity(1 << 20, file);
    let mut buffer = vec![0u8; 32 * 8192];
    loop {
        let mut filled = 0;
        while filled < buffer.len() {
            let n = reader.read(&mut buffer[filled..]).unwrap_or_else(|e| panic!("cannot read {path}: {e}"));
            if n == 0 {
                break;
            }
            filled += n;
        }
        if filled == 0 {
            break;
        }
        let whole = filled - filled % 32;
        for record in buffer[..whole].as_chunks::<32>().0 {
            if let Some(sample) = bullet_sample(record, lambda, scale) {
                push_sample(sample, samples, train_order, valid_indices, rng, valid, valid_threshold);
            } else {
                *skipped += 1;
            }
        }
        if filled % 32 != 0 {
            *skipped += 1;
        }
        if filled < buffer.len() {
            break;
        }
    }
}

#[inline(always)]
fn active_features(sample: &Sample, features: &mut [[u16; MAX_PIECES]; 2]) -> usize {
    let side = sample.side as usize;
    let mut occupied = sample.occupied;
    let mut i = 0usize;
    while occupied != 0 {
        let sq = occupied.trailing_zeros() as usize;
        occupied &= occupied - 1;
        let code = (sample.pieces[i / 2] >> (4 * (i % 2))) & 15;
        let raw = code as usize * 64 + sq;
        let black = BLACK_VIEW[raw] as usize;
        if side == WHITE {
            features[0][i] = raw as u16;
            features[1][i] = black as u16;
        } else {
            features[0][i] = black as u16;
            features[1][i] = raw as u16;
        }
        i += 1;
    }
    i
}

/// Scalar fallback: the same sparse update and gradient as the AVX2 path.
fn compute_chunk_scalar<const H: usize>(
    w: &[f32],
    samples: &[Sample],
    order: &[u32],
    start: usize,
    end: usize,
    grad: &mut [f32],
) {
    let bias_at = INPUTS * H;
    let out_at = bias_at + H;
    let out_bias_at = out_at + 2 * H;
    for k in start..end {
        let sample = &samples[order[k] as usize];
        let mut features = [[0u16; MAX_PIECES]; 2];
        let n = active_features(sample, &mut features);
        let mut hidden = [[0f32; H]; 2];
        let mut out = w[out_bias_at];
        for p in 0..2 {
            hidden[p].copy_from_slice(&w[bias_at..bias_at + H]);
            for &f in &features[p][..n] {
                let row = &w[f as usize * H..(f as usize + 1) * H];
                for h in 0..H {
                    hidden[p][h] += row[h];
                }
            }
            let output = &w[out_at + p * H..out_at + (p + 1) * H];
            for h in 0..H {
                out += hidden[p][h].clamp(0.0, 1.0) * output[h];
            }
        }
        let p = sigmoid(out);
        let d = 2.0 * (p - sample.target) * p * (1.0 - p);
        grad[out_bias_at] += d;
        let mut back = [0f32; H];
        for persp in 0..2 {
            let output = &w[out_at + persp * H..out_at + (persp + 1) * H];
            for h in 0..H {
                grad[out_at + persp * H + h] += d * hidden[persp][h].clamp(0.0, 1.0);
                back[h] = if hidden[persp][h] > 0.0 && hidden[persp][h] < 1.0 { d * output[h] } else { 0.0 };
                grad[bias_at + h] += back[h];
            }
            for &f in &features[persp][..n] {
                let row = &mut grad[f as usize * H..(f as usize + 1) * H];
                for h in 0..H {
                    row[h] += back[h];
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::needless_range_loop)]
unsafe fn compute_chunk_avx2<const H: usize>(
    w: &[f32],
    samples: &[Sample],
    order: &[u32],
    start: usize,
    end: usize,
    grad: &mut [f32],
) {
    use std::arch::x86_64::*;

    let chunks = H / 8;
    let bias_at = INPUTS * H;
    let out_at = bias_at + H;
    let out_bias_at = out_at + 2 * H;
    let wp = w.as_ptr();
    let gp = grad.as_mut_ptr();
    let zero = _mm256_setzero_ps();
    let one = _mm256_set1_ps(1.0);

    for k in start..end {
        let sample = &samples[order[k] as usize];
        let mut features = [[0u16; MAX_PIECES]; 2];
        let n = active_features(sample, &mut features);
        let mut hidden = [[0f32; H]; 2];
        let mut out = *wp.add(out_bias_at);
        let mut acc = [_mm256_setzero_ps(); MAX_CHUNKS];

        for p in 0..2 {
            for c in 0..chunks {
                acc[c] = _mm256_loadu_ps(wp.add(bias_at + c * 8));
            }
            for j in 0..n {
                let row = wp.add(features[p][j] as usize * H);
                for c in 0..chunks {
                    acc[c] = _mm256_add_ps(acc[c], _mm256_load_ps(row.add(c * 8)));
                }
            }
            let output = wp.add(out_at + p * H);
            let mut dot = zero;
            for c in 0..chunks {
                _mm256_storeu_ps(hidden[p].as_mut_ptr().add(c * 8), acc[c]);
                let a = _mm256_min_ps(_mm256_max_ps(acc[c], zero), one);
                dot = _mm256_fmadd_ps(a, _mm256_load_ps(output.add(c * 8)), dot);
            }
            let lo = _mm256_castps256_ps128(dot);
            let hi = _mm256_extractf128_ps(dot, 1);
            let mut sum = _mm_add_ps(lo, hi);
            sum = _mm_hadd_ps(sum, sum);
            sum = _mm_hadd_ps(sum, sum);
            out += _mm_cvtss_f32(sum);
        }

        let p = sigmoid(out);
        let d = 2.0 * (p - sample.target) * p * (1.0 - p);
        *gp.add(out_bias_at) += d;
        let dvec = _mm256_set1_ps(d);
        let mut back = [_mm256_setzero_ps(); MAX_CHUNKS];
        for persp in 0..2 {
            let output = wp.add(out_at + persp * H);
            let grad_out = gp.add(out_at + persp * H);
            let grad_bias = gp.add(bias_at);
            for c in 0..chunks {
                let pre = _mm256_loadu_ps(hidden[persp].as_ptr().add(c * 8));
                let a = _mm256_min_ps(_mm256_max_ps(pre, zero), one);
                let o = _mm256_load_ps(output.add(c * 8));
                let old = _mm256_load_ps(grad_out.add(c * 8));
                _mm256_store_ps(grad_out.add(c * 8), _mm256_fmadd_ps(dvec, a, old));
                let mask = _mm256_and_ps(_mm256_cmp_ps::<_CMP_GT_OQ>(pre, zero), _mm256_cmp_ps::<_CMP_LT_OQ>(pre, one));
                let b = _mm256_and_ps(mask, _mm256_mul_ps(dvec, o));
                back[c] = b;
                let old_bias = _mm256_load_ps(grad_bias.add(c * 8));
                _mm256_store_ps(grad_bias.add(c * 8), _mm256_add_ps(old_bias, b));
            }
            for j in 0..n {
                let row = gp.add(features[persp][j] as usize * H);
                for c in 0..chunks {
                    let old = _mm256_load_ps(row.add(c * 8));
                    _mm256_store_ps(row.add(c * 8), _mm256_add_ps(old, back[c]));
                }
            }
        }
    }
}

#[inline]
fn compute_chunk_for<const H: usize>(
    use_avx2: bool,
    w: &[f32],
    samples: &[Sample],
    order: &[u32],
    start: usize,
    end: usize,
    grad: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    if use_avx2 {
        // SAFETY: checked with is_x86_feature_detected at start-up; slices have
        // the offsets this function uses for H.
        unsafe {
            compute_chunk_avx2::<H>(w, samples, order, start, end, grad);
        }
        return;
    }
    let _ = use_avx2;
    compute_chunk_scalar::<H>(w, samples, order, start, end, grad);
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn compute_chunk(
    use_avx2: bool,
    hidden: usize,
    w: &[f32],
    samples: &[Sample],
    order: &[u32],
    start: usize,
    end: usize,
    grad: &mut [f32],
) {
    if start >= end {
        return;
    }
    match hidden {
        64 => compute_chunk_for::<64>(use_avx2, w, samples, order, start, end, grad),
        128 => compute_chunk_for::<128>(use_avx2, w, samples, order, start, end, grad),
        256 => compute_chunk_for::<256>(use_avx2, w, samples, order, start, end, grad),
        _ => unreachable!("hidden width is checked by main"),
    }
}

fn eval_chunk_scalar<const H: usize>(w: &[f32], samples: &[Sample], indices: &[u32]) -> f64 {
    let bias_at = INPUTS * H;
    let out_at = bias_at + H;
    let out_bias_at = out_at + 2 * H;
    let mut loss = 0f64;
    for &idx in indices {
        let sample = &samples[idx as usize];
        let mut features = [[0u16; MAX_PIECES]; 2];
        let n = active_features(sample, &mut features);
        let mut out = w[out_bias_at];
        for p in 0..2 {
            let mut hidden = [0f32; H];
            hidden.copy_from_slice(&w[bias_at..bias_at + H]);
            for &f in &features[p][..n] {
                let row = &w[f as usize * H..(f as usize + 1) * H];
                for h in 0..H {
                    hidden[h] += row[h];
                }
            }
            let output = &w[out_at + p * H..out_at + (p + 1) * H];
            for h in 0..H {
                out += hidden[h].clamp(0.0, 1.0) * output[h];
            }
        }
        let diff = (sigmoid(out) - sample.target) as f64;
        loss += diff * diff;
    }
    loss
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::needless_range_loop)]
unsafe fn eval_chunk_avx2<const H: usize>(w: &[f32], samples: &[Sample], indices: &[u32]) -> f64 {
    use std::arch::x86_64::*;

    let chunks = H / 8;
    let bias_at = INPUTS * H;
    let out_at = bias_at + H;
    let out_bias_at = out_at + 2 * H;
    let wp = w.as_ptr();
    let zero = _mm256_setzero_ps();
    let one = _mm256_set1_ps(1.0);
    let mut loss = 0f64;
    let mut acc = [_mm256_setzero_ps(); MAX_CHUNKS];

    for &idx in indices {
        let sample = &samples[idx as usize];
        let mut features = [[0u16; MAX_PIECES]; 2];
        let n = active_features(sample, &mut features);
        let mut out = *wp.add(out_bias_at);
        for p in 0..2 {
            for c in 0..chunks {
                acc[c] = _mm256_load_ps(wp.add(bias_at + c * 8));
            }
            for j in 0..n {
                let row = wp.add(features[p][j] as usize * H);
                for c in 0..chunks {
                    acc[c] = _mm256_add_ps(acc[c], _mm256_load_ps(row.add(c * 8)));
                }
            }
            let output = wp.add(out_at + p * H);
            let mut dot = zero;
            for c in 0..chunks {
                let a = _mm256_min_ps(_mm256_max_ps(acc[c], zero), one);
                dot = _mm256_fmadd_ps(a, _mm256_load_ps(output.add(c * 8)), dot);
            }
            let lo = _mm256_castps256_ps128(dot);
            let hi = _mm256_extractf128_ps(dot, 1);
            let mut sum = _mm_add_ps(lo, hi);
            sum = _mm_hadd_ps(sum, sum);
            sum = _mm_hadd_ps(sum, sum);
            out += _mm_cvtss_f32(sum);
        }
        let diff = (sigmoid(out) - sample.target) as f64;
        loss += diff * diff;
    }
    loss
}

fn eval_loss(use_avx2: bool, hidden: usize, w: &[f32], samples: &[Sample], indices: &[u32]) -> f64 {
    if indices.is_empty() {
        return f64::NAN;
    }
    let total = match hidden {
        64 => eval_for::<64>(use_avx2, w, samples, indices),
        128 => eval_for::<128>(use_avx2, w, samples, indices),
        256 => eval_for::<256>(use_avx2, w, samples, indices),
        _ => unreachable!(),
    };
    total / indices.len() as f64
}

#[inline]
fn eval_for<const H: usize>(use_avx2: bool, w: &[f32], samples: &[Sample], indices: &[u32]) -> f64 {
    #[cfg(target_arch = "x86_64")]
    if use_avx2 {
        // SAFETY: checked with is_x86_feature_detected at start-up.
        return unsafe { eval_chunk_avx2::<H>(w, samples, indices) };
    }
    let _ = use_avx2;
    eval_chunk_scalar::<H>(w, samples, indices)
}

fn capped_indices(all: &[u32], cap: usize) -> Vec<u32> {
    if all.len() <= cap {
        all.to_vec()
    } else {
        (0..cap).map(|i| all[i * all.len() / cap]).collect()
    }
}

struct Task {
    weights: Arc<AlignedF32>,
    order: Arc<Vec<u32>>,
    start: usize,
    end: usize,
    grad: AlignedF32,
}

#[allow(clippy::too_many_arguments)]
fn adam_step(
    w: &mut [f32],
    grad: &mut [f32],
    m: &mut [f32],
    v: &mut [f32],
    rate: f32,
    inv_batch: f32,
    step: usize,
    clip_until: usize,
) {
    let (b1, b2, eps) = (0.9f32, 0.999f32, 1e-8f32);
    let c1 = 1.0 - b1.powi(step as i32);
    let c2 = 1.0 - b2.powi(step as i32);
    let sqrt_c2 = c2.sqrt();
    let scale = rate * sqrt_c2 / c1;
    let eps2 = eps * sqrt_c2;
    for i in 0..w.len() {
        let g = grad[i] * inv_batch;
        let mi = b1 * m[i] + (1.0 - b1) * g;
        let vi = b2 * v[i] + (1.0 - b2) * g * g;
        m[i] = mi;
        v[i] = vi;
        let next = w[i] - scale * mi / (vi.sqrt() + eps2);
        w[i] = if i < clip_until { next.clamp(-CLIP, CLIP) } else { next };
        grad[i] = 0.0;
    }
}

/// Writes the quantised network in the file format of `nnue.rs`, with the
/// hidden width stored in the header.
fn quantise(w: &[f32], hidden: usize, scale: i32) -> Vec<u8> {
    let first = INPUTS * hidden;
    let bias = first;
    let out = bias + hidden;
    let out_bias = out + 2 * hidden;
    let params = out_bias + 1;
    debug_assert_eq!(w.len(), params);
    let round = |x: f32, by: i32| (x * by as f32).round().clamp(-32767.0, 32767.0) as i16;
    let expected = 12 + 2 * (first + hidden + 2 * hidden) + 4;
    let mut bytes = Vec::with_capacity(expected);
    bytes.extend_from_slice(MAGIC);
    bytes.extend_from_slice(&(hidden as i32).to_le_bytes());
    bytes.extend_from_slice(&scale.to_le_bytes());
    for &x in &w[..first] {
        bytes.extend_from_slice(&round(x, QA).to_le_bytes());
    }
    for &x in &w[bias..bias + hidden] {
        bytes.extend_from_slice(&round(x, QA).to_le_bytes());
    }
    for &x in &w[out..out + 2 * hidden] {
        bytes.extend_from_slice(&round(x, QB).to_le_bytes());
    }
    let output_bias = (w[out_bias] * (QA * QB) as f32).round() as i32;
    bytes.extend_from_slice(&output_bias.to_le_bytes());
    debug_assert_eq!(bytes.len(), expected);
    bytes
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let value = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    let files: Vec<&String> = match args.iter().position(|a| a == "--data") {
        Some(at) => args[at + 1..].iter().take_while(|a| !a.starts_with("--")).collect(),
        None => Vec::new(),
    };
    let (Some(out), false) = (value("--out"), files.is_empty()) else {
        eprintln!("usage: train --data FILE [FILE ...] --out net.bin [--hidden 64] [--epochs 30]");
        eprintln!("             [--rate 0.001] [--scale 400] [--lambda 0.5] [--threads 4] [--batch 4096]");
        eprintln!("             [--valid 0.05] [--checkpoint FILE] [--schedule cosine|step] [--seed N]");
        std::process::exit(2);
    };
    let hidden: usize = value("--hidden").and_then(|v| v.parse().ok()).unwrap_or(64);
    if !matches!(hidden, 64 | 128 | 256) {
        eprintln!("--hidden must be 64, 128 or 256");
        std::process::exit(2);
    }
    let epochs: usize = value("--epochs").and_then(|v| v.parse().ok()).unwrap_or(30);
    let rate: f32 = value("--rate").and_then(|v| v.parse().ok()).unwrap_or(0.001);
    let scale: i32 = value("--scale").and_then(|v| v.parse().ok()).unwrap_or(400);
    if scale <= 0 {
        eprintln!("--scale must be positive");
        std::process::exit(2);
    }
    let lambda: f32 = value("--lambda").and_then(|v| v.parse().ok()).unwrap_or(0.5);
    let threads: usize = value("--threads").and_then(|v| v.parse().ok()).unwrap_or(4).clamp(1, 64);
    let batch: usize = value("--batch").and_then(|v| v.parse().ok()).unwrap_or(4096).max(1);
    let valid: f32 = value("--valid").and_then(|v| v.parse().ok()).unwrap_or(0.05);
    if !(0.0..1.0).contains(&valid) {
        eprintln!("--valid must be in [0, 1)");
        std::process::exit(2);
    }
    let schedule = value("--schedule").unwrap_or_else(|| "cosine".to_string());
    if schedule != "cosine" && schedule != "step" {
        eprintln!("--schedule must be cosine or step");
        std::process::exit(2);
    }
    let checkpoint = value("--checkpoint");
    let seed: u64 = value("--seed").and_then(|v| v.parse().ok()).unwrap_or(0x2545_f491_4f6c_dd1d);

    let use_avx2 = {
        #[cfg(target_arch = "x86_64")]
        {
            is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    };

    let first = INPUTS * hidden;
    let bias_at = first;
    let out_at = bias_at + hidden;
    let out_bias_at = out_at + 2 * hidden;
    let params = out_bias_at + 1;

    let mut rng = Rng::new(seed);
    let text_bytes: u64 =
        files.iter().filter(|f| !is_binary(f)).filter_map(|f| fs::metadata(f).ok()).map(|m| m.len()).sum();
    let binary_bytes: u64 =
        files.iter().filter(|f| is_binary(f)).filter_map(|f| fs::metadata(f).ok()).map(|m| m.len()).sum();
    // datagen writes about 58 bytes per text line and 32 per binary record.
    let estimate = (text_bytes / 58 + binary_bytes / 32) as usize;
    let mut samples: Vec<Sample> = Vec::with_capacity(estimate + 1024);
    let mut train_order: Vec<u32> = Vec::with_capacity(((estimate + 1024) as f64 * (1.0 - valid as f64)) as usize);
    let mut valid_indices: Vec<u32> = Vec::with_capacity(((estimate + 1024) as f64 * valid as f64) as usize + 1);
    let valid_threshold = valid as f64 * (1u64 << 53) as f64;
    let scale_f = scale as f32;
    let mut skipped_lines = 0usize;
    let mut skipped_records = 0usize;

    for file in &files {
        if is_binary(file) {
            read_binary_file(
                file,
                lambda,
                scale_f,
                valid,
                valid_threshold,
                &mut rng,
                &mut samples,
                &mut train_order,
                &mut valid_indices,
                &mut skipped_records,
            );
            continue;
        }
        let reader =
            BufReader::with_capacity(1 << 20, File::open(file).unwrap_or_else(|e| panic!("cannot read {file}: {e}")));
        let mut reader = reader;
        let mut line = Vec::with_capacity(256);
        loop {
            line.clear();
            match reader.read_until(b'\n', &mut line) {
                Ok(0) => break,
                Ok(_) => {
                    if let Some(sample) = parse_line(&line, lambda, scale_f) {
                        push_sample(
                            sample,
                            &mut samples,
                            &mut train_order,
                            &mut valid_indices,
                            &mut rng,
                            valid,
                            valid_threshold,
                        );
                    } else if !line.iter().all(u8::is_ascii_whitespace) {
                        skipped_lines += 1;
                    }
                }
                Err(e) => panic!("cannot read {file}: {e}"),
            }
        }
    }
    if skipped_lines > 0 {
        eprintln!("skipped {skipped_lines} malformed lines");
    }
    if skipped_records > 0 {
        eprintln!("skipped {skipped_records} malformed records");
    }
    println!("{} positions, {} held out", samples.len(), valid_indices.len());

    let mut weights = AlignedF32::zeros(params);
    {
        let w = weights.as_mut_slice();
        for x in &mut w[..first] {
            *x = rng.uniform() * 0.2;
        }
        for x in &mut w[out_at..out_bias_at] {
            *x = rng.uniform() * 0.2;
        }
    }
    let mut weights = Arc::new(weights);
    let mut order = Arc::new(train_order);
    let mut m = vec![0f32; params];
    let mut v = vec![0f32; params];
    let mut main_grad = AlignedF32::zeros(params);
    let workers = threads - 1;
    let mut free_grads: Vec<AlignedF32> = (0..workers).map(|_| AlignedF32::zeros(params)).collect();
    let total_steps = epochs.saturating_mul(order.len().div_ceil(batch)).max(1) as f64;
    let mut step = 0usize;
    let mut best = f64::INFINITY;

    thread::scope(|scope| {
        let (task_tx, task_rx) = mpsc::channel::<Task>();
        let (result_tx, result_rx) = mpsc::channel::<AlignedF32>();
        let task_rx = Arc::new(Mutex::new(task_rx));
        for _ in 0..workers {
            let task_rx = task_rx.clone();
            let result_tx = result_tx.clone();
            let samples = &samples;
            scope.spawn(move || loop {
                let received = {
                    let guard = task_rx.lock().unwrap();
                    guard.recv()
                };
                let Ok(Task { weights, order, start, end, mut grad }) = received else {
                    break;
                };
                compute_chunk(use_avx2, hidden, &weights, samples, &order, start, end, &mut grad);
                drop(weights);
                drop(order);
                if result_tx.send(grad).is_err() {
                    break;
                }
            });
        }

        for epoch in 1..=epochs {
            let epoch_start = Instant::now();
            {
                let order = Arc::get_mut(&mut order).expect("workers hold no order between epochs");
                for i in (1..order.len()).rev() {
                    let j = (rng.next() % (i as u64 + 1)) as usize;
                    order.swap(i, j);
                }
            }
            let n_train = order.len();
            let mut done = 0usize;
            for start in (0..n_train).step_by(batch) {
                let end = (start + batch).min(n_train);
                let len = end - start;
                let per = len.div_ceil(threads);
                let mut sent = 0usize;
                for slot in 0..workers {
                    let ws = start + (slot + 1) * per;
                    if ws >= end {
                        break;
                    }
                    let we = (ws + per).min(end);
                    let grad = free_grads.pop().expect("worker gradient buffer");
                    task_tx
                        .send(Task { weights: weights.clone(), order: order.clone(), start: ws, end: we, grad })
                        .expect("training worker stopped");
                    sent += 1;
                }
                let main_end = (start + per).min(end);
                compute_chunk(use_avx2, hidden, &weights, &samples, &order, start, main_end, &mut main_grad);
                for _ in 0..sent {
                    let mut grad = result_rx.recv().expect("training worker result");
                    for (total, piece) in main_grad.as_mut_slice().iter_mut().zip(grad.as_slice()) {
                        *total += *piece;
                    }
                    grad.as_mut_slice().fill(0.0);
                    free_grads.push(grad);
                }
                let w = Arc::get_mut(&mut weights).expect("workers released weights");
                let lr = if schedule == "step" {
                    if epoch * 4 > epochs * 3 {
                        rate * 0.1
                    } else {
                        rate
                    }
                } else {
                    let progress = step as f64 / total_steps;
                    let cosine = 0.5 * (1.0 + (std::f64::consts::PI * progress).cos());
                    rate * (0.01 + 0.99 * cosine) as f32
                };
                step += 1;
                adam_step(
                    w.as_mut_slice(),
                    main_grad.as_mut_slice(),
                    &mut m,
                    &mut v,
                    lr,
                    1.0 / len as f32,
                    step,
                    out_at,
                );
                done += len;
            }
            let elapsed = epoch_start.elapsed().as_secs_f64();
            let throughput = done as f64 / elapsed.max(1e-9);
            let w = weights.as_slice();
            let train_eval = capped_indices(order.as_slice(), EVAL_CAP);
            let valid_eval = capped_indices(&valid_indices, EVAL_CAP);
            let train_loss = eval_loss(use_avx2, hidden, w, &samples, &train_eval);
            let held_loss = eval_loss(use_avx2, hidden, w, &samples, &valid_eval);
            println!("epoch {epoch}: train {train_loss:.6}, held out {held_loss:.6} ({throughput:.0} samples/s)");
            if let Some(path) = &checkpoint {
                if !held_loss.is_finite() || held_loss < best {
                    best = held_loss;
                    let bytes = quantise(w, hidden, scale);
                    fs::write(path, bytes).unwrap_or_else(|e| panic!("cannot write {path}: {e}"));
                    println!("checkpoint {path} (epoch {epoch})");
                }
            }
        }
        drop(task_tx);
    });

    let network = quantise(weights.as_slice(), hidden, scale);
    fs::write(&out, network).unwrap_or_else(|e| panic!("cannot write {out}: {e}"));
    println!("wrote {out}");
}

#[cfg(test)]
mod tests {
    use super::*;
    use chess::bitboard::bits;
    use chess::nnue::{feature, Network};
    use chess::position::Position;

    #[test]
    fn parses_fens_like_position() {
        let line = b"r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3;35;0.5\n";
        let sample = parse_line(line, 0.5, 400.0).expect("valid line");
        let pos = Position::from_fen("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3").unwrap();
        assert_eq!(sample.occupied, pos.occupied());
        assert_eq!(sample.side as usize, pos.side);
        let mut features = [[0u16; MAX_PIECES]; 2];
        let n = active_features(&sample, &mut features);
        assert_eq!(n, bits(sample.occupied).count());
        let mut expected = 0;
        for sq in bits(pos.occupied()) {
            let colour = if pos.colours[WHITE] & bit(sq) != 0 { WHITE } else { BLACK };
            let piece = pos.board[sq] as usize;
            let f0 = feature(WHITE, colour, piece, sq) as u16;
            let f1 = feature(BLACK, colour, piece, sq) as u16;
            assert!(features[0][..n].contains(&if pos.side == WHITE { f0 } else { f1 }));
            assert!(features[1][..n].contains(&if pos.side == WHITE { f1 } else { f0 }));
            expected += 1;
        }
        assert_eq!(n, expected);
        let target = 0.5 * 0.5 + 0.5 * sigmoid(35.0 / 400.0);
        assert!((sample.target - target).abs() < 1e-6);

        let black =
            parse_line(b"r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 2 3;35;0.5", 0.5, 400.0).unwrap();
        let black_target = 0.5 * 0.5 + 0.5 * sigmoid(-35.0 / 400.0);
        assert!((black.target - black_target).abs() < 1e-6);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_matches_scalar_gradient_and_loss() {
        if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")) {
            return;
        }
        let lines: [&[u8]; 2] = [
            b"r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3;35;0.5",
            b"r2q1rk1/ppp2ppp/2npb3/4p3/4P3/2NP1N2/PPP2PPP/R1BQR1K1 b - - 0 8;-20;0.0",
        ];
        let samples: Vec<Sample> = lines.iter().map(|l| parse_line(l, 0.5, 400.0).unwrap()).collect();
        let indices = [0u32, 1];
        for hidden in [64, 128, 256] {
            let params = INPUTS * hidden + hidden + 2 * hidden + 1;
            let mut rng = Rng::new(0x1234_5678_9abc_def1);
            let mut w = AlignedF32::zeros(params);
            for x in w.as_mut_slice() {
                *x = rng.uniform() * 0.4;
            }
            let mut scalar_grad = vec![0f32; params];
            // Use an aligned buffer for the AVX2 gradient path.
            let mut avx_aligned = AlignedF32::zeros(params);
            macro_rules! check {
                ($h:literal) => {{
                    compute_chunk_scalar::<$h>(&w, &samples, &indices, 0, 2, &mut scalar_grad);
                    unsafe {
                        compute_chunk_avx2::<$h>(&w, &samples, &indices, 0, 2, avx_aligned.as_mut_slice());
                    }
                    for (a, b) in scalar_grad.iter().zip(avx_aligned.as_slice()) {
                        assert!((a - b).abs() < 2e-4, "H=$h grad {a} vs {b}");
                    }
                    let scalar_loss = eval_chunk_scalar::<$h>(&w, &samples, &indices);
                    let avx_loss = unsafe { eval_chunk_avx2::<$h>(&w, &samples, &indices) };
                    assert!((scalar_loss - avx_loss).abs() < 2e-5, "H=$h loss");
                }};
            }
            match hidden {
                64 => check!(64),
                128 => check!(128),
                256 => check!(256),
                _ => unreachable!(),
            }
        }
    }

    #[test]
    fn quantise_has_dynamic_header_and_size() {
        for hidden in [64, 128, 256] {
            let params = INPUTS * hidden + hidden + 2 * hidden + 1;
            let bytes = quantise(&vec![0.0; params], hidden, 400);
            let expected = 12 + 2 * (INPUTS * hidden + hidden + 2 * hidden) + 4;
            assert_eq!(bytes.len(), expected);
            assert_eq!(&bytes[..4], b"CNN1");
            assert_eq!(i32::from_le_bytes(bytes[4..8].try_into().unwrap()), hidden as i32);
            assert_eq!(i32::from_le_bytes(bytes[8..12].try_into().unwrap()), 400);
            if hidden == 64 {
                let net = Network::from_bytes(&bytes).expect("engine reads hidden 64");
                assert_eq!(net.feature_weights.len(), INPUTS * 64);
            }
        }
    }

    #[test]
    fn bullet_record_matches_text_features_and_target() {
        let mut record = [0u8; 32];
        let occ = (1u64 << 4) | (1u64 << 60);
        record[0..8].copy_from_slice(&occ.to_le_bytes());
        record[8] = 5 | (13 << 4); // our king on e1, their king on e8
        record[24..26].copy_from_slice(&100i16.to_le_bytes());
        record[26] = 2;
        let sample = bullet_sample(&record, 0.5, 400.0).expect("valid record");
        assert_eq!(sample.occupied, occ);
        assert_eq!(sample.side as usize, WHITE);
        let mut decoded = [[0u16; MAX_PIECES]; 2];
        let n = active_features(&sample, &mut decoded);
        assert_eq!(n, 2);
        assert_eq!(&decoded[0][..2], &[5 * 64 + 4, 11 * 64 + 60]);
        assert_eq!(&decoded[1][..2], &[11 * 64 + 60, 5 * 64 + 4]);
        let target = 0.5 + 0.5 * sigmoid(100.0 / 400.0);
        assert!((sample.target - target).abs() < 1e-6);
        for line in
            [b"4k3/8/8/8/8/8/8/4K3 w - - 0 1;100;1.0".as_slice(), b"4k3/8/8/8/8/8/8/4K3 b - - 0 1;-100;0.0".as_slice()]
        {
            let text = parse_line(line, 0.5, 400.0).expect("valid line");
            assert!((text.target - sample.target).abs() < 1e-6);
            let mut from_text = [[0u16; MAX_PIECES]; 2];
            let m = active_features(&text, &mut from_text);
            assert_eq!(m, n);
            for p in 0..2 {
                let mut a = decoded[p][..n].to_vec();
                let mut b = from_text[p][..m].to_vec();
                a.sort_unstable();
                b.sort_unstable();
                assert_eq!(a, b);
            }
        }
        record[26] = 3;
        assert!(bullet_sample(&record, 0.5, 400.0).is_none());
    }
}
