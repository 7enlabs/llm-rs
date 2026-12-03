//! Q4_K with the 6 bit scales kept as integers, against an activation with one
//! scale per super block (the shape ggml calls q8_K).
//!
//! The first kernel converted every 32 value group to f32 and multiplied by a
//! broadcast factor. The disassembly showed the cost: a load, a scalar multiply, a
//! broadcast, a convert and an fma for each of the eight groups of a super block.
//!
//! Two changes remove that. The activation keeps a single scale per 256 values, so
//! the weight factor `d` and the activation factor are applied once per super block
//! instead of eight times. The 6 bit weight scale stays an integer and goes straight
//! into `vpmaddwd`, so a group costs three instructions instead of seven.
//!
//! Layout, one super block of 256 values: 128 bytes of nibbles (unchanged), eight
//! unsigned 6 bit scales, eight unsigned 6 bit minimums, and one f32 each for `d`
//! and `dmin`.

use crate::dequant::{f16_to_f32, Q4_K_SIZE, QK_K};
use crate::quant::{ActQ8, QK};

/// Activation for this kernel: int8 values, one scale per 256 values, and the sum
/// of the int8 values per 32 value block (the min term needs those).
#[derive(Debug, Clone, Default)]
pub struct ActQ8K {
    pub q: Vec<i8>,
    pub d: Vec<f32>,
    pub bsum: Vec<i32>,
}

impl ActQ8K {
    pub fn blocks(&self) -> usize {
        self.d.len()
    }
}

/// Re-quantize an existing per-32 activation to one scale per 256 values.
pub fn requantize(act: &ActQ8) -> ActQ8K {
    let n = act.q.len();
    assert!(n % QK_K == 0, "activation must be a whole number of super blocks");
    let nb = n / QK_K;
    let mut q = vec![0i8; n];
    let mut d = vec![0f32; nb];
    let mut bsum = vec![0i32; nb * 8];
    for b in 0..nb {
        let mut amax = 0f32;
        for sub in 0..8 {
            let i = b * QK_K + sub * 32;
            // Absolute value: taking the max over signed bytes would report zero
            // for a block whose values all happen to be negative.
            let peak = act.q[i..i + 32].iter().map(|v| v.unsigned_abs()).max().unwrap_or(0);
            let m = peak as f32 * act.d[b * 8 + sub];
            amax = amax.max(m);
        }
        if amax == 0.0 {
            continue;
        }
        let scale = amax / 127.0;
        d[b] = scale;
        for sub in 0..8 {
            let inv = act.d[b * 8 + sub] / scale;
            let mut s = 0i32;
            for j in 0..32 {
                let v = (act.q[b * QK_K + sub * 32 + j] as f32 * inv).round().clamp(-127.0, 127.0) as i32;
                q[b * QK_K + sub * 32 + j] = v as i8;
                s += v;
            }
            bsum[b * 8 + sub] = s;
        }
    }
    ActQ8K { q, d, bsum }
}

#[derive(Debug, Clone)]
pub struct PackedQ4KV2 {
    pub qs: Vec<u8>,
    pub sc: Vec<u8>,
    pub mn: Vec<u8>,
    pub d: Vec<f32>,
    pub dmin: Vec<f32>,
    pub rows: usize,
    pub cols: usize,
}

impl PackedQ4KV2 {
    pub fn blocks_per_row(&self) -> usize {
        self.cols / QK_K
    }
}

fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

pub fn pack(w: &[u8], rows: usize, cols: usize) -> PackedQ4KV2 {
    assert!(cols % QK_K == 0, "cols must be a multiple of 256");
    let bpr = cols / QK_K;
    assert!(w.len() >= rows * bpr * Q4_K_SIZE, "weight buffer too small");
    let n = rows * bpr;
    let mut qs = Vec::with_capacity(n * 128);
    let mut sc = Vec::with_capacity(n * 8);
    let mut mn = Vec::with_capacity(n * 8);
    let mut d = Vec::with_capacity(n);
    let mut dmin = Vec::with_capacity(n);
    for i in 0..n {
        let off = i * Q4_K_SIZE;
        d.push(f16_to_f32(u16::from_le_bytes([w[off], w[off + 1]])));
        dmin.push(f16_to_f32(u16::from_le_bytes([w[off + 2], w[off + 3]])));
        let scales = &w[off + 4..off + 16];
        for j in 0..8 {
            let (s, m) = scale_min_k4(j, scales);
            sc.push(s);
            mn.push(m);
        }
        qs.extend_from_slice(&w[off + 16..off + Q4_K_SIZE]);
    }
    PackedQ4KV2 { qs, sc, mn, d, dmin, rows, cols }
}

/// Portable path, used by tests and by machines without AVX2.
pub fn row_scalar(p: &PackedQ4KV2, r: usize, act: &ActQ8K) -> f32 {
    let bpr = p.blocks_per_row();
    let mut acc = 0f32;
    for b in 0..bpr {
        let bi = r * bpr + b;
        let qp = bi * 128;
        let mut dot = 0i32;
        for g in 0..8 {
            let c = g / 2;
            let high = g % 2 == 1;
            let base = qp + c * 32;
            for i in 0..32 {
                let byte = p.qs[base + i];
                let q = if high { (byte >> 4) as i32 } else { (byte & 0x0f) as i32 };
                dot += q * p.sc[bi * 8 + g] as i32 * act.q[b * 256 + g * 32 + i] as i32;
            }
        }
        let factor = p.d[bi] * act.d[b];
        let mut mins = 0i32;
        for g in 0..8 {
            mins += p.mn[bi * 8 + g] as i32 * act.bsum[b * 8 + g];
        }
        acc += factor * dot as f32 - p.dmin[bi] * act.d[b] * mins as f32;
    }
    acc
}

pub fn gemv(p: &PackedQ4KV2, act: &ActQ8K) -> Vec<f32> {
    let mut out = vec![0f32; p.rows];
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            for (r, slot) in out.iter_mut().enumerate() {
                // SAFETY: row r is inside the packed buffers, the activation covers cols.
                *slot = unsafe { row_avx2(p, r, act) };
            }
            return out;
        }
    }
    for (r, slot) in out.iter_mut().enumerate() {
        *slot = row_scalar(p, r, act);
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn row_avx2(p: &PackedQ4KV2, r: usize, act: &ActQ8K) -> f32 {
    use std::arch::x86_64::*;
    let bpr = p.blocks_per_row();
    let m4 = _mm256_set1_epi8(0x0f);
    let mut acc = _mm256_setzero_ps();

    // Epilogue of one super block: fold the i32 partials into the f32 accumulator
    // with the block factor, then subtract the min term.
    macro_rules! finish {
        ($iacc:expr, $bi:expr, $b:expr) => {{
            let factor = _mm256_set1_ps(p.d[$bi] * act.d[$b]);
            acc = _mm256_fmadd_ps(factor, _mm256_cvtepi32_ps($iacc), acc);
            let mnv = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(
                p.mn.as_ptr().add($bi * 8) as *const __m128i,
            )));
            let sumv = _mm256_cvtepi32_ps(_mm256_loadu_si256(
                act.bsum.as_ptr().add($b * 8) as *const __m256i,
            ));
            acc = _mm256_fnmadd_ps(
                _mm256_set1_ps(p.dmin[$bi] * act.d[$b]),
                _mm256_mul_ps(mnv, sumv),
                acc,
            );
        }};
    }

    // Two super blocks per pass, with both weight streams issued before either is
    // consumed. One block at a time gives the core two loads per iteration to work
    // with, and the model only reaches 44 percent of the measured streaming ceiling
    // because of it.
    let mut b = 0usize;
    while b + 2 <= bpr {
        let (bi0, bi1) = (r * bpr + b, r * bpr + b + 1);
        let q0 = p.qs.as_ptr().add(bi0 * 128);
        let q1 = p.qs.as_ptr().add(bi1 * 128);
        let s0 = p.sc.as_ptr().add(bi0 * 8);
        let s1 = p.sc.as_ptr().add(bi1 * 8);
        let a0 = act.q.as_ptr().add(b * 256);
        let a1 = act.q.as_ptr().add((b + 1) * 256);
        let mut iacc0 = _mm256_setzero_si256();
        let mut iacc1 = _mm256_setzero_si256();

        for c in 0..4 {
            let w0 = _mm256_loadu_si256(q0.add(c * 32) as *const __m256i);
            let w1 = _mm256_loadu_si256(q1.add(c * 32) as *const __m256i);
            let a0l = _mm256_loadu_si256(a0.add(c * 64) as *const __m256i);
            let a0h = _mm256_loadu_si256(a0.add(c * 64 + 32) as *const __m256i);
            let a1l = _mm256_loadu_si256(a1.add(c * 64) as *const __m256i);
            let a1h = _mm256_loadu_si256(a1.add(c * 64 + 32) as *const __m256i);

            let lo0 = _mm256_and_si256(w0, m4);
            let hi0 = _mm256_and_si256(_mm256_srli_epi16(w0, 4), m4);
            let lo1 = _mm256_and_si256(w1, m4);
            let hi1 = _mm256_and_si256(_mm256_srli_epi16(w1, 4), m4);

            let p0 = _mm256_add_epi32(
                _mm256_madd_epi16(_mm256_maddubs_epi16(lo0, a0l), _mm256_set1_epi16(*s0.add(c * 2) as i16)),
                _mm256_madd_epi16(_mm256_maddubs_epi16(hi0, a0h), _mm256_set1_epi16(*s0.add(c * 2 + 1) as i16)),
            );
            let p1 = _mm256_add_epi32(
                _mm256_madd_epi16(_mm256_maddubs_epi16(lo1, a1l), _mm256_set1_epi16(*s1.add(c * 2) as i16)),
                _mm256_madd_epi16(_mm256_maddubs_epi16(hi1, a1h), _mm256_set1_epi16(*s1.add(c * 2 + 1) as i16)),
            );
            iacc0 = _mm256_add_epi32(iacc0, p0);
            iacc1 = _mm256_add_epi32(iacc1, p1);
        }

        finish!(iacc0, bi0, b);
        finish!(iacc1, bi1, b + 1);
        b += 2;
    }

    while b < bpr {
        let bi = r * bpr + b;
        let qp = p.qs.as_ptr().add(bi * 128);
        let sp = p.sc.as_ptr().add(bi * 8);
        let aqp = act.q.as_ptr().add(b * 256);
        let mut iacc = _mm256_setzero_si256();
        for c in 0..4 {
            let raw = _mm256_loadu_si256(qp.add(c * 32) as *const __m256i);
            let lo = _mm256_and_si256(raw, m4);
            let hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), m4);
            let alo = _mm256_loadu_si256(aqp.add(c * 64) as *const __m256i);
            let ahi = _mm256_loadu_si256(aqp.add(c * 64 + 32) as *const __m256i);
            let slo = _mm256_set1_epi16(*sp.add(c * 2) as i16);
            let shi = _mm256_set1_epi16(*sp.add(c * 2 + 1) as i16);
            let plo = _mm256_madd_epi16(_mm256_maddubs_epi16(lo, alo), slo);
            let phi = _mm256_madd_epi16(_mm256_maddubs_epi16(hi, ahi), shi);
            iacc = _mm256_add_epi32(iacc, _mm256_add_epi32(plo, phi));
        }
        finish!(iacc, bi, b);
        b += 1;
    }

    let lo = _mm256_castps256_ps128(acc);
    let hi = _mm256_extractf128_ps(acc, 1);
    let q = _mm_add_ps(lo, hi);
    let q = _mm_hadd_ps(q, q);
    let q = _mm_hadd_ps(q, q);
    _mm_cvtss_f32(q)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::q4k::{gemv_q4k, pack_q4_k};
    use crate::quant::quantize;

    fn synthetic(rows: usize, cols: usize) -> Vec<u8> {
        let bpr = cols / QK_K;
        let mut w = vec![0u8; rows * bpr * Q4_K_SIZE];
        for (i, byte) in w.iter_mut().enumerate() {
            *byte = ((i * 37 + 11) % 251) as u8;
        }
        for b in 0..rows * bpr {
            let off = b * Q4_K_SIZE;
            let d = 0.0173f32.to_bits() as u16;
            w[off..off + 2].copy_from_slice(&d.to_le_bytes());
            w[off + 2..off + 4].copy_from_slice(&d.to_le_bytes());
            for j in 4..16 {
                w[off + j] = ((j * 13 + 5) % 64) as u8;
            }
        }
        w
    }

    #[test]
    fn integer_scales_match_the_float_path() {
        let (rows, cols) = (7usize, 768usize);
        let w = synthetic(rows, cols);
        let old = pack_q4_k(&w, rows, cols);
        let new = pack(&w, rows, cols);
        let x: Vec<f32> = (0..cols).map(|i| ((i * 7 % 23) as f32 - 11.0) / 7.0).collect();
        let act = quantize(&x);
        let actk = requantize(&act);

        let a = gemv_q4k(&old, &act);
        let b = gemv(&new, &actk);
        let mut worst = 0f32;
        for (u, v) in a.iter().zip(&b) {
            worst = worst.max((u - v).abs() / u.abs().max(1.0));
        }
        assert!(worst < 1e-3, "worst relative difference: {worst:e}");
    }

    #[test]
    fn requantize_keeps_block_sums() {
        let x: Vec<f32> = (0..QK_K).map(|i| ((i as f32) * 0.021).sin()).collect();
        let act = quantize(&x);
        let k = requantize(&act);
        for b in 0..8 {
            let s: i32 = k.q[b * 32..(b + 1) * 32].iter().map(|&v| v as i32).sum();
            assert_eq!(s, k.bsum[b]);
        }
        assert!(k.d[0] > 0.0);
    }
}

#[cfg(test)]
mod debug_probe {
    use super::*;
    use crate::q4k::{gemv_q4k, pack_q4_k};
    use crate::quant::quantize;

    #[test]
    fn print_three_ways() {
        let (rows, cols) = (2usize, 768usize);
        let bpr = cols / QK_K;
        let mut w = vec![0u8; rows * bpr * Q4_K_SIZE];
        for (i, b) in w.iter_mut().enumerate() { *b = ((i * 37 + 11) % 251) as u8; }
        for blk in 0..rows * bpr {
            let off = blk * Q4_K_SIZE;
            let d = 0.0173f32.to_bits() as u16;
            w[off..off+2].copy_from_slice(&d.to_le_bytes());
            w[off+2..off+4].copy_from_slice(&d.to_le_bytes());
            for j in 4..16 { w[off+j] = ((j*13+5)%64) as u8; }
        }
        let x: Vec<f32> = (0..cols).map(|i| ((i*7%23) as f32 - 11.0)/7.0).collect();
        let act = quantize(&x);
        let k = requantize(&act);
        let old = pack_q4_k(&w, rows, cols);
        let new = pack(&w, rows, cols);
        println!("old   {:?}", gemv_q4k(&old, &act));
        println!("scalar{:?}", (0..rows).map(|r| row_scalar(&new, r, &k)).collect::<Vec<_>>());
        println!("avx2  {:?}", gemv(&new, &k));
        use crate::dequant::dequant_q4_k;
        let row_bytes = &w[..cols / QK_K * Q4_K_SIZE];
        let wf = dequant_q4_k(row_bytes);
        let reference: f32 = wf.iter().zip(&x).map(|(a, b)| a * b).sum();
        println!("dequant ref {reference:.3}");
        // per block, three ways
        let bpr0 = cols / QK_K;
        for b in 0..bpr0 {
            let bi = b;
            let mut dot = 0i32;
            for g in 0..8 {
                let c = g / 2;
                let high = g % 2 == 1;
                for i in 0..32 {
                    let byte = new.qs[bi * 128 + c * 32 + i];
                    let q = if high { (byte >> 4) as i32 } else { (byte & 0x0f) as i32 };
                    dot += q * new.sc[bi * 8 + g] as i32 * k.q[b * 256 + g * 32 + i] as i32;
                }
            }
            let mut mins = 0i32;
            for g in 0..8 { mins += new.mn[bi * 8 + g] as i32 * k.bsum[b * 8 + g]; }
            println!("block {b}: d={:.6} dmin={:.6} dot={dot} mins={mins} contrib={:.3}",
                new.d[bi], new.dmin[bi],
                new.d[bi] * k.d[b] * dot as f32 - new.dmin[bi] * k.d[b] * mins as f32);
        }
        println!("act.d(k) {:?}", &k.d);
        for b in 0..(cols / QK_K) {
            let s_old: i32 = act.q[b * 256..(b + 1) * 256].iter().map(|&v| v as i32).sum();
            let s_new: i32 = k.q[b * 256..(b + 1) * 256].iter().map(|&v| v as i32).sum();
            println!("block {b}: act.q sum={s_old} k.q sum={s_new} len={}", k.q.len());
        }
        println!("act.d(per32) {:?}", &act.d);
        println!("act bsum {:?}", &k.bsum[..8]);
    }
}
