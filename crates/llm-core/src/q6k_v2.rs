//! Q6_K with the 8 bit block scales kept as integers.
//!
//! `token_embd` is Q6_K and 78 MB of the 372 MB model, and every token has to run
//! the whole thing to get logits over 151936 rows. Phase timers put that one matrix
//! at 13.3 ms per token, more than the entire Q4_K side (11.9 ms) on a fifth of the
//! bytes. The disassembly says why: 220 instructions per 256 values, of which 58 are
//! horizontal reductions, because Q6_K changes scale every 16 values.
//!
//! Here the two scales of a 32 value group are blended into one i16 vector and go
//! into `vpmaddwd`, so the scale is applied inside the multiply and the partial sum
//! never leaves the vector registers. With an activation that carries one scale per
//! 256 values (`ActQ8K`), the block factor is applied once per super block instead of
//! sixteen times.

// The loop index is the byte offset in these kernels; an iterator would compute the same
// address with more ceremony. Allowed here rather than reformatted into something slower.
#![allow(clippy::needless_range_loop)]
use crate::dequant::{f16_to_f32, Q6_K_SIZE, QK_K};
use crate::q4k_v2::ActQ8K;

#[derive(Debug, Clone)]
pub struct PackedQ6KV2 {
    pub ql: Vec<u8>,
    pub qh: Vec<u8>,
    /// Raw int8 scale per 16 values, sixteen per super block.
    pub si: Vec<i8>,
    /// Block factor from the file's f16 `d`, one per super block.
    pub d: Vec<f32>,
    pub rows: usize,
    pub cols: usize,
}

impl PackedQ6KV2 {
    pub fn blocks_per_row(&self) -> usize {
        self.cols / QK_K
    }
}

/// Same as [`pack`] but pulls the tensor one row at a time, so a 127 MB tensor
/// costs 127 MB of packed data and one row of scratch instead of two copies.
pub fn pack_stream<R: std::io::Read>(
    r: &mut R,
    rows: usize,
    cols: usize,
) -> std::io::Result<PackedQ6KV2> {
    assert!(cols.is_multiple_of(QK_K), "cols must be a multiple of 256");
    let bpr = cols / QK_K;
    let n = rows * bpr;
    let mut ql = Vec::with_capacity(n * 128);
    let mut qh = Vec::with_capacity(n * 64);
    let mut si = Vec::with_capacity(n * 16);
    let mut d = Vec::with_capacity(n);
    let mut row = vec![0u8; bpr * Q6_K_SIZE];
    for _ in 0..rows {
        r.read_exact(&mut row)?;
        for b in 0..bpr {
            let off = b * Q6_K_SIZE;
            ql.extend_from_slice(&row[off..off + 128]);
            qh.extend_from_slice(&row[off + 128..off + 192]);
            for j in 0..16 {
                si.push(row[off + 192 + j] as i8);
            }
            d.push(f16_to_f32(u16::from_le_bytes([
                row[off + 208],
                row[off + 209],
            ])));
        }
    }
    Ok(PackedQ6KV2 {
        ql,
        qh,
        si,
        d,
        rows,
        cols,
    })
}

pub fn pack(w: &[u8], rows: usize, cols: usize) -> PackedQ6KV2 {
    assert!(cols.is_multiple_of(QK_K), "cols must be a multiple of 256");
    let bpr = cols / QK_K;
    assert!(w.len() >= rows * bpr * Q6_K_SIZE, "weight buffer too small");
    let n = rows * bpr;
    let mut ql = Vec::with_capacity(n * 128);
    let mut qh = Vec::with_capacity(n * 64);
    let mut si = Vec::with_capacity(n * 16);
    let mut d = Vec::with_capacity(n);
    for i in 0..n {
        let off = i * Q6_K_SIZE;
        ql.extend_from_slice(&w[off..off + 128]);
        qh.extend_from_slice(&w[off + 128..off + 192]);
        for j in 0..16 {
            si.push(w[off + 192 + j] as i8);
        }
        d.push(f16_to_f32(u16::from_le_bytes([w[off + 208], w[off + 209]])));
    }
    PackedQ6KV2 {
        ql,
        qh,
        si,
        d,
        rows,
        cols,
    }
}

pub fn row_scalar(p: &PackedQ6KV2, r: usize, act: &ActQ8K) -> f32 {
    let bpr = p.blocks_per_row();
    let mut acc = 0f32;
    for b in 0..bpr {
        let bi = r * bpr + b;
        let ql = &p.ql[bi * 128..bi * 128 + 128];
        let qh = &p.qh[bi * 64..bi * 64 + 64];
        let si = &p.si[bi * 16..bi * 16 + 16];
        let mut dot = 0i32;
        // Same mapping as dequant_q6_k: two halves of 128 values, four interleaved
        // groups per half, two scales per group.
        for n in 0..2usize {
            let (qlo, qho, sco) = (n * 64, n * 32, n * 8);
            for l in 0..32usize {
                let is = l / 16;
                let a0 = b * 256 + n * 128 + l;
                let q1 = ((ql[qlo + l] & 0x0f) | ((qh[qho + l] & 3) << 4)) as i32 - 32;
                let q2 = ((ql[qlo + l + 32] & 0x0f) | (((qh[qho + l] >> 2) & 3) << 4)) as i32 - 32;
                let q3 = ((ql[qlo + l] >> 4) | (((qh[qho + l] >> 4) & 3) << 4)) as i32 - 32;
                let q4 = ((ql[qlo + l + 32] >> 4) | (((qh[qho + l] >> 6) & 3) << 4)) as i32 - 32;
                dot += q1 * si[sco + is] as i32 * act.q[a0] as i32;
                dot += q2 * si[sco + is + 2] as i32 * act.q[a0 + 32] as i32;
                dot += q3 * si[sco + is + 4] as i32 * act.q[a0 + 64] as i32;
                dot += q4 * si[sco + is + 6] as i32 * act.q[a0 + 96] as i32;
            }
        }
        acc += p.d[bi] * act.d[b] * dot as f32;
    }
    acc
}

/// One row against the pool's pointers, row offset already applied. Same arithmetic as
/// `row_scalar`, and the same reasoning as `q4k_v2::row_raw`: no copy of the row.
///
/// # Safety
/// `ql` must cover `bpr*128` bytes, `qh` `bpr*64`, `si` `bpr*16`, `d` `bpr`; `aq` `bpr*256`
/// values, `ad` `bpr`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn row_raw(
    ql: *const u8,
    qh: *const u8,
    si: *const i8,
    d: *const f32,
    bpr: usize,
    aq: *const i8,
    ad: *const f32,
) -> f32 {
    let mut acc = 0f32;
    for b in 0..bpr {
        let mut dot = 0i32;
        for n in 0..2usize {
            let (qlo, qho, sco) = (n * 64, n * 32, n * 8);
            for l in 0..32usize {
                let is = l / 16;
                let a0 = b * 256 + n * 128 + l;
                let b0 = *ql.add(b * 128 + qlo + l);
                let b1 = *ql.add(b * 128 + qlo + l + 32);
                let h = *qh.add(b * 64 + qho + l);
                let q1 = ((b0 & 0x0f) | ((h & 3) << 4)) as i32 - 32;
                let q2 = ((b1 & 0x0f) | (((h >> 2) & 3) << 4)) as i32 - 32;
                let q3 = ((b0 >> 4) | (((h >> 4) & 3) << 4)) as i32 - 32;
                let q4 = ((b1 >> 4) | (((h >> 6) & 3) << 4)) as i32 - 32;
                let s0 = *si.add(b * 16 + sco + is) as i32;
                let s2 = *si.add(b * 16 + sco + is + 2) as i32;
                let s4 = *si.add(b * 16 + sco + is + 4) as i32;
                let s6 = *si.add(b * 16 + sco + is + 6) as i32;
                dot += q1 * s0 * *aq.add(a0) as i32;
                dot += q2 * s2 * *aq.add(a0 + 32) as i32;
                dot += q3 * s4 * *aq.add(a0 + 64) as i32;
                dot += q4 * s6 * *aq.add(a0 + 96) as i32;
            }
        }
        acc += *d.add(b) * *ad.add(b) * dot as f32;
    }
    acc
}

/// One row on aarch64 through the dot product instruction, when the CPU has it.
///
/// `row_raw`'s arithmetic, chunk for chunk. A chunk is the 16 values that share one scale, so the
/// scale stays outside the dot: `vdotq_s32` accumulates the products, and the sum is multiplied by
/// the scale once. That is exact because the scale is constant inside the chunk, and the four
/// chunk sums per group are added in the same order as the scalar loop.
///
/// # Safety
/// Same buffers as `row_raw`, and the CPU must have `dotprod`.
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "dotprod")]
pub unsafe fn row_neon(
    ql: *const u8,
    qh: *const u8,
    si: *const i8,
    d: *const f32,
    bpr: usize,
    aq: *const i8,
    ad: *const f32,
) -> f32 {
    use std::arch::aarch64::*;
    let low = vdupq_n_u8(0x0f);
    let three = vdupq_n_u8(3);
    let bias = vdupq_n_s8(32);
    let mut acc = 0f32;
    for b in 0..bpr {
        let mut dot = 0i32;
        for n in 0..2usize {
            for is in 0..2usize {
                let l = n * 64 + is * 16;
                let h = n * 32 + is * 16;
                let b0 = vld1q_u8(ql.add(b * 128 + l));
                let b1 = vld1q_u8(ql.add(b * 128 + l + 32));
                let hv = vld1q_u8(qh.add(b * 64 + h));
                // Same packing as the scalar loop: two bits of qh are the top two of each value.
                let q1 = vsubq_s8(
                    vreinterpretq_s8_u8(vorrq_u8(
                        vandq_u8(b0, low),
                        vshlq_n_u8(vandq_u8(hv, three), 4),
                    )),
                    bias,
                );
                let q2 = vsubq_s8(
                    vreinterpretq_s8_u8(vorrq_u8(
                        vandq_u8(b1, low),
                        vshlq_n_u8(vandq_u8(vshrq_n_u8(hv, 2), three), 4),
                    )),
                    bias,
                );
                let q3 = vsubq_s8(
                    vreinterpretq_s8_u8(vorrq_u8(
                        vshrq_n_u8(b0, 4),
                        vshlq_n_u8(vandq_u8(vshrq_n_u8(hv, 4), three), 4),
                    )),
                    bias,
                );
                let q4 = vsubq_s8(
                    vreinterpretq_s8_u8(vorrq_u8(
                        vshrq_n_u8(b1, 4),
                        vshlq_n_u8(vandq_u8(vshrq_n_u8(hv, 6), three), 4),
                    )),
                    bias,
                );
                let a0 = b * 256 + n * 128 + is * 16;
                let zero = vdupq_n_s32(0);
                let d1 = vaddvq_s32(vdotq_s32(zero, q1, vld1q_s8(aq.add(a0))));
                let d2 = vaddvq_s32(vdotq_s32(zero, q2, vld1q_s8(aq.add(a0 + 32))));
                let d3 = vaddvq_s32(vdotq_s32(zero, q3, vld1q_s8(aq.add(a0 + 64))));
                let d4 = vaddvq_s32(vdotq_s32(zero, q4, vld1q_s8(aq.add(a0 + 96))));
                let base = b * 16 + n * 8 + is;
                dot += d1 * *si.add(base) as i32;
                dot += d2 * *si.add(base + 2) as i32;
                dot += d3 * *si.add(base + 4) as i32;
                dot += d4 * *si.add(base + 6) as i32;
            }
        }
        acc += *d.add(b) * *ad.add(b) * dot as f32;
    }
    acc
}

/// `row_raw`, or the dot product kernel where one exists. See `q4k_v2::row_best`.
///
/// # Safety
/// As `row_raw`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn row_best(
    ql: *const u8,
    qh: *const u8,
    si: *const i8,
    d: *const f32,
    bpr: usize,
    aq: *const i8,
    ad: *const f32,
) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        if crate::q4k_v2::has_neon_dot() {
            return row_neon(ql, qh, si, d, bpr, aq, ad);
        }
    }
    row_raw(ql, qh, si, d, bpr, aq, ad)
}

/// Four activations through one pass over the weights.
///
/// Prefill used to call `gemv` four times per batch, streaming the same Q6_K weights four times,
/// and Q6_K is most of the prefill matmul time. Here each block is unpacked once and dotted
/// against up to four activations before the loop moves on.
pub fn row4(p: &PackedQ6KV2, r: usize, acts: &[&ActQ8K]) -> [f32; 4] {
    let bpr = p.blocks_per_row();
    let n = acts.len().min(4);
    let mut acc = [0f32; 4];
    for b in 0..bpr {
        let bi = r * bpr + b;
        let ql = &p.ql[bi * 128..bi * 128 + 128];
        let qh = &p.qh[bi * 64..bi * 64 + 64];
        let si = &p.si[bi * 16..bi * 16 + 16];
        let mut dot = [0i32; 4];
        for half in 0..2usize {
            let (qlo, qho, sco) = (half * 64, half * 32, half * 8);
            for l in 0..32usize {
                let is = l / 16;
                let a0 = b * 256 + half * 128 + l;
                let q1 = ((ql[qlo + l] & 0x0f) | ((qh[qho + l] & 3) << 4)) as i32 - 32;
                let q2 = ((ql[qlo + l + 32] & 0x0f) | (((qh[qho + l] >> 2) & 3) << 4)) as i32 - 32;
                let q3 = ((ql[qlo + l] >> 4) | (((qh[qho + l] >> 4) & 3) << 4)) as i32 - 32;
                let q4 = ((ql[qlo + l + 32] >> 4) | (((qh[qho + l] >> 6) & 3) << 4)) as i32 - 32;
                let w0 = q1 * si[sco + is] as i32;
                let w1 = q2 * si[sco + is + 2] as i32;
                let w2 = q3 * si[sco + is + 4] as i32;
                let w3 = q4 * si[sco + is + 6] as i32;
                for (j, a) in acts.iter().enumerate().take(n) {
                    let q = &a.q;
                    dot[j] += w0 * q[a0] as i32
                        + w1 * q[a0 + 32] as i32
                        + w2 * q[a0 + 64] as i32
                        + w3 * q[a0 + 96] as i32;
                }
            }
        }
        for j in 0..n {
            acc[j] += p.d[bi] * acts[j].d[b] * dot[j] as f32;
        }
    }
    acc
}

/// Four activations through one row on AVX2: same unpack as `row_avx2`, four accumulators.
///
/// # Safety
/// The caller checked AVX2 and FMA; row `r` is inside the packed buffers and every activation
/// covers `cols` values.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn row4_avx2(p: &PackedQ6KV2, r: usize, acts: &[&ActQ8K], out: &mut [f32; 4]) {
    use std::arch::x86_64::*;
    let bpr = p.blocks_per_row();
    let n = acts.len().min(4);
    let m0f = _mm256_set1_epi8(0x0f);
    let m03 = _mm256_set1_epi8(0x03);
    let c32 = _mm256_set1_epi8(32);
    let mut acc = [_mm256_setzero_ps(); 4];

    for b in 0..bpr {
        let bi = r * bpr + b;
        let lp = p.ql.as_ptr().add(bi * 128);
        let hp = p.qh.as_ptr().add(bi * 64);
        let sp = p.si.as_ptr().add(bi * 16);
        let mut iacc = [_mm256_setzero_si256(); 4];

        for chunk in 0..2 {
            let qa = _mm256_loadu_si256(lp.add(chunk * 64) as *const __m256i);
            let qb = _mm256_loadu_si256(lp.add(chunk * 64 + 32) as *const __m256i);
            let h = _mm256_loadu_si256(hp.add(chunk * 32) as *const __m256i);

            let lo_a = _mm256_and_si256(qa, m0f);
            let lo_b = _mm256_and_si256(qb, m0f);
            let hi_a = _mm256_and_si256(_mm256_srli_epi16(qa, 4), m0f);
            let hi_b = _mm256_and_si256(_mm256_srli_epi16(qb, 4), m0f);

            let g0 = _mm256_sub_epi8(
                _mm256_or_si256(lo_a, _mm256_slli_epi16(_mm256_and_si256(h, m03), 4)),
                c32,
            );
            let g1 = _mm256_sub_epi8(
                _mm256_or_si256(
                    lo_b,
                    _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h, 2), m03), 4),
                ),
                c32,
            );
            let g2 = _mm256_sub_epi8(
                _mm256_or_si256(
                    hi_a,
                    _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h, 4), m03), 4),
                ),
                c32,
            );
            let g3 = _mm256_sub_epi8(
                _mm256_or_si256(
                    hi_b,
                    _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h, 6), m03), 4),
                ),
                c32,
            );

            let sb = chunk * 8;
            for (gi, gv) in [g0, g1, g2, g3].into_iter().enumerate() {
                let qv = _mm256_sign_epi8(gv, gv);
                let s0 = _mm256_set1_epi16(*sp.add(sb + gi * 2) as i16);
                let s1 = _mm256_set1_epi16(*sp.add(sb + gi * 2 + 1) as i16);
                let sv = _mm256_blend_epi32(s0, s1, 0b1111_0000);
                for k in 0..n {
                    let ap = acts[k].q.as_ptr().add(b * 256 + chunk * 128 + gi * 32);
                    let av = _mm256_loadu_si256(ap as *const __m256i);
                    let av = _mm256_sign_epi8(av, gv);
                    let sums = _mm256_maddubs_epi16(qv, av);
                    let scaled = _mm256_madd_epi16(sums, sv);
                    iacc[k] = _mm256_add_epi32(iacc[k], scaled);
                }
            }
        }

        for k in 0..n {
            let factor = _mm256_set1_ps(p.d[bi] * acts[k].d[b]);
            acc[k] = _mm256_fmadd_ps(factor, _mm256_cvtepi32_ps(iacc[k]), acc[k]);
        }
    }

    for k in 0..n {
        let lo = _mm256_castps256_ps128(acc[k]);
        let hi = _mm256_extractf128_ps(acc[k], 1);
        let q = _mm_add_ps(lo, hi);
        let q = _mm_hadd_ps(q, q);
        let q = _mm_hadd_ps(q, q);
        out[k] = _mm_cvtss_f32(q);
    }
}

/// Every row, four activations at a time.
pub fn gemv4(p: &PackedQ6KV2, acts: &[&ActQ8K]) -> Vec<[f32; 4]> {
    let mut out = vec![[0f32; 4]; p.rows];
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        for (r, slot) in out.iter_mut().enumerate() {
            // SAFETY: row r is inside the packed buffers, activations cover cols.
            unsafe { row4_avx2(p, r, acts, slot) };
        }
        return out;
    }
    for (r, slot) in out.iter_mut().enumerate() {
        *slot = row4(p, r, acts);
    }
    out
}

pub fn gemv(p: &PackedQ6KV2, act: &ActQ8K) -> Vec<f32> {
    let mut out = vec![0f32; p.rows];
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            for (r, slot) in out.iter_mut().enumerate() {
                // SAFETY: row r is inside the packed buffers, activation covers cols.
                *slot = unsafe { row_avx2(p, r, act) };
            }
            return out;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        let bpr = p.blocks_per_row();
        let (wq, wd) = (act.q.as_ptr(), act.d.as_ptr());
        for (r, slot) in out.iter_mut().enumerate() {
            // SAFETY: the row is inside the packed buffers, the activation covers cols.
            *slot = unsafe {
                row_best(
                    p.ql.as_ptr().add(r * bpr * 128),
                    p.qh.as_ptr().add(r * bpr * 64),
                    p.si.as_ptr().add(r * bpr * 16),
                    p.d.as_ptr().add(r * bpr),
                    bpr,
                    wq,
                    wd,
                )
            };
        }
        return out;
    }
    #[allow(unreachable_code)]
    for (r, slot) in out.iter_mut().enumerate() {
        *slot = row_scalar(p, r, act);
    }
    out
}

/// One row from raw pointers, so the pool can split by rows without building a
/// `PackedQ6KV2` view per job.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn row_ptrs(
    ql0: *const u8,
    qh0: *const u8,
    si0: *const i8,
    d0: *const f32,
    aqw: *const i8,
    adw: *const f32,
    bpr: usize,
) -> f32 {
    use std::arch::x86_64::*;
    let m0f = _mm256_set1_epi8(0x0f);
    let m03 = _mm256_set1_epi8(0x03);
    let c32 = _mm256_set1_epi8(32);
    let mut acc = _mm256_setzero_ps();

    for b in 0..bpr {
        let lp = ql0.add(b * 128);
        let hp = qh0.add(b * 64);
        let sp = si0.add(b * 16);
        let ap = aqw.add(b * 256);
        let mut iacc = _mm256_setzero_si256();

        for chunk in 0..2 {
            let qa = _mm256_loadu_si256(lp.add(chunk * 64) as *const __m256i);
            let qb = _mm256_loadu_si256(lp.add(chunk * 64 + 32) as *const __m256i);
            let h = _mm256_loadu_si256(hp.add(chunk * 32) as *const __m256i);

            let lo_a = _mm256_and_si256(qa, m0f);
            let lo_b = _mm256_and_si256(qb, m0f);
            let hi_a = _mm256_and_si256(_mm256_srli_epi16(qa, 4), m0f);
            let hi_b = _mm256_and_si256(_mm256_srli_epi16(qb, 4), m0f);

            let g0 = _mm256_sub_epi8(
                _mm256_or_si256(lo_a, _mm256_slli_epi16(_mm256_and_si256(h, m03), 4)),
                c32,
            );
            let g1 = _mm256_sub_epi8(
                _mm256_or_si256(
                    lo_b,
                    _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h, 2), m03), 4),
                ),
                c32,
            );
            let g2 = _mm256_sub_epi8(
                _mm256_or_si256(
                    hi_a,
                    _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h, 4), m03), 4),
                ),
                c32,
            );
            let g3 = _mm256_sub_epi8(
                _mm256_or_si256(
                    hi_b,
                    _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h, 6), m03), 4),
                ),
                c32,
            );

            let base = ap.add(chunk * 128);
            let sb = chunk * 8;
            for (gi, gv) in [g0, g1, g2, g3].into_iter().enumerate() {
                let av = _mm256_loadu_si256(base.add(gi * 32) as *const __m256i);
                let qv = _mm256_sign_epi8(gv, gv);
                let av = _mm256_sign_epi8(av, gv);
                let sums = _mm256_maddubs_epi16(qv, av);
                let s0 = _mm256_set1_epi16(*sp.add(sb + gi * 2) as i16);
                let s1 = _mm256_set1_epi16(*sp.add(sb + gi * 2 + 1) as i16);
                let sv = _mm256_blend_epi32(s0, s1, 0b1111_0000);
                iacc = _mm256_add_epi32(iacc, _mm256_madd_epi16(sums, sv));
            }
        }

        let factor = _mm256_set1_ps(*d0.add(b) * *adw.add(b));
        acc = _mm256_fmadd_ps(factor, _mm256_cvtepi32_ps(iacc), acc);
    }

    let lo = _mm256_castps256_ps128(acc);
    let hi = _mm256_extractf128_ps(acc, 1);
    let q = _mm_add_ps(lo, hi);
    let q = _mm_hadd_ps(q, q);
    let q = _mm_hadd_ps(q, q);
    _mm_cvtss_f32(q)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn row_avx2(p: &PackedQ6KV2, r: usize, act: &ActQ8K) -> f32 {
    use std::arch::x86_64::*;
    let bpr = p.blocks_per_row();
    let m0f = _mm256_set1_epi8(0x0f);
    let m03 = _mm256_set1_epi8(0x03);
    let c32 = _mm256_set1_epi8(32);
    let mut acc = _mm256_setzero_ps();

    for b in 0..bpr {
        let bi = r * bpr + b;
        let lp = p.ql.as_ptr().add(bi * 128);
        let hp = p.qh.as_ptr().add(bi * 64);
        let sp = p.si.as_ptr().add(bi * 16);
        let ap = act.q.as_ptr().add(b * 256);
        let mut iacc = _mm256_setzero_si256();

        for chunk in 0..2 {
            let qa = _mm256_loadu_si256(lp.add(chunk * 64) as *const __m256i);
            let qb = _mm256_loadu_si256(lp.add(chunk * 64 + 32) as *const __m256i);
            let h = _mm256_loadu_si256(hp.add(chunk * 32) as *const __m256i);

            let lo_a = _mm256_and_si256(qa, m0f);
            let lo_b = _mm256_and_si256(qb, m0f);
            let hi_a = _mm256_and_si256(_mm256_srli_epi16(qa, 4), m0f);
            let hi_b = _mm256_and_si256(_mm256_srli_epi16(qb, 4), m0f);

            let g0 = _mm256_sub_epi8(
                _mm256_or_si256(lo_a, _mm256_slli_epi16(_mm256_and_si256(h, m03), 4)),
                c32,
            );
            let g1 = _mm256_sub_epi8(
                _mm256_or_si256(
                    lo_b,
                    _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h, 2), m03), 4),
                ),
                c32,
            );
            let g2 = _mm256_sub_epi8(
                _mm256_or_si256(
                    hi_a,
                    _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h, 4), m03), 4),
                ),
                c32,
            );
            let g3 = _mm256_sub_epi8(
                _mm256_or_si256(
                    hi_b,
                    _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h, 6), m03), 4),
                ),
                c32,
            );

            let base = ap.add(chunk * 128);
            let sb = chunk * 8;
            for (gi, gv) in [g0, g1, g2, g3].into_iter().enumerate() {
                let av = _mm256_loadu_si256(base.add(gi * 32) as *const __m256i);
                // maddubs wants an unsigned first operand, so the usual ggml trick:
                // absolute value on the weights, sign moved onto the activation.
                let qv = _mm256_sign_epi8(gv, gv);
                let av = _mm256_sign_epi8(av, gv);
                let sums = _mm256_maddubs_epi16(qv, av);

                // Two scales per 32 value group: the low 8 pair lanes and the high 8.
                let s0 = _mm256_set1_epi16(*sp.add(sb + gi * 2) as i16);
                let s1 = _mm256_set1_epi16(*sp.add(sb + gi * 2 + 1) as i16);
                // blend_epi16 only has eight mask bits and repeats them over the two
                // halves, so the split has to be done at 32 bit lane granularity:
                // lanes 0..3 (pairs of the first 16 values) keep s0, 4..7 take s1.
                let sv = _mm256_blend_epi32(s0, s1, 0b1111_0000);
                let scaled = _mm256_madd_epi16(sums, sv);
                iacc = _mm256_add_epi32(iacc, scaled);
            }
        }

        // One conversion and one fma per super block instead of sixteen.
        let factor = _mm256_set1_ps(p.d[bi] * act.d[b]);
        acc = _mm256_fmadd_ps(factor, _mm256_cvtepi32_ps(iacc), acc);
    }

    let lo = _mm256_castps256_ps128(acc);
    let hi = _mm256_extractf128_ps(acc, 1);
    let q = _mm_add_ps(lo, hi);
    let q = _mm_hadd_ps(q, q);
    let q = _mm_hadd_ps(q, q);
    _mm_cvtss_f32(q)
}

#[cfg(all(test, target_arch = "aarch64"))]
mod neon_tests {
    use super::*;

    /// The dot product kernel against the scalar loop, bit for bit, on the same bytes.
    #[test]
    fn neon_matches_scalar_row_for_row() {
        if !crate::q4k_v2::has_neon_dot() {
            eprintln!("skipped: this CPU has no dotprod");
            return;
        }
        let (rows, cols) = (8, 512);
        let bpr = cols / QK_K;
        let mut raw = Vec::new();
        for i in 0..rows * bpr {
            let mut b = vec![0u8; Q6_K_SIZE];
            for (j, slot) in b.iter_mut().enumerate().take(192) {
                *slot = ((i * 37 + j * 7) % 256) as u8;
            }
            for j in 0..16 {
                b[192 + j] = ((i * 5 + j * 3) % 41) as i64 as u8 - 20i64 as u8;
            }
            b[208..210].copy_from_slice(&0x2000u16.to_le_bytes());
            raw.extend(b);
        }
        let p = pack(&raw, rows, cols);
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.017).sin()).collect();
        let a8 = crate::quant::quantize(&x);
        let act = a8.wide();
        let (wq, wd) = (act.q.as_ptr(), act.d.as_ptr());
        for r in 0..rows {
            let want = row_scalar(&p, r, &act);
            // SAFETY: the row is inside the packed buffers, the activation covers cols.
            let got = unsafe {
                row_best(
                    p.ql.as_ptr().add(r * bpr * 128),
                    p.qh.as_ptr().add(r * bpr * 64),
                    p.si.as_ptr().add(r * bpr * 16),
                    p.d.as_ptr().add(r * bpr),
                    bpr,
                    wq,
                    wd,
                )
            };
            assert_eq!(want.to_bits(), got.to_bits(), "row {r}: {want} vs {got}");
        }
    }
}

/// Every value of a packed matrix, in row major order, for the batched integer kernel.
///
/// Same six bit unpack as [`crate::q6k::to_f32`], with the block factor and the int8 scale kept
/// apart here, so the product is `d * si * (q - 32)`.
pub fn to_f32(p: &PackedQ6KV2) -> Vec<f32> {
    let bpr = p.blocks_per_row();
    let mut out = vec![0f32; p.rows * p.cols];
    for r in 0..p.rows {
        for b in 0..bpr {
            let blk = r * bpr + b;
            let lb = blk * 128;
            let hb = blk * 64;
            let sb = blk * 16;
            let base = r * p.cols + b * QK_K;
            for n in 0..2 {
                let (qlo, qho, sco) = (lb + n * 64, hb + n * 32, sb + n * 8);
                for l in 0..32usize {
                    let is = l / 16;
                    let q1 = ((p.ql[qlo + l] & 0x0f) | ((p.qh[qho + l] & 3) << 4)) as i32 - 32;
                    let q2 = ((p.ql[qlo + l + 32] & 0x0f) | (((p.qh[qho + l] >> 2) & 3) << 4))
                        as i32
                        - 32;
                    let q3 = ((p.ql[qlo + l] >> 4) | (((p.qh[qho + l] >> 4) & 3) << 4)) as i32 - 32;
                    let q4 =
                        ((p.ql[qlo + l + 32] >> 4) | (((p.qh[qho + l] >> 6) & 3) << 4)) as i32 - 32;
                    let b0 = base + n * 128;
                    let d = p.d[blk];
                    out[b0 + l] = d * p.si[sco + is] as f32 * q1 as f32;
                    out[b0 + l + 32] = d * p.si[sco + is + 2] as f32 * q2 as f32;
                    out[b0 + l + 64] = d * p.si[sco + is + 4] as f32 * q3 as f32;
                    out[b0 + l + 96] = d * p.si[sco + is + 6] as f32 * q4 as f32;
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::q4k_v2::requantize;
    use crate::q6k::{gemv_q6k, pack_q6_k};
    use crate::quant::quantize;

    fn synthetic(rows: usize, cols: usize) -> Vec<u8> {
        let bpr = cols / QK_K;
        let mut w = vec![0u8; rows * bpr * Q6_K_SIZE];
        for (i, byte) in w.iter_mut().enumerate() {
            *byte = ((i * 53 + 7) % 251) as u8;
        }
        for b in 0..rows * bpr {
            let off = b * Q6_K_SIZE;
            for j in 0..16 {
                w[off + 192 + j] = (j as u8).wrapping_mul(9).wrapping_add(3) % 40;
            }
            let d = 0.0121f32.to_bits() as u16;
            w[off + 208..off + 210].copy_from_slice(&d.to_le_bytes());
        }
        w
    }

    #[test]
    fn integer_scales_match_the_float_path() {
        let (rows, cols) = (5usize, 512usize);
        let w = synthetic(rows, cols);
        let old = pack_q6_k(&w, rows, cols);
        let new = pack(&w, rows, cols);
        let x: Vec<f32> = (0..cols)
            .map(|i| ((i * 11 % 31) as f32 - 15.0) / 8.0)
            .collect();
        let act = quantize(&x);
        let wide = requantize(&act);

        let a = gemv_q6k(&old, &act);
        let b = gemv(&new, &wide);
        let mut worst = 0f32;
        for (u, v) in a.iter().zip(&b) {
            worst = worst.max((u - v).abs() / u.abs().max(1.0));
        }
        assert!(worst < 5e-3, "worst relative difference: {worst:e}");
    }

    #[test]
    fn streaming_pack_equals_the_slice_pack() {
        let (rows, cols) = (3usize, 512usize);
        let w = synthetic(rows, cols);
        let a = pack(&w, rows, cols);
        let mut cursor = std::io::Cursor::new(w);
        let b = pack_stream(&mut cursor, rows, cols).expect("stream");
        assert_eq!(a.ql, b.ql);
        assert_eq!(a.qh, b.qh);
        assert_eq!(a.si, b.si);
        assert_eq!(a.d, b.d);
    }

    #[test]
    fn scalar_matches_the_vector_path() {
        let (rows, cols) = (3usize, 256usize);
        let w = synthetic(rows, cols);
        let p = pack(&w, rows, cols);
        let x: Vec<f32> = (0..cols).map(|i| ((i % 17) as f32 - 8.0) / 5.0).collect();
        let act = requantize(&quantize(&x));
        let v = gemv(&p, &act);
        for r in 0..rows {
            let s = row_scalar(&p, r, &act);
            assert!(
                (v[r] - s).abs() / s.abs().max(1.0) < 1e-3,
                "row {r}: {v:?} vs {s}"
            );
        }
    }

    #[test]
    fn the_batched_rows_match_one_at_a_time() {
        let (rows, cols) = (5usize, 512usize);
        let p = pack(&synthetic(rows, cols), rows, cols);
        let xs: Vec<Vec<f32>> = (0..4)
            .map(|j| {
                (0..cols)
                    .map(|i| ((i * (j + 3) % 71) as f32 - 35.0) / 7.0)
                    .collect()
            })
            .collect();
        let acts: Vec<ActQ8K> = xs.iter().map(|x| requantize(&quantize(x))).collect();
        let views: Vec<&ActQ8K> = acts.iter().collect();
        let batched = gemv4(&p, &views);
        for (r, row) in batched.iter().enumerate() {
            for (j, got) in row.iter().enumerate() {
                let want = row_scalar(&p, r, &acts[j]);
                assert!(
                    (got - want).abs() <= 1e-4 * want.abs().max(1.0),
                    "row {r} activation {j}: batched {got} vs single {want}"
                );
            }
        }
    }
}
