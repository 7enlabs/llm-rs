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

/// Four activations over one row, vectorised.
///
/// The scalar batch kernel unpacked a block once but did the arithmetic four times in scalar, which
/// lost to four AVX2 passes. Here the unpack (`g0..g3`) and the per-group scale vector are computed
/// once per 32 values and reused for all four activations, so both savings apply at once.
///
/// # Safety
///
/// `ql0`, `qh0`, `si0` and `d0` must point at a packed matrix with at least `r + 1` rows where
/// `r` is the row index, each activation pointer must cover `bpr * 256` int8 values, and its
/// scale pointer `bpr` floats.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn row4_avx2(
    ql0: *const u8,
    qh0: *const u8,
    si0: *const i8,
    d0: *const f32,
    bpr: usize,
    r: usize,
    aq: &[*const i8],
    ad: &[*const f32],
    out: &mut [f32; 4],
) {
    use std::arch::x86_64::*;
    let n = aq.len().min(4);
    let m0f = _mm256_set1_epi8(0x0f);
    let m03 = _mm256_set1_epi8(0x03);
    let c32 = _mm256_set1_epi8(32);
    let mut acc = [_mm256_setzero_ps(); 4];

    let row = r * bpr;
    for b in 0..bpr {
        let lp = ql0.add((row + b) * 128);
        let hp = qh0.add((row + b) * 64);
        let sp = si0.add((row + b) * 16);
        let db = *d0.add(row + b);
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
                let off = chunk * 128 + gi * 32;
                for j in 0..n {
                    let av = _mm256_loadu_si256(aq[j].add(b * 256 + off) as *const __m256i);
                    let av = _mm256_sign_epi8(av, gv);
                    let sums = _mm256_maddubs_epi16(qv, av);
                    iacc[j] = _mm256_add_epi32(iacc[j], _mm256_madd_epi16(sums, sv));
                }
            }
        }

        for j in 0..n {
            let factor = _mm256_set1_ps(db * *ad[j].add(b));
            acc[j] = _mm256_fmadd_ps(factor, _mm256_cvtepi32_ps(iacc[j]), acc[j]);
        }
    }

    for j in 0..n {
        let lo = _mm256_castps256_ps128(acc[j]);
        let hi = _mm256_extractf128_ps(acc[j], 1);
        let q = _mm_add_ps(lo, hi);
        let q = _mm_hadd_ps(q, q);
        let q = _mm_hadd_ps(q, q);
        out[j] = _mm_cvtss_f32(q);
    }
}

/// The same four-activation row at 64 values per register.
///
/// A block is 256 values, and the ql layout already holds contiguous nibbles for two 32 value
/// groups per 64 bytes, so one 512-bit load feeds two scale groups at once. The high nibbles of the
/// same load feed the next two groups, which is why four slices cover a block.
///
/// # Safety
///
/// The pointers must describe a packed matrix with row `r` present, each activation must cover
/// `bpr * 256` int8 values with `bpr` f32 scales, and `out` must hold four lanes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,fma")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn row4_avx512(
    ql0: *const u8,
    qh0: *const u8,
    si0: *const i8,
    d0: *const f32,
    bpr: usize,
    r: usize,
    aq: &[*const i8],
    ad: &[*const f32],
    out: &mut [f32; 4],
) {
    use std::arch::x86_64::*;
    let n = aq.len().min(4);
    let m0f = _mm512_set1_epi8(0x0f);
    let m03 = _mm256_set1_epi8(0x03);
    let c32 = _mm512_set1_epi8(32);
    let mut acc = [_mm512_setzero_ps(); 4];

    let row = r * bpr;
    for b in 0..bpr {
        let lp = ql0.add((row + b) * 128);
        let hp = qh0.add((row + b) * 64);
        let sp = si0.add((row + b) * 16);
        let db = *d0.add(row + b);
        let mut iacc = [_mm512_setzero_si512(); 4];

        for s in 0..4usize {
            // A 64-value slice takes its two high bits from qh as follows: for the low nibbles
            // (s = 0, 1) both 32-lane halves read the same 32 bytes, shifted by 0 and 2; for the high
            // nibbles (s = 2, 3) the halves read two different 32-byte blocks, both shifted by 4
            // (s = 2) or 6 (s = 3). Getting this wrong mixes values 128..255 with 0..127.
            let qoff = (s % 2) * 64;
            let high = s >= 2;
            let hoff = if high { 0 } else { (s % 2) * 32 };
            let sh = if high { (s - 2) * 2 + 4 } else { 0 };
            let qv = _mm512_loadu_si512(lp.add(qoff) as *const __m512i);
            let nib = if s % 2 == 0 {
                _mm512_and_si512(qv, m0f)
            } else {
                _mm512_and_si512(_mm512_srli_epi16::<4>(qv), m0f)
            };
            let h32a = _mm256_loadu_si256(hp.add(hoff) as *const __m256i);
            let h32b = if high {
                _mm256_loadu_si256(hp.add(hoff + 32) as *const __m256i)
            } else {
                h32a
            };
            // The shift amount is a const generic, so each case picks its own instantiation.
            let (h0, h1) = if sh == 0 {
                (_mm256_srli_epi16::<0>(h32a), _mm256_srli_epi16::<2>(h32b))
            } else if sh == 4 {
                (_mm256_srli_epi16::<4>(h32a), _mm256_srli_epi16::<4>(h32b))
            } else {
                (_mm256_srli_epi16::<6>(h32a), _mm256_srli_epi16::<6>(h32b))
            };
            let h_lo = _mm256_slli_epi16(_mm256_and_si256(h0, m03), 4);
            let h_hi = _mm256_slli_epi16(_mm256_and_si256(h1, m03), 4);
            let hc = _mm512_inserti64x4(_mm512_castsi256_si512(h_lo), h_hi, 1);
            let g = _mm512_sub_epi8(_mm512_or_si512(nib, hc), c32);

            // 64 values cover four scale groups of 16, four int32 lanes each.
            let gb = s * 4;
            // `madd_epi16` consumes 16-bit lanes, so the scale vector has to be 16-bit too: two
            // lanes per int32 output, eight per group of sixteen values. Built as i32 it starved
            // every other product and threw the row off by an order of magnitude.
            let mut sv = [0i16; 32];
            for lane in 0..32usize {
                sv[lane] = *sp.add(gb + lane / 8) as i16;
            }
            let svv = _mm512_loadu_si512(sv.as_ptr() as *const __m512i);
            // 512-bit has no `sign_epi8`: take the absolute value of the weights and flip the sign
            // of the activation wherever the weight was negative, which is the same product.
            let qs = _mm512_abs_epi8(g);
            let neg = _mm512_cmpgt_epi8_mask(_mm512_setzero_si512(), g);
            for j in 0..n {
                let av0 = _mm512_loadu_si512(aq[j].add(b * 256 + s * 64) as *const __m512i);
                let av = _mm512_mask_sub_epi8(av0, neg, _mm512_setzero_si512(), av0);
                let sums = _mm512_maddubs_epi16(qs, av);
                iacc[j] = _mm512_add_epi32(iacc[j], _mm512_madd_epi16(sums, svv));
            }
        }

        for j in 0..n {
            let factor = _mm512_set1_ps(db * *ad[j].add(b));
            acc[j] = _mm512_fmadd_ps(factor, _mm512_cvtepi32_ps(iacc[j]), acc[j]);
        }
    }

    for j in 0..n {
        out[j] = _mm512_reduce_add_ps(acc[j]);
    }
}

/// One row for up to four activations, from raw pointers.
///
/// The pool hands out pointers rather than a `PackedQ6KV2` (that type owns its buffers), so the
/// batch kernel needs this form to take part in the worker split. Same arithmetic as `row4`.
///
/// # Safety
///
/// The pointers must describe a packed matrix whose row `r` exists, every activation must cover
/// `bpr * 256` int8 values with `bpr` scales, and `out` must hold four lanes.
#[allow(clippy::too_many_arguments)]
pub unsafe fn row4_ptrs(
    ql: *const u8,
    qh: *const u8,
    si: *const i8,
    d: *const f32,
    bpr: usize,
    r: usize,
    aq: &[*const i8],
    ad: &[*const f32],
    out: &mut [f32; 4],
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vl")
        {
            row4_avx512(ql, qh, si, d, bpr, r, aq, ad, out);
            return;
        }
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            row4_avx2(ql, qh, si, d, bpr, r, aq, ad, out);
            return;
        }
    }
    let n = aq.len().min(4);
    let mut acc = [0f32; 4];
    for b in 0..bpr {
        let bi = r * bpr + b;
        let qlb = ql.add(bi * 128);
        let qhb = qh.add(bi * 64);
        let sib = si.add(bi * 16);
        let mut dot = [0i32; 4];
        for half in 0..2usize {
            let (qlo, qho, sco) = (half * 64, half * 32, half * 8);
            for l in 0..32usize {
                let is = l / 16;
                let a0 = b * 256 + half * 128 + l;
                let q1 = ((*qlb.add(qlo + l) & 0x0f) | ((*qhb.add(qho + l) & 3) << 4)) as i32 - 32;
                let q2 = ((*qlb.add(qlo + l + 32) & 0x0f) | (((*qhb.add(qho + l) >> 2) & 3) << 4))
                    as i32
                    - 32;
                let q3 =
                    ((*qlb.add(qlo + l) >> 4) | (((*qhb.add(qho + l) >> 4) & 3) << 4)) as i32 - 32;
                let q4 = ((*qlb.add(qlo + l + 32) >> 4) | (((*qhb.add(qho + l) >> 6) & 3) << 4))
                    as i32
                    - 32;
                let w0 = q1 * *sib.add(sco + is) as i32;
                let w1 = q2 * *sib.add(sco + is + 2) as i32;
                let w2 = q3 * *sib.add(sco + is + 4) as i32;
                let w3 = q4 * *sib.add(sco + is + 6) as i32;
                for j in 0..n {
                    let a = aq[j];
                    dot[j] += w0 * *a.add(a0) as i32
                        + w1 * *a.add(a0 + 32) as i32
                        + w2 * *a.add(a0 + 64) as i32
                        + w3 * *a.add(a0 + 96) as i32;
                }
            }
        }
        let db = *d.add(bi);
        for j in 0..n {
            acc[j] += db * *ad[j].add(b) * dot[j] as f32;
        }
    }
    out.copy_from_slice(&acc);
}

/// Every row, four activations at a time.
pub fn gemv4(p: &PackedQ6KV2, acts: &[&ActQ8K]) -> Vec<[f32; 4]> {
    let mut out = vec![[0f32; 4]; p.rows];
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
