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

// The loop index is the byte offset in these kernels; an iterator would compute the same
// address with more ceremony. Allowed here rather than reformatted into something slower.
#![allow(clippy::needless_range_loop)]
use crate::dequant::{f16_to_f32, Q4_K_SIZE, QK_K};
use crate::quant::ActQ8;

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

    pub fn view(&self) -> ActView {
        ActView {
            q: self.q.as_ptr(),
            d: self.d.as_ptr(),
            bsum: self.bsum.as_ptr(),
        }
    }
}

/// One activation as the kernel sees it: three pointers. A worker thread receives these
/// instead of a borrow, so a job can carry four activations across a thread boundary.
#[derive(Clone, Copy)]
pub struct ActView {
    pub q: *const i8,
    pub d: *const f32,
    pub bsum: *const i32,
}

// SAFETY: the pointers are only read, and the caller blocks until every worker reports.
unsafe impl Send for ActView {}

/// Re-quantize an existing per-32 activation to one scale per 256 values.
/// Requantise 32 int8 values with one scale, in the same arithmetic the scalar loop uses:
/// multiply by `inv`, round half away from zero, clamp, and sum the result.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn requant_32_avx2(src: *const i8, dst: *mut i8, inv: f32) -> i32 {
    use std::arch::x86_64::*;
    let iv = _mm256_set1_ps(inv);
    let half = _mm256_set1_ps(0.5);
    let halfneg = _mm256_set1_ps(-0.5);
    let zero = _mm256_setzero_ps();
    let vmax = _mm256_set1_ps(127.0);
    let vmin = _mm256_set1_ps(-127.0);
    let mut sum = _mm256_setzero_si256();
    for k in 0..4 {
        let bytes = _mm_loadl_epi64(src.add(k * 8) as *const __m128i);
        let v = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bytes));
        let v = _mm256_mul_ps(v, iv);
        let r = _mm256_add_ps(
            v,
            _mm256_blendv_ps(halfneg, half, _mm256_cmp_ps(v, zero, _CMP_GE_OQ)),
        );
        let r = _mm256_max_ps(_mm256_min_ps(r, vmax), vmin);
        let iv32 = _mm256_cvttps_epi32(r);
        sum = _mm256_add_epi32(sum, iv32);
        let packed = _mm256_packs_epi32(iv32, iv32);
        let packed = _mm256_packs_epi16(packed, packed);
        let lane0 = _mm256_extract_epi32(packed, 0).to_le_bytes();
        let lane1 = _mm256_extract_epi32(packed, 4).to_le_bytes();
        for j in 0..4 {
            *dst.add(k * 8 + j) = lane0[j] as i8;
            *dst.add(k * 8 + 4 + j) = lane1[j] as i8;
        }
    }
    let lo = _mm256_castsi256_si128(sum);
    let hi = _mm256_extracti128_si256(sum, 1);
    let s = _mm_add_epi32(lo, hi);
    let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0b01_00_11_10));
    let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0b00_01_00_01));
    _mm_cvtsi128_si32(s)
}

/// Quantise straight into the form the tile takes: one scale per 256 values, integer sums per 32.
///
/// The two step path quantised with one scale per 32 and then re-quantised that result with one
/// scale per 256, walking every value twice and rounding it twice. Both steps only ever produced
/// this structure, so the intermediate was pure cost.
pub fn quantize_k(x: &[f32]) -> ActQ8K {
    assert!(
        x.len().is_multiple_of(QK_K),
        "activation must be a whole number of super blocks"
    );
    let nb = x.len() / QK_K;
    let mut q = vec![0i8; x.len()];
    let mut d = vec![0f32; nb];
    let mut bsum = vec![0i32; nb * 8];
    let avx = {
        #[cfg(target_arch = "x86_64")]
        {
            std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    };
    for b in 0..nb {
        let start = b * QK_K;
        let scale = {
            #[cfg(target_arch = "x86_64")]
            if avx {
                // SAFETY: start..start+QK_K is inside `x` and `q`.
                let (scale, _) = unsafe {
                    crate::quant::quantize_block_avx2(
                        x.as_ptr().add(start),
                        QK_K,
                        q.as_mut_ptr().add(start),
                    )
                };
                scale
            } else {
                quantize_scalar(&x[start..start + QK_K], &mut q[start..start + QK_K])
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                quantize_scalar(&x[start..start + QK_K], &mut q[start..start + QK_K])
            }
        };
        d[b] = scale;
        for sub in 0..8 {
            let mut sum = 0i32;
            for v in &q[start + sub * 32..start + sub * 32 + 32] {
                sum += *v as i32;
            }
            bsum[b * 8 + sub] = sum;
        }
    }
    ActQ8K { q, d, bsum }
}

fn quantize_scalar(x: &[f32], q: &mut [i8]) -> f32 {
    let mut maxabs = 0f32;
    for v in x {
        maxabs = maxabs.max(v.abs());
    }
    if maxabs == 0.0 {
        return 0.0;
    }
    let scale = maxabs / 127.0;
    for (dst, v) in q.iter_mut().zip(x) {
        *dst = (*v / scale).round().clamp(-127.0, 127.0) as i8;
    }
    scale
}

pub fn requantize(act: &ActQ8) -> ActQ8K {
    let n = act.q.len();
    assert!(
        n.is_multiple_of(QK_K),
        "activation must be a whole number of super blocks"
    );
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
            let peak = act.q[i..i + 32]
                .iter()
                .map(|v| v.unsigned_abs())
                .max()
                .unwrap_or(0);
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
            let fast = {
                #[cfg(target_arch = "x86_64")]
                {
                    std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
                }
                #[cfg(not(target_arch = "x86_64"))]
                {
                    false
                }
            };
            // The vector requantiser only exists on x86, so the branch has to be compiled out
            // rather than merely never taken: otherwise the call is still resolved.
            #[cfg(target_arch = "x86_64")]
            if fast {
                let off = b * QK_K + sub * 32;
                // SAFETY: off..off+32 is one 32-value group inside both buffers.
                let s = unsafe {
                    requant_32_avx2(act.q.as_ptr().add(off), q.as_mut_ptr().add(off), inv)
                };
                bsum[b * 8 + sub] = s;
                continue;
            }
            let mut s = 0i32;
            for j in 0..32 {
                let v = (act.q[b * QK_K + sub * 32 + j] as f32 * inv)
                    .round()
                    .clamp(-127.0, 127.0) as i32;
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
    /// Scale per 32 value sub-block, kept as i16 so the kernel can broadcast it from
    /// memory in one instruction. As u8 the compiler loaded it with a pair of scalar
    /// moves per sub-block, which is what made this kernel slower per byte than v1.
    pub sc: Vec<i16>,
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
    assert!(cols.is_multiple_of(QK_K), "cols must be a multiple of 256");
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
            sc.push(s as i16);
            mn.push(m);
        }
        qs.extend_from_slice(&w[off + 16..off + Q4_K_SIZE]);
    }
    PackedQ4KV2 {
        qs,
        sc,
        mn,
        d,
        dmin,
        rows,
        cols,
    }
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
                let q = if high {
                    (byte >> 4) as i32
                } else {
                    (byte & 0x0f) as i32
                };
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

/// One row on aarch64 through the dot product instruction, when the CPU has it.
///
/// The arithmetic is `row_raw`'s, group for group: the four bit values are unsigned and the
/// activations signed, and `vdotq_s32` takes both as int8, which is why the nibbles are kept as
/// 0..15 and the minimum term stays a separate scalar sum. Eight groups of 32 values per super
/// block become sixteen dot instructions; the scalar path spends a multiply-accumulate on each of
/// those 256 values.
///
/// # Safety
/// Same buffers as `row_raw`, and the CPU must have `dotprod`.
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "dotprod")]
pub unsafe fn row_neon(
    qs: *const u8,
    sc: *const i16,
    mn: *const u8,
    d: *const f32,
    dmin: *const f32,
    bpr: usize,
    aq: *const i8,
    ad: *const f32,
    bsum: *const i32,
) -> f32 {
    use std::arch::aarch64::*;
    let low = vdupq_n_u8(0x0f);
    let mut acc = 0f32;
    for b in 0..bpr {
        let qp = b * 128;
        let mut dot = 0i32;
        for g in 0..8 {
            let base = qp + (g / 2) * 32;
            let bytes0 = vld1q_u8(qs.add(base));
            let bytes1 = vld1q_u8(qs.add(base + 16));
            let (q0, q1) = if g % 2 == 1 {
                (vshrq_n_u8(bytes0, 4), vshrq_n_u8(bytes1, 4))
            } else {
                (vandq_u8(bytes0, low), vandq_u8(bytes1, low))
            };
            let a0 = vld1q_s8(aq.add(b * 256 + g * 32));
            let a1 = vld1q_s8(aq.add(b * 256 + g * 32 + 16));
            let mut lane = vdupq_n_s32(0);
            lane = vdotq_s32(lane, vreinterpretq_s8_u8(q0), a0);
            lane = vdotq_s32(lane, vreinterpretq_s8_u8(q1), a1);
            dot += vaddvq_s32(lane) * *sc.add(b * 8 + g) as i32;
        }
        let mut mins = 0i32;
        for g in 0..8 {
            mins += *mn.add(b * 8 + g) as i32 * *bsum.add(b * 8 + g);
        }
        let factor = *d.add(b) * *ad.add(b);
        acc += factor * dot as f32 - *dmin.add(b) * *ad.add(b) * mins as f32;
    }
    acc
}

/// Whether this CPU can run `row_neon`. One probe, cached: the model calls this per row.
#[cfg(target_arch = "aarch64")]
pub fn has_neon_dot() -> bool {
    static ONCE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ONCE.get_or_init(|| std::arch::is_aarch64_feature_detected!("dotprod"))
}

/// `row_raw`, or the dot product kernel where one exists. Callers use this instead of choosing:
/// the choice is a property of the CPU, not of the call site.
///
/// # Safety
/// As `row_raw`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn row_best(
    qs: *const u8,
    sc: *const i16,
    mn: *const u8,
    d: *const f32,
    dmin: *const f32,
    bpr: usize,
    aq: *const i8,
    ad: *const f32,
    bsum: *const i32,
) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        if has_neon_dot() {
            return row_neon(qs, sc, mn, d, dmin, bpr, aq, ad, bsum);
        }
    }
    row_raw(qs, sc, mn, d, dmin, bpr, aq, ad, bsum)
}

/// One row, against the pointers the pool already holds, with the row offset already applied.
///
/// The pool hands out raw pointers instead of `PackedQ4KV2`, so `row_scalar` cannot be reused
/// without copying the row, and copying a row to read it once is the whole cost. This is the same
/// arithmetic written against those pointers, kept next to `row_scalar` so the two can be read
/// against each other.
///
/// # Safety
/// Every pointer must cover `bpr` blocks for one row: `qs` `bpr*128` bytes, `sc` and `mn` `bpr*8`,
/// `d` and `dmin` `bpr`. `aq` must cover `bpr*256` values, `ad` `bpr`, `bsum` `bpr*8`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn row_raw(
    qs: *const u8,
    sc: *const i16,
    mn: *const u8,
    d: *const f32,
    dmin: *const f32,
    bpr: usize,
    aq: *const i8,
    ad: *const f32,
    bsum: *const i32,
) -> f32 {
    let mut acc = 0f32;
    for b in 0..bpr {
        let qp = b * 128;
        let mut dot = 0i32;
        for g in 0..8 {
            let c = g / 2;
            let high = g % 2 == 1;
            let base = qp + c * 32;
            let scale = *sc.add(b * 8 + g) as i32;
            for i in 0..32 {
                let byte = *qs.add(base + i);
                let q = if high {
                    (byte >> 4) as i32
                } else {
                    (byte & 0x0f) as i32
                };
                dot += q * scale * *aq.add(b * 256 + g * 32 + i) as i32;
            }
        }
        let mut mins = 0i32;
        for g in 0..8 {
            mins += *mn.add(b * 8 + g) as i32 * *bsum.add(b * 8 + g);
        }
        let factor = *d.add(b) * *ad.add(b);
        acc += factor * dot as f32 - *dmin.add(b) * *ad.add(b) * mins as f32;
    }
    acc
}

pub fn gemv(p: &PackedQ4KV2, act: &ActQ8K) -> Vec<f32> {
    let mut out = vec![0f32; p.rows];
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // Two distant rows at a time. Reading one row at a time is a single stream and
            // measures 23.7 GB/s inside the model; two independent streams reach 44 GB/s on
            // this box, so the loop alternates between the two halves of the matrix. Each
            // row is computed by the same kernel, so the values are unchanged.
            let half = p.rows / 2;
            for i in 0..half {
                // SAFETY: both rows are inside the packed buffers, the activation covers cols.
                out[i] = unsafe { row_avx2(p, i, act) };
                out[i + half] = unsafe { row_avx2(p, i + half, act) };
            }
            for r in (half * 2)..p.rows {
                // SAFETY: as above.
                out[r] = unsafe { row_avx2(p, r, act) };
            }
            return out;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        // Same row at a time order as above, through the dot product kernel when the CPU has it.
        let bpr = p.blocks_per_row();
        let (wq, wd, wb) = (act.q.as_ptr(), act.d.as_ptr(), act.bsum.as_ptr());
        for (r, slot) in out.iter_mut().enumerate() {
            // SAFETY: the row is inside the packed buffers and the activation covers cols.
            *slot = unsafe {
                row_best(
                    p.qs.as_ptr().add(r * bpr * 128),
                    p.sc.as_ptr().add(r * bpr * 8),
                    p.mn.as_ptr().add(r * bpr * 8),
                    p.d.as_ptr().add(r * bpr),
                    p.dmin.as_ptr().add(r * bpr),
                    bpr,
                    wq,
                    wd,
                    wb,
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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn row_avx2(p: &PackedQ4KV2, r: usize, act: &ActQ8K) -> f32 {
    let bpr = p.blocks_per_row();
    row_ptrs(
        p.qs.as_ptr().add(r * bpr * 128),
        p.sc.as_ptr().add(r * bpr * 8),
        p.mn.as_ptr().add(r * bpr * 8),
        p.d.as_ptr().add(r * bpr),
        p.dmin.as_ptr().add(r * bpr),
        act.q.as_ptr(),
        act.d.as_ptr(),
        act.bsum.as_ptr(),
        bpr,
    )
}

/// One row of a Q4_K v2 matrix, given raw pointers, so a worker pool can hand out row
/// ranges without owning the matrix.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
// Raw pointers, one per buffer, exactly as the pool hands them out.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn row_ptrs(
    qs: *const u8,
    sc: *const i16,
    mn: *const u8,
    d: *const f32,
    dmin: *const f32,
    aq: *const i8,
    ad: *const f32,
    ab: *const i32,
    bpr: usize,
) -> f32 {
    use std::arch::x86_64::*;
    let m4 = _mm256_set1_epi8(0x0f);
    let mut acc = _mm256_setzero_ps();

    // Epilogue of one super block: fold the i32 partials into the f32 accumulator
    // with the block factor, then subtract the min term.
    macro_rules! finish {
        ($iacc:expr, $bi:expr, $b:expr) => {{
            let factor = _mm256_set1_ps(*d.add($bi) * *ad.add($b));
            acc = _mm256_fmadd_ps(factor, _mm256_cvtepi32_ps($iacc), acc);
            let mnv = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(
                mn.add($bi * 8) as *const __m128i
            )));
            let sumv = _mm256_cvtepi32_ps(_mm256_loadu_si256(ab.add($b * 8) as *const __m256i));
            acc = _mm256_fnmadd_ps(
                _mm256_set1_ps(*dmin.add($bi) * *ad.add($b)),
                _mm256_mul_ps(mnv, sumv),
                acc,
            );
        }};
    }

    // One super block per pass, with all four pointers advanced by addition. The
    // two block interleave that used to live here needed more vector registers than
    // x86-64 has, so the compiler spilled: 56 of the ~190 instructions per block were
    // `mov` traffic to and from the stack, more than the arithmetic saved.
    let mut q = qs;
    let mut s = sc;
    let mut a = aq;
    let mut bi = 0usize;
    for b in 0..bpr {
        let mut iacc = _mm256_setzero_si256();
        for c in 0..4 {
            let raw = _mm256_loadu_si256(q.add(c * 32) as *const __m256i);
            let lo = _mm256_and_si256(raw, m4);
            let hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), m4);
            let alo = _mm256_loadu_si256(a.add(c * 64) as *const __m256i);
            let ahi = _mm256_loadu_si256(a.add(c * 64 + 32) as *const __m256i);
            let slo = _mm256_set1_epi16(*s.add(c * 2));
            let shi = _mm256_set1_epi16(*s.add(c * 2 + 1));
            let plo = _mm256_madd_epi16(_mm256_maddubs_epi16(lo, alo), slo);
            let phi = _mm256_madd_epi16(_mm256_maddubs_epi16(hi, ahi), shi);
            iacc = _mm256_add_epi32(iacc, _mm256_add_epi32(plo, phi));
        }
        finish!(iacc, bi, b);
        q = q.add(128);
        s = s.add(8);
        a = a.add(256);
        bi += 1;
    }

    let lo = _mm256_castps256_ps128(acc);
    let hi = _mm256_extractf128_ps(acc, 1);
    let q = _mm_add_ps(lo, hi);
    let q = _mm_hadd_ps(q, q);
    let q = _mm_hadd_ps(q, q);
    _mm_cvtss_f32(q)
}

/// Quantise float rows into the v2 layout: four bits per value, one f32 scale and one f32
/// minimum per super block of 256, and one i16 scale plus one u8 minimum per sub block of 32.
///
/// The layout was written for the loader, which only ever repacked blocks that were already
/// quantised. This is the other direction, and it is what makes a narrower output matrix
/// possible: the layout is ours on both sides, so no standard file format has to be matched.
pub fn pack_f32(data: &[f32], rows: usize, cols: usize) -> PackedQ4KV2 {
    assert_eq!(data.len(), rows * cols);
    assert_eq!(cols % QK_K, 0, "columns must be whole super blocks");
    let bpr = cols / QK_K;
    let mut p = PackedQ4KV2 {
        qs: vec![0u8; rows * bpr * 128],
        sc: vec![0i16; rows * bpr * 8],
        mn: vec![0u8; rows * bpr * 8],
        d: vec![0f32; rows * bpr],
        dmin: vec![0f32; rows * bpr],
        rows,
        cols,
    };
    for r in 0..rows {
        for b in 0..bpr {
            let blk = &data[(r * cols + b * QK_K)..(r * cols + (b + 1) * QK_K)];
            let mut block_max = 0f32;
            let mut block_min = f32::INFINITY;
            // One pass to size the super block, so a single pair of scales covers all of it.
            for sub in 0..8 {
                let s = &blk[sub * 32..sub * 32 + 32];
                let hi = s.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let lo = s.iter().cloned().fold(f32::INFINITY, f32::min);
                block_max = block_max.max(hi);
                block_min = block_min.min(lo);
            }
            if !block_max.is_finite() || !block_min.is_finite() {
                continue;
            }
            let span = (block_max - block_min).max(1e-8);
            let dmin = span / 255.0;
            let bi = r * bpr + b;
            p.dmin[bi] = dmin;

            // One step per sub block, carried in `sc`, against a super block scale `d` chosen
            // so the largest step still fits in an i16. Using one step for the whole super
            // block costs about five percent on a dot product; this costs under one.
            let mut steps = [0f32; 8];
            let mut widest = 0f32;
            for sub in 0..8 {
                let s = &blk[sub * 32..sub * 32 + 32];
                let hi = s.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let lo = s.iter().cloned().fold(f32::INFINITY, f32::min);
                steps[sub] = ((hi - lo) / 15.0).max(1e-10);
                widest = widest.max(steps[sub]);
            }
            let d = widest / 1024.0;
            p.d[bi] = d;
            for sub in 0..8 {
                let s = &blk[sub * 32..sub * 32 + 32];
                let lo = s.iter().cloned().fold(f32::INFINITY, f32::min);
                let mn = if dmin > 0.0 {
                    (-lo / dmin).round().clamp(0.0, 255.0) as u8
                } else {
                    0
                };
                p.mn[bi * 8 + sub] = mn;
                let sc = (steps[sub] / d).round().clamp(1.0, 32767.0) as i16;
                p.sc[bi * 8 + sub] = sc;
                let step = d * sc as f32;
                let base = -dmin * mn as f32;
                for j in 0..32 {
                    let v = ((s[j] - base) / step).round().clamp(0.0, 15.0) as u8;
                    // Group `sub / 2` holds two sub blocks: the even one in the low nibbles
                    // and the odd one in the high nibbles, byte j of 32.
                    let byte = bi * 128 + (sub / 2) * 32 + j;
                    if sub % 2 == 0 {
                        p.qs[byte] = v;
                    } else {
                        p.qs[byte] |= v << 4;
                    }
                }
            }
        }
    }
    p
}

/// Four activations through one row of weights, for prompt processing.
///
/// A token at a time reads the whole matrix per token: 418 MB per token whatever the batch
/// size. Here the packed weights are unpacked once and multiplied against four activations,
/// so the same bytes produce four outputs and the prefill cost per token falls towards the
/// compute limit instead of the memory limit. Each activation keeps its own accumulator, so
/// the arithmetic per output is identical to `gemv`.
/// The row kernel on raw pointers, so a worker thread can call it for its own row range
/// without owning the packed matrix.
///
/// # Safety
/// Every pointer must address a matrix of `bpr * rows` blocks for some `rows > r`. Each
/// `ActView` in `acts` must point at a live activation of `bpr * 256` values: `q` at that many
/// signed bytes, `d` at `bpr` floats, `bsum` at `bpr * 8` integers. `out` must hold
/// `acts.len()` floats and `acts` may not be longer than four.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn row4_raw(
    qs: *const u8,
    sc: *const i16,
    mn: *const u8,
    d: *const f32,
    dmin: *const f32,
    bpr: usize,
    r: usize,
    acts: &[ActView],
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let m4 = _mm256_set1_epi8(0x0f);
    let mut q = qs.add(r * bpr * 128);
    let mut s = sc.add(r * bpr * 8);
    let mut mn = mn.add(r * bpr * 8);
    let mut d = d.add(r * bpr);
    let mut dmin = dmin.add(r * bpr);
    let n = acts.len();
    let mut acc = [_mm256_setzero_ps(); 4];

    for b in 0..bpr {
        let mut iacc = [_mm256_setzero_si256(); 4];
        for c in 0..4 {
            let raw = _mm256_loadu_si256(q.add(c * 32) as *const __m256i);
            let lo = _mm256_and_si256(raw, m4);
            let hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), m4);
            let slo = _mm256_set1_epi16(*s.add(c * 2));
            let shi = _mm256_set1_epi16(*s.add(c * 2 + 1));
            for k in 0..n {
                let a = acts[k].q.add(b * 256);
                let alo = _mm256_loadu_si256(a.add(c * 64) as *const __m256i);
                let ahi = _mm256_loadu_si256(a.add(c * 64 + 32) as *const __m256i);
                let plo = _mm256_madd_epi16(_mm256_maddubs_epi16(lo, alo), slo);
                let phi = _mm256_madd_epi16(_mm256_maddubs_epi16(hi, ahi), shi);
                iacc[k] = _mm256_add_epi32(iacc[k], _mm256_add_epi32(plo, phi));
            }
        }
        let mnv = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(mn as *const __m128i)));
        let dv = *d;
        let dminv = *dmin;
        for k in 0..n {
            let act = &acts[k];
            let factor = _mm256_set1_ps(dv * *act.d.add(b));
            acc[k] = _mm256_fmadd_ps(factor, _mm256_cvtepi32_ps(iacc[k]), acc[k]);
            let sumv =
                _mm256_cvtepi32_ps(_mm256_loadu_si256(act.bsum.add(b * 8) as *const __m256i));
            acc[k] = _mm256_fnmadd_ps(
                _mm256_set1_ps(dminv * *act.d.add(b)),
                _mm256_mul_ps(mnv, sumv),
                acc[k],
            );
        }
        q = q.add(128);
        s = s.add(8);
        mn = mn.add(8);
        d = d.add(1);
        dmin = dmin.add(1);
    }

    for k in 0..n {
        let lo = _mm256_castps256_ps128(acc[k]);
        let hi = _mm256_extractf128_ps(acc[k], 1);
        let v = _mm_add_ps(lo, hi);
        let v = _mm_hadd_ps(v, v);
        let v = _mm_hadd_ps(v, v);
        out[k] = _mm_cvtss_f32(v);
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn row4_avx2(p: &PackedQ4KV2, r: usize, acts: &[ActQ8K], out: &mut [f32]) {
    let mut views = [ActView {
        q: std::ptr::null(),
        d: std::ptr::null(),
        bsum: std::ptr::null(),
    }; 4];
    for (k, a) in acts.iter().enumerate() {
        views[k] = a.view();
    }
    row4_raw(
        p.qs.as_ptr(),
        p.sc.as_ptr(),
        p.mn.as_ptr(),
        p.d.as_ptr(),
        p.dmin.as_ptr(),
        p.blocks_per_row(),
        r,
        &views[..acts.len()],
        out,
    )
}

/// Four activations through one pass over the weights, on aarch64.
///
/// The point is not the dot instruction, it is not reading the row four times: `gemm` with four
/// activations is the shape prefill uses, and each block is unpacked once and dotted against every
/// activation before the loop moves on. The row is offset here, like `row4_raw`, because the caller
/// walks rows.
///
/// # Safety
/// As `row4_raw`, and the CPU must have `dotprod`.
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "dotprod")]
pub unsafe fn row4_neon(
    qs: *const u8,
    sc: *const i16,
    mn: *const u8,
    d: *const f32,
    dmin: *const f32,
    bpr: usize,
    r: usize,
    acts: &[ActView],
    out: &mut [f32],
) {
    use std::arch::aarch64::*;
    let low = vdupq_n_u8(0x0f);
    let qs = qs.add(r * bpr * 128);
    let sc = sc.add(r * bpr * 8);
    let mn = mn.add(r * bpr * 8);
    let d = d.add(r * bpr);
    let dmin = dmin.add(r * bpr);
    let n = acts.len();
    let mut acc = [0f32; 4];
    for b in 0..bpr {
        let mut iacc = [0i32; 4];
        for g in 0..8 {
            let base = b * 128 + (g / 2) * 32;
            let bytes0 = vld1q_u8(qs.add(base));
            let bytes1 = vld1q_u8(qs.add(base + 16));
            let (q0, q1) = if g % 2 == 1 {
                (
                    vreinterpretq_s8_u8(vshrq_n_u8(bytes0, 4)),
                    vreinterpretq_s8_u8(vshrq_n_u8(bytes1, 4)),
                )
            } else {
                (
                    vreinterpretq_s8_u8(vandq_u8(bytes0, low)),
                    vreinterpretq_s8_u8(vandq_u8(bytes1, low)),
                )
            };
            let scale = *sc.add(b * 8 + g) as i32;
            for k in 0..n {
                let a = acts[k].q.add(b * 256 + g * 32);
                let zero = vdupq_n_s32(0);
                let lane = vdotq_s32(zero, q0, vld1q_s8(a));
                let lane = vdotq_s32(lane, q1, vld1q_s8(a.add(16)));
                iacc[k] += vaddvq_s32(lane) * scale;
            }
        }
        for k in 0..n {
            let ad = *acts[k].d.add(b);
            let mut mins = 0i32;
            for g in 0..8 {
                mins += *mn.add(b * 8 + g) as i32 * *acts[k].bsum.add(b * 8 + g);
            }
            acc[k] += *d.add(b) * ad * iacc[k] as f32 - *dmin.add(b) * ad * mins as f32;
        }
    }
    out[..n].copy_from_slice(&acc[..n]);
}

/// Batched matvec: `acts.len()` outputs of the whole matrix, weights read once.
/// Falls back to repeated [`gemv`] on machines without AVX2 and for batches over four.
pub fn gemm(p: &PackedQ4KV2, acts: &[ActQ8K]) -> Vec<Vec<f32>> {
    if acts.len() > 4 || acts.is_empty() {
        return acts.iter().map(|a| gemv(p, a)).collect();
    }
    let mut out = vec![vec![0f32; p.rows]; acts.len()];
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            let mut col = [0f32; 4];
            for r in 0..p.rows {
                // SAFETY: row r is inside the packed buffers, each activation covers cols.
                unsafe { row4_avx2(p, r, acts, &mut col) };
                for k in 0..acts.len() {
                    out[k][r] = col[k];
                }
            }
            return out;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if has_neon_dot() {
            let mut views = [ActView {
                q: std::ptr::null(),
                d: std::ptr::null(),
                bsum: std::ptr::null(),
            }; 4];
            for (k, a) in acts.iter().enumerate() {
                views[k] = a.view();
            }
            let mut col = [0f32; 4];
            for r in 0..p.rows {
                // SAFETY: row r is inside the packed buffers, each activation covers cols.
                unsafe {
                    row4_neon(
                        p.qs.as_ptr(),
                        p.sc.as_ptr(),
                        p.mn.as_ptr(),
                        p.d.as_ptr(),
                        p.dmin.as_ptr(),
                        p.blocks_per_row(),
                        r,
                        &views[..acts.len()],
                        &mut col,
                    )
                };
                for k in 0..acts.len() {
                    out[k][r] = col[k];
                }
            }
            return out;
        }
    }
    acts.iter().map(|a| gemv(p, a)).collect()
}

#[cfg(test)]
mod neon_tests {
    use super::*;

    /// The dot product kernel against the scalar loop, on the same bytes.
    ///
    /// Integers make this an equality check rather than a tolerance check: `vdotq_s32` adds in a
    /// different order than the scalar loop, but the sum is exact, and the float work afterwards
    /// is the same operations in the same order.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_matches_scalar_row_for_row() {
        if !has_neon_dot() {
            eprintln!("skipped: this CPU has no dotprod");
            return;
        }
        let (rows, cols) = (8, 512);
        let bpr = cols / QK_K;
        let mut raw = Vec::new();
        for i in 0..rows * bpr {
            let mut b = vec![0u8; Q4_K_SIZE];
            b[0..2].copy_from_slice(&0x2000u16.to_le_bytes());
            b[2..4].copy_from_slice(&0x1800u16.to_le_bytes());
            for (j, slot) in b.iter_mut().enumerate().skip(4) {
                *slot = ((i * 23 + j * 11) % 256) as u8;
            }
            raw.extend(b);
        }
        let p = pack(&raw, rows, cols);
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.013).cos()).collect();
        let a8 = crate::quant::quantize(&x);
        let act = a8.wide();
        let (wq, wd, wb) = (act.q.as_ptr(), act.d.as_ptr(), act.bsum.as_ptr());
        for r in 0..rows {
            let want = row_scalar(&p, r, &act);
            // SAFETY: the row is inside the packed buffers, the activation covers cols.
            let got = unsafe {
                row_best(
                    p.qs.as_ptr().add(r * bpr * 128),
                    p.sc.as_ptr().add(r * bpr * 8),
                    p.mn.as_ptr().add(r * bpr * 8),
                    p.d.as_ptr().add(r * bpr),
                    p.dmin.as_ptr().add(r * bpr),
                    bpr,
                    wq,
                    wd,
                    wb,
                )
            };
            assert_eq!(want.to_bits(), got.to_bits(), "row {r}: {want} vs {got}");
        }
    }

    /// Four activations through one pass must equal four separate rows, bit for bit.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_row4_matches_four_single_rows() {
        if !has_neon_dot() {
            eprintln!("skipped: this CPU has no dotprod");
            return;
        }
        let (rows, cols) = (4, 512);
        let bpr = cols / QK_K;
        let mut raw = Vec::new();
        for i in 0..rows * bpr {
            let mut b = vec![0u8; Q4_K_SIZE];
            b[0..2].copy_from_slice(&0x2000u16.to_le_bytes());
            b[2..4].copy_from_slice(&0x1800u16.to_le_bytes());
            for (j, slot) in b.iter_mut().enumerate().skip(4) {
                *slot = ((i * 29 + j * 13) % 256) as u8;
            }
            raw.extend(b);
        }
        let p = pack(&raw, rows, cols);
        // `wide` borrows the narrow activation, so both generations have to outlive the views.
        let narrow: Vec<_> = (0..4)
            .map(|k| {
                let x: Vec<f32> = (0..cols)
                    .map(|i| ((i + k * 7) as f32 * 0.011).cos())
                    .collect();
                crate::quant::quantize(&x)
            })
            .collect();
        let acts: Vec<_> = narrow.iter().map(|a| a.wide()).collect();
        let views: Vec<ActView> = acts.iter().map(|a| a.view()).collect();
        let mut col = [0f32; 4];
        for r in 0..rows {
            // SAFETY: row r is inside the packed buffers, each activation covers cols.
            unsafe {
                row4_neon(
                    p.qs.as_ptr(),
                    p.sc.as_ptr(),
                    p.mn.as_ptr(),
                    p.d.as_ptr(),
                    p.dmin.as_ptr(),
                    bpr,
                    r,
                    &views,
                    &mut col,
                )
            };
            for k in 0..4 {
                let want = row_scalar(&p, r, &acts[k]);
                assert_eq!(
                    want.to_bits(),
                    col[k].to_bits(),
                    "row {r} act {k}: {want} vs {}",
                    col[k]
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::q4k::{gemv_q4k, pack_q4_k};
    use crate::quant::quantize;

    /// One pass and two passes must land on the same values: the intermediate only existed to be
    /// thrown away, not to change the arithmetic.
    #[test]
    fn one_pass_quantiser_matches_the_two_pass_one() {
        let x: Vec<f32> = (0..512)
            .map(|i| (((i * 17) % 251) as f32 - 125.0) / 41.0)
            .collect();
        let one = quantize_k(&x);
        let two = requantize(&quantize(&x));
        assert_eq!(one.d.len(), two.d.len());
        for b in 0..one.d.len() {
            let (a, c) = (one.d[b], two.d[b]);
            assert!(
                (a - c).abs() <= 1e-5 * c.abs().max(1.0),
                "block {b}: {a} vs {c}"
            );
        }
        for i in 0..x.len() {
            let b = i / QK_K;
            let got = one.q[i] as f32 * one.d[b];
            let want = two.q[i] as f32 * two.d[b];
            assert!(
                (got - want).abs() <= 1.01 * one.d[b],
                "i{i}: {got} vs {want}"
            );
        }
    }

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
    fn pack_f32_round_trips_within_a_quantisation_step() {
        let (rows, cols) = (6usize, 512usize);
        let data: Vec<f32> = (0..rows * cols)
            .map(|i| ((i * 37 % 251) as f32 / 251.0 - 0.5) * 3.0)
            .collect();
        let p = pack_f32(&data, rows, cols);
        // A one hot activation reads exactly one weight back, so this measures the error of
        // the quantiser itself instead of the cancellation of a random dot product.
        for j in [0usize, 37, 100, 255, 300, 511] {
            let mut x = vec![0f32; cols];
            x[j] = 1.0;
            let act = requantize(&quantize(&x));
            let got = gemv(&p, &act);
            for r in 0..rows {
                let want = data[r * cols + j];
                // One step of the sub block that holds column j: span / 15, half of it worst case.
                let sub_lo = (j / 32) * 32;
                let s = &data[r * cols + sub_lo..r * cols + sub_lo + 32];
                let hi = s.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let lo = s.iter().cloned().fold(f32::INFINITY, f32::min);
                let step = (hi - lo) / 15.0;
                assert!(
                    (got[r] - want).abs() <= step * 0.6 + 1e-4,
                    "row {r} col {j}: {:.5} vs {:.5}, step {step:.5}",
                    got[r],
                    want
                );
            }
        }
    }

    #[test]
    fn batched_gemm_matches_one_at_a_time() {
        let (rows, cols) = (24usize, 512usize);
        let raw = synthetic(rows, cols);
        let p = pack(&raw, rows, cols);
        let acts: Vec<ActQ8K> = (0..4)
            .map(|k| {
                let x: Vec<f32> = (0..cols)
                    .map(|i| ((i * 7 + k * 13) % 41) as f32 * 0.03 - 0.6)
                    .collect();
                requantize(&quantize(&x))
            })
            .collect();
        let batch = gemm(&p, &acts);
        for k in 0..acts.len() {
            let one = gemv(&p, &acts[k]);
            assert_eq!(batch[k], one, "activation {k} differs");
        }
    }

    #[test]
    fn integer_scales_match_the_float_path() {
        let (rows, cols) = (7usize, 768usize);
        let w = synthetic(rows, cols);
        let old = pack_q4_k(&w, rows, cols);
        let new = pack(&w, rows, cols);
        let x: Vec<f32> = (0..cols)
            .map(|i| ((i * 7 % 23) as f32 - 11.0) / 7.0)
            .collect();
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
    /// Pins the order of sub blocks inside one 256 byte super block of requantised activations.
    /// Readers and writers must agree on this and every other test goes through both of them, so
    /// a mismatch would show up as one big wrong number per row rather than a clean failure.
    /// Today the order is sub-major: sub block `s` sits at `s * 32`. A change to it must change
    /// this test at the same time, on purpose.
    #[test]
    fn activation_layout_is_pinned() {
        let x: Vec<f32> = (0..QK_K)
            .map(|i| ((i as f32) * 0.37).sin() * (1.0 + (i % 7) as f32 * 0.3))
            .collect();
        let act = quantize(&x);
        let k = requantize(&act);
        let scale = k.d[0];
        assert!(scale > 0.0, "the block was not rescaled");
        for sub in 0..8 {
            let inv = act.d[sub] / scale;
            for j in 0..32 {
                // The vector path rounds half away from zero and clamps at 127.
                let want = (act.q[sub * 32 + j] as f32 * inv)
                    .round()
                    .clamp(-127.0, 127.0) as i8;
                assert_eq!(
                    k.q[sub * 32 + j],
                    want,
                    "sub {sub} value {j} is not at offset {}",
                    sub * 32
                );
            }
        }
    }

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
