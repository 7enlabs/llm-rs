//! aarch64 kernels for the q4_k rows.
//!
//! In a file of their own because `q4k_v2.rs` passed the size limit, not because they are a
//! separate concern: the arithmetic sits next to the scalar loop it must match, in the tests.

use super::*;
use std::arch::aarch64::*;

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
