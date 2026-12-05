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
}

/// Four activations against one row, with the block unpacked once and four accumulators kept
/// side by side. The int32 sum is the same one the four-wide x86 kernel forms; it is turned into
/// floats once per block, which is where the reference loop converts it too.
///
/// # Safety
/// Same contract as `row4_raw`: pointers must address `bpr * rows` blocks for some `rows > r`,
/// every view must cover `bpr * 256` values, and `out` must hold one float per act.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
#[allow(clippy::too_many_arguments)]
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
    let m4 = vdupq_n_u8(0x0f);
    let n = acts.len();
    let mut acc = [0f32; 4];
    let mut q = qs.add(r * bpr * 128);
    let mut s = sc.add(r * bpr * 8);
    let mut mn = mn.add(r * bpr * 8);
    let mut d = d.add(r * bpr);
    let mut dmin = dmin.add(r * bpr);

    for b in 0..bpr {
        let mut iacc = [vdupq_n_s32(0); 4];
        for c in 0..4 {
            let r0 = vld1q_u8(q.add(c * 32));
            let r1 = vld1q_u8(q.add(c * 32 + 16));
            let lo0 = vreinterpretq_s8_u8(vandq_u8(r0, m4));
            let lo1 = vreinterpretq_s8_u8(vandq_u8(r1, m4));
            let hi0 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r0, 4), m4));
            let hi1 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r1, 4), m4));
            let slo = vdupq_n_s32(*s.add(c * 2) as i32);
            let shi = vdupq_n_s32(*s.add(c * 2 + 1) as i32);
            for k in 0..n {
                let a = acts[k].q.add(b * 256 + c * 64);
                let plo = vdotq_s32(
                    vdotq_s32(vdupq_n_s32(0), lo0, vld1q_s8(a)),
                    lo1,
                    vld1q_s8(a.add(16)),
                );
                let phi = vdotq_s32(
                    vdotq_s32(vdupq_n_s32(0), hi0, vld1q_s8(a.add(32))),
                    hi1,
                    vld1q_s8(a.add(48)),
                );
                iacc[k] = vaddq_s32(iacc[k], vaddq_s32(vmulq_s32(plo, slo), vmulq_s32(phi, shi)));
            }
        }
        let mn16 = vmovl_u8(vld1_u8(mn));
        let mnlo = vmovl_u16(vget_low_u16(mn16));
        let mnhi = vmovl_u16(vget_high_u16(mn16));
        let dv = *d;
        let dminv = *dmin;
        for k in 0..n {
            let act = &acts[k];
            let isum = vaddvq_s32(iacc[k]);
            let dot_mn = vaddvq_s32(vaddq_s32(
                vmulq_s32(vreinterpretq_s32_u32(mnlo), vld1q_s32(act.bsum.add(b * 8))),
                vmulq_s32(
                    vreinterpretq_s32_u32(mnhi),
                    vld1q_s32(act.bsum.add(b * 8 + 4)),
                ),
            ));
            acc[k] += dv * *act.d.add(b) * isum as f32 - dminv * *act.d.add(b) * dot_mn as f32;
        }
        q = q.add(128);
        s = s.add(8);
        mn = mn.add(8);
        d = d.add(1);
        dmin = dmin.add(1);
    }
    out[..n].copy_from_slice(&acc[..n]);
}
