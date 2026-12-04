//! Batched int8 GEMM over Q4_K weights: the shape a prefill needs instead of a four wide GEMV.
//!
//! The four wide kernel reads a weight row once per four tokens. On a 192 token prompt that is 48 reads
//! of every row, and it is why the engine sits at 296 tok/s where llama.cpp reads the same prompt at
//! 852. Here the weights are unpacked once into a layout where sixteen columns of one four value group
//! are adjacent, the activations are already int8, and one `vpdpbusd` folds four products into sixteen
//! columns for eight token rows at a time.
//!
//! The products are the same as `q4k_v2::row4_raw`, the accumulation is not: a scale is applied at the
//! end of every 32 value sub-block instead of once per 256 value block, because `vpdpbusd` accumulates
//! raw integer products and cannot carry an i16 multiplier the way `vpmaddubsw` does. So this path is
//! compared against exact arithmetic with a tolerance, never against the four wide kernel bit for bit.

use crate::dequant::QK_K;
use crate::q4k_v2::{ActView, PackedQ4KV2};

/// Sub-blocks of 32 values inside one 256 value block.
const SUB: usize = 8;
/// Token rows per tile.
const ROWS: usize = 8;
/// Output columns per tile, one 512-bit accumulator of f32.
const COLS: usize = 16;

/// One matrix, unpacked into the grouped layout the integer kernel wants.
pub struct Repacked {
    pub rows: usize,
    pub cols: usize,
    pub bpr: usize,
    /// `w[(group * rows + row) * 4 + d]`: four consecutive inner values of one output row, sixteen
    /// output rows per 512-bit load.
    pub w: Vec<u8>,
    /// Transposed metadata: every one of these is indexed `[block][output row]`, so sixteen lanes of a
    /// tile read sixteen adjacent entries and the whole epilogue stays in registers.
    pub sc: Vec<i16>,
    pub mn: Vec<u8>,
    pub d: Vec<f32>,
    pub dmin: Vec<f32>,
}

impl Repacked {
    /// Unpack once, at load, and never split a nibble again. Costs four times the matrix in memory.
    pub fn new(p: &PackedQ4KV2) -> Self {
        let (rows, cols) = (p.rows, p.cols);
        let bpr = p.blocks_per_row();
        let mut w = vec![0u8; cols * rows];
        for r in 0..rows {
            for b in 0..bpr {
                for c in 0..4 {
                    let base = r * bpr * 128 + b * 128 + c * 32;
                    for i in 0..32 {
                        let byte = p.qs[base + i];
                        let lo_v = b * QK_K + c * 64 + i;
                        let hi_v = lo_v + 32;
                        // Layout: one contiguous block per tile of sixteen output rows, and inside it
                        // the four values of a group at the tile row's offset. A tile then reads a
                        // single sequential stream, which is what the DRAM wants; the naive
                        // `[group][row]` order jumped 4096 bytes per load and ran at 1.3 GB/s.
                        let tiles = rows.div_ceil(16);
                        let groups = cols / 4;
                        let at =
                            |v: usize| ((r / 16) * groups + v / 4) * 64 + (r % 16) * 4 + (v % 4);
                        let _ = tiles;
                        w[at(lo_v)] = byte & 0x0f;
                        w[at(hi_v)] = byte >> 4;
                    }
                }
            }
        }
        let mut sc = vec![0i16; bpr * SUB * rows];
        let mut mn = vec![0u8; bpr * SUB * rows];
        let mut d = vec![0f32; bpr * rows];
        let mut dmin = vec![0f32; bpr * rows];
        for r in 0..rows {
            for b in 0..bpr {
                d[b * rows + r] = p.d[r * bpr + b];
                dmin[b * rows + r] = p.dmin[r * bpr + b];
                for sub in 0..SUB {
                    sc[(b * SUB + sub) * rows + r] = p.sc[(r * bpr + b) * SUB + sub];
                    mn[(b * SUB + sub) * rows + r] = p.mn[(r * bpr + b) * SUB + sub];
                }
            }
        }
        Self {
            rows,
            cols,
            bpr,
            w,
            sc,
            mn,
            d,
            dmin,
        }
    }

    /// Weight bytes a whole pass must read, for the counters elsewhere.
    pub fn bytes(&self) -> usize {
        self.w.len()
    }
}

/// One tile: eight token rows against sixteen output rows.
///
/// `i0` is the first token row, `j0` the first output row, `acts[i0..i0+8]` must exist.
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn tile(
    rep: &Repacked,
    acts: &[ActView],
    i0: usize,
    j0: usize,
    out: *mut f32,
    stride: usize,
) {
    use std::arch::x86_64::*;
    let mut wide = [_mm512_setzero_ps(); ROWS];
    for b in 0..rep.bpr {
        let dv = _mm512_loadu_ps(rep.d.as_ptr().add(b * rep.rows + j0));
        let dminv = _mm512_loadu_ps(rep.dmin.as_ptr().add(b * rep.rows + j0));
        let mut ip = [_mm512_setzero_si512(); ROWS];
        for sub in 0..SUB {
            let scv = _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm256_loadu_si256(
                rep.sc.as_ptr().add((b * SUB + sub) * rep.rows + j0) as *const __m256i,
            )));
            for g in 0..8 {
                let t = b * 64 + sub * 8 + g;
                let w = _mm512_loadu_si512(
                    rep.w.as_ptr().add(((j0 / 16) * (rep.cols / 4) + t) * 64) as *const __m512i,
                );
                for q in 0..ROWS {
                    let av = _mm512_set1_epi32(*(acts[i0 + q].q.add(t * 4) as *const i32));
                    ip[q] = _mm512_dpbusd_epi32(ip[q], w, av);
                }
            }
            for q in 0..ROWS {
                let ad = *acts[i0 + q].d.add(b);
                let f = _mm512_mul_ps(_mm512_mul_ps(dv, scv), _mm512_set1_ps(ad));
                wide[q] = _mm512_fmadd_ps(f, _mm512_cvtepi32_ps(ip[q]), wide[q]);
            }
            ip = [_mm512_setzero_si512(); ROWS];
        }
        // The block minimum against the activation sums: one vector per tile, because every output
        // row has its own minimums and every token row its own activation sums.
        for q in 0..ROWS {
            let ad = *acts[i0 + q].d.add(b);
            let mut m = _mm512_setzero_ps();
            for sub in 0..SUB {
                let mnv = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(
                    rep.mn.as_ptr().add((b * SUB + sub) * rep.rows + j0) as *const __m128i,
                )));
                let bsum = *acts[i0 + q].bsum.add(b * SUB + sub) as f32;
                m = _mm512_fmadd_ps(mnv, _mm512_set1_ps(bsum), m);
            }
            wide[q] = _mm512_fnmadd_ps(_mm512_mul_ps(dminv, _mm512_set1_ps(ad)), m, wide[q]);
        }
    }
    for q in 0..ROWS {
        let mut buf = [0f32; COLS];
        _mm512_storeu_ps(buf.as_mut_ptr(), wide[q]);
        for j in 0..COLS {
            *out.add(q * stride + j0 + j) = buf[j];
        }
    }
}

/// Full pass: every token row against every output row. `acts.len()` must be a multiple of eight.
///
/// # Safety
/// Views must point at activations of `rep.cols` values each with `rep.bpr` blocks of sums, and `out`
/// must have room for `acts.len() * stride`.
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
pub unsafe fn matmul(rep: &Repacked, acts: &[ActView], out: *mut f32, stride: usize) {
    assert_eq!(
        acts.len() % ROWS,
        0,
        "token rows must be a multiple of eight"
    );
    let mut i0 = 0;
    while i0 < acts.len() {
        let mut j0 = 0;
        while j0 + COLS <= rep.rows {
            tile(rep, acts, i0, j0, out.add(i0 * stride), stride);
            j0 += COLS;
        }
        i0 += ROWS;
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;
    use crate::q4k_v2::{pack_f32, requantize, row4_raw};
    use crate::quant::quantize;

    fn setup(rows: usize, cols: usize) -> (PackedQ4KV2, Vec<crate::q4k_v2::ActQ8K>) {
        let w: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32) * 0.0009).sin() * 0.8)
            .collect();
        let p = pack_f32(&w, rows, cols);
        let acts = (0..8)
            .map(|k| {
                let v: Vec<f32> = (0..cols)
                    .map(|i| ((i * (k + 3)) as f32 * 0.003).cos())
                    .collect();
                requantize(&quantize(&v))
            })
            .collect();
        (p, acts)
    }

    /// The tile must agree with the four wide kernel on the same quantised inputs. Not bit for bit,
    /// because the scale lands once per 32 values here and once per 256 there.
    #[test]
    fn tile_matches_four_wide() {
        if !(std::is_x86_feature_detected!("avx512vnni")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512f"))
        {
            return;
        }
        for (rows, cols) in [(16usize, 512usize), (32, 1024)] {
            let (p, acts) = setup(rows, cols);
            let views: Vec<ActView> = acts.iter().map(|a| a.view()).collect();
            let rep = Repacked::new(&p);
            let mut got = vec![0f32; 8 * rows];
            unsafe { matmul(&rep, &views, got.as_mut_ptr(), rows) };

            let mut want = vec![0f32; 8 * rows];
            let mut col = [0f32; 4];
            for row in 0..rows {
                unsafe {
                    row4_raw(
                        p.qs.as_ptr(),
                        p.sc.as_ptr(),
                        p.mn.as_ptr(),
                        p.d.as_ptr(),
                        p.dmin.as_ptr(),
                        p.blocks_per_row(),
                        row,
                        &views[..4],
                        &mut col,
                    );
                }
                for k in 0..4 {
                    want[k * rows + row] = col[k];
                }
                unsafe {
                    row4_raw(
                        p.qs.as_ptr(),
                        p.sc.as_ptr(),
                        p.mn.as_ptr(),
                        p.d.as_ptr(),
                        p.dmin.as_ptr(),
                        p.blocks_per_row(),
                        row,
                        &views[4..],
                        &mut col,
                    );
                }
                for k in 0..4 {
                    want[(k + 4) * rows + row] = col[k];
                }
            }
            let mut worst = 0f32;
            for i in 0..got.len() {
                let scale = want[i].abs().max(1e-3);
                worst = worst.max((got[i] - want[i]).abs() / scale);
            }
            assert!(worst < 2e-3, "{rows}x{cols}: worst relative {worst}");
        }
    }
}

/// One sixteen column tile, for a caller that splits the output rows across threads.
///
/// # Safety
/// Same contract as [`matmul`], plus `j0 + 16 <= rep.rows`.
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
pub unsafe fn matmul_cols(
    rep: &Repacked,
    acts: &[ActView],
    out: *mut f32,
    stride: usize,
    j0: usize,
) {
    assert_eq!(
        acts.len() % ROWS,
        0,
        "token rows must be a multiple of eight"
    );
    let mut i0 = 0;
    while i0 < acts.len() {
        tile(rep, acts, i0, j0, out.add(i0 * stride), stride);
        i0 += ROWS;
    }
}

/// The views are raw pointers into buffers that live for the whole pass and are never written while
/// workers read them, so handing them across threads is safe even though the compiler cannot know.
/// How many worker closures the threaded driver has run, for diagnostics.
pub static SPAWNED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

struct Views<'a>(&'a [ActView]);
unsafe impl Send for Views<'_> {}
unsafe impl Sync for Views<'_> {}
impl Clone for Views<'_> {
    fn clone(&self) -> Self {
        Self(self.0)
    }
}
impl Copy for Views<'_> {}

/// Every token row against every output row, split across threads by output rows.
///
/// # Safety
/// Same contract as [`matmul`].
pub unsafe fn matmul_threaded(
    rep: &Repacked,
    acts: &[ActView],
    out: &mut [f32],
    stride: usize,
    threads: usize,
) {
    if threads <= 1 || rep.rows < 32 {
        matmul(rep, acts, out.as_mut_ptr(), stride);
        return;
    }
    let views = Views(acts);
    let out_ptr = out.as_mut_ptr() as usize;
    let chunks = rep.rows.div_ceil(16 * threads);
    std::thread::scope(|s| {
        for w in 0..threads {
            let views = &views;
            s.spawn(move || {
                SPAWNED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let lo = w * chunks * 16;
                let hi = ((w + 1) * chunks * 16).min(rep.rows);
                let mut j = lo;
                while j + 16 <= hi {
                    matmul_cols(rep, views.0, out_ptr as *mut f32, stride, j);
                    j += 16;
                }
            });
        }
    });
}
