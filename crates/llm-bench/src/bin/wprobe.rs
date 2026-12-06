//! Isolated probe for specs/011-l2-tile, FR-003: the same inner loop at four and at eight
//! activations, on synthetic buffers, so the generated code can be compared without loading a model.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;
use std::time::Instant;

#[derive(Clone, Copy)]
struct View {
    q: *const u8,
    d: *const f32,
    bsum: *const i32,
}

const QK: usize = 256;

/// Four activations per weight load, the shape the engine ships.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn k4(
    qs: *const u8,
    sc: *const i16,
    mn: *const u8,
    d: *const f32,
    dmin: *const f32,
    bpr: usize,
    rows: usize,
    acts: &[View; 4],
    out: &mut [f32; 4],
) {
    let m4 = _mm256_set1_epi8(0x0f);
    let mut q = qs;
    let mut s = sc;
    let mut m = mn;
    let mut dp = d;
    let mut dm = dmin;
    for _r in 0..rows {
        let mut acc = [_mm256_setzero_ps(); 4];
        for b in 0..bpr {
            let mut iacc = [_mm256_setzero_si256(); 4];
            for c in 0..4 {
                let raw = _mm256_loadu_si256(q.add(c * 32) as *const __m256i);
                let lo = _mm256_and_si256(raw, m4);
                let hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), m4);
                let slo = _mm256_set1_epi16(*s.add(c * 2));
                let shi = _mm256_set1_epi16(*s.add(c * 2 + 1));
                for k in 0..4 {
                    let a = acts[k].q.add(b * QK);
                    let alo = _mm256_loadu_si256(a.add(c * 64) as *const __m256i);
                    let ahi = _mm256_loadu_si256(a.add(c * 64 + 32) as *const __m256i);
                    let plo = _mm256_madd_epi16(_mm256_maddubs_epi16(lo, alo), slo);
                    let phi = _mm256_madd_epi16(_mm256_maddubs_epi16(hi, ahi), shi);
                    iacc[k] = _mm256_add_epi32(iacc[k], _mm256_add_epi32(plo, phi));
                }
            }
            let mnv =
                _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(m as *const __m128i)));
            for k in 0..4 {
                let act = acts[k];
                let f = _mm256_set1_ps(*dp * *act.d.add(b));
                acc[k] = _mm256_fmadd_ps(f, _mm256_cvtepi32_ps(iacc[k]), acc[k]);
                let sv =
                    _mm256_cvtepi32_ps(_mm256_loadu_si256(act.bsum.add(b * 8) as *const __m256i));
                acc[k] = _mm256_fnmadd_ps(
                    _mm256_set1_ps(*dm * *act.d.add(b)),
                    _mm256_mul_ps(mnv, sv),
                    acc[k],
                );
            }
            q = q.add(128);
            s = s.add(8);
            m = m.add(8);
            dp = dp.add(1);
            dm = dm.add(1);
        }
        for k in 0..4 {
            let lo = _mm256_castps256_ps128(acc[k]);
            let hi = _mm256_extractf128_ps(acc[k], 1);
            let v = _mm_hadd_ps(_mm_add_ps(lo, hi), _mm_add_ps(lo, hi));
            out[k] = _mm_cvtss_f32(_mm_hadd_ps(v, v));
        }
    }
}

/// The same loop at eight activations. Identical body, twice the accumulators.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn k8(
    qs: *const u8,
    sc: *const i16,
    mn: *const u8,
    d: *const f32,
    dmin: *const f32,
    bpr: usize,
    rows: usize,
    acts: &[View; 8],
    out: &mut [f32; 8],
) {
    let m4 = _mm256_set1_epi8(0x0f);
    let mut q = qs;
    let mut s = sc;
    let mut m = mn;
    let mut dp = d;
    let mut dm = dmin;
    for _r in 0..rows {
        let mut acc = [_mm256_setzero_ps(); 8];
        for b in 0..bpr {
            let mut iacc = [_mm256_setzero_si256(); 8];
            for c in 0..4 {
                let raw = _mm256_loadu_si256(q.add(c * 32) as *const __m256i);
                let lo = _mm256_and_si256(raw, m4);
                let hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), m4);
                let slo = _mm256_set1_epi16(*s.add(c * 2));
                let shi = _mm256_set1_epi16(*s.add(c * 2 + 1));
                for k in 0..8 {
                    let a = acts[k].q.add(b * QK);
                    let alo = _mm256_loadu_si256(a.add(c * 64) as *const __m256i);
                    let ahi = _mm256_loadu_si256(a.add(c * 64 + 32) as *const __m256i);
                    let plo = _mm256_madd_epi16(_mm256_maddubs_epi16(lo, alo), slo);
                    let phi = _mm256_madd_epi16(_mm256_maddubs_epi16(hi, ahi), shi);
                    iacc[k] = _mm256_add_epi32(iacc[k], _mm256_add_epi32(plo, phi));
                }
            }
            let mnv =
                _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(m as *const __m128i)));
            for k in 0..8 {
                let act = acts[k];
                let f = _mm256_set1_ps(*dp * *act.d.add(b));
                acc[k] = _mm256_fmadd_ps(f, _mm256_cvtepi32_ps(iacc[k]), acc[k]);
                let sv =
                    _mm256_cvtepi32_ps(_mm256_loadu_si256(act.bsum.add(b * 8) as *const __m256i));
                acc[k] = _mm256_fnmadd_ps(
                    _mm256_set1_ps(*dm * *act.d.add(b)),
                    _mm256_mul_ps(mnv, sv),
                    acc[k],
                );
            }
            q = q.add(128);
            s = s.add(8);
            m = m.add(8);
            dp = dp.add(1);
            dm = dm.add(1);
        }
        for k in 0..8 {
            let lo = _mm256_castps256_ps128(acc[k]);
            let hi = _mm256_extractf128_ps(acc[k], 1);
            let v = _mm_hadd_ps(_mm_add_ps(lo, hi), _mm_add_ps(lo, hi));
            out[k] = _mm_cvtss_f32(_mm_hadd_ps(v, v));
        }
    }
}

fn main() {
    #[cfg(not(target_arch = "x86_64"))]
    {
        println!("x86_64 only");
        return;
    }
    #[cfg(target_arch = "x86_64")]
    run();
}

#[cfg(target_arch = "x86_64")]
fn run() {
    let (rows, bpr) = (4096usize, 64usize);
    let mb = rows as f64 * bpr as f64 * 144.0 / 1e6;
    let n = rows * bpr;
    let qs: Vec<u8> = (0..n * 128).map(|i| (i % 251) as u8).collect();
    let sc: Vec<i16> = (0..n * 8).map(|i| (i % 61) as i16 - 30).collect();
    let mnd: Vec<u8> = (0..n * 8).map(|i| (i % 29) as u8).collect();
    let d: Vec<f32> = (0..n).map(|i| 0.001 + (i % 7) as f32 * 1e-4).collect();
    let dmin: Vec<f32> = (0..n).map(|i| 0.002 + (i % 5) as f32 * 1e-4).collect();
    let aq: Vec<u8> = (0..bpr * QK).map(|i| (i % 121) as u8).collect();
    let ad: Vec<f32> = (0..bpr).map(|i| 0.01 + (i % 3) as f32 * 1e-3).collect();
    let ab: Vec<i32> = (0..bpr * 8).map(|i| (i % 97) as i32).collect();

    // Identical buffers for every activation, so the two kernels do the same loads.
    let views: [View; 8] = std::array::from_fn(|_| View {
        q: aq.as_ptr(),
        d: ad.as_ptr(),
        bsum: ab.as_ptr(),
    });

    let mut out8 = [0f32; 8];
    let mut best4 = f64::MAX;
    for _ in 0..5 {
        let t = Instant::now();
        unsafe {
            k4(
                qs.as_ptr(),
                sc.as_ptr(),
                mnd.as_ptr(),
                d.as_ptr(),
                dmin.as_ptr(),
                bpr,
                rows,
                &[views[0], views[1], views[2], views[3]],
                &mut [out8[0], out8[1], out8[2], out8[3]],
            )
        };
        best4 = best4.min(t.elapsed().as_secs_f64());
    }
    let mut best8 = f64::MAX;
    for _ in 0..5 {
        let t = Instant::now();
        unsafe {
            k8(
                qs.as_ptr(),
                sc.as_ptr(),
                mnd.as_ptr(),
                d.as_ptr(),
                dmin.as_ptr(),
                bpr,
                rows,
                &views,
                &mut out8,
            )
        };
        best8 = best8.min(t.elapsed().as_secs_f64());
    }
    println!(
        "matrix {rows}x{bpr} blocks, {mb:.1} MB; four wide {:.2} ms {:.1} GB/s x4, eight wide {:.2} ms {:.1} GB/s x8",
        best4 * 1e3,
        mb * 4.0 / (best4 * 1e3),
        best8 * 1e3,
        mb * 8.0 / (best8 * 1e3)
    );
    println!("sink {:.4}", out8.iter().sum::<f32>());
}
