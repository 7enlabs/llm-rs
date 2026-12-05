// Where the instructions in one Q4_K block actually go.
//
// One call walks one row's blocks for one activation, exactly like `row_avx2`, but stops at a chosen
// stage: `unpack` just extracts nibbles, `dot` unpacks and multiplies, `full` is the real row. Run each
// under `perf stat -e instructions` and divide by blocks * passes; the differences are the per block cost
// of unpacking, of the multiplies, and of the scale and min finish.
#[cfg(target_arch = "x86_64")]
use llm_core::q4k_v2::{pack_f32, quantize_k, row_avx2, ActQ8K, PackedQ4KV2};
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn unpack(p: &PackedQ4KV2, r: usize, act: &ActQ8K) -> f32 {
    let bpr = p.blocks_per_row();
    let nib = _mm256_set1_epi8(0x0f);
    let mut acc = 0i32;
    let _ = act;
    for b in 0..bpr {
        let qp = (r * bpr + b) * 128;
        let mut v = _mm256_setzero_si256();
        for c in 0..4 {
            let raw = _mm256_loadu_si256(p.qs.as_ptr().add(qp + c * 32) as *const __m256i);
            let lo = _mm256_and_si256(raw, nib);
            let hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), nib);
            v = _mm256_add_epi8(v, _mm256_add_epi8(lo, hi));
        }
        acc += _mm256_extract_epi16(_mm256_sad_epu8(v, _mm256_setzero_si256()), 0) as i32;
    }
    acc as f32
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot(p: &PackedQ4KV2, r: usize, act: &ActQ8K) -> f32 {
    let bpr = p.blocks_per_row();
    let nib = _mm256_set1_epi8(0x0f);
    let ones = _mm256_set1_epi16(1);
    let mut acc = 0i32;
    for b in 0..bpr {
        let bi = r * bpr + b;
        let qp = bi * 128;
        let mut iacc = _mm256_setzero_si256();
        for c in 0..4 {
            let raw = _mm256_loadu_si256(p.qs.as_ptr().add(qp + c * 32) as *const __m256i);
            let lo = _mm256_and_si256(raw, nib);
            let hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), nib);
            let a_lo = _mm256_loadu_si256(act.q.as_ptr().add(b * 256 + c * 64) as *const __m256i);
            let a_hi =
                _mm256_loadu_si256(act.q.as_ptr().add(b * 256 + c * 64 + 32) as *const __m256i);
            let s_lo = _mm256_set1_epi16(*p.sc.get_unchecked(bi * 8 + c * 2));
            let s_hi = _mm256_set1_epi16(*p.sc.get_unchecked(bi * 8 + c * 2 + 1));
            let plo = _mm256_madd_epi16(_mm256_maddubs_epi16(lo, a_lo), s_lo);
            let phi = _mm256_madd_epi16(_mm256_maddubs_epi16(hi, a_hi), s_hi);
            iacc = _mm256_add_epi32(iacc, _mm256_add_epi32(plo, phi));
        }
        acc += _mm256_extract_epi32(iacc, 0).wrapping_add(_mm256_extract_epi32(iacc, 1));
        let _ = ones;
    }
    acc as f32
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
    let mut args = std::env::args().skip(1);
    let variant = args.next().unwrap_or_else(|| "full".into());
    let rows: usize = args.next().and_then(|v| v.parse().ok()).unwrap_or(512);
    let cols: usize = args.next().and_then(|v| v.parse().ok()).unwrap_or(16384);
    let passes: usize = args.next().and_then(|v| v.parse().ok()).unwrap_or(8);

    let data: Vec<f32> = (0..rows * cols)
        .map(|i| ((i as f32) * 0.00013).sin() * 0.05 + ((i % 29) as f32 - 14.0) * 0.004)
        .collect();
    let p = pack_f32(&data, rows, cols);
    let act = quantize_k(
        &(0..cols)
            .map(|i| ((i as f32) * 0.0011).cos() * 1.7)
            .collect::<Vec<_>>(),
    );
    let blocks = p.blocks_per_row() * rows * passes;

    let mut acc = 0f32;
    let passes = if variant == "none" { 0 } else { passes };
    for _ in 0..passes {
        for r in 0..rows {
            acc += unsafe {
                match variant.as_str() {
                    "unpack" => unpack(&p, r, &act),
                    "dot" => dot(&p, r, &act),
                    _ => row_avx2(&p, r, &act),
                }
            };
        }
    }
    println!("{variant}: {blocks} blocks, checksum {acc:.3}");
}
