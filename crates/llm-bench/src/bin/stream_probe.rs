// These benches measure the AVX2 kernels themselves, so they are built for x86_64 only rather
// than given a scalar twin: a benchmark of vector code that falls back to scalar measures nothing.
#[cfg(not(target_arch = "x86_64"))]
fn main() {
    if usage::asked() {
        usage::print(
            "stream_probe",
            "stream_probe",
            "x86_64 only: probes the AVX2 streaming path",
        );
        return;
    }
    eprintln!("stream_probe: this bench measures AVX2 kernels and is built for x86_64 only");
}

// The row kernel alone reads at 31.8 GB/s on one matrix. The model reads at 22-23. The
// difference is 168 separate matrices per token, each cold. This probe rebuilds that shape:
// the real tensor list of Qwen3-0.6B (168 matmuls, 418 MB) and three row orders.
//   a  rows in order
//   b  rows in order, prefetch four rows ahead
//   c  two rows per iteration, two accumulator chains
// Whichever wins decides what the decode loop should do; the arithmetic is identical in all
// three, so a speed difference is pure addressing.
#[cfg(target_arch = "x86_64")]
use llm_core::q4k_v2::{pack, requantize, PackedQ4KV2};
#[cfg(target_arch = "x86_64")]
use llm_core::quant::quantize;
#[cfg(target_arch = "x86_64")]
use std::time::Instant;

#[path = "../usage.rs"]
mod usage;

#[cfg(target_arch = "x86_64")]
const QK: usize = 256;

#[cfg(target_arch = "x86_64")]
fn shapes() -> Vec<(usize, usize)> {
    // (rows, cols) as packed: attention and mlp for 28 layers, plus the output matrix.
    let (h, inter, kv) = (1024usize, 3072usize, 1024usize);
    let mut v = Vec::new();
    for _ in 0..28 {
        v.push((h, h)); // q
        v.push((kv, h)); // k
        v.push((kv, h)); // v
        v.push((h, h)); // o
        v.push((inter, h)); // gate
        v.push((inter, h)); // up
        v.push((h, inter)); // down
    }
    v.push((151936, h)); // token_embd
    v
}

#[cfg(target_arch = "x86_64")]
fn make(rows: usize, cols: usize) -> PackedQ4KV2 {
    let bpr = cols / QK;
    let mut raw = vec![0u8; rows * bpr * 144];
    for (i, b) in raw.iter_mut().enumerate() {
        *b = ((i * 37 + 11) % 251) as u8;
    }
    for b in 0..rows * bpr {
        let off = b * 144;
        let d = 0.0173f32.to_bits() as u16;
        raw[off..off + 2].copy_from_slice(&d.to_le_bytes());
        raw[off + 2..off + 4].copy_from_slice(&d.to_le_bytes());
        for j in 4..16 {
            raw[off + j] = ((j * 13 + 5) % 64) as u8;
        }
    }
    pack(&raw, rows, cols)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn row(
    p: &PackedQ4KV2,
    r: usize,
    aq: *const i8,
    ad: *const f32,
    ab: *const i32,
    blk: usize,
) -> f32 {
    use std::arch::x86_64::*;
    let m4 = _mm256_set1_epi8(0x0f);
    let mut acc = _mm256_setzero_ps();
    let mut q = p.qs.as_ptr().add(r * blk * 128);
    let mut s = p.sc.as_ptr().add(r * blk * 8);
    let mut mn = p.mn.as_ptr().add(r * blk * 8);
    let mut d = p.d.as_ptr().add(r * blk);
    let mut dmin = p.dmin.as_ptr().add(r * blk);
    for b in 0..blk {
        let mut iacc = _mm256_setzero_si256();
        for c in 0..4 {
            let raw = _mm256_loadu_si256(q.add(c * 32) as *const __m256i);
            let lo = _mm256_and_si256(raw, m4);
            let hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), m4);
            let alo = _mm256_loadu_si256(aq.add(b * QK + c * 64) as *const __m256i);
            let ahi = _mm256_loadu_si256(aq.add(b * QK + c * 64 + 32) as *const __m256i);
            let plo = _mm256_madd_epi16(
                _mm256_maddubs_epi16(lo, alo),
                _mm256_set1_epi16(*s.add(c * 2)),
            );
            let phi = _mm256_madd_epi16(
                _mm256_maddubs_epi16(hi, ahi),
                _mm256_set1_epi16(*s.add(c * 2 + 1)),
            );
            iacc = _mm256_add_epi32(iacc, _mm256_add_epi32(plo, phi));
        }
        let dv = *d * *ad.add(b);
        let mnv = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(mn as *const __m128i)));
        acc = _mm256_fmadd_ps(_mm256_set1_ps(dv), _mm256_cvtepi32_ps(iacc), acc);
        acc = _mm256_fnmadd_ps(
            _mm256_set1_ps(*dmin * *ad.add(b)),
            _mm256_mul_ps(
                mnv,
                _mm256_cvtepi32_ps(_mm256_loadu_si256(ab.add(b * 8) as *const __m256i)),
            ),
            acc,
        );
        q = q.add(128);
        s = s.add(8);
        mn = mn.add(8);
        d = d.add(1);
        dmin = dmin.add(1);
    }
    let lo = _mm256_castps256_ps128(acc);
    let hi = _mm256_extractf128_ps(acc, 1);
    let v = _mm_hadd_ps(_mm_add_ps(lo, hi), _mm_add_ps(lo, hi));
    _mm_cvtss_f32(_mm_hadd_ps(v, v))
}

#[cfg(target_arch = "x86_64")]
fn run(mat: &PackedQ4KV2, q: &[i8], d: &[f32], bsum: &[i32], mode: u8) -> f32 {
    let blk = mat.cols / QK;
    let (mut s1, mut s2) = (0f32, 0f32);
    let mut r = 0;
    while r < mat.rows {
        match mode {
            1 => unsafe {
                let _ = row(mat, r, q.as_ptr(), d.as_ptr(), bsum.as_ptr(), blk);
                s1 += 1.0;
            },
            _ => unsafe {
                s1 += row(mat, r, q.as_ptr(), d.as_ptr(), bsum.as_ptr(), blk);
            },
        }
        if mode == 2 && r + 1 < mat.rows {
            s2 += unsafe { row(mat, r + 1, q.as_ptr(), d.as_ptr(), bsum.as_ptr(), blk) };
            r += 1;
        }
        r += 1;
    }
    s1 + s2
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn row_pf(
    p: &PackedQ4KV2,
    r: usize,
    aq: *const i8,
    ad: *const f32,
    ab: *const i32,
    blk: usize,
) -> f32 {
    use std::arch::x86_64::*;
    // Four rows ahead is 4 x blk x 128 bytes: far enough to cover a DRAM round trip at
    // ~23 GB/s and close enough that the lines are still there.
    if r + 4 < p.rows {
        let nt = p.qs.as_ptr().add((r + 4) * blk * 128);
        for c in 0..4 {
            _mm_prefetch(nt.add(c * 32) as *const i8, _MM_HINT_T0);
        }
    }
    row(p, r, aq, ad, ab, blk)
}

#[cfg(target_arch = "x86_64")]
fn main() {
    let list = shapes();
    let mats: Vec<PackedQ4KV2> = list.iter().map(|&(r, c)| make(r, c)).collect();
    let total: f64 = list
        .iter()
        .map(|&(r, c)| (r * c) as f64 * 4.5 / 8.0)
        .sum::<f64>()
        / 1e6;
    let cols = 1024usize;
    let x: Vec<f32> = (0..cols)
        .map(|i| ((i * 7) % 41) as f32 * 0.03 - 0.6)
        .collect();
    let act = requantize(&quantize(&x));

    for (name, mode) in [("rows in order", 0u8), ("two rows at a time", 2u8)] {
        let mut best = f64::INFINITY;
        let mut sink = 0f32;
        for _ in 0..6 {
            let t = Instant::now();
            let mut acc = 0f32;
            for m in &mats {
                acc += run(m, &act.q, &act.d, &act.bsum, mode);
            }
            sink += std::hint::black_box(acc);
            best = best.min(t.elapsed().as_secs_f64());
        }
        println!(
            "{:20} {:6.2} ms  {:5.1} GB/s  ({:.1} MB/step)",
            name,
            best * 1e3,
            total / (best * 1e3),
            total
        );
        let _ = sink;
    }

    // Prefetch is a different signature, so measured on its own.
    let mut best = f64::INFINITY;
    for _ in 0..6 {
        let t = Instant::now();
        let mut acc = 0f32;
        for m in &mats {
            let blk = m.cols / QK;
            for r in 0..m.rows {
                acc +=
                    unsafe { row_pf(m, r, act.q.as_ptr(), act.d.as_ptr(), act.bsum.as_ptr(), blk) };
            }
        }
        std::hint::black_box(acc);
        best = best.min(t.elapsed().as_secs_f64());
    }
    println!(
        "{:20} {:6.2} ms  {:5.1} GB/s",
        "prefetch 4 rows",
        best * 1e3,
        total / (best * 1e3)
    );
}
