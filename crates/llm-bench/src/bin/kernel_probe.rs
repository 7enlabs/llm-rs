// These benches measure the AVX2 kernels themselves, so they are built for x86_64 only rather
// than given a scalar twin: a benchmark of vector code that falls back to scalar measures nothing.
#[cfg(not(target_arch = "x86_64"))]
fn main() {
    usage::print(
        "kernel_probe",
        "kernel_probe",
        "x86_64 only: probes the AVX2 kernels",
    );
    std::process::exit(1);
}

// What inside the row kernel actually costs the 25%?
//
// Three variants, same packed weights, timing only (two of them compute nonsense on purpose):
//   base     - the shipping loop: unpack nibbles with and/shift, then maddubs
//   nounpack - skip the and/shift, feed the raw bytes straight in. If this is not faster,
//              the unpack is not the cost and every repack idea is aimed at the wrong target.
//   unroll2  - two super-blocks per iteration with two accumulator chains, still correct math.
// Prints GB/s of weights read, best of 20, at a matrix size that does not fit in cache.
#[cfg(target_arch = "x86_64")]
use llm_core::q4k_v2::{gemv, pack, requantize, ActQ8K, PackedQ4KV2};
#[cfg(target_arch = "x86_64")]
use llm_core::quant::quantize;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;
#[cfg(target_arch = "x86_64")]
use std::time::Instant;

// Compiled in on every target, used only by the stub below when this is not x86_64.
#[path = "../usage.rs"]
#[allow(dead_code)]
mod usage;

#[cfg(target_arch = "x86_64")]
const QK: usize = 256;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn base(p: &PackedQ4KV2, r: usize, act: &ActQ8K, blk: usize) -> f32 {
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
            let a = act.q.as_ptr().add(b * QK);
            let alo = _mm256_loadu_si256(a.add(c * 64) as *const __m256i);
            let ahi = _mm256_loadu_si256(a.add(c * 64 + 32) as *const __m256i);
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
        let mnv = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(mn as *const __m128i)));
        let dv = *d;
        let dm = *dmin;
        acc = _mm256_fmadd_ps(_mm256_set1_ps(dv * act.d[b]), _mm256_cvtepi32_ps(iacc), acc);
        acc = _mm256_fnmadd_ps(
            _mm256_set1_ps(dm * act.d[b]),
            _mm256_mul_ps(
                mnv,
                _mm256_cvtepi32_ps(_mm256_loadu_si256(
                    act.bsum.as_ptr().add(b * 8) as *const __m256i
                )),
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
    let v = _mm_hadd_ps(v, v);
    _mm_cvtss_f32(v)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn nounpack(p: &PackedQ4KV2, r: usize, act: &ActQ8K, blk: usize) -> f32 {
    let mut acc = _mm256_setzero_ps();
    let mut q = p.qs.as_ptr().add(r * blk * 128);
    let mut s = p.sc.as_ptr().add(r * blk * 8);
    for b in 0..blk {
        let mut iacc = _mm256_setzero_si256();
        for c in 0..4 {
            // Deliberately no and/shift: uses the packed bytes as if they were nibbles already.
            let lo = _mm256_loadu_si256(q.add(c * 32) as *const __m256i);
            let hi = _mm256_loadu_si256(q.add(c * 32 + 16) as *const __m256i);
            let a = act.q.as_ptr().add(b * QK);
            let alo = _mm256_loadu_si256(a.add(c * 64) as *const __m256i);
            let ahi = _mm256_loadu_si256(a.add(c * 64 + 32) as *const __m256i);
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
        acc = _mm256_add_ps(acc, _mm256_cvtepi32_ps(iacc));
        q = q.add(128);
        s = s.add(8);
    }
    let lo = _mm256_castps256_ps128(acc);
    let hi = _mm256_extractf128_ps(acc, 1);
    let v = _mm_hadd_ps(_mm_add_ps(lo, hi), _mm_add_ps(lo, hi));
    let v = _mm_hadd_ps(v, v);
    _mm_cvtss_f32(v)
}

/// Two super-blocks per iteration, two independent accumulators: if the single chain is what
/// stalls, this shows up as a win at the same instruction count per value.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn unroll2(p: &PackedQ4KV2, r: usize, act: &ActQ8K, blk: usize) -> f32 {
    // Two blocks per pass. An odd count would leave the last block out, and the timing would look
    // good because the work was skipped: refuse instead, the same rule the argument parser follows.
    assert!(
        blk.is_multiple_of(2),
        "unroll2 reads two blocks per pass, got {blk}"
    );
    let m4 = _mm256_set1_epi8(0x0f);
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut q = p.qs.as_ptr().add(r * blk * 128);
    let mut s = p.sc.as_ptr().add(r * blk * 8);
    let mut mn = p.mn.as_ptr().add(r * blk * 8);
    let mut d = p.d.as_ptr().add(r * blk);
    let mut dmin = p.dmin.as_ptr().add(r * blk);
    let mut b = 0;
    while b + 1 < blk {
        let mut i0 = _mm256_setzero_si256();
        let mut i1 = _mm256_setzero_si256();
        for c in 0..4 {
            let r0 = _mm256_loadu_si256(q.add(c * 32) as *const __m256i);
            let r1 = _mm256_loadu_si256(q.add(128 + c * 32) as *const __m256i);
            let a0 = act.q.as_ptr().add(b * QK);
            let a1 = act.q.as_ptr().add((b + 1) * QK);
            let l0 = _mm256_and_si256(r0, m4);
            let h0 = _mm256_and_si256(_mm256_srli_epi16(r0, 4), m4);
            let l1 = _mm256_and_si256(r1, m4);
            let h1 = _mm256_and_si256(_mm256_srli_epi16(r1, 4), m4);
            let s0 = _mm256_set1_epi16(*s.add(c * 2));
            let s1 = _mm256_set1_epi16(*s.add(c * 2 + 1));
            let s0b = _mm256_set1_epi16(*s.add(8 + c * 2));
            let s1b = _mm256_set1_epi16(*s.add(8 + c * 2 + 1));
            i0 = _mm256_add_epi32(
                i0,
                _mm256_add_epi32(
                    _mm256_madd_epi16(
                        _mm256_maddubs_epi16(
                            l0,
                            _mm256_loadu_si256(a0.add(c * 64) as *const __m256i),
                        ),
                        s0,
                    ),
                    _mm256_madd_epi16(
                        _mm256_maddubs_epi16(
                            h0,
                            _mm256_loadu_si256(a0.add(c * 64 + 32) as *const __m256i),
                        ),
                        s1,
                    ),
                ),
            );
            i1 = _mm256_add_epi32(
                i1,
                _mm256_add_epi32(
                    _mm256_madd_epi16(
                        _mm256_maddubs_epi16(
                            l1,
                            _mm256_loadu_si256(a1.add(c * 64) as *const __m256i),
                        ),
                        s0b,
                    ),
                    _mm256_madd_epi16(
                        _mm256_maddubs_epi16(
                            h1,
                            _mm256_loadu_si256(a1.add(c * 64 + 32) as *const __m256i),
                        ),
                        s1b,
                    ),
                ),
            );
        }
        let mn0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(mn as *const __m128i)));
        let mn1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(
            mn.add(8) as *const __m128i
        )));
        acc0 = _mm256_fmadd_ps(_mm256_set1_ps(*d * act.d[b]), _mm256_cvtepi32_ps(i0), acc0);
        acc0 = _mm256_fnmadd_ps(
            _mm256_set1_ps(*dmin * act.d[b]),
            _mm256_mul_ps(
                mn0,
                _mm256_cvtepi32_ps(_mm256_loadu_si256(
                    act.bsum.as_ptr().add(b * 8) as *const __m256i
                )),
            ),
            acc0,
        );
        acc1 = _mm256_fmadd_ps(
            _mm256_set1_ps(*d.add(1) * act.d[b + 1]),
            _mm256_cvtepi32_ps(i1),
            acc1,
        );
        acc1 = _mm256_fnmadd_ps(
            _mm256_set1_ps(*dmin.add(1) * act.d[b + 1]),
            _mm256_mul_ps(
                mn1,
                _mm256_cvtepi32_ps(_mm256_loadu_si256(
                    act.bsum.as_ptr().add((b + 1) * 8) as *const __m256i
                )),
            ),
            acc1,
        );
        q = q.add(256);
        s = s.add(16);
        mn = mn.add(16);
        d = d.add(2);
        dmin = dmin.add(2);
        b += 2;
    }
    let acc = _mm256_add_ps(acc0, acc1);
    let lo = _mm256_castps256_ps128(acc);
    let hi = _mm256_extractf128_ps(acc, 1);
    let v = _mm_hadd_ps(_mm_add_ps(lo, hi), _mm_add_ps(lo, hi));
    let v = _mm_hadd_ps(v, v);
    _mm_cvtss_f32(v)
}

/// The same walk with 512 bit registers. This kernel is deliberately not correct: it applies
/// one scale to the whole 64 byte load, which Q4_K never does because one load spans two sub
/// blocks. It is here to answer one question with a number: does the 512 bit form of our
/// instruction mix, three operations per 64 values, go faster on this chip than the 256 bit
/// form? If it does not, a full AVX-512 kernel cannot help and does not get written.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,fma")]
unsafe fn zmm_probe(p: &PackedQ4KV2, r: usize, act: &ActQ8K, blk: usize) -> f32 {
    use std::arch::x86_64::*;
    let bpr = p.blocks_per_row();
    let m4 = _mm512_set1_epi8(0x0f);
    let mut q = p.qs.as_ptr().add(r * bpr * 128);
    let mut s = p.sc.as_ptr().add(r * bpr * 8);
    let mut mn = p.mn.as_ptr().add(r * bpr * 8);
    let mut d = p.d.as_ptr().add(r * bpr);
    let mut dmin = p.dmin.as_ptr().add(r * bpr);
    let mut acc = _mm512_setzero_ps();

    for b in 0..bpr.min(blk) {
        let mut iacc = _mm512_setzero_si512();
        for c in 0..2 {
            let raw = _mm512_loadu_si512(q.add(c * 64) as *const std::arch::x86_64::__m512i);
            let lo = _mm512_and_si512(raw, m4);
            let hi = _mm512_and_si512(_mm512_srli_epi16(raw, 4), m4);
            let a = act.q.as_ptr().add(b * 256 + c * 64);
            let alo = _mm512_cvtepi8_epi16(_mm256_loadu_si256(a as *const __m256i));
            let ahi = _mm512_cvtepi8_epi16(_mm256_loadu_si256(a.add(32) as *const __m256i));
            let p1 = _mm512_madd_epi16(
                _mm512_maddubs_epi16(lo, alo),
                _mm512_set1_epi16(*s.add(c * 2)),
            );
            let p2 = _mm512_madd_epi16(
                _mm512_maddubs_epi16(hi, ahi),
                _mm512_set1_epi16(*s.add(c * 2 + 1)),
            );
            iacc = _mm512_add_epi32(_mm512_add_epi32(iacc, p1), p2);
        }
        let dv = *d;
        let dminv = *dmin;
        let mnv = _mm512_set1_ps(*mn as f32);
        let sum = _mm512_cvtepi32_ps(iacc);
        let factor = _mm512_set1_ps(dv * act.d[b]);
        acc = _mm512_fmadd_ps(factor, sum, acc);
        acc = _mm512_fnmadd_ps(_mm512_set1_ps(dminv * act.d[b]), mnv, acc);
        q = q.add(128);
        s = s.add(8);
        mn = mn.add(8);
        d = d.add(1);
        dmin = dmin.add(1);
    }
    let mut out = [0f32; 16];
    _mm512_storeu_ps(out.as_mut_ptr(), acc);
    out.iter().sum()
}

// A synthetic dot-product bench lived here and was removed. Three attempts at it measured
// artifacts rather than the machine: the first saturated i16 because the test data used whole
// bytes instead of nibbles, the second measured the latency of one dependent accumulator chain
// instead of throughput, and the third kept its four accumulators in an array, which the
// compiler spilt to the stack. The number that matters is the one the real kernel produces on a
// real matrix (`gemm4`: 66.8 GMAC/s on a 37.7 MB matrix), and any wider-vector attempt has to be
// measured the same way, as an A/B of two kernels over the model, not in a loop that fits in L1.

#[cfg(target_arch = "x86_64")]
fn main() {
    let rows: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(65536);
    let cols: usize = std::env::args()
        .nth(2)
        .and_then(|s| s.parse().ok())
        .unwrap_or(1024);
    let blk = cols / QK;
    let mut raw = vec![0u8; rows * blk * 144];
    for (i, byte) in raw.iter_mut().enumerate() {
        *byte = ((i * 37 + 11) % 251) as u8;
    }
    for b in 0..rows * blk {
        let off = b * 144;
        let d = 0.0173f32.to_bits() as u16;
        raw[off..off + 2].copy_from_slice(&d.to_le_bytes());
        raw[off + 2..off + 4].copy_from_slice(&d.to_le_bytes());
        for j in 4..16 {
            raw[off + j] = ((j * 13 + 5) % 64) as u8;
        }
    }
    let p = pack(&raw, rows, cols);
    let x: Vec<f32> = (0..cols)
        .map(|i| ((i * 7) % 41) as f32 * 0.03 - 0.6)
        .collect();
    let act = requantize(&quantize(&x));
    let mb = (rows * cols) as f64 * 4.5 / 8.0 / 1e6;

    let has512 = is_x86_feature_detected!("avx512f")
        && is_x86_feature_detected!("avx512bw")
        && is_x86_feature_detected!("avx512vl");
    println!("avx512f bw vl: {has512}");
    let names = ["base", "nounpack", "unroll2", "zmm(wrong math)"];
    type GemvFn = unsafe fn(&PackedQ4KV2, usize, &ActQ8K, usize) -> f32;
    let fns: [GemvFn; 4] = [base, nounpack, unroll2, zmm_probe];

    // zmm_probe is not checked: its arithmetic is wrong on purpose, only its instruction mix
    // matches a real kernel.
    // Correctness of unroll2 against the shipping kernel, so a timing win is believable.
    let ship = gemv(&p, &act);
    for r in [0usize, 1, 977, rows - 1] {
        let u = unsafe { unroll2(&p, r, &act, blk) };
        let b = unsafe { base(&p, r, &act, blk) };
        assert!(
            (u - ship[r]).abs() < 1e-3,
            "unroll2 row {r}: {u} vs {}",
            ship[r]
        );
        assert!(
            (b - ship[r]).abs() < 1e-3,
            "base row {r}: {b} vs {}",
            ship[r]
        );
    }

    for (i, f) in fns.iter().enumerate() {
        if i == 3 && !has512 {
            println!("zmm        skipped, this machine has no AVX-512");
            continue;
        }
        let mut best = f64::INFINITY;
        let mut sink = 0f32;
        for _ in 0..20 {
            let t = Instant::now();
            let mut acc = 0f32;
            for r in 0..rows {
                acc += unsafe { f(&p, r, &act, blk) };
            }
            sink += std::hint::black_box(acc);
            best = best.min(t.elapsed().as_secs_f64());
        }
        println!(
            "{:9} {:6.2} ms  {:5.1} GB/s   (checksum {:.3})",
            names[i],
            best * 1e3,
            mb / (best * 1e3),
            sink % 1.0
        );
    }
}
