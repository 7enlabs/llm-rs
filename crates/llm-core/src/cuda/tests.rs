use super::*;
use crate::model::f32_to_bf16;
use crate::packed::pack_q8_0;

/// The default build repacks Q8_0 into the four-row layout, so `Mat::Q8x4` is what
/// the backend sees in a normal run. Accepting only `Mat::Q8` left the GPU idle at
/// 0 MiB VRAM with no error until that arm was added.
///
/// Two fixtures, because they answer different questions:
///
/// - `positive`: every weight and activation is non-negative, so the dot product has
///   no cancellation. A transpose, a wrong stride or a wrong scale index shows up
///   here as a large relative error; fp32 summation-order noise stays near 1e-7.
/// - `signed`: what a real model has. Cancellation amplifies rounding, so each path
///   is compared against an f64 reference built from the same int8 payload and f16
///   scales, not against the other fp32 path.
fn q8_bytes(rows: usize, cols: usize, vary: usize, positive: bool) -> Vec<u8> {
    let bpr = cols / 32;
    let mut raw = Vec::with_capacity(rows * bpr * 34);
    for r in 0..rows {
        for b in 0..bpr {
            // A different positive scale per block: if the reader picks the wrong
            // scale index, or reads the matrix transposed, the blocks stop agreeing
            // and the test says so. Built from a float rather than a bit pattern so
            // the fixture reads as a value, not as an encoded secret.
            let scale = 0.0625 * (1.0 + ((r * 7 + b * 3 + vary) % 127) as f32);
            raw.extend_from_slice(&crate::model::f32_to_f16(scale).to_le_bytes());
            for i in 0..32 {
                let v = ((r * 131 + b * 17 + i * 5 + vary) % 255) as i32 - 127;
                raw.push((if positive { v.abs() } else { v }) as i8 as u8);
            }
        }
    }
    raw
}

fn activation(cols: usize, vary: usize, positive: bool) -> Vec<f32> {
    (0..cols)
        .map(|i| {
            let v = (((i * 37 + vary) % 97) as f32 - 48.0) / 13.0;
            if positive {
                v.abs() + 0.01
            } else {
                v
            }
        })
        .collect()
}

/// The same arithmetic in f64, straight from the int8 payload and the f16 scale, so
/// it is independent of both fp32 implementations and of their summation order.
fn reference_f64(bytes: &[u8], rows: usize, cols: usize, act: &[f32]) -> Vec<f64> {
    let bpr = cols / 32;
    let mut out = vec![0f64; rows];
    for (r, slot) in out.iter_mut().enumerate() {
        for b in 0..bpr {
            let off = (r * bpr + b) * 34;
            let d =
                crate::dequant::f16_to_f32(u16::from_le_bytes([bytes[off], bytes[off + 1]])) as f64;
            let mut acc = 0f64;
            for i in 0..32 {
                acc += bytes[off + 2 + i] as i8 as f64 * act[b * 32 + i] as f64;
            }
            *slot += acc * d;
        }
    }
    out
}

fn worst_rel(got: &[f64], want: &[f64]) -> (f64, usize) {
    let mut worst = 0f64;
    let mut at = 0usize;
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        let e = (g - w).abs() / (1.0 + w.abs());
        if e > worst {
            worst = e;
            at = i;
        }
    }
    (worst, at)
}

fn gemv(mat: &Mat, positive: bool) -> (Vec<f64>, Vec<f64>) {
    let act = crate::quant::quantize(&activation(mat.cols(), mat.rows() % 89, positive));
    let gpu = try_gemv(mat, &act).expect("cuda feature is on but the GEMV did not run");
    let cpu = mat.gemv_cpu(&act);
    (
        gpu.iter().map(|v| *v as f64).collect(),
        cpu.iter().map(|v| *v as f64).collect(),
    )
}

/// Whether this machine can run the kernel at all. `--features cuda` is a build
/// option, not a promise that a GPU is attached: a laptop, a CI container and any
/// box doing a cross-check have the feature on and no device. Failing there says
/// "your machine is not this one", which is not what a test is for.
///
/// Not `#[ignore]`: with a device present these run, and they fail loudly if the
/// kernel is wrong. The skip is the absence of a device, detected rather than assumed.
/// `LLM_RS_REQUIRE_CUDA=1` turns the skip into a panic, so a GPU job can assert that
/// it really had a card instead of quietly measuring nothing. This helper is adapted
/// from Grover Review's PR #482, which proposed the same idea for three tests.
fn device_ready() -> bool {
    if vram_bytes().is_some() {
        return true;
    }
    if crate::config::get().require_cuda {
        panic!(
            "LLM_RS_REQUIRE_CUDA=1 but no usable CUDA device initialised, so the GEMV \
             parity tests cannot run: this machine is supposed to have a card"
        );
    }
    eprintln!(
        "cuda: no usable device on this machine, so the GEMV parity tests are skipped; \
         the kernel is unverified here, not proven wrong"
    );
    false
}

fn assert_structural(mat: &Mat, tag: &str) {
    let (gpu, cpu) = gemv(mat, true);
    let (g, at) = worst_rel(&gpu, &cpu);
    assert!(
        g <= 1e-6,
        "{tag}: gpu vs cpu {g:.3e} at row {at} (gpu {}, cpu {}) rows={} cols={}",
        gpu[at],
        cpu[at],
        mat.rows(),
        mat.cols()
    );
}

#[test]
fn q8_gemv_is_exact_without_cancellation() {
    if !device_ready() {
        return;
    }
    let (rows, cols) = (1024, 1024);
    let mat = Mat::Q8(pack_q8_0(
        &q8_bytes(rows, cols, rows % 31, true),
        rows,
        cols,
    ));
    assert_structural(&mat, "Q8");
}

#[test]
fn q8x4_gemv_is_exact_without_cancellation() {
    if !device_ready() {
        return;
    }
    let (rows, cols) = (1024, 1024);
    let raw = q8_bytes(rows, cols, cols % 17, true);
    let mat = Mat::Q8x4(crate::packed4::pack_q8_0_x4(&raw, rows, cols));
    assert_structural(&mat, "Q8x4");
}

/// Per-row sum of |term| in f64. This is the quantity that decides how much
/// rounding a dot product can accumulate, so it is what the tolerance is measured
/// against. A fixture with heavy cancellation has a large bound even when the
/// answer is small, and a flat relative threshold then calls correct arithmetic
/// wrong: on a T4 the GPU came out at 1.146e-3 on a row whose |sum| was 23122,
/// which is inside the error the fp32 sum of that row can make.
fn row_abs_sums(bytes: &[u8], rows: usize, cols: usize, act: &[f32]) -> Vec<f64> {
    let bpr = cols / 32;
    let mut out = vec![0f64; rows];
    for (r, slot) in out.iter_mut().enumerate() {
        for b in 0..bpr {
            let off = (r * bpr + b) * 34;
            let d =
                crate::dequant::f16_to_f32(u16::from_le_bytes([bytes[off], bytes[off + 1]])) as f64;
            let mut acc = 0f64;
            for i in 0..32 {
                acc += (bytes[off + 2 + i] as i8 as f64 * act[b * 32 + i] as f64).abs();
            }
            *slot += acc * d.abs();
        }
    }
    out
}

/// fp32 summation error for one row of `cols` products: `gamma_n * sum|term|` with
/// `gamma_n = n*eps/(1 - n*eps)` and eps = 2^-24. The factor 4 covers the split
/// accumulators both implementations use instead of one straight running sum.
fn error_bound(abs_sum: f64, cols: usize) -> f64 {
    let eps = f64::from(f32::EPSILON) / 2.0;
    let n = cols as f64;
    let gamma = n * eps / (1.0 - n * eps);
    4.0 * gamma * abs_sum
}

#[test]
fn bf16_conversion_uses_round_to_nearest_even_and_preserves_special_values() {
    assert_eq!(f32_to_bf16(1.0), 0x3f80);
    assert_eq!(f32_to_bf16(1.003_906_3), 0x3f80);
    assert_eq!(f32_to_bf16(1.011_718_8), 0x3f82);
    assert_eq!(f32_to_bf16(-0.0), 0x8000);
    assert_eq!(f32_to_bf16(f32::INFINITY), 0x7f80);
    assert_eq!(f32_to_bf16(f32::NEG_INFINITY), 0xff80);
    assert_eq!(f32_to_bf16(f32::NAN) & 0x7fc0, 0x7fc0);
    assert_eq!(
        f32::from_bits((f32_to_bf16(0.33333334) as u32) << 16),
        0.333_984_38
    );
}

#[test]
fn bf16_storage_tracks_the_f64_reference() {
    let (rows, cols) = (512, 1024);
    let raw = q8_bytes(rows, cols, cols % 23, true);
    let act_q = crate::quant::quantize(&activation(cols, rows % 89, true));
    let act_deq = crate::quant::dequantize(&act_q);
    let want = reference_f64(&raw, rows, cols, &act_deq);
    if !device_ready() {
        return;
    }
    let mat = Mat::Q8(pack_q8_0(&raw, rows, cols));
    let mut guard = DEVICE.lock().unwrap();
    let dev = guard
        .as_mut()
        .and_then(|x| x.as_mut().ok())
        .expect("CUDA device not initialized");
    dev.set_bf16_for_test(true);
    let out = unsafe { dev.run(&mat, &act_q) }.expect("BF16 GEMV did not run");
    let (worst, row) = worst_rel(&out.iter().map(|&x| x as f64).collect::<Vec<_>>(), &want);
    dev.set_bf16_for_test(false);
    println!("BF16 vs f64: worst relative error {worst:.3e} at row {row}");
    assert!(worst <= 2e-2, "BF16 path error {worst:.3e} at row {row}");
}

/// f16 weight storage halves the bytes but must not change the answer beyond f16
/// quantisation of each weight. Checked against the f64 reference on the positive
/// fixture, where the only error source is that quantisation.
#[test]
fn f16_storage_tracks_the_f64_reference() {
    let (rows, cols) = (512, 1024);
    let raw = q8_bytes(rows, cols, cols % 23, true);
    let act_q = crate::quant::quantize(&activation(cols, rows % 89, true));
    let act_deq = crate::quant::dequantize(&act_q);
    let want = reference_f64(&raw, rows, cols, &act_deq);

    if !device_ready() {
        return;
    }
    let mat = Mat::Q8(pack_q8_0(&raw, rows, cols));
    let f32_out = try_gemv(&mat, &act_q).expect("cuda GEMV did not run");
    let (g32, at32) = worst_rel(
        &f32_out.iter().map(|v| *v as f64).collect::<Vec<_>>(),
        &want,
    );

    let mut guard = DEVICE.lock().unwrap();
    if guard.is_none() {
        *guard = Some(unsafe { init() });
    }
    let dev = guard
        .as_mut()
        .expect("no device slot")
        .as_mut()
        .expect("cuda feature is on but no device initialised");
    dev.set_f16_for_test(true);
    let f16_out = unsafe { dev.run(&mat, &act_q) }.expect("f16 GEMV did not run");
    let (g16, at16) = worst_rel(
        &f16_out.iter().map(|v| *v as f64).collect::<Vec<_>>(),
        &want,
    );
    dev.set_f16_for_test(false);

    println!("vs f64: f32 {g32:.3e} (row {at32}) | f16 {g16:.3e} (row {at16})");
    // f16 holds 11 significand bits, so each weight carries ~5e-4 relative error.
    // The dot product averages it down; the bound is generous enough to catch a
    // wrong call and tight enough to catch a broken conversion.
    assert!(
        g32 <= 1e-6,
        "f32 path should be exact without cancellation, got {g32:.3e}"
    );
    assert!(
        g16 <= 5e-3,
        "f16 path drifted {g16:.3e} from f64 at row {at16}, which is more than f16 storage explains"
    );
}

#[test]
fn both_paths_stay_inside_the_fp32_summation_bound() {
    if !device_ready() {
        return;
    }
    let (rows, cols) = (1024, 1024);
    let raw = q8_bytes(rows, cols, cols % 29, false);
    let act_q = crate::quant::quantize(&activation(cols, rows % 89, false));
    let act_deq = crate::quant::dequantize(&act_q);
    let want = reference_f64(&raw, rows, cols, &act_deq);
    let abs_sum = row_abs_sums(&raw, rows, cols, &act_deq);

    let q8 = Mat::Q8(pack_q8_0(&raw, rows, cols));
    let q8x4 = Mat::Q8x4(crate::packed4::pack_q8_0_x4(&raw, rows, cols));
    let to_f64 = |v: Vec<f32>| v.into_iter().map(|x| x as f64).collect::<Vec<_>>();
    let gpu = to_f64(try_gemv(&q8x4, &act_q).expect("cuda GEMV did not run"));
    let cpu = to_f64(q8.gemv_cpu(&act_q));

    let (mut worst_g, mut worst_c, mut at) = (0f64, 0f64, 0usize);
    for r in 0..rows {
        let lim = error_bound(abs_sum[r], cols);
        let g = (gpu[r] - want[r]).abs() / lim;
        let c = (cpu[r] - want[r]).abs() / lim;
        if g > worst_g {
            worst_g = g;
            at = r;
        }
        worst_c = worst_c.max(c);
        assert!(
            g <= 1.0 && c <= 1.0,
            "row {r}: gpu {g:.3} and cpu {c:.3} of the summation bound \
             (want {}, gpu {}, cpu {}, bound {lim:.3e})",
            want[r],
            gpu[r],
            cpu[r]
        );
    }
    println!(
        "share of the summation bound used: gpu {worst_g:.3} (worst row {at}), cpu {worst_c:.3}"
    );
}

/// `pack_q8_0_x4` refuses a row count that is not a multiple of four, so the four-row
/// layout has no tail to get wrong. Pinned here so a future tail path cannot land
/// without coverage of its own.
#[test]
fn the_four_row_layout_rejects_a_row_remainder() {
    let (rows, cols) = (1023, 1024);
    let raw = q8_bytes(rows, cols, rows % 37, true);
    let caught = std::panic::catch_unwind(|| {
        crate::packed4::pack_q8_0_x4(&raw, rows, cols);
    });
    assert!(
        caught.is_err(),
        "1023 rows must not pack into the four-row layout"
    );
}

#[test]
fn device_info_summary_names_compute_sm_and_versions() {
    let info = DeviceInfo {
        compute_major: 8,
        compute_minor: 6,
        multiprocessors: 40,
        clock_khz: 2_100_000,
        runtime_version: 13000,
        driver_version: 13010,
    };
    assert_eq!(
        info.to_string(),
        "sm_86, 40 SMs, 2100 MHz, CUDA runtime 13000 driver 13010"
    );
}

#[test]
fn generic_host_weight_preserves_rows_for_f32_and_quantized_v2() {
    let rows = 2usize;
    let cols = 256usize;
    let data: Vec<f32> = (0..rows * cols)
        .map(|i| ((i * 17) % 61) as f32 * 0.01 - 0.3)
        .collect();
    let f32_mat = Mat::F32 {
        data: data.clone(),
        rows,
        cols,
    };
    match host_weight_from_rows(&f32_mat, false, false) {
        HostWeight::F32(v) => assert_eq!(v, data),
        _ => panic!("f32 storage expected"),
    }
    match host_weight_from_rows(&f32_mat, true, false) {
        HostWeight::F16(v) => {
            let mut want = Vec::new();
            let mut row16 = Vec::new();
            for r in 0..rows {
                crate::model::f32_to_f16_vec(&data[r * cols..(r + 1) * cols], &mut row16);
                want.extend_from_slice(&row16);
            }
            assert_eq!(v, want);
        }
        _ => panic!("f16 storage expected"),
    }
    match host_weight_from_rows(&f32_mat, false, true) {
        HostWeight::BF16(v) => {
            let want: Vec<u16> = data.iter().map(|&x| crate::model::f32_to_bf16(x)).collect();
            assert_eq!(v, want);
        }
        _ => panic!("bf16 storage expected"),
    }
    let q = Mat::Q4KV2(crate::q4k_v2::pack_f32(&data, rows, cols));
    let h = host_weight_from_rows(&q, true, false);
    match h {
        HostWeight::F16(v) => {
            assert_eq!(v.len(), rows * cols);
            assert!(
                v.iter().any(|&x| x != 0),
                "dequantised f16 weights must not be all zero"
            );
        }
        _ => panic!("f16 storage expected for Q4KV2"),
    }
}
