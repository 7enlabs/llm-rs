use crate::model::Mat;
use crate::quant::ActQ8;
use std::collections::HashMap;
use std::ffi::{c_char, c_void};
use std::sync::Mutex;

type Handle = *mut c_void;
type CudaMalloc = unsafe extern "C" fn(*mut *mut c_void, usize) -> i32;
type CudaFree = unsafe extern "C" fn(*mut c_void) -> i32;
type CudaMemcpy = unsafe extern "C" fn(*mut c_void, *const c_void, usize, i32) -> i32;
type CudaVersion = unsafe extern "C" fn(*mut i32) -> i32;
type CudaDeviceCount = unsafe extern "C" fn(*mut i32) -> i32;
type CudaErrorString = unsafe extern "C" fn(i32) -> *const c_char;
type CudaMemGetInfo = unsafe extern "C" fn(*mut usize, *mut usize) -> i32;
type CublasCreate = unsafe extern "C" fn(*mut Handle) -> i32;
type CublasDestroy = unsafe extern "C" fn(Handle) -> i32;
type CublasSgemv = unsafe extern "C" fn(
    Handle,
    i32,
    i32,
    i32,
    *const f32,
    *const f32,
    i32,
    *const f32,
    i32,
    *const f32,
    *mut f32,
    i32,
) -> i32;

unsafe extern "C" {
    fn dlopen(name: *const c_char, flags: i32) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
}

/// Resolved path of a shared object the process has mapped, for diagnostics only.
///
/// Reads `/proc/self/maps` instead of walking the loader link map, so no pointer
/// returned by the loader is dereferenced here.
fn loaded_path(needle: &str) -> String {
    let Ok(maps) = std::fs::read_to_string("/proc/self/maps") else {
        return "unknown".into();
    };
    for line in maps.lines() {
        let Some(path) = line.split_whitespace().last() else {
            continue;
        };
        if path.contains(needle) {
            return path.to_string();
        }
    }
    "not mapped".into()
}

struct Api {
    _runtime: *mut c_void,
    _blas: *mut c_void,
    malloc: CudaMalloc,
    free: CudaFree,
    memcpy: CudaMemcpy,
    create: CublasCreate,
    destroy: CublasDestroy,
    gemv: CublasSgemv,
    set_device: unsafe extern "C" fn(i32) -> i32,
    runtime_version: CudaVersion,
    driver_version: CudaVersion,
    device_count: CudaDeviceCount,
    error_string: CudaErrorString,
    mem_get_info: CudaMemGetInfo,
    handle: Handle,
}
unsafe impl Send for Api {}

struct Device {
    api: Api,
    weights: HashMap<usize, (usize, usize, *mut c_void)>,
    /// Activation staging buffer, reused across calls.
    ///
    /// A decode step is ~49 matvecs per layer times 28 layers, and the measured cost of
    /// `cudaMalloc` + `cudaMemcpy` + `cudaFree` on each of them was the whole reason the
    /// T4 measured 1.00x against the CPU. These two buffers grow to the largest shape seen
    /// and are freed in `Drop`.
    dx: (*mut c_void, usize),
    dy: (*mut c_void, usize),
}
unsafe impl Send for Device {}

impl Drop for Device {
    fn drop(&mut self) {
        unsafe {
            for (_, _, ptr) in self.weights.drain().map(|(_, v)| v) {
                let _ = (self.api.free)(ptr);
            }
            for (ptr, cap) in [self.dx, self.dy] {
                if cap > 0 && !ptr.is_null() {
                    let _ = (self.api.free)(ptr);
                }
            }
            let _ = (self.api.destroy)(self.api.handle);
        }
    }
}

static DEVICE: Mutex<Option<Result<Device, String>>> = Mutex::new(None);

unsafe fn symbol<T: Copy>(h: *mut c_void, name: &'static [u8]) -> Result<T, String> {
    let p = dlsym(h, name.as_ptr() as *const c_char);
    if p.is_null() {
        return Err(format!(
            "missing CUDA symbol {}",
            String::from_utf8_lossy(&name[..name.len() - 1])
        ));
    }
    Ok(std::mem::transmute_copy(&p))
}

unsafe fn init() -> Result<Device, String> {
    let runtime = dlopen(c"libcudart.so".as_ptr(), 2);
    if runtime.is_null() {
        return Err("libcudart.so not found".into());
    }
    let blas = dlopen(c"libcublas.so".as_ptr(), 2);
    if blas.is_null() {
        return Err("libcublas.so not found".into());
    }
    let runtime_path = loaded_path("libcudart.so");
    let blas_path = loaded_path("libcublas.so");
    let mut api = Api {
        _runtime: runtime,
        _blas: blas,
        malloc: symbol(runtime, b"cudaMalloc\0")?,
        free: symbol(runtime, b"cudaFree\0")?,
        memcpy: symbol(runtime, b"cudaMemcpy\0")?,
        create: symbol(blas, b"cublasCreate_v2\0")?,
        destroy: symbol(blas, b"cublasDestroy_v2\0")?,
        gemv: symbol(blas, b"cublasSgemv_v2\0")?,
        set_device: symbol(runtime, b"cudaSetDevice\0")?,
        runtime_version: symbol(runtime, b"cudaRuntimeGetVersion\0")?,
        driver_version: symbol(runtime, b"cudaDriverGetVersion\0")?,
        device_count: symbol(runtime, b"cudaGetDeviceCount\0")?,
        error_string: symbol(runtime, b"cudaGetErrorString\0")?,
        mem_get_info: symbol(runtime, b"cudaMemGetInfo\0")?,
        handle: std::ptr::null_mut(),
    };
    let (mut runtime_ver, mut driver_ver, mut ndev) = (0i32, 0i32, 0i32);
    let rv_rc = (api.runtime_version)(&mut runtime_ver);
    let dv_rc = (api.driver_version)(&mut driver_ver);
    let dc_rc = (api.device_count)(&mut ndev);
    let dev_rc = (api.set_device)(0);
    if dev_rc != 0 {
        let msg = std::ffi::CStr::from_ptr((api.error_string)(dev_rc)).to_string_lossy();
        return Err(format!(
            "cudaSetDevice failed rc={dev_rc} ({msg}); runtime {runtime_ver} rc={rv_rc}, driver {driver_ver} rc={dv_rc}, devices {ndev} rc={dc_rc}; cudart {runtime_path} ({blas_path})"
        ));
    }
    let rc = (api.create)(&mut api.handle);
    if rc != 0 {
        return Err(format!("cublasCreate_v2 failed rc={rc}"));
    }
    Ok(Device {
        api,
        weights: HashMap::new(),
        dx: (std::ptr::null_mut(), 0),
        dy: (std::ptr::null_mut(), 0),
    })
}

impl Device {
    unsafe fn run(&mut self, m: &Mat, act: &ActQ8) -> Result<Vec<f32>, String> {
        // Both Q8 layouts reach the device. The default build repacks Q8_0 into the
        // four-row layout at load, so accepting only `Mat::Q8` meant every matvec fell
        // back to the CPU with the card idle and no error: measured on a T4, `llm-gen`
        // stayed at 0 MiB VRAM until this arm existed. `LLM_RS_NO_REPACK=1` reached the
        // GPU only because it is the one setting that keeps `Mat::Q8`.
        let (rows, cols, key, dequant): (usize, usize, usize, Box<dyn Fn() -> Vec<f32> + '_>) =
            match m {
                Mat::Q8(p) => {
                    let (rows, cols) = (p.rows, p.cols);
                    (
                        rows,
                        cols,
                        p.q.as_ptr() as usize,
                        Box::new(move || {
                            let mut w = vec![0f32; rows * cols];
                            for r in 0..rows {
                                for k in 0..cols {
                                    w[r * cols + k] = p.q[r * cols + k] as f32
                                        * p.scales[r * (cols / 32) + k / 32];
                                }
                            }
                            w
                        }),
                    )
                }
                Mat::Q8x4(p) => {
                    let (rows, cols) = (p.rows, p.cols);
                    (
                        rows,
                        cols,
                        p.q.as_ptr() as usize,
                        Box::new(move || {
                            let mut w = vec![0f32; rows * cols];
                            for r in 0..rows {
                                let row = crate::packed4::row_x4(p, r);
                                w[r * cols..(r + 1) * cols].copy_from_slice(&row);
                            }
                            w
                        }),
                    )
                }
                _ => return Err("CUDA backend supports Q8_0 layouts only".into()),
            };
        if cols == 0
            || rows == 0
            || cols % 32 != 0
            || act.q.len() != cols
            || act.d.len() != cols / 32
        {
            return Err("invalid Q8 GEMV shape".into());
        }
        if !self.weights.contains_key(&key) {
            let w = dequant();
            let mut dw = std::ptr::null_mut();
            if (self.api.malloc)(&mut dw, w.len() * 4) != 0 {
                return Err("cudaMalloc weights failed".into());
            }
            if (self.api.memcpy)(dw, w.as_ptr() as *const c_void, w.len() * 4, 1) != 0 {
                let _ = (self.api.free)(dw);
                return Err("cudaMemcpy weights failed".into());
            }
            self.weights.insert(key, (rows, cols, dw));
        }
        let (wr, wc, dw) = *self.weights.get(&key).ok_or("CUDA weight cache miss")?;
        if wr != rows || wc != cols {
            return Err("CUDA cached weight shape changed".into());
        }
        let mut x = vec![0f32; cols];
        for k in 0..cols {
            x[k] = act.q[k] as f32 * act.d[k / 32];
        }
        let dx = self.slot_activation(cols)?;
        let dy = self.slot_output(rows)?;
        (|| {
            if (self.api.memcpy)(dx, x.as_ptr() as *const c_void, cols * 4, 1) != 0 {
                return Err("cudaMemcpy activation failed".into());
            }
            let alpha = 1.0f32;
            let beta = 0.0f32;
            // The packed Q8 matrix is explicitly dequantized once and cached above. cuBLAS reads
            // its row-major bytes as column-major W^T, then computes op(T) * x.
            if (self.api.gemv)(
                self.api.handle,
                1,
                cols as i32,
                rows as i32,
                &alpha,
                dw as *const f32,
                cols as i32,
                dx as *const f32,
                1,
                &beta,
                dy as *mut f32,
                1,
            ) != 0
            {
                return Err("cublasSgemv_v2 failed".into());
            }
            let mut out = vec![0f32; rows];
            if (self.api.memcpy)(
                out.as_mut_ptr() as *mut c_void,
                dy as *const c_void,
                rows * 4,
                2,
            ) != 0
            {
                return Err("cudaMemcpy output failed".into());
            }
            Ok(out)
        })()
    }

    /// Device scratch for one activation vector, allocated once and kept.
    unsafe fn slot_activation(&mut self, len: usize) -> Result<*mut c_void, String> {
        if self.dx.1 < len {
            if !self.dx.0.is_null() {
                let _ = (self.api.free)(self.dx.0);
            }
            let mut p = std::ptr::null_mut();
            if (self.api.malloc)(&mut p, len * 4) != 0 {
                self.dx = (std::ptr::null_mut(), 0);
                return Err("cudaMalloc activation failed".into());
            }
            self.dx = (p, len);
        }
        Ok(self.dx.0)
    }

    /// Device scratch for one output vector, allocated once and kept.
    unsafe fn slot_output(&mut self, len: usize) -> Result<*mut c_void, String> {
        if self.dy.1 < len {
            if !self.dy.0.is_null() {
                let _ = (self.api.free)(self.dy.0);
            }
            let mut p = std::ptr::null_mut();
            if (self.api.malloc)(&mut p, len * 4) != 0 {
                self.dy = (std::ptr::null_mut(), 0);
                return Err("cudaMalloc output failed".into());
            }
            self.dy = (p, len);
        }
        Ok(self.dy.0)
    }
}

/// Free and total device memory in bytes, as the runtime reports them.
///
/// Issue #413 asks for VRAM and the only defensible answer is the number the driver
/// returns on the card that ran the measurement, not a calculation from tensor sizes.
/// `None` when CUDA is not loaded or the device did not initialise.
pub fn vram_bytes() -> Option<(usize, usize)> {
    let mut guard = DEVICE.lock().ok()?;
    if guard.is_none() {
        let res = unsafe { init() };
        if let Err(e) = &res {
            eprintln!("llm-rs cuda: init failed ({e})");
        }
        *guard = Some(res);
    }
    let device = guard.as_mut()?.as_mut().ok()?;
    let (mut free, mut total) = (0usize, 0usize);
    let rc = unsafe { (device.api.mem_get_info)(&mut free, &mut total) };
    if rc != 0 {
        eprintln!("llm-rs cuda: cudaMemGetInfo failed rc={rc}");
        return None;
    }
    Some((free, total))
}

/// How many Q8 matvecs the device actually executed, and how many attempts returned
/// `None`. Printed by `llm-gen` at exit, because a tok/s number is only a GPU number if
/// this counter is non-zero: a silent fallback looks exactly like a slow GPU otherwise.
static DEVICE_RUNS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static DEVICE_MISSES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// `(executed on the device, handed back to the CPU)` since process start.
pub fn device_runs() -> (usize, usize) {
    (
        DEVICE_RUNS.load(std::sync::atomic::Ordering::Relaxed),
        DEVICE_MISSES.load(std::sync::atomic::Ordering::Relaxed),
    )
}

pub fn try_gemv(m: &Mat, act: &ActQ8) -> Option<Vec<f32>> {
    if !matches!(m, Mat::Q8(_) | Mat::Q8x4(_)) {
        DEVICE_MISSES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        return None;
    }
    let mut guard = DEVICE.lock().ok()?;
    if guard.is_none() {
        let res = unsafe { init() };
        if let Err(e) = &res {
            eprintln!("llm-rs cuda: init failed ({e})");
        }
        *guard = Some(res);
    }
    let device = match guard.as_mut() {
        Some(Ok(d)) => d,
        _ => {
            DEVICE_MISSES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return None;
        }
    };
    match unsafe { device.run(m, act) } {
        Ok(v) => {
            DEVICE_RUNS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Some(v)
        }
        Err(e) => {
            eprintln!("llm-rs cuda: fallback ({e})");
            DEVICE_MISSES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::packed::pack_q8_0;

    /// Whether this machine can run the kernel at all, asked once per test process.
    ///
    /// These tests used to assert `try_gemv(..).expect("cuda feature is on but the GEMV did not
    /// run")`, which is correct on a machine with a card and a failure on a machine without one.
    /// `--features cuda` is a build option, not a promise that a GPU is attached: a laptop, a CI
    /// container, and any box doing a cross-check have the feature on and no device. Failing there
    /// says "your machine is not this one", which is not what a test is for.
    ///
    /// It is deliberately not a `#[ignore]`: with a device present these run, and they fail loudly
    /// if the kernel does not. The skip is the absence of a device, detected rather than assumed.
    fn device_ready() -> bool {
        if unsafe { init() }.is_ok() {
            return true;
        }
        // A GPU runner sets this, so "no device" cannot quietly become "nothing was checked" there:
        // the whole point of running on a card is that these assertions run. Unset, as on every
        // machine without one, the skip is reported and the rest of the suite still has meaning.
        if std::env::var("LLM_RS_REQUIRE_CUDA").ok().as_deref() == Some("1") {
            panic!(
                "LLM_RS_REQUIRE_CUDA=1 but no usable CUDA device initialised, so the GEMV parity \
                 tests cannot run: this machine is supposed to have a card"
            );
        }
        eprintln!(
            "cuda: no usable device on this machine, so the GEMV parity tests are skipped; \
             the kernel is unverified here, not proven wrong"
        );
        false
    }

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
                let d = crate::dequant::f16_to_f32(u16::from_le_bytes([bytes[off], bytes[off + 1]]))
                    as f64;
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
                let d = crate::dequant::f16_to_f32(u16::from_le_bytes([bytes[off], bytes[off + 1]]))
                    as f64;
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
}
