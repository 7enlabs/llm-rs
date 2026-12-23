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
/// FP16 storage, FP32 accumulate: `cublasGemmEx` with `CUDA_R_16F` operands and
/// `CUBLAS_COMPUTE_32F`. Halves both the resident weight bytes and the bytes moved per
/// matvec, which is the limit a decode step hits on a small model.
const CUBLAS_GEMM_DEFAULT: i32 = -1;

type CublasGemmEx = unsafe extern "C" fn(
    Handle,
    i32,           // opA
    i32,           // opB
    i32,           // m
    i32,           // n
    i32,           // k
    *const c_void, // alpha
    *const c_void, // A
    i32,           // Atype
    i32,           // lda
    *const c_void, // B
    i32,           // Btype
    i32,           // ldb
    *const c_void, // beta
    *mut c_void,   // C
    i32,           // Ctype
    i32,           // ldc
    i32,           // computeType
    i32,           // algo  <- present in the real signature; omitting it shifts every
                   // argument after ldc and cuBLAS reports computeType as illegal.
) -> i32;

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
    gemm_ex: CublasGemmEx,
    set_device: unsafe extern "C" fn(i32) -> i32,
    runtime_version: CudaVersion,
    driver_version: CudaVersion,
    device_count: CudaDeviceCount,
    error_string: CudaErrorString,
    mem_get_info: CudaMemGetInfo,
    handle: Handle,
}
unsafe impl Send for Api {}

/// A dequantised weight on the host, in the format that is about to be uploaded.
/// One enum rather than a Vec<f32> plus a conversion step, so a f16 upload never
/// materialises the f32 copy at all.
enum HostWeight {
    F32(Vec<f32>),
    F16(Vec<u16>),
    BF16(Vec<u16>),
}

struct Device {
    api: Api,
    weights: HashMap<usize, (usize, usize, *mut c_void)>,
    /// Store weights as f16 and call `cublasGemmEx`. Off by default so the f32 path
    /// stays the reference; `LLM_RS_CUDA_F16=1` turns it on.
    f16: bool,
    bf16: bool,
    /// Activation staging buffer, reused across calls.
    ///
    /// A decode step is ~49 matvecs per layer times 28 layers, and the measured cost of
    /// `cudaMalloc` + `cudaMemcpy` + `cudaFree` on each of them was the whole reason the
    /// T4 measured 1.00x against the CPU. These two buffers grow to the largest shape seen
    /// and are freed in `Drop`.
    dx: (*mut c_void, usize),
    dy: (*mut c_void, usize),
    /// f16 activation staging, used when `f16` is on.
    dh: (*mut c_void, usize),
}
unsafe impl Send for Device {}

impl Drop for Device {
    fn drop(&mut self) {
        unsafe {
            for (_, _, ptr) in self.weights.drain().map(|(_, v)| v) {
                let _ = (self.api.free)(ptr);
            }
            for (ptr, cap) in [self.dx, self.dy, self.dh] {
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
        gemm_ex: symbol(blas, b"cublasGemmEx\0")?,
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
        f16: crate::config::get().cuda_f16,
        bf16: crate::config::get().cuda_bf16 && !crate::config::get().cuda_f16,
        dx: (std::ptr::null_mut(), 0),
        dy: (std::ptr::null_mut(), 0),
        dh: (std::ptr::null_mut(), 0),
    })
}

impl Device {
    /// Dequantise a weight and leave it on the device, once per host matrix.
    ///
    /// Keyed by the quantised host pointer, which is stable for the life of the model, so a
    /// decode step's ~258 matvecs pay for one upload per matrix and nothing after that. The
    /// dequant target is the format about to be uploaded: building an f32 copy and converting
    /// it afterwards costs a second full pass over every weight (measured on a T4: 7.26 s
    /// against 2.52 s of prefill).
    unsafe fn weight(&mut self, m: &Mat) -> Result<(usize, usize, *mut c_void), String> {
        let want_f16 = self.f16;
        let want_bf16 = self.bf16;
        let (rows, cols, key, dequant): (usize, usize, usize, Box<dyn Fn() -> HostWeight + '_>) =
            match m {
                Mat::Q8(p) => {
                    let (rows, cols) = (p.rows, p.cols);
                    (
                        rows,
                        cols,
                        p.q.as_ptr() as usize,
                        Box::new(move || {
                            let bpr = cols / 32;
                            if want_f16 {
                                // The per-value `f32_to_f16` this replaced cost 159 million
                                // scalar conversions on a 0.6B model and made the f16 load 5.6 s
                                // against 2.0 s for f32. Dequantise one row into f32, then let the
                                // vector path convert eight at a time: measured on a T4 the load
                                // drops to the f32 figure and decode gets faster, not slower.
                                let mut h = Vec::with_capacity(rows * cols);
                                let mut row = vec![0f32; cols];
                                let mut hrow: Vec<u16> = Vec::with_capacity(cols);
                                for r in 0..rows {
                                    for b in 0..bpr {
                                        let sc = p.scales[r * bpr + b];
                                        for k in b * 32..b * 32 + 32 {
                                            row[k] = p.q[r * cols + k] as f32 * sc;
                                        }
                                    }
                                    crate::model::f32_to_f16_vec(&row, &mut hrow);
                                    h.extend_from_slice(&hrow);
                                }
                                HostWeight::F16(h)
                            } else if want_bf16 {
                                let mut h = Vec::with_capacity(rows * cols);
                                for r in 0..rows {
                                    for k in 0..cols {
                                        h.push(crate::model::f32_to_bf16(
                                            p.q[r * cols + k] as f32 * p.scales[r * bpr + k / 32],
                                        ));
                                    }
                                }
                                HostWeight::BF16(h)
                            } else {
                                let mut w = vec![0f32; rows * cols];
                                for r in 0..rows {
                                    for k in 0..cols {
                                        w[r * cols + k] =
                                            p.q[r * cols + k] as f32 * p.scales[r * bpr + k / 32];
                                    }
                                }
                                HostWeight::F32(w)
                            }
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
                            if want_f16 {
                                let mut h = Vec::with_capacity(rows * cols);
                                let mut hrow: Vec<u16> = Vec::with_capacity(cols);
                                for r in 0..rows {
                                    crate::model::f32_to_f16_vec(
                                        &crate::packed4::row_x4(p, r),
                                        &mut hrow,
                                    );
                                    h.extend_from_slice(&hrow);
                                }
                                HostWeight::F16(h)
                            } else if want_bf16 {
                                let mut h = Vec::with_capacity(rows * cols);
                                for r in 0..rows {
                                    h.extend(
                                        crate::packed4::row_x4(p, r)
                                            .iter()
                                            .map(|&x| crate::model::f32_to_bf16(x)),
                                    );
                                }
                                HostWeight::BF16(h)
                            } else {
                                let mut w = vec![0f32; rows * cols];
                                for r in 0..rows {
                                    let row = crate::packed4::row_x4(p, r);
                                    w[r * cols..(r + 1) * cols].copy_from_slice(&row);
                                }
                                HostWeight::F32(w)
                            }
                        }),
                    )
                }
                _ => return Err("CUDA backend supports Q8_0 layouts only".into()),
            };
        if cols == 0 || rows == 0 || cols % 32 != 0 {
            return Err("invalid Q8 GEMV shape".into());
        }
        if !self.weights.contains_key(&key) {
            let w = dequant();
            let mut dw = std::ptr::null_mut();
            match &w {
                HostWeight::F16(h) => {
                    if (self.api.malloc)(&mut dw, h.len() * 2) != 0 {
                        return Err("cudaMalloc weights failed".into());
                    }
                    if (self.api.memcpy)(dw, h.as_ptr() as *const c_void, h.len() * 2, 1) != 0 {
                        let _ = (self.api.free)(dw);
                        return Err("cudaMemcpy weights failed".into());
                    }
                }
                HostWeight::BF16(h) => {
                    if (self.api.malloc)(&mut dw, h.len() * 2) != 0 {
                        return Err("cudaMalloc weights failed".into());
                    }
                    if (self.api.memcpy)(dw, h.as_ptr() as *const c_void, h.len() * 2, 1) != 0 {
                        let _ = (self.api.free)(dw);
                        return Err("cudaMemcpy weights failed".into());
                    }
                }
                HostWeight::F32(f) => {
                    if (self.api.malloc)(&mut dw, f.len() * 4) != 0 {
                        return Err("cudaMalloc weights failed".into());
                    }
                    if (self.api.memcpy)(dw, f.as_ptr() as *const c_void, f.len() * 4, 1) != 0 {
                        let _ = (self.api.free)(dw);
                        return Err("cudaMemcpy weights failed".into());
                    }
                }
            }
            self.weights.insert(key, (rows, cols, dw));
        }
        let (wr, wc, dw) = *self.weights.get(&key).ok_or("CUDA weight cache miss")?;
        if wr != rows || wc != cols {
            return Err("CUDA cached weight shape changed".into());
        }
        Ok((rows, cols, dw))
    }

    unsafe fn run(&mut self, m: &Mat, act: &ActQ8) -> Result<Vec<f32>, String> {
        // Both Q8 layouts reach the device. The default build repacks Q8_0 into the
        // four-row layout at load, so accepting only `Mat::Q8` meant every matvec fell
        // back to the CPU with the card idle and no error: measured on a T4, `llm-gen`
        // stayed at 0 MiB VRAM until this arm existed. `LLM_RS_NO_REPACK=1` reached the
        // GPU only because it is the one setting that keeps `Mat::Q8`.
        // The weight is dequantised straight into the format that gets uploaded, one pass
        // and one buffer. Building an f32 copy and converting it afterwards costs a second
        // full pass over every weight and doubled prefill on the T4 (7.26 s against 2.52 s).
        let (rows, cols, dw) = self.weight(m)?;
        if act.q.len() != cols || act.d.len() != cols / 32 {
            return Err("invalid Q8 GEMV shape".into());
        }
        let mut x = vec![0f32; cols];
        for k in 0..cols {
            x[k] = act.q[k] as f32 * act.d[k / 32];
        }
        if self.f16 {
            return self.gemv_half(rows, cols, dw, &x, 2);
        }
        if self.bf16 {
            return self.gemv_half(rows, cols, dw, &x, 14);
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

    /// Let a test choose the storage without a process-wide env var, since `init`
    /// reads it once. Only compiled for tests.
    #[cfg(test)]
    pub(crate) fn set_f16_for_test(&mut self, on: bool) {
        self.f16 = on;
        self.bf16 = false;
        self.weights.clear();
    }

    #[cfg(test)]
    pub(crate) fn set_bf16_for_test(&mut self, on: bool) {
        self.bf16 = on;
        self.f16 = false;
        self.weights.clear();
    }

    /// `y = W x` with W stored as f16 or BF16 on the device and FP32 accumulation.
    ///
    /// cuBLAS is column-major. The host uploads W row-major, which is exactly W^T in
    /// column-major terms, so a column-major `C = A * B` with `A = W^T`, `B = x`
    /// (length `cols`, which column-major sees as a cols x 1 matrix) gives the row
    /// vector `y` with `m = rows`, `n = 1`, `k = cols`.
    unsafe fn gemv_half(
        &mut self,
        rows: usize,
        cols: usize,
        dw: *mut c_void,
        x: &[f32],
        dtype: i32,
    ) -> Result<Vec<f32>, String> {
        let hx: Vec<u16> = if dtype == 2 {
            let mut out = Vec::with_capacity(x.len());
            crate::model::f32_to_f16_vec(x, &mut out);
            out
        } else {
            x.iter().map(|&v| crate::model::f32_to_bf16(v)).collect()
        };
        let dx = self.slot_activation_h(cols)?;
        let dy = self.slot_output(rows)?;
        (|| {
            if (self.api.memcpy)(dx, hx.as_ptr() as *const c_void, hx.len() * 2, 1) != 0 {
                return Err("cudaMemcpy activation failed".into());
            }
            let alpha = 1.0f32;
            let beta = 0.0f32;
            // CUDA_R_16F = 2, CUBLAS_COMPUTE_32F = 68, CUBLAS_OP_N = 0
            // Measured on a T4 (cuBLAS 13.1.1.3), a 1024x1024 all-ones weight and an
            // all-ones activation, expecting 1024.0:
            //   transA=N, lda=rows  -> rc=15 NOT_SUPPORTED
            //   transA=T, lda=cols  -> rc=0, 1024.0
            // The host buffer is W row-major, which column-major reads as a cols x rows
            // matrix, so its leading dimension is `cols`, not `rows`. Passing `rows` was
            // the bug in the first attempt, not a missing library mode.
            let rc = (self.api.gemm_ex)(
                self.api.handle,
                1, // CUBLAS_OP_T
                0, // CUBLAS_OP_N
                rows as i32,
                1,
                cols as i32,
                &alpha as *const f32 as *const c_void,
                dw as *const c_void,
                dtype, // CUDA_R_16F or CUDA_R_16BF
                cols as i32,
                dx as *const c_void,
                dtype,
                cols as i32,
                &beta as *const f32 as *const c_void,
                dy,
                0, // CUDA_R_32F: the output buffer is f32, and this version pairs
                // COMPUTE_32F with an f32 C. Declaring C as 16F here returned
                // rc=7 "parameter number 18 had an illegal value" even with the
                // stride fixed.
                rows as i32,
                68, // CUBLAS_COMPUTE_32F
                CUBLAS_GEMM_DEFAULT,
            );
            if rc != 0 {
                return Err(format!("cublasGemmEx failed rc={rc}"));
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

    /// `Y = W X` for several activations in one cuBLAS call, so prefill touches a weight
    /// once instead of once per token.
    ///
    /// `mm_batch_inner` in `model.rs` only takes its batched path for the packed Q4_K and Q6_K
    /// layouts, so a Q8 weight reached `mm1` once per token: each token paid its own activation
    /// upload, its own `cublasGemmEx` with `n = 1` and its own download. On a T4 that made a
    /// five token prompt take 2130 ms against llama.cpp's 30.69 ms, while decode was only 3.2x
    /// behind, which is the shape of a per-call overhead rather than slow arithmetic.
    ///
    /// cuBLAS is column-major and the host buffer is W row-major, which column-major reads as a
    /// cols x rows matrix, so `opA = T` with `lda = cols`. The activations become `B` with
    /// `k = cols`, `n = b` and `ldb = b`; the output is `rows x b` with `ldc = rows`.
    unsafe fn gemm_batch(&mut self, m: &Mat, acts: &[ActQ8]) -> Result<Vec<Vec<f32>>, String> {
        let (rows, cols, dw) = self.weight(m)?;
        let b = acts.len();
        if b < 2 {
            return Err("a batch needs at least two activations".into());
        }
        for a in acts {
            if a.q.len() != cols || a.d.len() != cols / 32 {
                return Err("invalid batched activation shape".into());
            }
        }
        // Column-major k x b: element (k, j) sits at k + j * cols, so the leading dimension is
        // `cols`. Packing it as k * b + j instead puts the stride in the wrong slot and cuBLAS
        // rejects the call with "parameter had an illegal value" before reading a byte.
        let mut xa = vec![0f32; cols * b];
        for (j, a) in acts.iter().enumerate() {
            for k in 0..cols {
                xa[k + j * cols] = a.q[k] as f32 * a.d[k / 32];
            }
        }
        let dy = self.slot_output(rows * b)?;
        // The output stays f32 in both branches: declaring C as CUDA_R_16F returned rc=7
        // "parameter number 18 had an illegal value" in the single-activation path too.
        let (dx, dtype) = if self.f16 || self.bf16 {
            let dtype = if self.f16 { 2 } else { 14 };
            let hx: Vec<u16> = if self.f16 {
                let mut out = Vec::with_capacity(xa.len());
                crate::model::f32_to_f16_vec(&xa, &mut out);
                out
            } else {
                xa.iter().map(|&x| crate::model::f32_to_bf16(x)).collect()
            };
            let dx = self.slot_activation_h(xa.len())?;
            if (self.api.memcpy)(dx, hx.as_ptr() as *const c_void, hx.len() * 2, 1) != 0 {
                return Err("cudaMemcpy batched activation failed".into());
            }
            (dx, dtype)
        } else {
            let dx = self.slot_activation(xa.len())?;
            if (self.api.memcpy)(dx, xa.as_ptr() as *const c_void, xa.len() * 4, 1) != 0 {
                return Err("cudaMemcpy batched activation failed".into());
            }
            (dx, 0) // CUDA_R_32F
        };
        let alpha = 1.0f32;
        let beta = 0.0f32;
        let rc = (self.api.gemm_ex)(
            self.api.handle,
            1, // CUBLAS_OP_T
            0, // CUBLAS_OP_N
            rows as i32,
            b as i32,
            cols as i32,
            &alpha as *const f32 as *const c_void,
            dw as *const c_void,
            dtype,
            cols as i32,
            dx as *const c_void,
            dtype,
            cols as i32,
            &beta as *const f32 as *const c_void,
            dy,
            0, // the output stays f32 in both cases
            rows as i32,
            68, // CUBLAS_COMPUTE_32F
            CUBLAS_GEMM_DEFAULT,
        );
        if rc != 0 {
            return Err(format!("cublasGemmEx batched failed rc={rc}"));
        }
        let mut flat = vec![0f32; rows * b];
        if (self.api.memcpy)(
            flat.as_mut_ptr() as *mut c_void,
            dy as *const c_void,
            flat.len() * 4,
            2,
        ) != 0
        {
            return Err("cudaMemcpy batched output failed".into());
        }
        // C came back column-major with leading dimension `rows`, so element (i, j) sits at
        // i + j * rows. Reading it as i * b + j returns a transposed-block scramble that only
        // looks right when b == rows, which is why the parity test caught it and a decode
        // spot check would not have.
        let mut out = vec![vec![0f32; rows]; b];
        for i in 0..rows {
            for j in 0..b {
                out[j][i] = flat[i + j * rows];
            }
        }
        Ok(out)
    }

    /// f16 staging buffer for the activation, same reuse rule as `slot_activation`.
    unsafe fn slot_activation_h(&mut self, len: usize) -> Result<*mut c_void, String> {
        if self.dh.1 < len {
            if !self.dh.0.is_null() {
                let _ = (self.api.free)(self.dh.0);
            }
            let mut p = std::ptr::null_mut();
            if (self.api.malloc)(&mut p, len * 2) != 0 {
                self.dh = (std::ptr::null_mut(), 0);
                return Err("cudaMalloc activation failed".into());
            }
            self.dh = (p, len);
        }
        Ok(self.dh.0)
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

/// A whole prompt chunk through one cuBLAS call per weight. `None` means the caller should
/// fall back to one matvec per activation, which is what every non-CUDA build does.
pub fn try_gemm_batch(m: &Mat, acts: &[ActQ8]) -> Option<Vec<Vec<f32>>> {
    if acts.len() < 2 || !matches!(m, Mat::Q8(_) | Mat::Q8x4(_)) {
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
            DEVICE_MISSES.fetch_add(acts.len(), std::sync::atomic::Ordering::Relaxed);
            return None;
        }
    };
    match unsafe { device.gemm_batch(m, acts) } {
        Ok(v) => {
            DEVICE_RUNS.fetch_add(acts.len(), std::sync::atomic::Ordering::Relaxed);
            Some(v)
        }
        Err(e) => {
            eprintln!("llm-rs cuda: batched fallback ({e})");
            DEVICE_MISSES.fetch_add(acts.len(), std::sync::atomic::Ordering::Relaxed);
            None
        }
    }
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
}

mod warm;
pub use warm::warm_weights;

#[cfg(test)]
mod batched_tests {
    use super::*;

    fn packed(rows: usize, cols: usize) -> Mat {
        let q: Vec<i8> = (0..rows * cols)
            .map(|i| ((i * 37) % 251) as i8 - 125)
            .collect();
        let scales = vec![0.0078125f32; rows * cols / 32];
        Mat::Q8(crate::packed::PackedQ8 {
            q,
            scales,
            rows,
            cols,
        })
    }

    /// A batched gemm is only worth having if it returns what the loop it replaces returns.
    /// Without a device both paths return `None` and there is nothing to compare, which is not
    /// a failure: the CPU build has no batched CUDA path at all.
    #[test]
    fn batched_gemm_matches_one_call_per_activation() {
        let mut compared = 0;
        for (cols, b) in [(64usize, 3usize), (256, 2), (256, 4), (128, 5)] {
            let rows = 32;
            let mat = packed(rows, cols);
            let acts: Vec<ActQ8> = (0..b)
                .map(|j| ActQ8 {
                    q: (0..cols)
                        .map(|k| (((k + j) * 13) % 101) as i8 - 50)
                        .collect(),
                    d: vec![0.00390625f32; cols / 32],
                    ..Default::default()
                })
                .collect();
            let single: Vec<Vec<f32>> = acts.iter().filter_map(|a| try_gemv(&mat, a)).collect();
            let batched = match try_gemm_batch(&mat, &acts) {
                Some(v) => v,
                None => continue,
            };
            assert_eq!(
                single.len(),
                acts.len(),
                "device answered the batch but not one row"
            );
            assert_eq!(batched.len(), acts.len(), "batch lost a row block");
            for (j, (s, bv)) in single.iter().zip(batched.iter()).enumerate() {
                assert_eq!(s.len(), bv.len());
                for (i, (x, y)) in s.iter().zip(bv.iter()).enumerate() {
                    assert!(
                        (x - y).abs() <= 1e-3 * x.abs().max(1.0),
                        "activation {j} row {i}: batched {y} against single {x}"
                    );
                }
            }
            compared += 1;
        }
        if compared == 0 {
            eprintln!("no device in this build: batched parity was not exercised");
        }
    }
}
