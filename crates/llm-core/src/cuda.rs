use crate::model::Mat;
use crate::quant::ActQ8;
use std::collections::HashMap;
use std::ffi::{c_char, c_void};
use std::sync::Mutex;

type Handle = *mut c_void;
type CudaMalloc = unsafe extern "C" fn(*mut *mut c_void, usize) -> i32;
type CudaFree = unsafe extern "C" fn(*mut c_void) -> i32;
type CudaMemcpy = unsafe extern "C" fn(*mut c_void, *const c_void, usize, i32) -> i32;
type CudaMemcpyAsync =
    unsafe extern "C" fn(*mut c_void, *const c_void, usize, i32, *mut c_void) -> i32;
type CudaHostAlloc = unsafe extern "C" fn(*mut *mut c_void, usize, u32) -> i32;
type CudaFreeHost = unsafe extern "C" fn(*mut c_void) -> i32;
type CudaStreamCreate = unsafe extern "C" fn(*mut *mut c_void, u32) -> i32;
type CudaStreamSync = unsafe extern "C" fn(*mut c_void) -> i32;
type CudaStreamDestroy = unsafe extern "C" fn(*mut c_void) -> i32;
type CublasSetStream = unsafe extern "C" fn(Handle, *mut c_void) -> i32;
type CudaVersion = unsafe extern "C" fn(*mut i32) -> i32;
type CudaDeviceCount = unsafe extern "C" fn(*mut i32) -> i32;
type CudaErrorString = unsafe extern "C" fn(i32) -> *const c_char;
type CudaMemGetInfo = unsafe extern "C" fn(*mut usize, *mut usize) -> i32;
type CudaDeviceGetAttribute = unsafe extern "C" fn(*mut i32, i32, i32) -> i32;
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
    device_attribute: CudaDeviceGetAttribute,
    memcpy_async: CudaMemcpyAsync,
    host_alloc: CudaHostAlloc,
    free_host: CudaFreeHost,
    stream_create: CudaStreamCreate,
    stream_sync: CudaStreamSync,
    stream_destroy: CudaStreamDestroy,
    set_stream: CublasSetStream,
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
    /// Pinned host staging for the decode path, so copies can run async on `stream`.
    hx_host: (*mut c_void, usize),
    hy_host: (*mut c_void, usize),
    stream: *mut c_void,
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
            for (ptr, cap) in [self.hx_host, self.hy_host] {
                if cap > 0 && !ptr.is_null() {
                    let _ = (self.api.free_host)(ptr);
                }
            }
            if !self.stream.is_null() {
                let _ = (self.api.stream_destroy)(self.stream);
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
        device_attribute: symbol(runtime, b"cudaDeviceGetAttribute\0")?,
        memcpy_async: symbol(runtime, b"cudaMemcpyAsync\0")?,
        host_alloc: symbol(runtime, b"cudaHostAlloc\0")?,
        free_host: symbol(runtime, b"cudaFreeHost\0")?,
        stream_create: symbol(runtime, b"cudaStreamCreate\0")?,
        stream_sync: symbol(runtime, b"cudaStreamSynchronize\0")?,
        stream_destroy: symbol(runtime, b"cudaStreamDestroy\0")?,
        set_stream: symbol(blas, b"cublasSetStream_v2\0")?,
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
    let mut stream = std::ptr::null_mut();
    let src = (api.stream_create)(&mut stream, 0);
    if src != 0 {
        let _ = (api.destroy)(api.handle);
        return Err(format!("cudaStreamCreate failed rc={src}"));
    }
    let ssrc = (api.set_stream)(api.handle, stream);
    if ssrc != 0 {
        let _ = (api.stream_destroy)(stream);
        let _ = (api.destroy)(api.handle);
        return Err(format!("cublasSetStream_v2 failed rc={ssrc}"));
    }
    Ok(Device {
        api,
        weights: HashMap::new(),
        f16: crate::config::get().cuda_f16,
        bf16: crate::config::get().cuda_bf16 && !crate::config::get().cuda_f16,
        dx: (std::ptr::null_mut(), 0),
        dy: (std::ptr::null_mut(), 0),
        dh: (std::ptr::null_mut(), 0),
        hx_host: (std::ptr::null_mut(), 0),
        hy_host: (std::ptr::null_mut(), 0),
        stream,
    })
}

/// Dequantise an in-memory matrix row by row into the storage the CUDA path wants.
/// This is the generic fallback for every layout except Q8/Q8x4; it is separate so
/// host tests can verify row order and dtype without a CUDA device.
fn host_weight_from_rows(m: &Mat, want_f16: bool, want_bf16: bool) -> HostWeight {
    let (rows, cols) = (m.rows(), m.cols());
    if want_f16 {
        let mut h = Vec::with_capacity(rows * cols);
        let mut row16 = Vec::with_capacity(cols);
        for r in 0..rows {
            crate::model::f32_to_f16_vec(&m.row(r), &mut row16);
            h.extend_from_slice(&row16);
        }
        HostWeight::F16(h)
    } else if want_bf16 {
        let mut h = Vec::with_capacity(rows * cols);
        for r in 0..rows {
            h.extend(m.row(r).iter().map(|&x| crate::model::f32_to_bf16(x)));
        }
        HostWeight::BF16(h)
    } else {
        let mut w = Vec::with_capacity(rows * cols);
        for r in 0..rows {
            w.extend_from_slice(&m.row(r));
        }
        HostWeight::F32(w)
    }
}

unsafe fn slot_host(
    api: &Api,
    buf: &mut (*mut c_void, usize),
    bytes: usize,
) -> Result<*mut c_void, String> {
    if buf.1 < bytes {
        if !buf.0.is_null() {
            let _ = (api.free_host)(buf.0);
        }
        let mut p = std::ptr::null_mut();
        if (api.host_alloc)(&mut p, bytes.max(1), 0) != 0 {
            *buf = (std::ptr::null_mut(), 0);
            return Err("cudaHostAlloc failed".into());
        }
        *buf = (p, bytes.max(1));
    }
    Ok(buf.0)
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
                // Any matrix that already lives in host memory can be dequantised a row at a
                // time. `File` is deliberately excluded: its rows are a streaming cache for a
                // mixture of experts, and uploading every row would turn a small resident set
                // into a copy of the whole file in VRAM.
                Mat::File(_) => return Err("CUDA backend skips Mat::File weights".into()),
                _ => {
                    let (rows, cols) = (m.rows(), m.cols());
                    (
                        rows,
                        cols,
                        m as *const Mat as usize,
                        Box::new(move || host_weight_from_rows(m, want_f16, want_bf16)),
                    )
                }
            };
        if cols == 0 || rows == 0 || cols % 32 != 0 {
            return Err("invalid CUDA GEMV shape".into());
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
        let hx = slot_host(&self.api, &mut self.hx_host, cols * 4)?;
        let hy = slot_host(&self.api, &mut self.hy_host, rows * 4)?;
        (|| {
            std::ptr::copy_nonoverlapping(x.as_ptr(), hx as *mut f32, cols);
            if (self.api.memcpy_async)(dx, hx, cols * 4, 1, self.stream) != 0 {
                return Err("cudaMemcpyAsync activation failed".into());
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
            if (self.api.memcpy_async)(hy, dy as *const c_void, rows * 4, 2, self.stream) != 0 {
                return Err("cudaMemcpyAsync output failed".into());
            }
            if (self.api.stream_sync)(self.stream) != 0 {
                return Err("cudaStreamSynchronize failed".into());
            }
            Ok(std::slice::from_raw_parts(hy as *const f32, rows).to_vec())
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
        let host_x = slot_host(&self.api, &mut self.hx_host, hx.len() * 2)?;
        let host_y = slot_host(&self.api, &mut self.hy_host, rows * 4)?;
        (|| {
            std::ptr::copy_nonoverlapping(hx.as_ptr() as *const c_void, host_x, hx.len() * 2);
            if (self.api.memcpy_async)(dx, host_x, hx.len() * 2, 1, self.stream) != 0 {
                return Err("cudaMemcpyAsync activation failed".into());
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
            if (self.api.memcpy_async)(host_y, dy as *const c_void, rows * 4, 2, self.stream) != 0 {
                return Err("cudaMemcpyAsync output failed".into());
            }
            if (self.api.stream_sync)(self.stream) != 0 {
                return Err("cudaStreamSynchronize failed".into());
            }
            Ok(std::slice::from_raw_parts(host_y as *const f32, rows).to_vec())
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
        if (self.api.stream_sync)(self.stream) != 0 {
            return Err("cudaStreamSynchronize failed before batched GEMM".into());
        }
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
        if (self.api.stream_sync)(self.stream) != 0 {
            return Err("cudaStreamSynchronize failed after batched GEMM".into());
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
/// Static device facts used by benchmarks to prove which GPU and which SM count actually ran.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceInfo {
    pub compute_major: i32,
    pub compute_minor: i32,
    pub multiprocessors: i32,
    pub clock_khz: i32,
    pub runtime_version: i32,
    pub driver_version: i32,
}

impl std::fmt::Display for DeviceInfo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "sm_{}{}, {} SMs, {} MHz, CUDA runtime {} driver {}",
            self.compute_major,
            self.compute_minor,
            self.multiprocessors,
            self.clock_khz / 1000,
            self.runtime_version,
            self.driver_version
        )
    }
}

/// Query SM count, compute capability, clock and runtime/driver versions from the driver.
///
/// `None` when no CUDA device initialises. This is a diagnostic only; it does not
/// change dispatch or allocate memory.
pub fn device_info() -> Option<DeviceInfo> {
    let mut guard = DEVICE.lock().ok()?;
    if guard.is_none() {
        let res = unsafe { init() };
        if let Err(e) = &res {
            eprintln!("llm-rs cuda: init failed ({e})");
        }
        *guard = Some(res);
    }
    let device = guard.as_mut()?.as_mut().ok()?;
    let attr = |which: i32| -> Option<i32> {
        let mut value = 0i32;
        let rc = unsafe { (device.api.device_attribute)(&mut value, which, 0) };
        (rc == 0).then_some(value)
    };
    let (mut rv, mut dv) = (0i32, 0i32);
    unsafe {
        let _ = (device.api.runtime_version)(&mut rv);
        let _ = (device.api.driver_version)(&mut dv);
    }
    Some(DeviceInfo {
        compute_major: attr(75)?,
        compute_minor: attr(76)?,
        multiprocessors: attr(16)?,
        clock_khz: attr(13)?,
        runtime_version: rv,
        driver_version: dv,
    })
}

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
    if acts.len() < 2 || matches!(m, Mat::File(_)) {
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
    if matches!(m, Mat::File(_)) {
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
mod tests;

mod warm;
pub use warm::warm_weights;

#[cfg(test)]
mod batched_tests {
    use super::*;

    fn packed(rows: usize, cols: usize) -> Mat {
        let q: Vec<i8> = (0..rows * cols)
            .map(|i| (((i * 37) % 251) as i32 - 125) as i8)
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
