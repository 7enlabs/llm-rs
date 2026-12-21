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
        let Mat::Q8(p) = m else {
            return Err("CUDA backend currently supports Q8 only".into());
        };
        let (rows, cols) = (p.rows, p.cols);
        if cols == 0
            || rows == 0
            || cols % 32 != 0
            || act.q.len() != cols
            || act.d.len() != cols / 32
        {
            return Err("invalid Q8 GEMV shape".into());
        }
        let key = p.q.as_ptr() as usize;
        if !self.weights.contains_key(&key) {
            let mut w = vec![0f32; rows * cols];
            for r in 0..rows {
                for k in 0..cols {
                    w[r * cols + k] = p.q[r * cols + k] as f32 * p.scales[r * (cols / 32) + k / 32];
                }
            }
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
    if !matches!(m, Mat::Q8(_)) {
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

    /// Q8_0 blocks built from plain values: f16 scale 1.0 for every block, int8 payloads.
    fn q8_matrix(rows: usize, cols: usize) -> Mat {
        let mut raw = Vec::with_capacity(rows * (cols / 32) * 34);
        for r in 0..rows {
            for b in 0..cols / 32 {
                raw.extend_from_slice(&[0x00, 0x3C]);
                for i in 0..32 {
                    raw.push((((r * cols + b * 32 + i) * 7) % 61) as i8 as u8);
                }
            }
        }
        Mat::Q8(pack_q8_0(&raw, rows, cols))
    }

    #[test]
    fn q8_gemv_matches_cpu_when_cuda_is_present() {
        let (rows, cols) = (3, 256);
        let mat = q8_matrix(rows, cols);
        let x: Vec<f32> = (0..cols)
            .map(|i| ((i * 13 % 31) as f32 - 15.0) / 8.0)
            .collect();
        let act = crate::quant::quantize(&x);
        let gpu = try_gemv(&mat, &act).expect("cuda feature is on but the Q8 GEMV did not run");
        let cpu = mat.gemv_cpu(&act);
        for (g, c) in gpu.iter().zip(cpu.iter()) {
            assert!((g - c).abs() <= 2e-5 * (1.0 + c.abs()), "CUDA {g} CPU {c}");
        }
    }
}
