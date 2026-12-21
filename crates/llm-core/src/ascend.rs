//! Ascend (CANN) Q8 decode mat-vec through `aclnnGemm`, loaded with `dlopen`.
//!
//! This is the #414 counterpart of [`crate::cuda`]. It is written now and **untested on
//! hardware**: there is no Ascend NPU in the lab, so the numbers that issue #414 asks for
//! (tok/s, VRAM, parity against the ACLNN reference) are still missing. What this module
//! does prove is that the code path compiles, resolves its symbols lazily, and cannot
//! break a CPU or CUDA build: the feature is off by default, everything goes through
//! `dlopen`, and a missing library returns `None` so the caller keeps the CPU kernel.
//!
//! ## Shape of the call
//!
//! `aclnnGemm` computes `out = alpha * (A @ B) + beta * C`. A decode step is one row of
//! activations against a `[rows, cols]` weight, so `A` is `[1, cols]`, `B` is the weight
//! with `transB = 1` (giving `[cols, rows]`), and `C` is a zeros tensor of `[1, rows]`
//! with `beta = 0`. The signature is the CANN 8.0 one:
//!
//! ```text
//! aclnnStatus aclnnGemmGetWorkspaceSize(const aclTensor *A, const aclTensor *B,
//!     const aclTensor *C, float alpha, float beta, int64_t transA, int64_t transB,
//!     aclTensor *out, int8_t cubeMathType, uint64_t *workspaceSize,
//!     aclOpExecutor **executor);
//! aclnnStatus aclnnGemm(void *workspace, uint64_t workspaceSize,
//!     aclOpExecutor *executor, aclrtStream stream);
//! ```

use crate::model::Mat;
use crate::quant::ActQ8;
use std::collections::HashMap;
use std::ffi::{c_char, c_void};
use std::sync::Mutex;

type Handle = *mut c_void;

type AclInit = unsafe extern "C" fn(*const c_char) -> i32;
type AclrtSetDevice = unsafe extern "C" fn(i32) -> i32;
type AclrtCreateStream = unsafe extern "C" fn(*mut Handle) -> i32;
type AclrtSynchronizeStream = unsafe extern "C" fn(Handle) -> i32;
type AclrtDestroyStream = unsafe extern "C" fn(Handle) -> i32;
type AclrtMalloc = unsafe extern "C" fn(*mut *mut c_void, usize, i32) -> i32;
type AclrtFree = unsafe extern "C" fn(*mut c_void) -> i32;
type AclrtMemcpy = unsafe extern "C" fn(*mut c_void, usize, *const c_void, usize, i32) -> i32;
type AclrtGetSocName = unsafe extern "C" fn() -> *const c_char;

type AclCreateTensor = unsafe extern "C" fn(
    *const i64,
    u64,
    i32,
    *const i64,
    i64,
    i32,
    *const i64,
    u64,
    *mut c_void,
) -> *mut c_void;
type AclDestroyTensor = unsafe extern "C" fn(*mut c_void) -> i32;

type AclnnGemmGetWorkspaceSize = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *const c_void,
    f32,
    f32,
    i64,
    i64,
    *mut c_void,
    i8,
    *mut u64,
    *mut *mut c_void,
) -> i32;
type AclnnGemm = unsafe extern "C" fn(*mut c_void, u64, *mut c_void, Handle) -> i32;

unsafe extern "C" {
    fn dlopen(name: *const c_char, flags: i32) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
}

/// `aclDataType::ACL_FLOAT`.
const ACL_FLOAT: i32 = 0;
/// `aclFormat::ACL_FORMAT_ND`.
const ACL_FORMAT_ND: i32 = 2;
/// `aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE`.
const HOST_TO_DEVICE: i32 = 1;
/// `aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST`.
const DEVICE_TO_HOST: i32 = 2;
/// `aclrtMemMallocPolicy::ACL_MEM_MALLOC_HUGE_FIRST`.
const MEM_HUGE_FIRST: i32 = 0;
/// `CubeMathType::KEEP_DTYPE`, which keeps the F32 operands in F32 rather than downcasting.
const KEEP_DTYPE: i8 = 0;

/// Libraries that may carry the runtime and the aclnn operator API, in the order CANN
/// installations tend to use. `libopapi.so` is where the aclnn entry points live on
/// CANN 7 and later; the others are kept so an older layout still resolves.
const RUNTIME_LIBS: &[&[u8]] = &[b"libascendcl.so\0", b"libacl.so\0"];
const OPAPI_LIBS: &[&[u8]] = &[b"libopapi.so\0", b"libaclnn_ops_nn.so\0"];

struct Api {
    _runtime: *mut c_void,
    _opapi: *mut c_void,
    init: AclInit,
    set_device: AclrtSetDevice,
    create_stream: AclrtCreateStream,
    sync_stream: AclrtSynchronizeStream,
    destroy_stream: AclrtDestroyStream,
    malloc: AclrtMalloc,
    free: AclrtFree,
    memcpy: AclrtMemcpy,
    soc_name: Option<AclrtGetSocName>,
    create_tensor: AclCreateTensor,
    destroy_tensor: AclDestroyTensor,
    gemm_size: AclnnGemmGetWorkspaceSize,
    gemm: AclnnGemm,
    stream: Handle,
}

unsafe impl Send for Api {}

struct Device {
    api: Api,
    /// Keyed by the packed weight pointer, because the model owns its `Mat` for the life of
    /// the process and the pointer is stable. Same scheme as the CUDA cache.
    weights: HashMap<usize, (usize, usize, *mut c_void)>,
}

unsafe impl Send for Device {}

impl Drop for Device {
    fn drop(&mut self) {
        unsafe {
            for (_, (_, _, ptr)) in self.weights.drain() {
                let _ = (self.api.free)(ptr);
            }
            let _ = (self.api.destroy_stream)(self.api.stream);
        }
    }
}

static DEVICE: Mutex<Option<Result<Device, String>>> = Mutex::new(None);

unsafe fn try_dlopen(names: &[&[u8]]) -> Option<*mut c_void> {
    for name in names {
        let h = dlopen(name.as_ptr() as *const c_char, 2);
        if !h.is_null() {
            return Some(h);
        }
    }
    None
}

unsafe fn symbol<T: Copy>(h: *mut c_void, name: &'static [u8]) -> Result<T, String> {
    let p = dlsym(h, name.as_ptr() as *const c_char);
    if p.is_null() {
        return Err(format!(
            "missing ACL symbol {}",
            String::from_utf8_lossy(&name[..name.len() - 1])
        ));
    }
    Ok(std::mem::transmute_copy(&p))
}

/// Path of a mapped library, from `/proc/self/maps`. Diagnostics only, and the same helper
/// the CUDA backend uses so the two failure lines read alike.
fn mapped_path(needle: &str) -> String {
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

unsafe fn init() -> Result<Device, String> {
    let runtime = try_dlopen(RUNTIME_LIBS).ok_or("no libascendcl.so found")?;
    let opapi = try_dlopen(OPAPI_LIBS).ok_or("no libopapi.so found")?;

    let mut api = Api {
        _runtime: runtime,
        _opapi: opapi,
        init: symbol(runtime, b"aclInit\0")?,
        set_device: symbol(runtime, b"aclrtSetDevice\0")?,
        create_stream: symbol(runtime, b"aclrtCreateStream\0")?,
        sync_stream: symbol(runtime, b"aclrtSynchronizeStream\0")?,
        destroy_stream: symbol(runtime, b"aclrtDestroyStream\0")?,
        malloc: symbol(runtime, b"aclrtMalloc\0")?,
        free: symbol(runtime, b"aclrtFree\0")?,
        memcpy: symbol(runtime, b"aclrtMemcpy\0")?,
        soc_name: symbol(runtime, b"aclrtGetSocName\0").ok(),
        create_tensor: symbol(runtime, b"aclCreateTensor\0")?,
        destroy_tensor: symbol(runtime, b"aclDestroyTensor\0")?,
        gemm_size: symbol(opapi, b"aclnnGemmGetWorkspaceSize\0")?,
        gemm: symbol(opapi, b"aclnnGemm\0")?,
        stream: std::ptr::null_mut(),
    };

    let init_rc = (api.init)(std::ptr::null());
    if init_rc != 0 {
        return Err(format!("aclInit failed rc={init_rc}"));
    }
    let dev_rc = (api.set_device)(0);
    if dev_rc != 0 {
        return Err(format!(
            "aclrtSetDevice failed rc={dev_rc}; acl {} ({})",
            mapped_path("libascendcl.so"),
            mapped_path("libopapi.so")
        ));
    }
    let stream_rc = (api.create_stream)(&mut api.stream);
    if stream_rc != 0 {
        return Err(format!("aclrtCreateStream failed rc={stream_rc}"));
    }
    Ok(Device {
        api,
        weights: HashMap::new(),
    })
}

impl Device {
    /// Build an `aclTensor` over device memory. The dims and strides arrays must outlive the
    /// call, so callers keep them in locals.
    unsafe fn tensor(api: &Api, dims: &mut [i64], ptr: *mut c_void) -> *mut c_void {
        let n = dims.len() as u64;
        let mut strides = vec![1i64; dims.len()];
        for i in (0..dims.len().saturating_sub(1)).rev() {
            strides[i] = strides[i + 1] * dims[i + 1];
        }
        (api.create_tensor)(
            dims.as_ptr(),
            n,
            ACL_FLOAT,
            strides.as_ptr(),
            0,
            ACL_FORMAT_ND,
            dims.as_ptr(),
            n,
            ptr,
        )
    }

    unsafe fn run(&mut self, m: &Mat, act: &ActQ8) -> Result<Vec<f32>, String> {
        let Mat::Q8(p) = m else {
            return Err("Ascend backend currently supports Q8 only".into());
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
            if (self.api.malloc)(&mut dw, w.len() * 4, MEM_HUGE_FIRST) != 0 {
                return Err("aclrtMalloc weights failed".into());
            }
            if (self.api.memcpy)(
                dw,
                w.len() * 4,
                w.as_ptr() as *const c_void,
                w.len() * 4,
                HOST_TO_DEVICE,
            ) != 0
            {
                let _ = (self.api.free)(dw);
                return Err("aclrtMemcpy weights failed".into());
            }
            self.weights.insert(key, (rows, cols, dw));
        }
        let (wr, wc, dw) = *self.weights.get(&key).ok_or("Ascend weight cache miss")?;
        if wr != rows || wc != cols {
            return Err("Ascend cached weight shape changed".into());
        }

        let mut x = vec![0f32; cols];
        for k in 0..cols {
            x[k] = act.q[k] as f32 * act.d[k / 32];
        }
        let zeros = vec![0f32; rows];

        let mut dx = std::ptr::null_mut();
        let mut dy = std::ptr::null_mut();
        let mut dc = std::ptr::null_mut();
        if (self.api.malloc)(&mut dx, cols * 4, MEM_HUGE_FIRST) != 0 {
            return Err("aclrtMalloc activation failed".into());
        }
        if (self.api.malloc)(&mut dy, rows * 4, MEM_HUGE_FIRST) != 0 {
            let _ = (self.api.free)(dx);
            return Err("aclrtMalloc output failed".into());
        }
        if (self.api.malloc)(&mut dc, rows * 4, MEM_HUGE_FIRST) != 0 {
            let _ = (self.api.free)(dx);
            let _ = (self.api.free)(dy);
            return Err("aclrtMalloc addend failed".into());
        }

        let out = (|| {
            if (self.api.memcpy)(
                dx,
                cols * 4,
                x.as_ptr() as *const c_void,
                cols * 4,
                HOST_TO_DEVICE,
            ) != 0
            {
                return Err("aclrtMemcpy activation failed".into());
            }
            if (self.api.memcpy)(
                dc,
                rows * 4,
                zeros.as_ptr() as *const c_void,
                rows * 4,
                HOST_TO_DEVICE,
            ) != 0
            {
                return Err("aclrtMemcpy addend failed".into());
            }

            // A is [1, cols], B is [rows, cols] with transB = 1, C and out are [1, rows].
            let mut a_dims = [1i64, cols as i64];
            let mut b_dims = [rows as i64, cols as i64];
            let mut c_dims = [1i64, rows as i64];
            let mut o_dims = [1i64, rows as i64];
            let ta = Self::tensor(&self.api, &mut a_dims, dx);
            let tb = Self::tensor(&self.api, &mut b_dims, dw);
            let tc = Self::tensor(&self.api, &mut c_dims, dc);
            let to = Self::tensor(&self.api, &mut o_dims, dy);
            if ta.is_null() || tb.is_null() || tc.is_null() || to.is_null() {
                for t in [ta, tb, tc, to] {
                    if !t.is_null() {
                        let _ = (self.api.destroy_tensor)(t);
                    }
                }
                return Err("aclCreateTensor failed".into());
            }

            let mut workspace_size = 0u64;
            let mut executor: *mut c_void = std::ptr::null_mut();
            let rc = (self.api.gemm_size)(
                ta,
                tb,
                tc,
                1.0,
                0.0,
                0,
                1,
                to,
                KEEP_DTYPE,
                &mut workspace_size,
                &mut executor,
            );
            if rc != 0 {
                for t in [ta, tb, tc, to] {
                    let _ = (self.api.destroy_tensor)(t);
                }
                return Err(format!("aclnnGemmGetWorkspaceSize failed rc={rc}"));
            }

            let mut workspace = std::ptr::null_mut();
            if workspace_size > 0
                && (self.api.malloc)(&mut workspace, workspace_size as usize, MEM_HUGE_FIRST) != 0
            {
                for t in [ta, tb, tc, to] {
                    let _ = (self.api.destroy_tensor)(t);
                }
                return Err("aclrtMalloc workspace failed".into());
            }

            let exec_rc = (self.api.gemm)(workspace, workspace_size, executor, self.api.stream);
            let sync_rc = (self.api.sync_stream)(self.api.stream);
            if !workspace.is_null() {
                let _ = (self.api.free)(workspace);
            }
            for t in [ta, tb, tc, to] {
                let _ = (self.api.destroy_tensor)(t);
            }
            if exec_rc != 0 {
                return Err(format!("aclnnGemm failed rc={exec_rc}"));
            }
            if sync_rc != 0 {
                return Err(format!("aclrtSynchronizeStream failed rc={sync_rc}"));
            }

            let mut out = vec![0f32; rows];
            if (self.api.memcpy)(
                out.as_mut_ptr() as *mut c_void,
                rows * 4,
                dy as *const c_void,
                rows * 4,
                DEVICE_TO_HOST,
            ) != 0
            {
                return Err("aclrtMemcpy output failed".into());
            }
            Ok(out)
        })();

        let _ = (self.api.free)(dx);
        let _ = (self.api.free)(dy);
        let _ = (self.api.free)(dc);
        out
    }
}

/// One Q8 decode mat-vec on the NPU, or `None` when the layout, the libraries or the
/// device are not there. `None` is the normal answer on a machine without an Ascend NPU.
pub fn try_gemv(m: &Mat, act: &ActQ8) -> Option<Vec<f32>> {
    if !matches!(m, Mat::Q8(_)) {
        return None;
    }
    let mut guard = DEVICE.lock().ok()?;
    if guard.is_none() {
        let res = unsafe { init() };
        if let Err(e) = &res {
            eprintln!("llm-rs ascend: init failed ({e})");
        }
        *guard = Some(res);
    }
    let device = guard.as_mut()?.as_mut().ok()?;
    match unsafe { device.run(m, act) } {
        Ok(v) => Some(v),
        Err(e) => {
            eprintln!("llm-rs ascend: fallback ({e})");
            None
        }
    }
}

/// SoC name the runtime reports, or `None` when the runtime is not loaded. This is what the
/// #414 report needs first: it says which chip the numbers came from.
pub fn soc_name() -> Option<String> {
    let mut guard = DEVICE.lock().ok()?;
    if guard.is_none() {
        *guard = Some(unsafe { init() });
    }
    let device = guard.as_mut()?.as_mut().ok()?;
    let f = device.api.soc_name?;
    let p = unsafe { f() };
    if p.is_null() {
        return None;
    }
    Some(
        unsafe { std::ffi::CStr::from_ptr(p) }
            .to_string_lossy()
            .into_owned(),
    )
}
