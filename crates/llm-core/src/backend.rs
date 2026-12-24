//! Device boundary for inference kernels.
//!
//! Every matmul currently calls an x86 SIMD kernel directly, so there is no place to put a
//! second implementation. This trait is that place: it names the operations a model step needs,
//! and the CPU implementation forwards to the kernels that already exist.
//!
//! The CPU type is zero sized and the methods are generic, so a caller that knows its backend
//! statically gets the same code it had before this module existed. `Mat::gemv` and
//! `Pool::gemv_mat` keep working unchanged; the trait only adds a named seam.

use crate::model::Mat;
use crate::quant::ActQ8;

/// Memory a backend owns on the caller's behalf.
///
/// Today weights and activations are host `Vec`s handed to kernels as slices, so there is nowhere
/// to put a device allocation. This type is that place: the CPU variant is a plain `Vec<f32>` and
/// costs nothing extra, and a device backend swaps the payload for its own handle without changing
/// a single call site, because every caller only ever asks for `download` or passes it back to the
/// backend that made it.
#[derive(Debug, Clone, PartialEq)]
pub enum Buf {
    /// Resident in host memory, which is what the CPU backend always returns.
    Host(Vec<f32>),
}

impl Buf {
    /// Number of `f32` this buffer holds.
    pub fn len(&self) -> usize {
        match self {
            Buf::Host(v) => v.len(),
        }
    }

    /// True when the buffer holds no values.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The values as host memory.
    ///
    /// On a device backend this is the copy that crosses the bus, which is why callers that only
    /// read once per layer keep using `gemv` instead of downloading weights every token.
    pub fn download(&self) -> &[f32] {
        match self {
            Buf::Host(v) => v,
        }
    }

    /// Mutable host view, for building a buffer before uploading it.
    pub fn host_mut(&mut self) -> &mut [f32] {
        match self {
            Buf::Host(v) => v,
        }
    }
}

/// The operations a model step needs from a device.
///
/// Deliberately narrow: a matrix-vector product, the same product for several activations, the
/// number of rows, and a sync point. Attention and SSM run on the caller for now because they are
/// written against host slices; a device backend that owns those buffers will add its own
/// methods rather than being forced into today's signatures.
/// Head geometry of one attention layer, so the backend never has to look at a `Config`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AttnDims {
    pub n_head: usize,
    pub n_kv: usize,
    pub head_dim: usize,
}

/// The state of one SSM layer for one token, already projected and split.
///
/// The parts are the ones `mamba::Step` carries; the struct exists so the trait does not expose a
/// lifetime-parameterised internal type.
pub struct SsmStep<'a> {
    /// `inner` values: the projected token.
    pub x: &'a [f32],
    /// The step size after its bias, per channel or per head.
    pub dt: &'a [f32],
    /// The decay, same length rule as `dt`.
    pub a: &'a [f32],
    /// `groups * state` values.
    pub b: &'a [f32],
    /// `groups * state` values.
    pub c: &'a [f32],
    /// `ssm_D`, per channel or per head.
    pub d: &'a [f32],
    /// `heads`, so the per-channel/per-head indexing does not have to be guessed from lengths.
    pub heads: usize,
    /// Channels per group.
    pub groups: usize,
    /// State width per channel.
    pub state: usize,
}

pub trait Backend {
    /// Human readable name, used by diagnostics and by `llm-gen --backend`.
    fn name(&self) -> &'static str;
    /// Rows of the weight matrix this backend can serve.
    fn rows(&self, m: &Mat) -> usize;
    /// One matrix-vector product over quantized activations.
    fn gemv(&self, m: &Mat, act: &ActQ8) -> Vec<f32>;
    /// One weight pass for several activations, when the backend can batch them.
    ///
    /// `None` means "no batched kernel for this layout", and the caller must fall back to one
    /// `gemv` per activation. Returning `Some` promises the values equal the per-activation
    /// results bit for bit, which the CPU implementation gets from the shared accumulator order.
    fn gemv_batch(&self, m: &Mat, acts: &[ActQ8]) -> Option<Vec<Vec<f32>>>;
    /// Causal attention over the cached keys and values, without the output projection.
    ///
    /// The caches hold every position up to and including `pos`, laid out `[pos + 1][n_kv][head_dim]`.
    fn attention(
        &self,
        dims: AttnDims,
        q: &[f32],
        k_cache: &[f32],
        v_cache: &[f32],
        pos: usize,
    ) -> Vec<f32>;
    /// One SSM step: advance `state` and write one token's outputs into `y`.
    fn ssm_step(&self, step: &SsmStep<'_>, state: &mut [f32], y: &mut [f32]);
    /// A mat-vec this backend can compute on a device, or `None` to keep the CPU kernel.
    ///
    /// The pool asks this before starting workers, so a device result must not also be
    /// computed on the CPU. A layout with no shader returns `None` and the caller falls back.
    fn device_gemv(&self, _m: &Mat, _act: &ActQ8) -> Option<Vec<f32>> {
        None
    }
    /// Reserve memory of the backend's own choosing, zeroed.
    ///
    /// A device backend returns device memory here; the CPU returns a host `Vec`. The caller never
    /// learns which, and only has to give the buffer back to the same backend.
    fn alloc(&self, len: usize) -> Buf;
    /// Copy host values into backend memory.
    fn upload(&self, src: &[f32]) -> Buf;
    /// Wait for queued device work. A no-op on the CPU.
    fn sync(&self);
}

/// The CPU backend: the kernels in this crate, unchanged.
#[derive(Debug, Clone, Copy, Default)]
pub struct Cpu;

impl Backend for Cpu {
    fn name(&self) -> &'static str {
        "cpu"
    }

    fn rows(&self, m: &Mat) -> usize {
        m.rows()
    }

    fn gemv(&self, m: &Mat, act: &ActQ8) -> Vec<f32> {
        m.gemv_cpu(act)
    }

    fn gemv_batch(&self, m: &Mat, acts: &[ActQ8]) -> Option<Vec<Vec<f32>>> {
        Some(acts.iter().map(|a| m.gemv_cpu(a)).collect())
    }

    fn attention(
        &self,
        dims: AttnDims,
        q: &[f32],
        k_cache: &[f32],
        v_cache: &[f32],
        pos: usize,
    ) -> Vec<f32> {
        crate::nemotron::attention_core(
            dims.n_head,
            dims.n_kv,
            dims.head_dim,
            q,
            k_cache,
            v_cache,
            pos,
        )
    }

    fn ssm_step(&self, s: &SsmStep<'_>, state: &mut [f32], y: &mut [f32]) {
        let cfg = crate::mamba::MambaConfig {
            inner: s.x.len(),
            state: s.state,
            groups: s.groups,
            heads: s.heads,
        };
        let p = crate::mamba::Step {
            x: s.x,
            dt: s.dt,
            a: s.a,
            b: s.b,
            c: s.c,
            d: s.d,
        };
        crate::mamba::step_into(state, &cfg, &p, y)
            .expect("ssm step refused: lengths come from the same config that built the state");
    }

    fn alloc(&self, len: usize) -> Buf {
        Buf::Host(vec![0.0f32; len])
    }

    fn upload(&self, src: &[f32]) -> Buf {
        Buf::Host(src.to_vec())
    }

    fn sync(&self) {}
}

/// Vulkan mat-vec for the layouts with a shader, CPU kernels for everything else.
///
/// The shader result is returned as it comes: decode already checked it against the CPU
/// kernels with the tolerances in `vulkan::tests`, so this backend is a speed choice, not a
/// bit-for-bit replacement. Layouts without a shader (Q6_K, Q5_K, IQ, F32, Raw) and a machine
/// with no Vulkan device both fall through to `Cpu` on the same call.
#[derive(Debug, Clone, Copy, Default)]
pub struct Vulkan;

impl Backend for Vulkan {
    fn name(&self) -> &'static str {
        "vulkan"
    }

    fn rows(&self, m: &Mat) -> usize {
        m.rows()
    }

    fn gemv(&self, m: &Mat, act: &ActQ8) -> Vec<f32> {
        match self.device_gemv(m, act) {
            Some(out) => out,
            None => m.gemv_cpu(act),
        }
    }

    fn gemv_batch(&self, m: &Mat, acts: &[ActQ8]) -> Option<Vec<Vec<f32>>> {
        Some(acts.iter().map(|a| self.gemv(m, a)).collect())
    }

    fn device_gemv(&self, m: &Mat, act: &ActQ8) -> Option<Vec<f32>> {
        crate::vulkan::try_gemv(m, act)
    }

    fn attention(
        &self,
        dims: AttnDims,
        q: &[f32],
        k_cache: &[f32],
        v_cache: &[f32],
        pos: usize,
    ) -> Vec<f32> {
        Cpu.attention(dims, q, k_cache, v_cache, pos)
    }

    fn ssm_step(&self, step: &SsmStep<'_>, state: &mut [f32], y: &mut [f32]) {
        Cpu.ssm_step(step, state, y)
    }

    fn alloc(&self, len: usize) -> Buf {
        Cpu.alloc(len)
    }

    fn upload(&self, src: &[f32]) -> Buf {
        Cpu.upload(src)
    }

    fn sync(&self) {}
}

/// CUDA Q8 decode mat-vec when the `cuda` feature is built in; every other operation and
/// layout falls through to [`Cpu`]. The feature is off by default, so a normal build never
/// loads CUDA libraries.
#[cfg(all(feature = "cuda", unix))]
#[derive(Debug, Clone, Copy, Default)]
pub struct Cuda;

#[cfg(all(feature = "cuda", unix))]
impl Backend for Cuda {
    fn name(&self) -> &'static str {
        "cuda"
    }

    fn rows(&self, m: &Mat) -> usize {
        m.rows()
    }

    fn gemv(&self, m: &Mat, act: &ActQ8) -> Vec<f32> {
        match self.device_gemv(m, act) {
            Some(out) => out,
            None => m.gemv_cpu(act),
        }
    }

    fn gemv_batch(&self, m: &Mat, acts: &[ActQ8]) -> Option<Vec<Vec<f32>>> {
        Some(acts.iter().map(|a| self.gemv(m, a)).collect())
    }

    fn device_gemv(&self, m: &Mat, act: &ActQ8) -> Option<Vec<f32>> {
        crate::cuda::try_gemv(m, act)
    }

    fn attention(
        &self,
        dims: AttnDims,
        q: &[f32],
        k_cache: &[f32],
        v_cache: &[f32],
        pos: usize,
    ) -> Vec<f32> {
        Cpu.attention(dims, q, k_cache, v_cache, pos)
    }

    fn ssm_step(&self, step: &SsmStep<'_>, state: &mut [f32], y: &mut [f32]) {
        Cpu.ssm_step(step, state, y)
    }

    fn alloc(&self, len: usize) -> Buf {
        Cpu.alloc(len)
    }

    fn upload(&self, src: &[f32]) -> Buf {
        Cpu.upload(src)
    }

    fn sync(&self) {}
}

/// The backend this build runs on.
///
/// The only place that reads `LLM_RS_VULKAN` and `LLM_RS_CUDA`: with the switches off (the
/// default) this is [`Cpu`]. Vulkan wins when both are on. A device backend still falls back
/// per operation and per layout.
/// Ascend (CANN / ACLNN) Q8 decode mat-vec when the `ascend` feature is built in. Every
/// other operation and layout falls through to [`Cpu`], like the CUDA backend does.
///
/// **Untested on hardware**: the lab has no Ascend NPU, so this type exists to make the
/// code path compile and to give issue #414 a place to land its numbers. Selecting it on a
/// machine without CANN returns `None` from every device call and the CPU kernel runs, which
/// is what the test below pins.
#[cfg(all(feature = "ascend", unix))]
#[derive(Debug, Clone, Copy, Default)]
pub struct Ascend;

#[cfg(all(feature = "ascend", unix))]
impl Backend for Ascend {
    fn name(&self) -> &'static str {
        "ascend"
    }

    fn rows(&self, m: &Mat) -> usize {
        m.rows()
    }

    fn gemv(&self, m: &Mat, act: &ActQ8) -> Vec<f32> {
        match self.device_gemv(m, act) {
            Some(out) => out,
            None if crate::config::get().require_ascend => {
                panic!("LLM_RS_REQUIRE_ASCEND=1 but Ascend GEMV did not execute")
            }
            None => m.gemv_cpu(act),
        }
    }

    fn gemv_batch(&self, m: &Mat, acts: &[ActQ8]) -> Option<Vec<Vec<f32>>> {
        Some(acts.iter().map(|a| self.gemv(m, a)).collect())
    }

    fn device_gemv(&self, m: &Mat, act: &ActQ8) -> Option<Vec<f32>> {
        crate::ascend::try_gemv(m, act)
    }

    fn attention(
        &self,
        dims: AttnDims,
        q: &[f32],
        k_cache: &[f32],
        v_cache: &[f32],
        pos: usize,
    ) -> Vec<f32> {
        Cpu.attention(dims, q, k_cache, v_cache, pos)
    }

    fn ssm_step(&self, step: &SsmStep<'_>, state: &mut [f32], y: &mut [f32]) {
        Cpu.ssm_step(step, state, y)
    }

    fn alloc(&self, len: usize) -> Buf {
        Cpu.alloc(len)
    }

    fn upload(&self, src: &[f32]) -> Buf {
        Cpu.upload(src)
    }

    fn sync(&self) {}
}

pub fn active() -> &'static dyn Backend {
    if crate::config::get().vulkan {
        return &Vulkan;
    }
    #[cfg(all(feature = "cuda", unix))]
    if crate::config::get().cuda {
        return &Cuda;
    }
    #[cfg(all(feature = "ascend", unix))]
    if crate::config::get().ascend {
        return &Ascend;
    }
    &Cpu
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::packed::pack_q8_0;

    fn weights() -> Mat {
        // Two rows of eight Q8_0 values: 8 is not a multiple of 32, so use 32 columns of packed data.
        let rows = 2usize;
        let cols = 32usize;
        let mut raw = Vec::new();
        for r in 0..rows {
            // f16 scale of 1.0 is 0x3C00, little endian.
            raw.extend_from_slice(&[0x00, 0x3C]);
            for i in 0..cols {
                raw.push(((r * cols + i) % 7) as u8);
            }
        }
        Mat::Q8(pack_q8_0(&raw, rows, cols))
    }

    #[test]
    fn cpu_backend_matches_the_direct_path() {
        let m = weights();
        let x: Vec<f32> = (0..32).map(|i| (i as f32) * 0.03125).collect();
        let act = crate::quant::quantize(&x);
        let direct = m.gemv(&act);
        let through = Cpu.gemv(&m, &act);
        assert_eq!(direct.len(), through.len());
        for (a, b) in direct.iter().zip(through.iter()) {
            assert_eq!(a.to_bits(), b.to_bits(), "backend changed the numbers");
        }
        assert_eq!(Cpu.rows(&m), 2);
        assert_eq!(Cpu.name(), "cpu");
        Cpu.sync();
    }

    #[test]
    fn batched_gemv_equals_one_call_per_activation() {
        let m = weights();
        let mk = |s: f32| {
            let x: Vec<f32> = (0..32).map(|i| (i as f32) * s).collect();
            crate::quant::quantize(&x)
        };
        let acts = vec![mk(0.03125), mk(0.0625)];
        let batched = Cpu.gemv_batch(&m, &acts).expect("cpu batches");
        assert_eq!(batched.len(), 2);
        for (k, act) in acts.iter().enumerate() {
            let one = Cpu.gemv(&m, act);
            for (a, b) in one.iter().zip(batched[k].iter()) {
                assert_eq!(a.to_bits(), b.to_bits());
            }
        }
    }

    #[cfg(all(feature = "ascend", unix))]
    #[test]
    fn ascend_falls_back_to_cpu_bit_exact_without_a_npu() {
        let m = weights();
        let x: Vec<f32> = (0..32).map(|i| (i as f32) * 0.03125).collect();
        let act = crate::quant::quantize(&x);
        let cpu = Cpu.gemv(&m, &act);
        let got = Ascend.gemv(&m, &act);
        assert_eq!(got.len(), cpu.len());
        if crate::ascend::try_gemv(&m, &act).is_none() {
            for (a, b) in got.iter().zip(cpu.iter()) {
                assert_eq!(a.to_bits(), b.to_bits(), "fallback changed the numbers");
            }
        }
        assert_eq!(Ascend.rows(&m), Cpu.rows(&m));
        assert_eq!(Ascend.name(), "ascend");
        Ascend.sync();
    }

    #[test]
    fn active_backend_is_the_cpu_one() {
        assert_eq!(active().name(), "cpu");
    }

    #[test]
    fn vulkan_backend_matches_cpu_with_or_without_a_device() {
        let m = weights();
        let x: Vec<f32> = (0..32).map(|i| (i as f32) * 0.03125).collect();
        let act = crate::quant::quantize(&x);
        let cpu = Cpu.gemv(&m, &act);
        let got = Vulkan.gemv(&m, &act);
        assert_eq!(got.len(), cpu.len());
        if crate::vulkan::try_gemv(&m, &act).is_none() {
            for (a, b) in got.iter().zip(cpu.iter()) {
                assert_eq!(a.to_bits(), b.to_bits(), "fallback changed the numbers");
            }
        } else {
            for (a, b) in got.iter().zip(cpu.iter()) {
                assert!((a - b).abs() <= 1e-3 * (1.0 + b.abs()), "gpu {a} cpu {b}");
            }
        }
        assert_eq!(Vulkan.rows(&m), Cpu.rows(&m));
        assert_eq!(Vulkan.name(), "vulkan");
        Vulkan.sync();
    }

    /// A buffer round trip must preserve every bit, and its values must still feed the kernels.
    /// Without the second half the type is untested plumbing.
    #[test]
    fn buffers_round_trip_and_feed_the_kernels() {
        let src: Vec<f32> = (0..32).map(|i| ((i as f32) * 0.37).sin()).collect();
        let buf = Cpu.upload(&src);
        assert_eq!(buf.len(), src.len());
        for (a, b) in src.iter().zip(buf.download().iter()) {
            assert_eq!(a.to_bits(), b.to_bits(), "upload changed a value");
        }

        let mut zeros = Cpu.alloc(src.len());
        assert_eq!(zeros.len(), src.len());
        assert!(
            zeros.download().iter().all(|v| *v == 0.0),
            "alloc not zeroed"
        );
        zeros.host_mut().copy_from_slice(&src);
        for (a, b) in src.iter().zip(zeros.download().iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }

        // The uploaded values still go through the matmul: the seam must not change the numbers.
        let m = weights();
        let act = crate::quant::quantize(buf.download());
        let direct = m.gemv(&act);
        let through = Cpu.gemv(&m, &act);
        for (a, b) in direct.iter().zip(through.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    /// The backend attention must produce exactly what the pre-seam inline loop produced.
    /// This re-implements the original loop in the test so a future edit to `attention_core`
    /// cannot silently change both sides.
    #[test]
    fn backend_attention_matches_the_inline_reference_loop() {
        let (n_head, n_kv, hd) = (4usize, 2usize, 8usize);
        let pos = 3usize;
        let q: Vec<f32> = (0..n_head * hd)
            .map(|i| ((i as f32) * 0.017).sin())
            .collect();
        let k: Vec<f32> = (0..(pos + 1) * n_kv * hd)
            .map(|i| ((i as f32) * 0.031).cos())
            .collect();
        let v: Vec<f32> = (0..(pos + 1) * n_kv * hd)
            .map(|i| ((i as f32) * 0.011).sin())
            .collect();

        // Reference: the loop exactly as it lived inside `nemotron::attn` before the seam.
        let group = n_head / n_kv;
        let inv = 1.0 / (hd as f32).sqrt();
        let mut want = vec![0.0f32; n_head * hd];
        for h in 0..n_head {
            let kvh = h / group;
            let qh = &q[h * hd..(h + 1) * hd];
            let mut scores = Vec::with_capacity(pos + 1);
            for j in 0..=pos {
                let off = j * n_kv * hd + kvh * hd;
                let kj = &k[off..off + hd];
                let dot: f32 = qh.iter().zip(kj).map(|(a, b)| a * b).sum();
                scores.push(dot * inv);
            }
            let m = scores.iter().cloned().fold(f32::MIN, f32::max);
            let mut sum = 0f32;
            for s in scores.iter_mut() {
                *s = (*s - m).exp();
                sum += *s;
            }
            let out = &mut want[h * hd..(h + 1) * hd];
            for (si, j) in (0..=pos).enumerate() {
                let off = j * n_kv * hd + kvh * hd;
                let vj = &v[off..off + hd];
                let w = scores[si] / sum;
                for d in 0..hd {
                    out[d] += w * vj[d];
                }
            }
        }

        let got = Cpu.attention(
            AttnDims {
                n_head,
                n_kv,
                head_dim: hd,
            },
            &q,
            &k,
            &v,
            pos,
        );
        assert_eq!(got.len(), want.len());
        for (a, b) in want.iter().zip(got.iter()) {
            assert_eq!(a.to_bits(), b.to_bits(), "attention drifted");
        }
    }

    /// The backend SSM step must produce exactly the documented recurrence, computed here
    /// independently of `mamba::step`. Comparing against `mamba::step` would be useless: the
    /// backend forwards to it, so a bad edit would move both sides together.
    #[test]
    fn backend_ssm_step_matches_the_documented_recurrence() {
        let (inner, dim, groups, heads) = (4usize, 4usize, 2usize, 2usize);
        let x = vec![0.5f32, -1.25, 0.75, 2.0];
        // Per head, repeated over its channels (head_dim = inner / heads = 2).
        let dt = vec![0.25f32, 0.5];
        let a = vec![-1.5f32, -0.75];
        let d = vec![0.1f32, -0.2];
        let b = vec![0.1f32, 0.2, -0.3, 0.4, 0.5, -0.6, 0.7, 0.8];
        let c = vec![1.0f32, -0.5, 0.25, 0.125, -1.0, 0.5, -0.25, 0.125];

        let mut state: Vec<f32> = (0..inner * dim).map(|i| (i as f32) * 0.03 - 0.2).collect();

        // Independent reference: the formula in `mamba::step`'s doc comment, spelled out.
        let head_of = |i: usize| i / (inner / heads);
        let group_of = |i: usize| i * groups / inner;
        let mut want_y = vec![0.0f32; inner];
        let mut want_state = state.clone();
        for i in 0..inner {
            let h = head_of(i);
            let g = group_of(i);
            let e = (dt[h] * a[h]).exp();
            let bx = dt[h] * x[i];
            let mut sum = 0f32;
            for s in 0..dim {
                let v = e * want_state[i * dim + s] + bx * b[g * dim + s];
                want_state[i * dim + s] = v;
                sum += c[g * dim + s] * v;
            }
            want_y[i] = sum + d[h] * x[i];
        }

        let mut got_y = vec![0.0f32; inner];
        Cpu.ssm_step(
            &SsmStep {
                x: &x,
                dt: &dt,
                a: &a,
                b: &b,
                c: &c,
                d: &d,
                heads,
                groups,
                state: dim,
            },
            &mut state,
            &mut got_y,
        );

        for (a, b) in want_y.iter().zip(got_y.iter()) {
            assert_eq!(a.to_bits(), b.to_bits(), "ssm output drifted");
        }
        for (a, b) in want_state.iter().zip(state.iter()) {
            assert_eq!(a.to_bits(), b.to_bits(), "ssm state drifted");
        }
    }
}
