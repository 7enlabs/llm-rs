//! Qwen3-style decoder: embeddings, per-layer attention with GQA, SwiGLU FFN,
//! and a tied output projection.
//!
//! Every matmul goes through the packed int8 GEMV, so a decode step reads model
//! weights once and nothing else. Activations are quantized per 32 values, the
//! same shape as the assembly engine this crate is modelled on.

use std::collections::BTreeMap;
use std::collections::HashMap;
use std::io;

use crate::gguf::{Gguf, Value};
use crate::packed::{gemv_fast, pack_q8_0, PackedQ8};
use crate::pool::Pool;
use crate::q4k::{gemv_q4k, pack_q4_k, PackedQ4K};
use crate::q4k_v2::PackedQ4KV2;
use crate::q6k::{gemv_q6k, pack_q6_k, PackedQ6K};
use crate::q6k_v2::PackedQ6KV2;
use crate::quant::{quantize, ActQ8};

/// llama.cpp's rope table (`llama_model_rope_type`): the Llama family rotates consecutive pairs
/// `(2i, 2i + 1)`, the Qwen family rotates pairs offset by `n_rot / 2`. Mistral sits with Llama in
/// that table, but no Mistral file has been measured against a reference here, so it is not in
/// [`supported_arch`] and does not reach this choice.
pub fn rope_is_interleaved(arch: &str) -> bool {
    matches!(arch, "llama" | "mistral")
}

/// Architectures this engine has run against a reference implementation.
///
/// A file from any other architecture would be a guess at the rope layout and at which tensors are
/// optional, and a wrong guess produces fluent text that is simply not the model. Refuse it by name
/// instead; adding one entry is a one line change once it has been measured.
pub fn supported_arch(arch: &str) -> bool {
    matches!(
        arch,
        "qwen3"
            | "qwen2"
            | "llama"
            | "mistral"
            | "phi2"
            | "gemma2"
            | "gemma"
            | "deepseek2"
            | "stablelm"
    )
}

#[derive(Debug, Clone)]
pub struct Config {
    pub n_layer: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    /// Width of one value head, from `attention.value_length`.
    ///
    /// Equal to `head_dim` for every file this engine supported before, and a field of its own because a gguf may
    /// give V a different width. **The caches are still sized from `head_dim` for both**: `KvCache` carries one
    /// `kv_dim` and `attention` reads K and V at the same stride, so a file where the two widths differ is still
    /// read wrongly. This field exists so the number is not lost and so the change that separates the caches has
    /// somewhere to read it from, and it is asserted against `head_dim` at load time until that change lands.
    pub v_dim: usize,
    pub n_embd: usize,
    pub n_ffn: usize,
    pub eps: f32,
    pub rope_base: f32,
    /// A Llama GGUF is converted with q and k permuted so the rotation pairs adjacent values;
    /// the half split layout is what Qwen and GPT-NeoX files carry. Both rotate by the same angle
    /// per pair, only the pairing differs, so a wrong choice matches at position 0 and diverges
    /// from position 1 on.
    pub rope_interleaved: bool,
    pub vocab: usize,
    pub ctx: usize,
    /// Positions older than `pos + 1 - sliding_window` are masked out of attention. Zero means no window.
    /// Mistral 7B v0.1 and v0.2 set 4096 on every layer; a model built from a checkpoint with this field set
    /// and not applied attends further back than it was trained to, and nothing about the shapes says so.
    pub sliding_window: usize,
    /// Per layer: does this layer use the window? Empty means every layer does, which is the v0.1/v0.2 and
    /// tiny-checkpoint case. A model that alternates says which layers where, because the parity rule is not
    /// the field's meaning: `MinistralConfig` fills `layer_types` uniformly when a window is set.
    pub windowed: Vec<bool>,
}

/// The parts of a Phi-2 block that the Llama block does not have: a bias on every normalisation
/// and on every projection, and a sequential FFN that reads the same normalised tensor the
/// attention saw. Kept beside [`Layer`] rather than inside it so the Llama/Qwen path keeps its
/// shape and its tests.
#[derive(Debug)]
pub struct Phi2Layer {
    pub attn_norm_b: Vec<f32>,
    /// StableLM-3B normalises before its FFN; the 12B drops this tensor and runs the FFN on the
    /// attention input instead (parallel residual). The file decides, not the architecture name.
    pub ffn_norm: Option<(Vec<f32>, Vec<f32>)>,
    pub wo_bias: Vec<f32>,
    pub up_bias: Vec<f32>,
    pub down_bias: Vec<f32>,
}

#[derive(Debug)]
pub struct Phi2Arch {
    /// Phi-2 rotates only the first `n_rot` values of each head (32 of 80), the rest stay put.
    /// StableLM reads its own key, which keeps a quarter of each head still.
    pub n_rot: usize,

    pub layers: Vec<Phi2Layer>,
    pub out_norm_b: Vec<f32>,
    pub out_bias: Option<Vec<f32>>,
}

/// One tensor left on disk: its file, where it starts, and how a row is laid out.
///
/// `read_at` is the portable part: unix reads at an offset without moving the file cursor, so
/// several workers can read different rows at once; elsewhere a clone of the handle seeks and
/// reads, which costs one syscall more per row and keeps the same result.
#[derive(Debug)]
pub struct FileMat {
    /// One handle per tensor, not per expert: a 64 expert layer would otherwise hold 64 handles and
    /// the 16B file needs 4992 of them, past the default limit of 1024.
    pub file: std::sync::Arc<std::fs::File>,
    /// The whole file mapped read-only, shared by every `FileMat` cut from it. `None` on targets
    /// without `mmap` or when the map failed, and `read_at` then reads the bytes instead.
    pub map: Option<std::sync::Arc<crate::mmap::Mapping>>,
    pub offset: u64,
    pub row_bytes: usize,
    pub rows: usize,
    pub cols: usize,
    pub kind: String,
}

impl FileMat {
    /// The largest matrix this will read in one go. An expert row set is about a megabyte; a table
    /// that would need more than this keeps reading row by row instead of doubling peak memory.
    pub const SLAB_MAX_BYTES: u64 = 64 << 20;

    /// Read `buf.len()` bytes at `at` without moving the file cursor.
    fn read_at(&self, buf: &mut [u8], at: u64) -> io::Result<()> {
        // Mapped: the bytes are already in the address space, so this is a copy with no syscall
        // and no page fault per read once the page is hot.
        if let Some(m) = &self.map {
            return match m.get(at, buf.len() as u64) {
                Some(s) => {
                    buf.copy_from_slice(s);
                    Ok(())
                }
                None => Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "tensor reads past the end of the mapped file",
                )),
            };
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt;
            self.file.read_exact_at(buf, at)
        }
        #[cfg(not(unix))]
        {
            use std::io::{Read, Seek, SeekFrom};
            let mut f = (*self.file).try_clone()?;
            f.seek(SeekFrom::Start(at))?;
            f.read_exact(buf)
        }
    }

    /// The whole matrix as on-disk bytes, in one read, or `None` when it is larger than the cap.
    pub fn read_slab(&self) -> Option<Vec<u8>> {
        let n = (self.rows as u64).checked_mul(self.row_bytes as u64)?;
        if n == 0 || n > Self::SLAB_MAX_BYTES {
            return None;
        }
        let mut buf = vec![0u8; n as usize];
        match self.read_at(&mut buf, self.offset) {
            Ok(()) => Some(buf),
            Err(_) => None,
        }
    }

    fn read_row(&self, r: usize, buf: &mut Vec<u8>) -> io::Result<()> {
        buf.resize(self.row_bytes, 0);
        let delta = r
            .checked_mul(self.row_bytes)
            .and_then(|n| u64::try_from(n).ok())
            .ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "tensor row offset overflows")
            })?;
        let at = self.offset.checked_add(delta).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "tensor row offset overflows")
        })?;
        self.read_at(buf, at)
    }

    /// The rows as f32, one at a time, so the caller can matvec without holding the tensor.
    pub fn row(&self, r: usize) -> Vec<f32> {
        let mut buf = Vec::new();
        if self.read_row(r, &mut buf).is_err() {
            return vec![0f32; self.cols];
        }
        crate::formats::dequant_by_name(&self.kind, &buf).unwrap_or_else(|| vec![0f32; self.cols])
    }
}

/// Weight matrix in one of the two quantized layouts this crate implements.
#[derive(Debug)]
pub enum Mat {
    Q8(PackedQ8),
    /// Q8_0 with four rows interleaved, see [`crate::packed4`].
    Q8x4(crate::packed4::PackedQ8x4),
    Q4K(PackedQ4K),
    Q4KV2(PackedQ4KV2),
    Q6KV2(PackedQ6KV2),
    Q6K(PackedQ6K),
    /// Q5_K blocks, 176 bytes per 256 values, the ggml layout, see [`crate::q5k`].
    Q5K(crate::q5k::PackedQ5K),
    /// Rows read from the file when a matvec needs them. The mixture of experts in a 16B file is
    /// about five gigabytes; keeping it in memory needs more than the machine has, and a token only
    /// touches six of sixty four experts, so reading the rows that are used is cheaper than holding
    /// all of them.
    File(std::sync::Arc<FileMat>),
    /// Plain f32 weights, used for F16 tensors and small matrices.
    F32 {
        data: Vec<f32>,
        rows: usize,
        cols: usize,
    },
    /// NVFP4 packed the way NVIDIA's checkpoints pack it: nibbles and scales in separate tensors, plus one f32
    /// scale for the whole matrix. Not the same container as the ggml 36-byte block, which is why it is its own
    /// variant instead of a `Raw` kind string.
    Nvfp4(crate::nvfp4::NvidiaMatrix),
    /// Any other block type: kept as raw bytes and dequantized per row.
    /// Correct for every type ggml defines, just slower than a native kernel.
    Raw {
        raw: Vec<u8>,
        kind: String,
        rows: usize,
        cols: usize,
        row_bytes: usize,
    },
}

impl Mat {
    /// Bytes the kernel actually reads for one pass over this matrix.
    pub fn read_bytes(&self) -> usize {
        match self {
            Mat::Q4KV2(p) => {
                p.qs.len() + p.sc.len() * 2 + p.mn.len() + (p.d.len() + p.dmin.len()) * 4
            }
            Mat::Q6KV2(p) => p.ql.len() + p.qh.len() + p.si.len() + p.d.len() * 4,
            Mat::Q8(p) => p.q.len() + p.scales.len() * 4,
            Mat::Q8x4(p) => p.q.len() + p.scales.len() * 4,
            Mat::Q4K(p) => p.qs.len() + (p.sc.len() + p.mn.len()) * 4,
            Mat::Q6K(p) => p.ql.len() + p.qh.len() + p.sc.len() * 4,
            Mat::Q5K(p) => p.bytes(),
            Mat::F32 { data, .. } => data.len() * 4,
            Mat::Nvfp4(m) => m.rows * m.cols.div_ceil(2),
            Mat::Raw { raw, .. } => raw.len(),
            Mat::File(f) => f.rows * f.row_bytes,
        }
    }
}

/// Coarse phase timers, off unless `LLM_RS_PHASE` is set. They exist because the
/// microbenchmarks kept disagreeing with the model: a kernel can be 30 percent
/// faster on a warm tensor and change nothing here, so the model itself has to say
/// where its time goes.
pub mod phase {
    use std::sync::atomic::{AtomicU64, Ordering};

    pub static MATMUL: AtomicU64 = AtomicU64::new(0);
    pub static ATTN: AtomicU64 = AtomicU64::new(0);
    pub static NORM_QUANT: AtomicU64 = AtomicU64::new(0);
    pub static Q4: AtomicU64 = AtomicU64::new(0);
    pub static Q6: AtomicU64 = AtomicU64::new(0);
    /// The single 151936 x 1024 matrix that produces logits: 127 MB of every token.
    pub static LOGITS: AtomicU64 = AtomicU64::new(0);
    /// Bytes of weights read, so throughput per token is measured, not assumed.
    pub static BYTES: AtomicU64 = AtomicU64::new(0);
    /// Time and bytes per matrix size bucket: small (<1.5k rows), medium (<4k), large.
    pub static SMALL_NS: AtomicU64 = AtomicU64::new(0);
    pub static SMALL_B: AtomicU64 = AtomicU64::new(0);
    pub static MED_NS: AtomicU64 = AtomicU64::new(0);
    pub static MED_B: AtomicU64 = AtomicU64::new(0);
    pub static LARGE_NS: AtomicU64 = AtomicU64::new(0);
    pub static LARGE_B: AtomicU64 = AtomicU64::new(0);
    pub static CALLS: AtomicU64 = AtomicU64::new(0);
    pub static OTH: AtomicU64 = AtomicU64::new(0);
    /// The whole prefill call, and the part of it that went through `mm_batch`. The difference is
    /// the answer to "where does the rest go": everything else in a prefill pass.
    pub static PREFILL: AtomicU64 = AtomicU64::new(0);
    pub static BATCH: AtomicU64 = AtomicU64::new(0);
    /// Time the caller spent blocked on the workers. `prefill` minus this is caller work.
    pub static WAIT: AtomicU64 = AtomicU64::new(0);
    pub static PRE_ATTN: AtomicU64 = AtomicU64::new(0);
    /// The four buckets that the "outside the kernels" remainder was hiding in.
    pub static ROPE: AtomicU64 = AtomicU64::new(0);
    pub static SILU: AtomicU64 = AtomicU64::new(0);
    pub static ATTVEC: AtomicU64 = AtomicU64::new(0);
    /// The three suspects that `rest` was made of, named so the remainder can be read as `rest` again.
    /// `kvstore` is the f16 write of one token's keys and values into the cache, `resid` is the two
    /// residual adds of a layer, and `attnq` is quantising a finished attention vector for `wo`.
    pub static KVSTORE: AtomicU64 = AtomicU64::new(0);
    /// The per-head normalisation of q and k inside the prefill loop. `norm+quant` measured the
    /// quantiser alone, so the norm of every head had no name and hid inside `rest`.
    pub static NORMH: AtomicU64 = AtomicU64::new(0);
    pub static RESID: AtomicU64 = AtomicU64::new(0);
    pub static ATTNQ: AtomicU64 = AtomicU64::new(0);
    /// Nanoseconds spent inside pool workers actually running kernels. `MATMUL` and `BATCH` both
    /// measure the caller's dispatch, which is why 51 ms of an 83 ms prompt pass had no name: the
    /// work was in the workers and no counter looked there.
    pub static WORKER: AtomicU64 = AtomicU64::new(0);
    /// How many workers the pool runs, so a summed worker time can be compared with wall clock.
    pub static WORKERS: AtomicU64 = AtomicU64::new(1);
    /// The same worker nanoseconds, split by weight format, so "the kernel is 52 ms" says which
    /// kernel.
    pub static WQ4: AtomicU64 = AtomicU64::new(0);
    pub static WQ6: AtomicU64 = AtomicU64::new(0);
    pub static WOTHER: AtomicU64 = AtomicU64::new(0);
    /// Weight bytes actually read, per format, so the kernel counters can be read as GB/s instead
    /// of milliseconds. Milliseconds alone cannot tell "this format is slower" from "this format has
    /// more weights".
    pub static OSINGLE: AtomicU64 = AtomicU64::new(0);
    pub static OLEGACY: AtomicU64 = AtomicU64::new(0);
    pub static WQ4_BYTES: AtomicU64 = AtomicU64::new(0);
    pub static WQ6_BYTES: AtomicU64 = AtomicU64::new(0);
    static ON: AtomicU64 = AtomicU64::new(u64::MAX);

    pub fn enabled() -> bool {
        match ON.load(Ordering::Relaxed) {
            u64::MAX => {
                let on = crate::config::get().phase as u64;
                ON.store(on, Ordering::Relaxed);
                on == 1
            }
            v => v == 1,
        }
    }

    #[inline]
    pub fn add(counter: &AtomicU64, nanos: u128) {
        counter.fetch_add(nanos as u64, Ordering::Relaxed);
    }

    /// Zeroes every counter, so `dump` reports one pass instead of a running total.
    pub fn reset() {
        for c in [
            &MATMUL,
            &ATTN,
            &NORM_QUANT,
            &Q4,
            &Q6,
            &LOGITS,
            &BYTES,
            &SMALL_NS,
            &SMALL_B,
            &MED_NS,
            &MED_B,
            &LARGE_NS,
            &LARGE_B,
            &CALLS,
            &OTH,
            &PREFILL,
            &BATCH,
            &WAIT,
            &PRE_ATTN,
            &ROPE,
            &NORMH,
            &SILU,
            &ATTVEC,
            &KVSTORE,
            &RESID,
            &ATTNQ,
            &WORKER,
            &WQ4,
            &WQ6,
            &WOTHER,
        ] {
            c.store(0, Ordering::Relaxed);
        }
        WAIT.swap(0, Ordering::Relaxed);
    }

    pub fn dump() -> String {
        let m = MATMUL.load(Ordering::Relaxed) as f64 / 1e6;
        let a = ATTN.load(Ordering::Relaxed) as f64 / 1e6;
        let nh = NORMH.load(Ordering::Relaxed) as f64 / 1e6;
        let n = NORM_QUANT.load(Ordering::Relaxed) as f64 / 1e6;
        let q4 = Q4.load(Ordering::Relaxed) as f64 / 1e6;
        let q6 = Q6.load(Ordering::Relaxed) as f64 / 1e6;
        let oth = OTH.load(Ordering::Relaxed) as f64 / 1e6;
        let lg = LOGITS.load(Ordering::Relaxed) as f64 / 1e6;
        let total = m + a + n;
        let pf = PREFILL.load(Ordering::Relaxed) as f64 / 1e6;
        let bt = BATCH.load(Ordering::Relaxed) as f64 / 1e6;
        let pa = PRE_ATTN.load(Ordering::Relaxed) as f64 / 1e6;
        let bytes = BYTES.load(Ordering::Relaxed) as f64 / 1e6;
        let calls = CALLS.load(Ordering::Relaxed);
        let rp = ROPE.load(Ordering::Relaxed) as f64 / 1e6;
        let sl = SILU.load(Ordering::Relaxed) as f64 / 1e6;
        let av = ATTVEC.load(Ordering::Relaxed) as f64 / 1e6;
        let kv = KVSTORE.load(Ordering::Relaxed) as f64 / 1e6;
        let rs = RESID.load(Ordering::Relaxed) as f64 / 1e6;
        let aq = ATTNQ.load(Ordering::Relaxed) as f64 / 1e6;
        let workers = WORKERS.load(Ordering::Relaxed).max(1) as f64;
        let wk = WORKER.load(Ordering::Relaxed) as f64 / 1e6 / workers;
        let wq4 = WQ4.load(Ordering::Relaxed) as f64 / 1e6 / workers;
        let wq6 = WQ6.load(Ordering::Relaxed) as f64 / 1e6 / workers;
        let wother = WOTHER.load(Ordering::Relaxed) as f64 / 1e6 / workers;
        let osingle = OSINGLE.load(Ordering::Relaxed) as f64 / 1e6 / workers;
        let olegacy = OLEGACY.load(Ordering::Relaxed) as f64 / 1e6 / workers;
        let q4b = WQ4_BYTES.load(Ordering::Relaxed) as f64;
        let q6b = WQ6_BYTES.load(Ordering::Relaxed) as f64;
        let q4gbs = if wk > 0.0 {
            q4b / (WQ4.load(Ordering::Relaxed) as f64).max(1.0)
        } else {
            0.0
        };
        let q6gbs = if wk > 0.0 {
            q6b / (WQ6.load(Ordering::Relaxed) as f64).max(1.0)
        } else {
            0.0
        };
        let rate = |ns: u64, b: u64| {
            if ns == 0 {
                0.0
            } else {
                b as f64 / ns as f64
            }
        };
        let s = (
            rate(
                SMALL_NS.load(Ordering::Relaxed),
                SMALL_B.load(Ordering::Relaxed),
            ),
            rate(
                MED_NS.load(Ordering::Relaxed),
                MED_B.load(Ordering::Relaxed),
            ),
            rate(
                LARGE_NS.load(Ordering::Relaxed),
                LARGE_B.load(Ordering::Relaxed),
            ),
        );
        let bl = WAIT.swap(0, Ordering::Relaxed) as f64 / 1e6;
        let cl = pf - bl;
        // Everything the caller runs on its own thread once the weight jobs are away. The pool is
        // idle for all of it, which is why this sum is the ceiling on what threads can buy.
        let serial = a + rp + nh + sl + av + kv + rs + aq;
        let other = pf - bt - serial;

        format!(
            "phases ms: matmul {m:.1} [q4k {q4:.1}, q6k {q6:.1}, other {oth:.1}] bytes {bytes:.0} MB logits {lg:.1} GB/s small {:.1} med {:.1} large {:.1} calls {calls} attention {a:.1} norm+quant {n:.1} accounted {total:.1} | prefill {pf:.1} of which mm_batch {bt:.1} prefill-attention {pa:.1} | rope {rp:.1} normh {nh:.1} silu {sl:.1} attnvec {av:.1} kvstore {kv:.1} resid {rs:.1} attnq {aq:.1} blocked {bl:.1} caller {cl:.1} worker/thread {wk:.1} [q4k {wq4:.1} ({q4gbs:.1} GB/s) q6k {wq6:.1} ({q6gbs:.1} GB/s) other {wother:.1} = single {osingle:.1} + legacy {olegacy:.1}] serial {serial:.1} other {other:.1}",
            s.0,
            s.1,
            s.2,
        )
    }
}

impl Mat {
    /// The variant name, for the messages that explain why a matrix took a fallback.
    pub fn kind_name(&self) -> &'static str {
        match self {
            Mat::Q8(_) => "Q8",
            Mat::Q8x4(_) => "Q8x4",
            Mat::Q4K(_) => "Q4K",
            Mat::Q4KV2(_) => "Q4KV2",
            Mat::Q6KV2(_) => "Q6KV2",
            Mat::Q6K(_) => "Q6K",
            Mat::Q5K(_) => "Q5K",
            Mat::Nvfp4(_) => "NVFP4",
            Mat::F32 { .. } => "F32",
            Mat::Raw { .. } => "Raw",
            Mat::File(f) => {
                // The kind is a String; the label only has to be stable, so it names the file path
                // form rather than borrowing.
                let _ = f;
                "File"
            }
        }
    }

    /// The whole matrix as f32, for the paths that want to requantise it themselves.
    pub fn to_f32(&self) -> Option<Vec<f32>> {
        match self {
            Mat::Q6K(p) => Some(crate::q6k::to_f32(p)),
            Mat::Q6KV2(p) => Some(crate::q6k_v2::to_f32(p)),
            Mat::Q8x4(p) => {
                let mut out = Vec::with_capacity(p.rows * p.cols);
                for r in 0..p.rows {
                    out.extend_from_slice(&crate::packed4::row_x4(p, r));
                }
                Some(out)
            }
            Mat::F32 { data, .. } => Some(data.clone()),
            _ => None,
        }
    }

    pub fn rows(&self) -> usize {
        match self {
            Mat::Q8(p) => p.rows,
            Mat::Q8x4(p) => p.rows,
            Mat::Q4K(p) => p.rows,
            Mat::Q4KV2(p) => p.rows,
            Mat::Q6KV2(p) => p.rows,
            Mat::Q6K(p) => p.rows,
            Mat::Q5K(p) => p.rows,
            Mat::F32 { rows, .. } => *rows,
            Mat::Raw { rows, .. } => *rows,
            Mat::Nvfp4(m) => m.rows,
            Mat::File(f) => f.rows,
        }
    }

    pub fn cols(&self) -> usize {
        match self {
            Mat::Q8(p) => p.cols,
            Mat::Q8x4(p) => p.cols,
            Mat::Q4K(p) => p.cols,
            Mat::Q4KV2(p) => p.cols,
            Mat::Q6KV2(p) => p.cols,
            Mat::Q6K(p) => p.cols,
            Mat::Q5K(p) => p.cols,
            Mat::F32 { cols, .. } => *cols,
            Mat::Raw { cols, .. } => *cols,
            Mat::Nvfp4(m) => m.cols,
            Mat::File(f) => f.cols,
        }
    }

    pub fn gemv(&self, act: &ActQ8) -> Vec<f32> {
        crate::backend::active().gemv(self, act)
    }

    /// The CPU kernels for one mat-vec. Called by the CPU backend and by a device backend
    /// when its layout has no shader, so there is exactly one dispatch decision.
    pub(crate) fn gemv_cpu(&self, act: &ActQ8) -> Vec<f32> {
        match self {
            Mat::Q8(p) => gemv_fast(p, act),
            Mat::Q8x4(p) => crate::packed4::gemv_x4(p, act),
            Mat::Q4K(p) => gemv_q4k(p, act),
            Mat::Q4KV2(p) => crate::q4k_v2::gemv(p, act.wide()),
            Mat::Q6KV2(p) => crate::q6k_v2::gemv(p, act.wide()),
            Mat::Q6K(p) => gemv_q6k(p, act),
            Mat::Q5K(p) => crate::q5k::gemv(p, act.wide()),
            Mat::Nvfp4(m) => {
                let x = crate::quant::dequantize(act);
                let mut out = vec![0f32; m.rows];
                for (r, o) in out.iter_mut().enumerate() {
                    *o = m.dot_row(r, &x).unwrap_or(0.0);
                }
                out
            }
            Mat::F32 { data, rows, cols } => {
                let x = crate::quant::dequantize(act);
                let mut out = vec![0f32; *rows];
                for r in 0..*rows {
                    let w = &data[r * cols..(r + 1) * cols];
                    let mut s = 0f32;
                    for i in 0..*cols {
                        s += w[i] * x[i];
                    }
                    out[r] = s;
                }
                out
            }
            Mat::File(f) => {
                // The file path was invisible in the phase dump: it reported 38 ms of a 2.4 s token,
                // because nothing counted this arm. Time it here, so the next optimisation is chosen
                // by a measurement instead of by the size of the code.
                let t0 = std::time::Instant::now();
                let x = crate::quant::dequantize(act);
                let mut out = vec![0f32; f.rows];
                // One read for the whole matrix. An expert is 1408 rows of 672 bytes in Q2_K, and the
                // row loop was 1408 reads of paths about a kilobyte apart; the slab is about one
                // megabyte. The bytes are the same bytes, so the result is bit identical and only the
                // number of system calls changes. oMLX's expert offload uses the same idea.
                if let Some(slab) = f.read_slab() {
                    // Fuse dequantise and dot for the type the experts are stored in: the row path
                    // below writes an 8 KB Vec per row, 1408 times per expert.
                    let q2k = f.kind == "Q2_K" && f.cols % crate::dequant::QK_K == 0;
                    for (r, o) in out.iter_mut().enumerate() {
                        let bytes = &slab[r * f.row_bytes..(r + 1) * f.row_bytes];
                        if q2k {
                            *o = crate::formats::dot_q2_k_row(bytes, &x);
                            continue;
                        }
                        let w = crate::formats::dequant_by_name(&f.kind, bytes)
                            .unwrap_or_else(|| vec![0f32; f.cols]);
                        let mut sum = 0f32;
                        for i in 0..f.cols {
                            sum += w[i] * x[i];
                        }
                        *o = sum;
                    }
                    phase::BYTES.fetch_add(slab.len() as u64, std::sync::atomic::Ordering::Relaxed);
                    phase::OTH.fetch_add(
                        t0.elapsed().as_nanos() as u64,
                        std::sync::atomic::Ordering::Relaxed,
                    );
                    return out;
                }
                let mut buf = Vec::new();
                // MXFP4 gets the fused row kernel here too. This is the path a mixture actually uses: the experts
                // are read from the file one row at a time, so the per-row allocation the kernel avoids is paid
                // once per row per expert rather than once per matrix.
                let fused = f.kind == "MXFP4";
                for (r, o) in out.iter_mut().enumerate() {
                    if f.read_row(r, &mut buf).is_err() {
                        continue;
                    }
                    if fused {
                        // the vector path falls back to the scalar one when the host has no AVX-512, so this is
                        // safe on any x86_64 and on any other target
                        *o = crate::mxfp4::dot_row_simd(&buf, &x).unwrap_or(0.0);
                        continue;
                    }
                    let w = crate::formats::dequant_by_name(&f.kind, &buf)
                        .unwrap_or_else(|| vec![0f32; f.cols]);
                    let mut sum = 0f32;
                    for i in 0..f.cols {
                        sum += w[i] * x[i];
                    }
                    *o = sum;
                }
                phase::OTH.fetch_add(
                    t0.elapsed().as_nanos() as u64,
                    std::sync::atomic::Ordering::Relaxed,
                );
                out
            }
            Mat::Raw {
                raw,
                kind,
                rows,
                cols,
                row_bytes,
            } => {
                let x = crate::quant::dequantize(act);
                let mut out = vec![0f32; *rows];
                // MXFP4 has a fused row kernel: it walks the nibbles and accumulates, so a 1408 wide row
                // costs no allocation instead of one 5.6 KB Vec per row per expert.
                if kind == "MXFP4" {
                    for r in 0..*rows {
                        let bytes = &raw[r * row_bytes..(r + 1) * row_bytes];
                        out[r] = crate::mxfp4::dot_row_simd(bytes, &x).unwrap_or(0.0);
                    }
                    return out;
                }
                for r in 0..*rows {
                    let bytes = &raw[r * row_bytes..(r + 1) * row_bytes];
                    let w = crate::formats::dequant_by_name(kind, bytes)
                        .unwrap_or_else(|| vec![0f32; *cols]);
                    let mut s = 0f32;
                    for i in 0..*cols {
                        s += w[i] * x[i];
                    }
                    out[r] = s;
                }
                out
            }
        }
    }

    /// Matvec with the activation quantisation ggml uses for this weight type:
    /// Q8_0 (f16 scale, nearest even) for `IQ4_NL`/`Q8_0`, Q8_K (one scale per 256)
    /// for the K-quants and `IQ2_S`/`IQ3_S`. F32/F16 weights keep the f32 activation.
    pub fn gemv_ggml(&self, x: &[f32]) -> Vec<f32> {
        match self {
            Mat::Raw {
                raw,
                kind,
                rows,
                cols,
                row_bytes,
            } => {
                let xq = crate::quant::act_for_weight(kind, x);
                let exact = if kind == "IQ4_NL" {
                    Some(crate::quant::quantize_q8_0_ggml(x))
                } else {
                    None
                };
                let q8s = if kind == "Q8_0" {
                    Some(crate::quant::quantize_q8_0_ggml(x))
                } else {
                    None
                };
                let q8k = if kind == "IQ3_S" || kind == "IQ2_S" {
                    Some(crate::quant::quantize_q8_k(x))
                } else {
                    None
                };
                let mut out = vec![0f32; *rows];
                for r in 0..*rows {
                    let bytes = &raw[r * row_bytes..(r + 1) * row_bytes];
                    if let Some(aq) = &exact {
                        if let Some(v) = crate::quant::dot_iq4_nl_q8_0(bytes, aq) {
                            out[r] = v;
                            continue;
                        }
                    }
                    if let Some(aq) = &q8s {
                        if let Some(v) = crate::quant::dot_q8_0_q8_0(bytes, aq) {
                            out[r] = v;
                            continue;
                        }
                    }
                    if let Some((q8, qd)) = &q8k {
                        if kind == "IQ3_S" {
                            if let Some(v) = crate::quant::dot_iq3_s_q8_k(bytes, q8, qd) {
                                out[r] = v;
                                continue;
                            }
                        } else if kind == "IQ2_S" {
                            out[r] = crate::iq2s::dot_iq2_s_q8_k(bytes, q8, qd);
                            continue;
                        }
                    }
                    let w = crate::formats::dequant_by_name(kind, bytes)
                        .unwrap_or_else(|| vec![0f32; *cols]);
                    let mut s = 0f32;
                    for i in 0..*cols {
                        s += w[i] * xq[i];
                    }
                    out[r] = s;
                }
                out
            }
            Mat::Q8(p) => crate::packed::gemv_q8_ggml(p, &crate::quant::quantize_q8_0_ggml(x)),
            _ => self.gemv(&crate::quant::quantize_q8_0_ggml(x)),
        }
    }

    /// `W^T y`: the gradient of `y = W x` with respect to `x`.
    ///
    /// This exists for the backward pass (#99). It walks rows rather than columns because every layout
    /// in this engine stores a row contiguously, so a column walk would touch memory once per row
    /// anyway; the cost is the same as `mv`, and the correctness is easier to keep.
    pub fn mv_t(&self, y: &[f32]) -> Vec<f32> {
        let rows = self.rows();
        let cols = self.cols();
        debug_assert_eq!(y.len(), rows, "mv_t needs one value per row");
        let mut out = vec![0f32; cols];
        for (r, g) in y.iter().enumerate().take(rows) {
            if *g == 0.0 {
                continue;
            }
            let w = self.row(r);
            for i in 0..cols {
                out[i] += g * w[i];
            }
        }
        out
    }

    /// Dequantize a single row to f32. Only the embedding table needs this.
    pub fn row(&self, r: usize) -> Vec<f32> {
        match self {
            Mat::Nvfp4(m) => {
                let mut out = vec![0f32; m.cols];
                m.dequant_row(r, &mut out);
                out
            }
            Mat::File(f) => f.row(r),
            Mat::Q5K(p) => {
                let bpr = p.cols / 256;
                let mut out = Vec::with_capacity(p.cols);
                for b in 0..bpr {
                    out.extend_from_slice(&crate::q5k::dequantise_block(p.block(r, b)));
                }
                out
            }
            Mat::Q8x4(p) => crate::packed4::row_x4(p, r),
            Mat::Q8(p) => {
                let blocks = p.cols / 32;
                (0..p.cols)
                    .map(|i| p.q[r * p.cols + i] as f32 * p.scales[r * blocks + i / 32])
                    .collect()
            }
            Mat::Q6KV2(p) => {
                let bpr = p.cols / 256;
                let mut out = vec![0f32; p.cols];
                for b in 0..bpr {
                    let bi = r * bpr + b;
                    let ql = &p.ql[bi * 128..bi * 128 + 128];
                    let qh = &p.qh[bi * 64..bi * 64 + 64];
                    for n in 0..2usize {
                        let (qlo, qho, sco) = (n * 64, n * 32, n * 8);
                        for l in 0..32usize {
                            let is = l / 16;
                            let q1 = ((ql[qlo + l] & 0x0f) | ((qh[qho + l] & 3) << 4)) as i32 - 32;
                            let q2 = ((ql[qlo + l + 32] & 0x0f) | (((qh[qho + l] >> 2) & 3) << 4))
                                as i32
                                - 32;
                            let q3 =
                                ((ql[qlo + l] >> 4) | (((qh[qho + l] >> 4) & 3) << 4)) as i32 - 32;
                            let q4 = ((ql[qlo + l + 32] >> 4) | (((qh[qho + l] >> 6) & 3) << 4))
                                as i32
                                - 32;
                            let b0 = b * 256 + n * 128 + l;
                            out[b0] = p.d[bi] * p.si[bi * 16 + sco + is] as f32 * q1 as f32;
                            out[b0 + 32] =
                                p.d[bi] * p.si[bi * 16 + sco + is + 2] as f32 * q2 as f32;
                            out[b0 + 64] =
                                p.d[bi] * p.si[bi * 16 + sco + is + 4] as f32 * q3 as f32;
                            out[b0 + 96] =
                                p.d[bi] * p.si[bi * 16 + sco + is + 6] as f32 * q4 as f32;
                        }
                    }
                }
                out
            }
            Mat::Q4KV2(p) => {
                let bpr = p.cols / 256;
                let mut out = vec![0f32; p.cols];
                for b in 0..bpr {
                    let bi = r * bpr + b;
                    for c in 0..4 {
                        for i in 0..32 {
                            let byte = p.qs[bi * 128 + c * 32 + i];
                            out[b * 256 + c * 64 + i] =
                                p.d[bi] * p.sc[bi * 8 + c * 2] as f32 * (byte & 0x0f) as f32
                                    - p.dmin[bi] * p.mn[bi * 8 + c * 2] as f32;
                            out[b * 256 + c * 64 + 32 + i] =
                                p.d[bi] * p.sc[bi * 8 + c * 2 + 1] as f32 * (byte >> 4) as f32
                                    - p.dmin[bi] * p.mn[bi * 8 + c * 2 + 1] as f32;
                        }
                    }
                }
                out
            }
            Mat::Q4K(p) => {
                let bpr = p.cols / 256;
                let mut out = vec![0f32; p.cols];
                for b in 0..bpr {
                    let qbase = (r * bpr + b) * 128;
                    let sbase = (r * bpr + b) * 8;
                    for c in 0..4 {
                        for i in 0..32 {
                            let byte = p.qs[qbase + c * 32 + i];
                            out[b * 256 + c * 64 + i] =
                                p.sc[sbase + c * 2] * (byte & 0x0f) as f32 - p.mn[sbase + c * 2];
                            out[b * 256 + c * 64 + 32 + i] = p.sc[sbase + c * 2 + 1]
                                * (byte >> 4) as f32
                                - p.mn[sbase + c * 2 + 1];
                        }
                    }
                }
                out
            }
            Mat::Q6K(p) => {
                let bpr = p.cols / 256;
                let mut out = vec![0f32; p.cols];
                for b in 0..bpr {
                    let lbase = (r * bpr + b) * 128;
                    let hbase = (r * bpr + b) * 64;
                    let sbase = (r * bpr + b) * 16;
                    for chunk in 0..2 {
                        let ql = &p.ql[lbase + chunk * 64..lbase + chunk * 64 + 64];
                        let qh = &p.qh[hbase + chunk * 32..hbase + chunk * 32 + 32];
                        let sc = &p.sc[sbase + chunk * 8..sbase + chunk * 8 + 8];
                        for j in 0..32 {
                            let lo_a = ql[j];
                            let lo_b = ql[j + 32];
                            let hb = qh[j];
                            let base = b * 256 + chunk * 128;
                            for (slot, raw) in [
                                (0usize, (lo_a & 0x0f) | ((hb & 3) << 4)),
                                (32, (lo_b & 0x0f) | (((hb >> 2) & 3) << 4)),
                                (64, (lo_a >> 4) | (((hb >> 4) & 3) << 4)),
                                (96, (lo_b >> 4) | (((hb >> 6) & 3) << 4)),
                            ] {
                                let q = raw as i32 - 32;
                                out[base + slot + j] = sc[slot / 16 + j / 16] * q as f32;
                            }
                        }
                    }
                }
                out
            }
            Mat::F32 { data, cols, .. } => {
                // A tensor whose declared `cols` does not divide its data is a file the loader misread, which is
                // what happens when a latent-attention checkpoint is opened as multi-head. Indexing straight into
                // the slice turned that into `range end index 800 out of range for slice of length 768` from
                // inside the engine, naming neither the tensor nor the cause. This path has no Result to carry
                // the reason, so it zeroes the row and lets the shapes downstream disagree visibly.
                let end = (r + 1) * cols;
                if end > data.len() {
                    eprintln!(
                        "llm-rs: row {r} of a {cols}-column tensor needs {end} values, the tensor holds {};                          this file does not match the architecture it is being read as",
                        data.len()
                    );
                    return vec![0f32; *cols];
                }
                data[r * cols..end].to_vec()
            }
            Mat::Raw {
                raw,
                kind,
                cols,
                row_bytes,
                ..
            } => {
                let bytes = &raw[r * row_bytes..(r + 1) * row_bytes];
                let mut v = crate::formats::dequant_by_name(kind, bytes)
                    .unwrap_or_else(|| vec![0f32; *cols]);
                v.truncate(*cols);
                v
            }
        }
    }
}

/// Gemma keeps four normalisations per layer where Phi-2 and the Llama block keep two: one after
/// attention and one after the feed forward, each applied to that block's output before the
/// residual add. It also scales the embedding by the square root of the hidden size.
#[derive(Debug)]
pub struct GemmaArch {
    /// Gemma 2 normalises each sub block's output before the residual add; Gemma 1 adds it plain.
    pub post_attn_norm: Option<Vec<Vec<f32>>>,
    pub post_ffw_norm: Option<Vec<Vec<f32>>>,
    pub embed_scale: f32,
    /// Gemma 2 caps the attention scores and the final logits with `cap * tanh(x / cap)`.
    pub attn_cap: Option<f32>,
    pub logit_cap: Option<f32>,
    /// Even layers look at the last `window` positions only.
    pub window: Option<usize>,
}

#[derive(Debug)]
pub struct Layer {
    pub attn_norm: Vec<f32>,
    pub wq: Mat,
    /// Per-head QK norm, as Qwen3 has it. Llama, Mistral and Qwen2 do not, so this is optional:
    /// a missing tensor means the model simply has no norm there, not that the file is broken.
    pub q_norm: Option<Vec<f32>>,
    pub wk: Mat,
    pub k_norm: Option<Vec<f32>>,
    pub wv: Mat,
    /// Qwen2 carries a bias on q, k and v; Llama has none. Added to the projection before the
    /// head work, the same place the reference model adds it.
    pub qbias: Option<Vec<f32>>,
    pub kbias: Option<Vec<f32>>,
    pub vbias: Option<Vec<f32>>,
    pub wo: Mat,
    pub ffn_norm: Vec<f32>,
    pub gate: Mat,
    pub up: Mat,
    pub down: Mat,
}

/// One worker's share of the per-token block: its rows of q, k and v, its slots in the key and
/// value caches, and the index of its first token in the pass.
type TokenChunk<'a> = (
    &'a mut [f32],
    &'a mut [f32],
    &'a mut [f32],
    &'a mut [u16],
    &'a mut [u16],
    usize,
);

pub struct Model {
    pub cfg: Config,
    pub tok_embd: Mat,
    /// Separate lm_head when the file carries `output.weight`. Llama and many Qwen2 files do;
    /// Qwen3 ties it to `token_embd`, which is the fallback.
    pub output: Option<Mat>,
    pub layers: Vec<Layer>,
    pub out_norm: Vec<f32>,
    /// Present only for a Phi-2 file; its presence is also the forward dispatch.
    pub phi2: Option<Phi2Arch>,
    /// Present only for a Gemma file, same rule.
    pub gemma: Option<GemmaArch>,
    /// Present only for a deepseek2 file: its attention is compressed and its FFN is a mixture,
    /// so it runs its own forward instead of the Llama block.
    pub ds2: Option<crate::ds2::Ds2>,
    /// Position multiplier for the rope table. 1.0 for a file with no scaling. A `rope_scaling` block of
    /// kind `linear` sets it to `1 / factor`; `yarn` sets [`Model::rope_yarn`] instead and leaves this at
    /// 1.0; every other kind is refused at load, because applying a factor without also matching the
    /// reference angle blend is worse than refusing.
    pub rope_pos_scale: f32,
    /// Present when the file declares `rope_scaling` of kind `yarn`. YaRN is not a position multiplier:
    /// each pair of the dimension keeps a different frequency, with a linear ramp between the two
    /// correction dims, so it needs its own table rather than a scaled position.
    pub rope_yarn: Option<Yarn>,
    /// Present when the file declares `rope_scaling` of kind `llama3`. The reference leaves high
    /// frequency pairs untouched, divides low frequency pairs by `factor`, and blends the ones
    /// between `high_freq_wavelen` and `low_freq_wavelen` on wavelength, not on dimension index.
    pub rope_llama3: Option<Llama3>,
    /// Multiplier on every attention and FFN branch before it is added to the residual stream.
    /// 1.0 unless the file declares `residual_scaling`: models trained with that set use `1/sqrt(n_layer)`.
    pub resid_scale: f32,
    /// Dense-block adapter from `LLM_RS_LORA`. DeepSeek2 carries its own copy in `ds2`, so this is
    /// `None` there; phi2 and gemma are refused at load rather than silently ignoring it.
    pub lora: Option<crate::lora::Lora>,
}

/// Llama 3.1 rope scaling parameters (`_compute_llama3_parameters` in transformers).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Llama3 {
    pub factor: f32,
    pub orig_ctx: f32,
    pub low_freq_factor: f32,
    pub high_freq_factor: f32,
}

impl Llama3 {
    pub fn inv_freq(&self, dim: usize, base: f32) -> Vec<f32> {
        let low_wavelen = self.orig_ctx / self.low_freq_factor;
        let high_wavelen = self.orig_ctx / self.high_freq_factor;
        (0..dim / 2)
            .map(|i| {
                let inv = 1.0 / base.powf((2 * i) as f32 / dim as f32);
                let wavelen = 2.0 * std::f32::consts::PI / inv;
                if wavelen > low_wavelen {
                    inv / self.factor
                } else if wavelen < high_wavelen {
                    inv
                } else {
                    let smooth = (self.orig_ctx / wavelen - self.low_freq_factor)
                        / (self.high_freq_factor - self.low_freq_factor);
                    (1.0 - smooth) * (inv / self.factor) + smooth * inv
                }
            })
            .collect()
    }

    /// Same table shape as [`rope_table_at`]. The reference leaves the magnitude at 1.0.
    pub fn table_at(&self, pos: f32, dim: usize, base: f32) -> Vec<(f32, f32)> {
        self.inv_freq(dim, base)
            .into_iter()
            .map(|f| (pos * f).sin_cos())
            .collect()
    }
}

impl Model {
    /// The rope table for one position, through whichever scaling the file declared.
    pub fn rope_table(&self, pos: f32, dim: usize, base: f32) -> Vec<(f32, f32)> {
        if let Some(yarn) = &self.rope_yarn {
            yarn.table_at(pos, dim, base)
        } else if let Some(l3) = &self.rope_llama3 {
            l3.table_at(pos, dim, base)
        } else {
            rope_table_at(pos * self.rope_pos_scale, dim, base)
        }
    }
}

/// YaRN parameters from a `config.json`: the frequency blend across the dimension plus the magnitude
/// applied to the rotation.
///
/// This follows the reference formula (`modeling_rope_utils._compute_yarn_parameters` in transformers),
/// which is what a safetensors checkpoint was trained with. Low dims keep their original frequency,
/// high dims are divided by the factor, and `beta_fast`/`beta_slow` place the two ends of the ramp.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Yarn {
    pub factor: f32,
    /// Context the model was trained on; the ramp is computed against it, not against the new window.
    pub orig_ctx: f32,
    pub beta_fast: f32,
    pub beta_slow: f32,
    /// Multiplier on cos and sin: `0.1 * ln(factor) + 1`, or derived from `mscale` when the file has it.
    pub attn_factor: f32,
}

impl Yarn {
    /// The inverse frequency per pair, in table order.
    pub fn inv_freq(&self, dim: usize, base: f32) -> Vec<f32> {
        let half = dim / 2;
        // Where a rotation count lands on the dimension: the reference clamps the low end at 0 and the
        // high end at `dim - 1`, not at `half - 1`, even though the ramp is only `half` long.
        let corr = |rotations: f32| {
            (dim as f32 * (self.orig_ctx / (rotations * 2.0 * std::f32::consts::PI)).ln())
                / (2.0 * base.ln())
        };
        let low = corr(self.beta_fast).floor().max(0.0);
        let mut high = corr(self.beta_slow).ceil().min(dim as f32 - 1.0);
        if low == high {
            // The reference stops a singularity this way rather than dividing by zero.
            high += 0.001;
        }
        (0..half)
            .map(|i| {
                let ramp = ((i as f32 - low) / (high - low)).clamp(0.0, 1.0);
                let extrapolation = 1.0 - ramp;
                let freq = base.powf((2 * i) as f32 / dim as f32);
                (1.0 / (self.factor * freq)) * (1.0 - extrapolation) + (1.0 / freq) * extrapolation
            })
            .collect()
    }

    /// A rope table at one position, same shape as [`rope_table_at`]: `(sin, cos)` per pair, both
    /// multiplied by the attention factor.
    pub fn table_at(&self, pos: f32, dim: usize, base: f32) -> Vec<(f32, f32)> {
        self.inv_freq(dim, base)
            .into_iter()
            .map(|f| {
                let (sin, cos) = (pos * f).sin_cos();
                (sin * self.attn_factor, cos * self.attn_factor)
            })
            .collect()
    }
}

#[inline]
pub fn rmsnorm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let mut sum = 0f32;
    for v in x {
        sum += v * v;
    }
    let scale = 1.0 / (sum / x.len() as f32 + eps).sqrt();
    x.iter().zip(w).map(|(a, b)| a * scale * b).collect()
}

/// Add a bias when the file carries one: Phi-2 and StableLM differ in which projections have it,
/// and a missing vector must leave the projection alone rather than drop it.
#[inline]
pub fn add_bias_opt(dst: &mut [f32], bias: &[f32]) {
    if bias.len() == dst.len() {
        for (d, b) in dst.iter_mut().zip(bias) {
            *d += b;
        }
    }
}

/// Phi-2's normalisation: mean and variance over the row, then a scale, a shift, and a bias.
pub fn layernorm(x: &[f32], w: &[f32], b: &[f32], eps: f32) -> Vec<f32> {
    let n = x.len() as f32;
    let mean = x.iter().sum::<f32>() / n;
    let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let scale = 1.0 / (var + eps).sqrt();
    x.iter()
        .enumerate()
        .map(|(i, v)| (v - mean) * scale * w[i] + b[i])
        .collect()
}

/// The tanh form of GELU, which is the one ggml evaluates.
pub fn gelu(x: f32) -> f32 {
    let c = (2.0f32 / std::f32::consts::PI).sqrt();
    0.5 * x * (1.0 + (c * (x + 0.044_715 * x * x * x)).tanh())
}

/// Rotate the first `n_rot` values of a head, leaving the rest untouched. Phi-2 sets `n_rot` to 32
/// of its 80 per head values; a full-head rotation would turn the last 48 values into noise.
pub fn rope_partial(v: &mut [f32], pos: usize, base: f32, n_rot: usize) {
    let half = n_rot / 2;
    for i in 0..half {
        let theta = pos as f32 / base.powf(2.0 * i as f32 / n_rot as f32);
        let (s, c) = theta.sin_cos();
        let (a, b) = (v[i], v[i + half]);
        v[i] = a * c - b * s;
        v[i + half] = a * s + b * c;
    }
}

/// Dot product of two f32 slices, vectorised. Attention spends most of its time here:
/// 16 heads times positions times 128 values, in scalar loops.
#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            return unsafe { dot_avx2(a, b) };
        }
    }
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len().min(b.len());
    let mut acc = _mm256_setzero_ps();
    let mut i = 0;
    while i + 8 <= n {
        let x = _mm256_loadu_ps(a.as_ptr().add(i));
        let y = _mm256_loadu_ps(b.as_ptr().add(i));
        acc = _mm256_fmadd_ps(x, y, acc);
        i += 8;
    }
    let lo = _mm256_castps256_ps128(acc);
    let hi = _mm256_extractf128_ps(acc, 1);
    let q = _mm_add_ps(lo, hi);
    let q = _mm_hadd_ps(q, q);
    let q = _mm_hadd_ps(q, q);
    let mut sum = _mm_cvtss_f32(q);
    while i < n {
        sum += *a.get_unchecked(i) * *b.get_unchecked(i);
        i += 1;
    }
    sum
}

/// `out += w * src`, vectorised; the second half of the attention inner loop.
#[inline]
/// f32 to f16 and back, in software so the crate keeps zero dependencies. Used for the KV
/// cache: one token reads about 44 MB of KV at 192 positions, twice the cost of storing it
/// in half the bytes, and f16 is the normal precision for a cache like this.
/// Whole-slice f32 to f16, for the activation vector and the weights on their way to the device.
///
/// Always compiled, not gated on the cuda feature: the parity test that guards this vector path
/// has to run in the configuration the crate is normally tested in, and a function behind a
/// feature is invisible to a test module without it.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn f32_to_f16_vec(src: &[f32], dst: &mut Vec<u16>) {
    dst.clear();
    dst.reserve(src.len());
    // `vcvtps2ph` converts eight values per instruction and produces the same bits as the
    // scalar path for every input below, which is why the scalar one stays as the fallback and
    // as the reference the test compares against. Uploading a 0.6B model's weights as f16 means
    // 159 million conversions, and one at a time that was the whole difference between a 2.5 s
    // f32 load and a 6.5 s f16 load on a T4.
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("f16c") {
        unsafe { f32_to_f16_vec_f16c(src, dst) };
        return;
    }
    dst.extend(src.iter().map(|s| f32_to_f16(*s)));
}

/// Eight values per `vcvtps2ph`, with the same round-to-nearest-even the scalar path implements
/// by hand.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "f16c,avx")]
unsafe fn f32_to_f16_vec_f16c(src: &[f32], dst: &mut Vec<u16>) {
    use std::arch::x86_64::*;
    let mut i = 0;
    dst.reserve(src.len());
    let spare = dst.spare_capacity_mut();
    while i + 8 <= src.len() {
        let v = _mm256_loadu_ps(src.as_ptr().add(i));
        // `vcvtps2ph` takes an 8-bit immediate in which bit 2 is "suppress exceptions", so
        // `_MM_FROUND_NO_EXC` (0x08) is rejected at compile time as an invalid imm. Round-to-
        // nearest-even is 0x00 and is also the default the scalar path implements.
        // The 256-bit form returns the eight halves packed into one 128-bit register, already in
        // lane order, so a single 16-byte store is the whole write.
        let h: __m128i = _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT);
        _mm_storeu_si128(spare.as_mut_ptr().add(i) as *mut __m128i, h);
        i += 8;
    }
    dst.set_len(i);
    for s in &src[i..] {
        dst.push(f32_to_f16(*s));
    }
}

/// Round f32 to BF16 using round-to-nearest, ties-to-even.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn f32_to_bf16(x: f32) -> u16 {
    let bits = x.to_bits();
    let upper = (bits >> 16) as u16;
    let lower = bits as u16;
    if bits & 0x7f80_0000 == 0x7f80_0000 && bits & 0x007f_ffff != 0 {
        return upper | 0x0040;
    }
    upper.wrapping_add(u16::from(
        lower > 0x8000 || (lower == 0x8000 && upper & 1 != 0),
    ))
}

pub(crate) fn f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let man = bits & 0x007f_ffff;
    if exp <= 0 {
        if exp < -10 {
            return sign;
        }
        let man = man | 0x0080_0000;
        let shift = 14 - exp;
        let mut half = (man >> shift) as u16;
        if (man >> (shift - 1)) & 1 == 1 {
            half += 1;
        }
        return sign | half;
    }
    if exp >= 31 {
        return sign | 0x7c00;
    }
    let mut half = ((exp as u32) << 10) as u16 | (man >> 13) as u16;
    let rem = man & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (half & 1) == 1) {
        half += 1;
    }
    sign | half
}

#[inline]
pub(crate) fn f16_to_f32_scalar(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let man = (h & 0x03ff) as u32;
    let bits = if exp == 0 {
        if man == 0 {
            sign
        } else {
            // Subnormal: the value is man * 2^-24. Building the exponent by shifting the
            // mantissa was wrong: 0x0001 came back as 16.0 and 0x00fc as 4032.0, which is how a
            // cache holding a small key turned into NaN downstream.
            let v = (man as f32) * (1.0 / 16_777_216.0);
            if sign != 0 {
                (-v).to_bits()
            } else {
                v.to_bits()
            }
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (man << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (man << 13)
    };
    f32::from_bits(bits)
}

/// One token's attention over the cache rows written up to `pos`, for every head.
///
/// Kept a free function so the caller can run a chunk's tokens on several threads: with the chunk
/// already in the cache, a token reads only rows at or before its own position.
#[allow(clippy::too_many_arguments)]
fn attn_one(
    n_head: usize,
    group: usize,
    hd: usize,
    inv: f32,
    li: usize,
    pos: usize,
    kv: &Kv,
    q: &[f32],
    scores: &mut [f32],
    out: &mut [f32],
) {
    for hh in 0..n_head {
        let kvh = hh / group;
        let qh = &q[hh * hd..(hh + 1) * hd];
        kv.scores(li, kvh, hd, Span::upto(pos), qh, &mut scores[..pos + 1]);
        for v in scores[..pos + 1].iter_mut() {
            *v *= inv;
        }
        softmax_inplace(&mut scores[..pos + 1]);
        let dst = &mut out[hh * hd..(hh + 1) * hd];
        kv.accumulate(li, kvh, hd, 0, pos, &scores[..pos + 1], dst);
    }
}

/// Store f32 values as f16.
///
/// Eight per instruction with F16C. The hardware rounds to nearest even; the scalar fallback below
/// rounds ties away from zero, so the two differ by one ulp on an exact tie and nowhere else,
/// which is about one value in eight thousand.
/// Load an f16 row back to f32, the inverse of []. Public because a caller caching keys
/// outside the model, or measuring one cache precision against another, needs it.
pub fn load_f16_row(dst: &mut [f32], src: &[u16]) {
    for (d, s) in dst.iter_mut().zip(src) {
        *d = f16_to_f32_scalar(*s);
    }
}

pub fn store_f16(dst: &mut [u16], src: &[f32]) {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("f16c") {
        unsafe { store_f16_avx2(dst, src) };
        return;
    }
    for (d, s) in dst.iter_mut().zip(src) {
        *d = f32_to_f16(*s);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
unsafe fn store_f16_avx2(dst: &mut [u16], src: &[f32]) {
    use std::arch::x86_64::*;
    let n = dst.len().min(src.len());
    let mut i = 0;
    while i + 8 <= n {
        let v = _mm256_loadu_ps(src.as_ptr().add(i));
        let h = _mm256_cvtps_ph::<0>(v);
        _mm_storeu_si128(dst.as_mut_ptr().add(i) as *mut __m128i, h);
        i += 8;
    }
    while i < n {
        dst[i] = f32_to_f16(src[i]);
        i += 1;
    }
}

pub fn dot_f16(a: &[f32], b: &[u16]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
            && std::is_x86_feature_detected!("f16c")
        {
            return unsafe { dot_f16_avx2(a, b) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("fp16") {
            return unsafe { dot_f16_neon(a, b) };
        }
    }
    a.iter()
        .zip(b)
        .map(|(x, y)| x * f16_to_f32_scalar(*y))
        .sum()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_f16_avx2(a: &[f32], b: &[u16]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len().min(b.len());
    let mut acc = _mm256_setzero_ps();
    let mut i = 0;
    while i + 8 <= n {
        let x = _mm256_loadu_ps(a.as_ptr().add(i));
        let y = _mm256_cvtph_ps(_mm_loadu_si128(b.as_ptr().add(i) as *const __m128i));
        acc = _mm256_fmadd_ps(x, y, acc);
        i += 8;
    }
    let lo = _mm256_castps256_ps128(acc);
    let hi = _mm256_extractf128_ps(acc, 1);
    let q = _mm_add_ps(lo, hi);
    let q = _mm_hadd_ps(q, q);
    let q = _mm_hadd_ps(q, q);
    let mut s = _mm_cvtss_f32(q);
    while i < n {
        s += *a.get_unchecked(i) * f16_to_f32_scalar(*b.get_unchecked(i));
        i += 1;
    }
    s
}

/// One query against one cached row: the tail of the score loop, and the whole decode path.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,fp16")]
unsafe fn dot_f16_neon(a: &[f32], b: &[u16]) -> f32 {
    use std::arch::aarch64::*;
    let n = a.len().min(b.len());
    let mut acc = vdupq_n_f32(0.0);
    let mut i = 0;
    while i + 4 <= n {
        let x = vld1q_f32(a.as_ptr().add(i));
        let y = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(b.as_ptr().add(i))));
        acc = vfmaq_f32(acc, x, y);
        i += 4;
    }
    let mut s = vaddvq_f32(acc);
    while i < n {
        s += *a.get_unchecked(i) * f16_to_f32_scalar(*b.get_unchecked(i));
        i += 1;
    }
    s
}

pub fn axpy_f16(out: &mut [f32], w: f32, src: &[u16]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
            && std::is_x86_feature_detected!("f16c")
        {
            unsafe { axpy_f16_avx2(out, w, src) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("fp16") {
            unsafe { axpy_f16_neon(out, w, src) };
            return;
        }
    }
    for (o, s) in out.iter_mut().zip(src) {
        *o += w * f16_to_f32_scalar(*s);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn axpy_f16_avx2(out: &mut [f32], w: f32, src: &[u16]) {
    use std::arch::x86_64::*;
    let n = out.len().min(src.len());
    let wv = _mm256_set1_ps(w);
    let mut i = 0;
    while i + 8 <= n {
        let o = _mm256_loadu_ps(out.as_ptr().add(i));
        let s = _mm256_cvtph_ps(_mm_loadu_si128(src.as_ptr().add(i) as *const __m128i));
        _mm256_storeu_ps(out.as_mut_ptr().add(i), _mm256_fmadd_ps(wv, s, o));
        i += 8;
    }
    while i < n {
        *out.get_unchecked_mut(i) += w * f16_to_f32_scalar(*src.get_unchecked(i));
        i += 1;
    }
}

/// Four heads worth of dot products at once: `q` stays in registers while four positions
/// stream past, so each position costs a load of its own K vector instead of reloading the
/// query. Returns the four scores.
#[inline]
pub fn dot8_f16(q: &[f32], k: &[u16], stride: usize, base: usize, n: usize) -> [f32; 8] {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("f16c")
            && std::is_x86_feature_detected!("fma")
        {
            return unsafe { dot8_f16_avx512(q, k, stride, base, n) };
        }
        if std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
            && std::is_x86_feature_detected!("f16c")
        {
            return unsafe { dot8_f16_avx2(q, k, stride, base, n) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        // fp16 doubles the lanes the conversion costs, and every phone-class core since 8.2 has
        // it. Where it is missing the scalar loop below runs, unchanged.
        if std::arch::is_aarch64_feature_detected!("fp16") {
            return unsafe { dot8_f16_neon(q, k, stride, base, n) };
        }
    }
    dot8_f16_scalar(q, k, stride, base, n)
}

/// The reference the vector kernels are checked against.
fn dot8_f16_scalar(q: &[f32], k: &[u16], stride: usize, base: usize, n: usize) -> [f32; 8] {
    let mut out = [0f32; 8];
    for (i, o) in out.iter_mut().enumerate() {
        let start = (base + i) * stride;
        *o = q
            .iter()
            .take(n)
            .zip(&k[start..start + n])
            .map(|(a, b)| a * f16_to_f32_scalar(*b))
            .sum();
    }
    out
}

/// Eight positions' scores in one pass, four floats at a time. `q` stays in one register while the
/// eight K rows stream past; the f16 conversion is what the fp16 extension is for, so without it
/// the caller gets the scalar path rather than a half-vectorised one.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,fp16")]
unsafe fn dot8_f16_neon(q: &[f32], k: &[u16], stride: usize, base: usize, n: usize) -> [f32; 8] {
    use std::arch::aarch64::*;
    let mut acc = [vdupq_n_f32(0.0); 8];
    let mut i = 0;
    while i + 4 <= n {
        let qv = vld1q_f32(q.as_ptr().add(i));
        for (lane, a) in acc.iter_mut().enumerate() {
            let src = k.as_ptr().add((base + lane) * stride + i) as *const u16;
            let kv = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(src)));
            *a = vfmaq_f32(*a, qv, kv);
        }
        i += 4;
    }
    let mut out = [0f32; 8];
    for (lane, o) in out.iter_mut().enumerate() {
        let mut v = vaddvq_f32(acc[lane]);
        let mut j = i;
        while j < n {
            v += *q.get_unchecked(j)
                * f16_to_f32_scalar(*k.get_unchecked((base + lane) * stride + j));
            j += 1;
        }
        *o = v;
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot8_f16_avx2(q: &[f32], k: &[u16], stride: usize, base: usize, n: usize) -> [f32; 8] {
    use std::arch::x86_64::*;
    let mut acc = [_mm256_setzero_ps(); 8];
    let mut i = 0;
    while i + 8 <= n {
        let qv = _mm256_loadu_ps(q.as_ptr().add(i));
        for (lane, a) in acc.iter_mut().enumerate() {
            let src = k.as_ptr().add((base + lane) * stride + i);
            let kv = _mm256_cvtph_ps(_mm_loadu_si128(src as *const __m128i));
            *a = _mm256_fmadd_ps(qv, kv, *a);
        }
        i += 8;
    }
    let mut out = [0f32; 8];
    for lane in 0..8 {
        let lo = _mm256_castps256_ps128(acc[lane]);
        let hi = _mm256_extractf128_ps(acc[lane], 1);
        let s = _mm_add_ps(lo, hi);
        let s = _mm_hadd_ps(s, s);
        let s = _mm_hadd_ps(s, s);
        let mut v = _mm_cvtss_f32(s);
        let mut j = i;
        while j < n {
            v += *q.get_unchecked(j)
                * f16_to_f32_scalar(*k.get_unchecked((base + lane) * stride + j));
            j += 1;
        }
        out[lane] = v;
    }
    out
}

/// Four weighted adds at once, keeping the accumulator vector in registers across positions.
#[inline]
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,fp16")]
unsafe fn axpy_f16_neon(out: &mut [f32], w: f32, src: &[u16]) {
    use std::arch::aarch64::*;
    let n = out.len().min(src.len());
    let wv = vdupq_n_f32(w);
    let mut i = 0;
    while i + 4 <= n {
        let s = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(src.as_ptr().add(i))));
        let o = vld1q_f32(out.as_ptr().add(i));
        vst1q_f32(out.as_mut_ptr().add(i), vfmaq_f32(o, wv, s));
        i += 4;
    }
    while i < n {
        *out.get_unchecked_mut(i) += w * f16_to_f32_scalar(*src.get_unchecked(i));
        i += 1;
    }
}

pub fn axpy8_f16(out: &mut [f32], w: [f32; 8], v: &[u16], stride: usize, base: usize, n: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("f16c")
            && std::is_x86_feature_detected!("fma")
        {
            unsafe { axpy8_f16_avx512(out, w, v, stride, base, n) };
            return;
        }
        if std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
            && std::is_x86_feature_detected!("f16c")
        {
            unsafe { axpy8_f16_avx2(out, w, v, stride, base, n) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("fp16") {
            unsafe { axpy8_f16_neon(out, w, v, stride, base, n) };
            return;
        }
    }
    axpy8_f16_scalar(out, w, v, stride, base, n)
}

/// The reference the eight-position value kernel is checked against. One accumulator lives in a
/// register across the eight weights, so the output vector is loaded and stored once per four
/// dimensions rather than eight times.
fn axpy8_f16_scalar(out: &mut [f32], w: [f32; 8], v: &[u16], stride: usize, base: usize, n: usize) {
    for (lane, wt) in w.iter().enumerate() {
        let start = (base + lane) * stride;
        for (o, s) in out.iter_mut().take(n).zip(&v[start..start + n]) {
            *o += wt * f16_to_f32_scalar(*s);
        }
    }
}

/// Eight cached rows of values added into one output vector, four dimensions at a time. The
/// attention tails use the single-position form, so both live here.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,fp16")]
unsafe fn axpy8_f16_neon(
    out: &mut [f32],
    w: [f32; 8],
    v: &[u16],
    stride: usize,
    base: usize,
    n: usize,
) {
    use std::arch::aarch64::*;
    let n = out.len().min(n);
    let mut i = 0;
    while i + 4 <= n {
        let mut acc = vld1q_f32(out.as_ptr().add(i));
        for (lane, wt) in w.iter().enumerate() {
            let src = v.as_ptr().add((base + lane) * stride + i);
            let kv = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(src)));
            acc = vfmaq_f32(acc, kv, vdupq_n_f32(*wt));
        }
        vst1q_f32(out.as_mut_ptr().add(i), acc);
        i += 4;
    }
    while i < n {
        let mut acc = *out.get_unchecked(i);
        for (lane, wt) in w.iter().enumerate() {
            acc += wt * f16_to_f32_scalar(*v.get_unchecked((base + lane) * stride + i));
        }
        *out.get_unchecked_mut(i) = acc;
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn axpy8_f16_avx2(
    out: &mut [f32],
    w: [f32; 8],
    v: &[u16],
    stride: usize,
    base: usize,
    n: usize,
) {
    use std::arch::x86_64::*;
    let mut wv = [_mm256_setzero_ps(); 8];
    for (lane, v) in wv.iter_mut().enumerate() {
        *v = _mm256_set1_ps(w[lane]);
    }
    let mut i = 0;
    while i + 8 <= n {
        let mut acc = _mm256_loadu_ps(out.as_ptr().add(i));
        for (lane, w) in wv.iter().enumerate().take(8) {
            let src = v.as_ptr().add((base + lane) * stride + i);
            let kv = _mm256_cvtph_ps(_mm_loadu_si128(src as *const __m128i));
            acc = _mm256_fmadd_ps(*w, kv, acc);
        }
        _mm256_storeu_ps(out.as_mut_ptr().add(i), acc);
        i += 8;
    }
    while i < n {
        let mut acc = *out.get_unchecked(i);
        for (lane, wt) in w.iter().enumerate() {
            acc += wt * f16_to_f32_scalar(*v.get_unchecked((base + lane) * stride + i));
        }
        *out.get_unchecked_mut(i) = acc;
        i += 1;
    }
}

pub fn axpy_f32(out: &mut [f32], w: f32, src: &[f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            unsafe { axpy_avx2(out, w, src) };
            return;
        }
    }
    for (o, s) in out.iter_mut().zip(src) {
        *o += w * s;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_avx2(out: &mut [f32], w: f32, src: &[f32]) {
    use std::arch::x86_64::*;
    let n = out.len().min(src.len());
    let wv = _mm256_set1_ps(w);
    let mut i = 0;
    while i + 8 <= n {
        let o = _mm256_loadu_ps(out.as_ptr().add(i));
        let s = _mm256_loadu_ps(src.as_ptr().add(i));
        _mm256_storeu_ps(out.as_mut_ptr().add(i), _mm256_fmadd_ps(wv, s, o));
        i += 8;
    }
    while i < n {
        *out.get_unchecked_mut(i) += w * *src.get_unchecked(i);
        i += 1;
    }
}

/// Same as [`rmsnorm`] but writes into `out`, so the per token path can reuse one
/// buffer instead of allocating per head per layer.
/// Normalise a head in place: one pass to measure, one to scale, no buffer and no copy.
///
/// `rmsnorm_into` took a source and a destination, which forced every caller to own a scratch head
/// and copy the result back. A head is 512 bytes; a prompt pass touches 44 of them per layer, and
/// the copies showed up in the rope bucket at 10,3 ms of an 83,5 ms pass.
pub fn rmsnorm_in_place(x: &mut [f32], w: &[f32], eps: f32) {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx512f") {
        unsafe { rmsnorm_in_place_avx512(x, w, eps) };
        return;
    }
    let mut sum = 0f32;
    for v in x.iter() {
        sum += v * v;
    }
    let scale = 1.0 / (sum / x.len() as f32 + eps).sqrt();
    for (v, b) in x.iter_mut().zip(w) {
        *v = *v * scale * b;
    }
}

/// The same normalisation, sixteen values per instruction.
///
/// This runs 129.000 times per prefill, once per head per token per layer, over 128 values each,
/// so the scale and multiply are worth widening even though the reduction is not.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn rmsnorm_in_place_avx512(x: &mut [f32], w: &[f32], eps: f32) {
    use std::arch::x86_64::*;
    let n = x.len().min(w.len());
    // The sum stays sequential. Adding it in sixteen lanes changes the low bits, and on this model
    // that was enough to flip one greedy answer in `llm-eval`; the scaling below is bit for bit the
    // same expression as the scalar loop, so it can be widened for free.
    let mut sum = 0f32;
    for v in x.iter() {
        sum += v * v;
    }
    let scale = 1.0 / (sum / x.len() as f32 + eps).sqrt();
    let s = _mm512_set1_ps(scale);
    let mut i = 0;
    while i + 16 <= n {
        let v = _mm512_loadu_ps(x.as_ptr().add(i));
        let wv = _mm512_loadu_ps(w.as_ptr().add(i));
        _mm512_storeu_ps(
            x.as_mut_ptr().add(i),
            _mm512_mul_ps(_mm512_mul_ps(v, s), wv),
        );
        i += 16;
    }
    while i < n {
        x[i] = x[i] * scale * w[i];
        i += 1;
    }
}

pub fn rmsnorm_into(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let mut sum = 0f32;
    for v in x {
        sum += v * v;
    }
    let scale = 1.0 / (sum / x.len() as f32 + eps).sqrt();
    for (o, (a, b)) in out.iter_mut().zip(x.iter().zip(w)) {
        *o = a * scale * b;
    }
}

#[inline]
/// `silu(gate) * up` over the whole buffer, with an exponential written as instructions.
///
/// The gate half of the feed forward layer is 3072 wide over every token of every layer: 16,5
/// million `exp` calls for a 192 token prompt, which is the single largest block of work outside
/// the GEMM. `exp` is replaced by the usual reduction to `2^k * poly(r)`, sixteen values per
/// instruction, accurate to a few parts in 1e8.
pub fn silu_mul_in_place(gate: &[f32], up: &[f32], out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx512f") {
        unsafe { silu_mul_avx512(gate, up, out) };
        return;
    }
    for ((o, g), u) in out.iter_mut().zip(gate.iter()).zip(up.iter()) {
        *o = silu(*g) * *u;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn silu_mul_avx512(gate: &[f32], up: &[f32], out: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = gate.len().min(up.len()).min(out.len());
    let log2e = _mm512_set1_ps(std::f32::consts::LOG2_E);
    // Split so the reduction keeps its bits: `k * ln2` alone loses them once k is large.
    let ln2hi = _mm512_set1_ps(6.931_457_5e-1);
    let ln2lo = _mm512_set1_ps(1.428_606_8e-6);
    let one = _mm512_set1_ps(1.0);
    let c2 = _mm512_set1_ps(0.5);
    let c3 = _mm512_set1_ps(1.6666666e-1);
    let c4 = _mm512_set1_ps(4.1666666e-2);
    let c5 = _mm512_set1_ps(8.333_333e-3);
    let lo = _mm512_set1_ps(-150.0);
    let hi = _mm512_set1_ps(150.0);
    let mut i = 0;
    while i + 16 <= n {
        let g = _mm512_loadu_ps(gate.as_ptr().add(i));
        let u = _mm512_loadu_ps(up.as_ptr().add(i));
        let t = _mm512_max_ps(_mm512_min_ps(_mm512_sub_ps(_mm512_setzero_ps(), g), hi), lo);
        let k = _mm512_roundscale_ps::<0>(_mm512_mul_ps(t, log2e));
        let r = _mm512_sub_ps(
            _mm512_sub_ps(t, _mm512_mul_ps(k, ln2hi)),
            _mm512_mul_ps(k, ln2lo),
        );
        let mut poly = _mm512_fmadd_ps(c5, r, c4);
        poly = _mm512_fmadd_ps(poly, r, c3);
        poly = _mm512_fmadd_ps(poly, r, c2);
        poly = _mm512_fmadd_ps(poly, r, one);
        poly = _mm512_fmadd_ps(poly, r, one);
        let e = _mm512_scalef_ps(poly, k);
        let s = _mm512_div_ps(one, _mm512_add_ps(one, e));
        _mm512_storeu_ps(
            out.as_mut_ptr().add(i),
            _mm512_mul_ps(_mm512_mul_ps(g, s), u),
        );
        i += 16;
    }
    while i < n {
        out[i] = silu(gate[i]) * up[i];
        i += 1;
    }
}

pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// NeoX style rotation over one head, applied in place.
/// The rotation table for one position: one `sin`, one `cos` per pair.
///
/// `rope` recomputed `base.powf(2i/dim)` and `sin_cos` for every head of every layer of every
/// token: 2,15 million `powf` calls for a 25 token prompt. The table depends only on the position,
/// so it is built once and reused by all 24 heads, with the same arguments and therefore the same
/// bits.
pub fn rope_table(pos: usize, dim: usize, base: f32) -> Vec<(f32, f32)> {
    rope_table_at(pos as f32, dim, base)
}

/// The same table at a fractional position.
///
/// Linear `rope_scaling` is exactly this: frequencies untouched, position divided by the factor, so a
/// checkpoint trained at 4096 positions and extended to 8192 by `factor: 2` rotates position 8192 the way
/// the plain table rotates 4096. Keeping it in one function means the scaled path cannot drift from the
/// plain one: at factor 1 both compute the same expression.
pub fn rope_table_at(pos: f32, dim: usize, base: f32) -> Vec<(f32, f32)> {
    let half = dim / 2;
    (0..half)
        .map(|i| (pos / base.powf((2 * i) as f32 / dim as f32)).sin_cos())
        .collect()
}

/// Add a per output row bias to one row.
fn add_bias(v: &mut [f32], b: &Option<Vec<f32>>) {
    if let Some(b) = b {
        for (v, x) in v.iter_mut().zip(b) {
            *v += *x;
        }
    }
}

fn add_bias_rows(rows: &mut [Vec<f32>], b: &Option<Vec<f32>>) {
    if let Some(b) = b {
        for r in rows.iter_mut() {
            for (v, x) in r.iter_mut().zip(b) {
                *v += *x;
            }
        }
    }
}

fn add_bias_flat(flat: &mut [f32], per_row: usize, b: &Option<Vec<f32>>) {
    if let Some(b) = b {
        for chunk in flat.chunks_mut(per_row) {
            for (v, x) in chunk.iter_mut().zip(b) {
                *v += *x;
            }
        }
    }
}

/// Rotate a head with a table from [`rope_table`], half split layout.
pub fn rope_with(v: &mut [f32], table: &[(f32, f32)]) {
    rope_with_style(v, table, false);
}

/// Rotate a head with a table, choosing the pairing.
///
/// `interleaved` pairs adjacent values `(2i, 2i + 1)`, the layout a Llama GGUF carries after
/// conversion; the default pairs `(i, i + half)`. Same angle per pair either way, so a wrong
/// choice is invisible on the first token (theta = 0) and wrong from the second.
pub fn rope_with_style(v: &mut [f32], table: &[(f32, f32)], interleaved: bool) {
    let half = v.len() / 2;
    for (i, (s, c)) in table.iter().enumerate().take(half) {
        let (lo, hi) = if interleaved {
            (2 * i, 2 * i + 1)
        } else {
            (i, i + half)
        };
        let (a, b) = (v[lo], v[hi]);
        v[lo] = a * c - b * s;
        v[hi] = a * s + b * c;
    }
}

pub fn rope(v: &mut [f32], pos: usize, base: f32) {
    rope_style(v, pos, base, false);
}

pub fn rope_style(v: &mut [f32], pos: usize, base: f32, interleaved: bool) {
    rope_style_at(v, pos as f32, base, interleaved);
}

/// The same rotation at a fractional position, which is what a linear `rope_scaling` factor produces:
/// position `n * factor` lands on the angles the whole table gives `n`. `rope_style` calls this with the
/// integer position, so a scaled pass and a plain pass share one expression and cannot drift apart.
pub fn rope_style_at(v: &mut [f32], pos: f32, base: f32, interleaved: bool) {
    let dim = v.len();
    let half = dim / 2;
    for i in 0..half {
        let theta = pos / base.powf((2 * i) as f32 / dim as f32);
        let (s, c) = theta.sin_cos();
        let (lo, hi) = if interleaved {
            (2 * i, 2 * i + 1)
        } else {
            (i, i + half)
        };
        let (a, b) = (v[lo], v[hi]);
        v[lo] = a * c - b * s;
        v[hi] = a * s + b * c;
    }
}

fn softmax_inplace(s: &mut [f32]) {
    let mut m = f32::NEG_INFINITY;
    for v in s.iter() {
        if *v > m {
            m = *v;
        }
    }
    let mut sum = 0f32;
    for v in s.iter_mut() {
        *v = (*v - m).exp();
        sum += *v;
    }
    if sum > 0.0 {
        for v in s.iter_mut() {
            *v /= sum;
        }
    }
}

/// KV cache for all layers, f32, laid out layer-major.
pub struct KvCache {
    /// Half precision: a token reads the whole cache once per layer, and f16 is what every
    /// other engine stores here.
    pub k: Vec<u16>,
    pub v: Vec<u16>,
    pub len: usize,
    pub ctx: usize,
    /// Stride of one key head, per position.
    pub kv_dim: usize,
    /// Stride of one value head, per position. Equal to `kv_dim` for every file that existed before
    /// `attention.value_length` was read; a gguf may make it different, and `KvCache::with_widths` is how.
    pub v_dim: usize,
}

impl KvCache {
    /// Drop every position from `len` on. Speculative decoding accepts a prefix of the tokens it
    /// drafted, so the cache has to end where the accepted prefix ends or the next token attends to
    /// keys the model never produced.
    pub fn truncate(&mut self, len: usize) {
        self.len = len.min(self.len);
    }

    pub fn new(layers: usize, ctx: usize, kv_dim: usize) -> KvCache {
        Self::with_widths(layers, ctx, kv_dim, kv_dim)
    }

    /// Build with K and V at their own widths.
    ///
    /// The two halves of the cache are indexed by different strides, so a caller with a gguf that gives V its own
    /// width needs this rather than `new`. `new` stays for every model where the widths agree, which is all of
    /// them until a file says otherwise.
    pub fn with_widths(layers: usize, ctx: usize, kv_dim: usize, v_dim: usize) -> KvCache {
        KvCache {
            k: vec![0u16; layers * ctx * kv_dim],
            v: vec![0u16; layers * ctx * v_dim],
            len: 0,
            ctx,
            kv_dim,
            v_dim,
        }
    }

    pub fn ctx(&self) -> usize {
        self.ctx
    }

    pub fn kv_dim(&self) -> usize {
        self.kv_dim
    }

    pub fn v_dim(&self) -> usize {
        self.v_dim
    }
}

/// The cached positions one attention pass reads: `from..=to`. A sliding-window model starts at
/// `from > 0`, everything else at 0.
#[derive(Clone, Copy)]
pub struct Span {
    pub from: usize,
    pub to: usize,
}

impl Span {
    pub fn upto(to: usize) -> Span {
        Span { from: 0, to }
    }
}

/// Where the attention keys and values live.
///
/// Two layouts behind one name, so attention asks for scores and for a weighted sum instead of
/// indexing the buffers. [`KvCache`] stores every key and value as f16; [`crate::kv4::KvCache4`]
/// stores keys as INT8 and values as Q4_0 after a rotation, 204 bytes per head per position against
/// 512 for f16. It buys memory, not speed: the module docs of `kv4` measure a packed scoring dot at
/// 6.1 ns against 5.8 ns for a single-head f16 dot, and an unpacked value row at about 2.4x the f16
/// cost. `LLM_RS_KV` picks one.
pub enum Kv {
    Half(KvCache),
    Packed(crate::kv4::KvCache4),
}

impl Kv {
    pub fn half(layers: usize, ctx: usize, kv_dim: usize, v_dim: usize) -> Kv {
        Kv::Half(KvCache::with_widths(layers, ctx, kv_dim, v_dim))
    }

    /// Fails when the widths cannot carry the packing; the caller falls back to [`Kv::Half`] and
    /// says so, because a cache that silently changes layout is worse than one that does not exist.
    pub fn packed(
        layers: usize,
        ctx: usize,
        kv_dim: usize,
        v_dim: usize,
        head_dim: usize,
    ) -> Result<Kv, String> {
        Ok(Kv::Packed(crate::kv4::KvCache4::new(
            layers, ctx, kv_dim, v_dim, head_dim,
        )?))
    }

    /// The cache the config asks for. `LLM_RS_KV=k8v4` builds the packed one; if the widths cannot
    /// carry the packing the reason goes to stderr and f16 runs, because a cache that silently
    /// changes layout is worse than a cache that says no.
    pub fn build(
        cfg: &crate::config::Config,
        layers: usize,
        ctx: usize,
        kv_dim: usize,
        v_dim: usize,
        head_dim: usize,
    ) -> Kv {
        if cfg.kv_packed {
            match Kv::packed(layers, ctx, kv_dim, v_dim, head_dim) {
                Ok(k) => return k,
                Err(why) => eprintln!("kv: LLM_RS_KV=k8v4 not used: {why}"),
            }
        }
        Kv::half(layers, ctx, kv_dim, v_dim)
    }

    /// The f16 cache, for the two callers that serialize it. `None` for the packed layout, which has
    /// no on-disk form yet.
    pub fn as_half(&self) -> Option<&KvCache> {
        match self {
            Kv::Half(c) => Some(c),
            Kv::Packed(_) => None,
        }
    }

    pub fn is_packed(&self) -> bool {
        matches!(self, Kv::Packed(_))
    }

    /// Bytes the cache holds for the positions it has seen. Takes the layer count because the f16
    /// layout is sized by it and the cache does not carry it.
    pub fn bytes_used(&self, layers: usize) -> usize {
        match self {
            Kv::Half(c) => c.len * layers * (c.kv_dim + c.v_dim) * 2,
            Kv::Packed(c) => c.bytes_used(),
        }
    }

    /// Bytes the cache would hold once it has seen `tokens` positions. `bytes_used` reads the
    /// length, which is zero before the prompt is stored, so a budget printed at startup has to
    /// ask this instead or it reports a cache that costs nothing.
    pub fn bytes_at(&self, layers: usize, tokens: usize) -> usize {
        match self {
            Kv::Half(c) => tokens * layers * (c.kv_dim + c.v_dim) * 2,
            Kv::Packed(c) => tokens * c.bytes_per_cell(),
        }
    }

    pub fn ctx(&self) -> usize {
        match self {
            Kv::Half(c) => c.ctx,
            Kv::Packed(c) => c.ctx,
        }
    }

    pub fn kv_dim(&self) -> usize {
        match self {
            Kv::Half(c) => c.kv_dim,
            Kv::Packed(c) => c.kv_dim,
        }
    }

    pub fn v_dim(&self) -> usize {
        match self {
            Kv::Half(c) => c.v_dim,
            Kv::Packed(c) => c.v_dim,
        }
    }

    pub fn len(&self) -> usize {
        match self {
            Kv::Half(c) => c.len,
            Kv::Packed(c) => c.len,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Set once the last layer of one position is stored; the cache does not know how many layers
    /// the model has, so the caller says when a position is complete.
    pub fn set_len(&mut self, len: usize) {
        match self {
            Kv::Half(c) => c.len = len,
            Kv::Packed(c) => c.len = len,
        }
    }

    pub fn truncate(&mut self, len: usize) {
        match self {
            Kv::Half(c) => c.truncate(len),
            Kv::Packed(c) => c.len = len.min(c.len),
        }
    }

    pub fn store(&mut self, layer: usize, pos: usize, k: &[f32], v: &[f32]) {
        match self {
            Kv::Half(c) => {
                let base = layer * c.ctx * c.kv_dim + pos * c.kv_dim;
                let vbase = layer * c.ctx * c.v_dim + pos * c.v_dim;
                store_f16(&mut c.k[base..base + c.kv_dim], k);
                store_f16(&mut c.v[vbase..vbase + c.v_dim], v);
            }
            Kv::Packed(c) => {
                c.store(layer, pos, k, v)
                    .expect("widths were checked when the cache was built");
            }
        }
    }

    /// Attention scores of one query head against the cached positions the span names, written to
    /// `out[span.from..=span.to]`. A model with a sliding window masks the rest itself.
    pub fn scores(
        &self,
        layer: usize,
        kvh: usize,
        hd: usize,
        span: Span,
        q: &[f32],
        out: &mut [f32],
    ) {
        let (from, pos) = (span.from, span.to);
        match self {
            Kv::Half(c) => {
                let layer_base = layer * c.ctx * c.kv_dim + kvh * hd;
                let mut t = from;
                while t + 8 <= pos + 1 {
                    let s = dot8_f16(q, &c.k[layer_base..], c.kv_dim, t, hd);
                    out[t..t + 8].copy_from_slice(&s);
                    t += 8;
                }
                while t <= pos {
                    let kb = layer_base + t * c.kv_dim;
                    out[t] = dot_f16(q, &c.k[kb..kb + hd]);
                    t += 1;
                }
            }
            Kv::Packed(c) => {
                c.scores_f32(layer, kvh, hd, from, pos, q, out);
            }
        }
    }

    /// `out += w[t] * value[t]` across every cached position `from..=pos`.
    #[allow(clippy::too_many_arguments)]
    pub fn accumulate(
        &self,
        layer: usize,
        kvh: usize,
        hd: usize,
        from: usize,
        pos: usize,
        w: &[f32],
        out: &mut [f32],
    ) {
        match self {
            Kv::Half(c) => {
                let v_layer_base = layer * c.ctx * c.v_dim + kvh * hd;
                let mut t = from;
                while t + 8 <= pos + 1 {
                    let mut eight = [0f32; 8];
                    for (k, wt) in eight.iter_mut().enumerate() {
                        *wt = w[t + k];
                    }
                    axpy8_f16(out, eight, &c.v[v_layer_base..], c.v_dim, t, hd);
                    t += 8;
                }
                for (t, wt) in w.iter().enumerate().take(pos + 1).skip(t) {
                    let vb = v_layer_base + t * c.v_dim;
                    axpy_f16(out, *wt, &c.v[vb..vb + hd]);
                }
            }
            Kv::Packed(c) => c.accumulate(layer, kvh, hd, from, pos, w, out),
        }
    }
}

/// One chunk's worth of state while it is in flight.
///
/// A chunk is processed as four stages per layer, each one a dispatch followed by the caller work
/// that consumes it. Two of these, one stage apart, are what the pipeline alternates between.
struct St {
    n: usize,
    base: usize,
    x: Vec<Vec<f32>>,
    scores: Vec<f32>,
    acts: Vec<ActQ8>,
    qs: Vec<Vec<f32>>,
    ks: Vec<Vec<f32>>,
    vs: Vec<Vec<f32>>,
    attn: Vec<Vec<f32>>,
    attn_acts: Vec<ActQ8>,
    aos: Vec<Vec<f32>>,
    acts2: Vec<ActQ8>,
    gates: Vec<Vec<f32>>,
    ups: Vec<Vec<f32>>,
    mlp: Vec<ActQ8>,
    downs: Vec<Vec<f32>>,
}

/// Everything the pipeline's caller side needs that is not per chunk.
struct PCtx<'a> {
    kv: &'a mut Kv,
    rope: &'a [Vec<(f32, f32)>],
    start: usize,
    hd: usize,
    q_dim: usize,
    group: usize,
    inv: f32,
}

impl St {
    fn new(x: Vec<Vec<f32>>, base: usize, ctx: usize) -> St {
        St {
            n: x.len(),
            base,
            x,
            scores: vec![0f32; ctx],
            acts: Vec::new(),
            qs: Vec::new(),
            ks: Vec::new(),
            vs: Vec::new(),
            attn: Vec::new(),
            attn_acts: Vec::new(),
            aos: Vec::new(),
            acts2: Vec::new(),
            gates: Vec::new(),
            ups: Vec::new(),
            mlp: Vec::new(),
            downs: Vec::new(),
        }
    }
}

/// Build a [`Mat`] from the raw bytes of one tensor, choosing the same layout the loader would
/// have chosen. Used for the rows of a fused matrix that has to be split before packing.
/// Load one tensor from an open gguf as a `Mat`, checking the shape the caller expects.
///
/// Public because the training path builds f32 copies of these weights, and a copy that quietly read the
/// wrong shape would train on noise.
pub fn mat_from_tensor(
    g: &crate::gguf::Gguf,
    path: &str,
    name: &str,
    rows: usize,
    cols: usize,
) -> std::io::Result<Mat> {
    let info = g
        .tensors
        .iter()
        .find(|t| t.name == name)
        .ok_or_else(|| {
            std::io::Error::new(std::io::ErrorKind::InvalidData, format!("no tensor {name}"))
        })?
        .clone();
    let raw = g.read_tensor(path, name)?;
    mat_from_raw(info.kind, raw, rows, cols, false)
}

pub(crate) fn mat_from_raw(
    kind: &str,
    raw: Vec<u8>,
    rows: usize,
    cols: usize,
    force_raw: bool,
) -> io::Result<Mat> {
    Ok(match (kind, force_raw) {
        ("Q4_K", false) if crate::config::get().q4k_v2 => {
            Mat::Q4KV2(crate::q4k_v2::pack(&raw, rows, cols))
        }
        ("Q4_K", false) => Mat::Q4K(pack_q4_k(&raw, rows, cols)),
        ("Q5_K", false) => Mat::Q5K(crate::q5k::pack_raw(&raw, rows, cols)),
        ("Q6_K", false) => Mat::Q6K(pack_q6_k(&raw, rows, cols)),
        ("Q8_0", false) => Mat::Q8(pack_q8_0(&raw, rows, cols)),
        ("F32", _) | ("F16", _) => {
            let v = crate::formats::dequant_by_name(kind, &raw)
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "bad float tensor"))?;
            Mat::F32 {
                data: v,
                rows,
                cols,
            }
        }
        (other, _) => {
            let bs = crate::formats::block_size(other).ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("unsupported type {other}"),
                )
            })?;
            let bv = crate::formats::block_values(other);
            Mat::Raw {
                raw,
                kind: other.to_string(),
                rows,
                cols,
                row_bytes: (cols / bv) * bs,
            }
        }
    })
}

/// The width of one value head, from a gguf's `attention.value_length`.
///
/// Absent means "the same as the keys", which is every file this engine read before the field existed, so a missing
/// key is normal rather than an error. Present means it is used: the two halves are separate allocations now, and
/// a value width that quietly fell back to the key width would be read wrongly at the wrong stride.
fn value_width(v: Option<&Value>, head_dim: usize) -> Result<usize, String> {
    match v {
        None => Ok(head_dim),
        Some(Value::U(w)) => {
            let w = *w as usize;
            if w == 0 {
                return Err("is 0, so a value head would hold nothing".to_string());
            }
            Ok(w)
        }
        Some(other) => Err(format!(
            "must be an unsigned integer, found {}",
            match other {
                Value::I(_) => "a signed integer",
                Value::F(_) => "a float",
                Value::Bool(_) => "a bool",
                Value::Str(_) => "a string",
                Value::Arr(_) => "an array",
                Value::U(_) => unreachable!(),
            }
        )),
    }
}

/// The rope scaling a gguf `rope.scaling` block asks for, read from the file's metadata.
///
/// llama.cpp writes `{arch}.rope.scaling.type` and `{arch}.rope.scaling.factor`. `linear` is a factor
/// on the position; `yarn` is the reference frequency blend with its own table, using the keys
/// llama.cpp writes beside it. Every other kind is refused with the kind in the message.
#[derive(Debug)]
struct GgufRope {
    pos_scale: f32,
    yarn: Option<Yarn>,
}

fn gguf_num(kv: &BTreeMap<String, Value>, key: &str) -> io::Result<Option<f64>> {
    match kv.get(key) {
        None => Ok(None),
        Some(Value::F(f)) => Ok(Some(*f)),
        Some(Value::U(u)) => Ok(Some(*u as f64)),
        Some(other) => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{key} must be a number, found {other:?}"),
        )),
    }
}

fn rope_scaling_for(kv: &BTreeMap<String, Value>, arch: &str) -> io::Result<GgufRope> {
    let key = format!("{arch}.rope.scaling.type");
    let kind = match kv.get(&key) {
        None => {
            return Ok(GgufRope {
                pos_scale: 1.0,
                yarn: None,
            })
        }
        Some(Value::Str(s)) => s.as_str(),
        Some(other) => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("{key} must be a string, found {other:?}"),
            ))
        }
    };
    let plain = GgufRope {
        pos_scale: 1.0,
        yarn: None,
    };
    match kind {
        "none" => Ok(plain),
        "linear" => {
            let fkey = format!("{arch}.rope.scaling.factor");
            let factor = gguf_num(kv, &fkey)?.ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("{key} is linear but {fkey} is missing"),
                )
            })?;
            if !factor.is_finite() || factor <= 0.0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("{fkey} is {factor}, a position multiplier needs a finite factor above zero"),
                ));
            }
            Ok(GgufRope { pos_scale: 1.0 / factor as f32, yarn: None })
        }
        "yarn" => {
            let factor = gguf_num(kv, &format!("{arch}.rope.scaling.factor"))?
                .ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("{key} is yarn but its factor is missing"),
                    )
                })?;
            if !factor.is_finite() || factor <= 0.0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("{key} is yarn with factor {factor}, needs a finite factor above zero"),
                ));
            }
            let orig = match gguf_num(kv, &format!("{arch}.rope.scaling.original_context_length"))? {
                Some(v) => v,
                None => gguf_num(kv, &format!("{arch}.context_length"))?.unwrap_or(0.0),
            };
            if !orig.is_finite() || orig <= 0.0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("{key} is yarn without an original context length"),
                ));
            }
            let beta_fast = gguf_num(kv, &format!("{arch}.rope.scaling.yarn_beta_fast"))?.unwrap_or(32.0);
            let beta_slow = gguf_num(kv, &format!("{arch}.rope.scaling.yarn_beta_slow"))?.unwrap_or(1.0);
            let f = factor as f32;
            let attn_factor = match gguf_num(kv, &format!("{arch}.rope.scaling.yarn_attn_factor"))? {
                Some(v) if v > 0.0 => v as f32,
                _ if f <= 1.0 => 1.0,
                _ => 0.1 * f.ln() + 1.0,
            };
            Ok(GgufRope {
                pos_scale: 1.0,
                yarn: Some(Yarn {
                    factor: f,
                    orig_ctx: orig as f32,
                    beta_fast: beta_fast as f32,
                    beta_slow: beta_slow as f32,
                    attn_factor,
                }),
            })
        }
        other => Err(io::Error::new(
            io::ErrorKind::Unsupported,
            format!(
                "{key} is {other}, which blends the rope frequencies per dimension; this engine applies \
                 linear and yarn only, so the file is refused rather than loaded at the plain angles"
            ),
        )),
    }
}

impl Model {
    pub fn load(path: &str, force_raw: bool) -> io::Result<Model> {
        let g = Gguf::open(path)?;
        let get_u = |k: &str| -> io::Result<u64> {
            match g.kv.get(k) {
                Some(Value::U(v)) => Ok(*v),
                _ => Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("missing {k}"),
                )),
            }
        };
        let arch = match g.kv.get("general.architecture") {
            Some(Value::Str(s)) => s.clone(),
            _ => "qwen3".to_string(),
        };
        let p = |s: &str| format!("{arch}.{s}");
        // StableLM declares `layer_norm_epsilon` (mean-subtracting LayerNorm), the RMS families
        // declare `layer_norm_rms_epsilon`. Reading only the second left StableLM on a default.
        let eps = match g.kv.get(&p("attention.layer_norm_rms_epsilon")) {
            Some(Value::F(f)) => *f as f32,
            _ => match g.kv.get(&p("attention.layer_norm_epsilon")) {
                Some(Value::F(f)) => *f as f32,
                _ => 1e-6,
            },
        };
        let rope_base = match g.kv.get(&p("rope.freq_base")) {
            Some(Value::F(f)) => *f as f32,
            _ => 10_000.0,
        };
        let n_embd = get_u(&p("embedding_length"))? as usize;
        let n_head = get_u(&p("attention.head_count"))? as usize;
        // Llama records `key_length`; older files leave it out and mean `embedding / head_count`.
        let head_dim = match get_u(&p("attention.key_length")) {
            Ok(v) => v as usize,
            Err(_) if n_head > 0 => n_embd / n_head,
            Err(e) => return Err(e),
        };
        // A file may give V its own width. This engine stores K and V in one `head_dim` and sizes both caches
        // from it, so a file where they differ would be read with the wrong number of value columns and the
        // result would be a plausible tensor of the wrong shape, not an error.
        //
        // Refusing is the honest answer until the two widths are separate fields. Measured on a real file:
        // `NVIDIA-Nemotron-3.5-Bolt-E4B` (arch `gemma4`) records `key_length = 512` and `value_length = 512`,
        // so it is not blocked by this; the guard exists for the file where they differ, which this engine
        // cannot read correctly.
        // A file may give V its own width; `KvCache::with_widths` sizes the two halves separately, so this is read
        // and carried rather than refused. The rule lives in `value_width` so it can be tested without a file.
        let v_dim = value_width(g.kv.get(&p("attention.value_length")), head_dim).map_err(|e| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("{}: {}", p("attention.value_length"), e),
            )
        })?;
        // A file with no `head_count_kv` is plain multi head attention, not a broken file.
        let n_head_kv = get_u(&p("attention.head_count_kv")).unwrap_or(n_head as u64) as usize;
        if !supported_arch(&arch) {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                format!(
                    "architecture {arch:?} is not supported: this engine has measured qwen3, \
                     qwen2, llama, mistral, phi2 and gemma2 against llama.cpp, and guessing the block of \
                     another family would produce text that is not the model"
                ),
            ));
        }
        let rope_interleaved = rope_is_interleaved(&arch);
        // The Q4_K path works in whole 256 value super blocks: `requantize` refuses anything else,
        // and a model with, say, a hidden size of 896 (Qwen2.5-0.5B) used to reach that assert and
        // abort mid generation. Say it at load, before a token is spent.
        // deepseek2 runs its own block and never touches the Q4_K super-block path.
        if arch != "deepseek2" && !n_embd.is_multiple_of(256) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "hidden size {n_embd} is not a multiple of 256: this engine's Q4_K path works \
                     in whole super blocks"
                ),
            ));
        }
        let cfg = Config {
            n_layer: get_u(&p("block_count"))? as usize,
            n_head,
            n_head_kv,
            head_dim,
            v_dim,
            n_embd,
            n_ffn: get_u(&p("feed_forward_length"))? as usize,
            eps,
            rope_base,
            rope_interleaved,
            vocab: g
                .tensor("token_embd.weight")
                .map(|t| t.rows() as usize)
                .unwrap_or(0),
            ctx: get_u(&p("context_length")).unwrap_or(4096) as usize,
            // A gguf llama-family file carries the window under this key; absent means none. Gemma reads the
            // same idea into its own block, which is why this one is only the general case.
            sliding_window: match g.kv.get(&p("attention.sliding_window")) {
                Some(Value::U(v)) => *v as usize,
                _ => 0,
            },
            // A gguf has no `layer_types` list; Gemma's alternation lives in its own block. A file that wants
            // per-layer windows through this path has to say so elsewhere, and none does today.
            windowed: Vec::new(),
        };

        if arch == "deepseek2" {
            // Compressed attention and a mixture of experts: a block of its own, with its own
            // key and value caches, so the Llama fields below stay empty on purpose.
            let d = crate::ds2::Ds2::load(&g, path, force_raw)?;
            return Ok(Model {
                cfg,
                tok_embd: Mat::F32 {
                    data: Vec::new(),
                    rows: 0,
                    cols: 0,
                },
                output: None,
                layers: Vec::new(),
                out_norm: Vec::new(),
                phi2: None,
                gemma: None,
                ds2: Some(d),
                rope_pos_scale: 1.0,
                rope_yarn: None,
                rope_llama3: None,
                resid_scale: 1.0,
                lora: None,
            });
        }
        let ds2 = None;
        let is_phi2 = arch == "phi2";
        // Gemma 1 and 2 share a block; the second adds two soft caps and a sliding window, both
        // read from the file, so one loader covers both.
        let is_gemma = arch == "gemma" || arch == "gemma2";
        let mut mats: HashMap<String, Mat> = HashMap::new();
        let mut f32s: HashMap<String, Vec<f32>> = HashMap::new();
        // `force_raw` is passed in, not read here: a process wide flag read at load
        // time pins the path for every later caller in the same process, which makes
        // the two paths untestable in one test binary.
        for t in &g.tensors {
            // Phi-2 ships one fused `attn_qkv` matrix. It is split by rows further down, where
            // each part can go straight through the same packer as any other matrix.
            if is_phi2 && t.name.ends_with("attn_qkv.weight") {
                continue;
            }
            let rows = t.rows() as usize;
            let cols = t.cols() as usize;
            let is_matrix = t.dims.len() >= 2;
            match t.kind {
                "F32" if !is_matrix => {
                    let raw = g.read_tensor(path, &t.name)?;
                    let mut v = Vec::with_capacity(raw.len() / 4);
                    for c in raw.as_chunks::<4>().0 {
                        v.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                    }
                    f32s.insert(t.name.clone(), v);
                }
                "F32" | "F16" => {
                    let raw = g.read_tensor(path, &t.name)?;
                    let v = crate::formats::dequant_by_name(t.kind, &raw).ok_or_else(|| {
                        io::Error::new(io::ErrorKind::InvalidData, "bad float tensor")
                    })?;
                    mats.insert(
                        t.name.clone(),
                        Mat::F32 {
                            data: v,
                            rows,
                            cols,
                        },
                    );
                }
                "Q8_0" if !force_raw => {
                    let raw = g.read_tensor(path, &t.name)?;
                    let m = if crate::config::get().repack && rows.is_multiple_of(4) && rows >= 8 {
                        Mat::Q8x4(crate::packed4::pack_q8_0_x4(&raw, rows, cols))
                    } else {
                        Mat::Q8(pack_q8_0(&raw, rows, cols))
                    };
                    mats.insert(t.name.clone(), m);
                }
                // A 1-D Q4_K tensor is a norm, and the vector map is where the loader looks for one. The
                // quantised branch below builds a , which is only read for matrices, so a quantised file
                // lost every norm with "no tensor output_norm.weight".
                "Q4_K" if !is_matrix => {
                    let raw = g.read_tensor(path, &t.name)?;
                    let v = crate::formats::dequant_by_name("Q4_K", &raw).ok_or_else(|| {
                        io::Error::new(io::ErrorKind::InvalidData, "bad Q4_K vector")
                    })?;
                    f32s.insert(t.name.clone(), v);
                }
                "Q4_K" if !force_raw => {
                    let raw = g.read_tensor(path, &t.name)?;
                    let m = if crate::config::get().q4k_v2 {
                        Mat::Q4KV2(crate::q4k_v2::pack(&raw, rows, cols))
                    } else {
                        Mat::Q4K(pack_q4_k(&raw, rows, cols))
                    };
                    mats.insert(t.name.clone(), m);
                }
                "Q5_K" if !force_raw => {
                    let raw = g.read_tensor(path, &t.name)?;
                    mats.insert(
                        t.name.clone(),
                        Mat::Q5K(crate::q5k::pack_raw(&raw, rows, cols)),
                    );
                }
                "Q6_K" if !force_raw => {
                    // The output matrix is the single biggest tensor and a third of the bytes
                    // one token reads. `LLM_RS_EMBD_KIND=f32` dequantises it so the quantised
                    // path has a reference to be measured against, instead of the agreement
                    // being claimed in the spec and never checked.
                    let is_embd = t.name == "token_embd.weight";
                    if is_embd && crate::config::get().embd_q4 {
                        // The output matrix is 182 MB of the 418 MB a token reads. At four bits
                        // it is 126 MB, which is thirteen percent of every token.
                        let raw = g.read_tensor(path, &t.name)?;
                        let f = crate::dequant::dequant_q6_k(&raw);
                        mats.insert(
                            t.name.clone(),
                            Mat::Q4KV2(crate::q4k_v2::pack_f32(&f, rows, cols)),
                        );
                        continue;
                    }
                    if is_embd && crate::config::get().embd_f32 {
                        let raw = g.read_tensor(path, &t.name)?;
                        let data = crate::dequant::dequant_q6_k(&raw);
                        mats.insert(t.name.clone(), Mat::F32 { data, rows, cols });
                        continue;
                    }
                    // Stream the tensor: `token_embd` alone is 127 MB and holding the raw
                    // copy next to the packed one is what pushed peak memory over the line.
                    let to_four = match crate::config::get().q6_to_q4 {
                        Some("all") => true,
                        Some("v") => t.name.contains("attn_v"),
                        Some("down") => t.name.contains("ffn_down"),
                        _ => false,
                    };
                    if crate::config::get().down_q5 && t.name.contains("ffn_down") {
                        // Five bits for `ffn_down`: four bits here breaks three answers and moves
                        // logits by 17,8, six bits costs 11,4 ms per thread. This is the middle
                        // point, and it runs through the reference row path until a kernel exists.
                        let raw = g.read_tensor(path, &t.name)?;
                        let f = crate::dequant::dequant_q6_k(&raw);
                        mats.insert(
                            t.name.clone(),
                            Mat::Q5K(crate::q5k::pack_f32(&f, rows, cols)),
                        );
                        continue;
                    }
                    if to_four {
                        // Six bits to four: the same tensor, a third fewer bytes, and the harness
                        // says whether the answers survive. Not applied to `token_embd`, which has
                        // its own switches and is measured on its own.
                        let raw = g.read_tensor(path, &t.name)?;
                        let f = crate::dequant::dequant_q6_k(&raw);
                        mats.insert(
                            t.name.clone(),
                            Mat::Q4KV2(crate::q4k_v2::pack_f32(&f, rows, cols)),
                        );
                        continue;
                    }
                    let m = if crate::config::get().q6k_v2 {
                        let mut r = g.tensor_reader(path, &t.name)?;
                        Mat::Q6KV2(crate::q6k_v2::pack_stream(&mut r, rows, cols)?)
                    } else {
                        let raw = g.read_tensor(path, &t.name)?;
                        Mat::Q6K(pack_q6_k(&raw, rows, cols))
                    };
                    mats.insert(t.name.clone(), m);
                }
                other => {
                    let bs = match crate::formats::block_size(other) {
                        Some(b) => b,
                        None => {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                format!("tensor {} has unsupported type {other}", t.name),
                            ))
                        }
                    };
                    let bv = crate::formats::block_values(other);
                    let raw = g.read_tensor(path, &t.name)?;
                    let row_bytes = (cols / bv) * bs;
                    mats.insert(
                        t.name.clone(),
                        Mat::Raw {
                            raw,
                            kind: other.to_string(),
                            rows,
                            cols,
                            row_bytes,
                        },
                    );
                }
            }
        }

        fn take<T>(map: &mut HashMap<String, T>, n: &str) -> io::Result<T> {
            map.remove(n)
                .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("no tensor {n}")))
        }

        let tok_embd = take(&mut mats, "token_embd.weight")?;
        let output = mats.remove("output.weight");
        let out_norm = take(&mut f32s, "output_norm.weight")?;
        let mut layers = Vec::with_capacity(cfg.n_layer);
        let mut phi2 = None;
        let mut gemma = None;
        if is_gemma {
            let mut post_attn = Vec::with_capacity(cfg.n_layer);
            let mut post_ffw = Vec::with_capacity(cfg.n_layer);
            for i in 0..cfg.n_layer {
                let b = |s: &str| format!("blk.{i}.{s}");
                layers.push(Layer {
                    attn_norm: take(&mut f32s, &b("attn_norm.weight"))?,
                    wq: take(&mut mats, &b("attn_q.weight"))?,
                    q_norm: None,
                    wk: take(&mut mats, &b("attn_k.weight"))?,
                    k_norm: None,
                    wv: take(&mut mats, &b("attn_v.weight"))?,
                    qbias: None,
                    kbias: None,
                    vbias: None,
                    wo: take(&mut mats, &b("attn_output.weight"))?,
                    ffn_norm: take(&mut f32s, &b("ffn_norm.weight"))?,
                    gate: take(&mut mats, &b("ffn_gate.weight"))?,
                    up: take(&mut mats, &b("ffn_up.weight"))?,
                    down: take(&mut mats, &b("ffn_down.weight"))?,
                });
                // Gemma 1 has neither of these; Gemma 2 has both, on every layer.
                if let Some(v) = f32s.remove(&b("post_attention_norm.weight")) {
                    post_attn.push(v);
                }
                if let Some(v) = f32s.remove(&b("post_ffw_norm.weight")) {
                    post_ffw.push(v);
                }
            }
            gemma = Some(GemmaArch {
                post_attn_norm: (!post_attn.is_empty()).then_some(post_attn),
                post_ffw_norm: (!post_ffw.is_empty()).then_some(post_ffw),
                embed_scale: (cfg.n_embd as f32).sqrt(),
                attn_cap: match g.kv.get(&p("attn_logit_softcapping")) {
                    Some(Value::F(v)) if *v > 0.0 => Some(*v as f32),
                    _ => None,
                },
                logit_cap: match g.kv.get(&p("final_logit_softcapping")) {
                    Some(Value::F(v)) if *v > 0.0 => Some(*v as f32),
                    _ => None,
                },
                window: match g.kv.get(&p("attention.sliding_window")) {
                    Some(Value::U(v)) if *v > 0 => Some(*v as usize),
                    _ => None,
                },
            });
        }
        if is_phi2 || arch == "stablelm" {
            let mut pls = Vec::with_capacity(cfg.n_layer);
            for i in 0..cfg.n_layer {
                let b = |s: &str| format!("blk.{i}.{s}");
                // Phi-2 stores q, k and v in one matrix; StableLM ships them apart.
                let name = b("attn_qkv.weight");
                let (wq, wk, wv, qbias, kbias, vbias);
                if g.tensor(&name).is_none() {
                    wq = take(&mut mats, &b("attn_q.weight"))?;
                    wk = take(&mut mats, &b("attn_k.weight"))?;
                    wv = take(&mut mats, &b("attn_v.weight"))?;
                    qbias = f32s.remove(&b("attn_q.bias"));
                    kbias = f32s.remove(&b("attn_k.bias"));
                    vbias = f32s.remove(&b("attn_v.bias"));
                    let attn_norm_b = take(&mut f32s, &b("attn_norm.bias"))?;
                    let ffn_norm = match (
                        f32s.remove(&b("ffn_norm.weight")),
                        f32s.remove(&b("ffn_norm.bias")),
                    ) {
                        (Some(w), Some(bias)) => Some((w, bias)),
                        _ => None,
                    };
                    let empty = || Mat::F32 {
                        data: Vec::new(),
                        rows: 0,
                        cols: 0,
                    };
                    layers.push(Layer {
                        attn_norm: take(&mut f32s, &b("attn_norm.weight"))?,
                        wq,
                        q_norm: None,
                        wk,
                        k_norm: None,
                        wv,
                        qbias,
                        kbias,
                        vbias,
                        wo: take(&mut mats, &b("attn_output.weight"))?,
                        ffn_norm: Vec::new(),
                        gate: mats.remove(&b("ffn_gate.weight")).unwrap_or_else(empty),
                        up: take(&mut mats, &b("ffn_up.weight"))?,
                        down: take(&mut mats, &b("ffn_down.weight"))?,
                    });
                    pls.push(Phi2Layer {
                        attn_norm_b,
                        ffn_norm,
                        wo_bias: f32s.remove(&b("attn_output.bias")).unwrap_or_default(),
                        up_bias: f32s.remove(&b("ffn_up.bias")).unwrap_or_default(),
                        down_bias: f32s.remove(&b("ffn_down.bias")).unwrap_or_default(),
                    });
                    continue;
                }
                let t = g.tensor(&name).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::NotFound, format!("no tensor {name}"))
                })?;
                let raw = g.read_tensor(path, &name)?;
                let cols = t.cols() as usize;
                let rows_total = t.rows() as usize;
                if !rows_total.is_multiple_of(3) {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "{name} has {rows_total} rows, not a multiple of the three projections"
                        ),
                    ));
                }
                let part = rows_total / 3;
                let bs = crate::formats::block_size(t.kind).ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("{name}: type {}", t.kind),
                    )
                })?;
                let bv = crate::formats::block_values(t.kind);
                let rb = (cols / bv) * bs;
                let split = |k: usize| -> io::Result<Mat> {
                    let from = k * part * rb;
                    mat_from_raw(
                        t.kind,
                        raw[from..from + part * rb].to_vec(),
                        part,
                        cols,
                        force_raw,
                    )
                };
                let (wq, wk, wv) = (split(0)?, split(1)?, split(2)?);
                let (qbias, kbias, vbias) = match f32s.remove(&b("attn_qkv.bias")) {
                    Some(v) if v.len() == 3 * part => (
                        Some(v[..part].to_vec()),
                        Some(v[part..2 * part].to_vec()),
                        Some(v[2 * part..].to_vec()),
                    ),
                    Some(v) => {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!(
                                "{} has {} values, the projection has {}",
                                b("attn_qkv.bias"),
                                v.len(),
                                3 * part
                            ),
                        ))
                    }
                    None => (None, None, None),
                };
                let attn_norm_b = take(&mut f32s, &b("attn_norm.bias"))?;
                layers.push(Layer {
                    attn_norm: take(&mut f32s, &b("attn_norm.weight"))?,
                    wq,
                    q_norm: None,
                    wk,
                    k_norm: None,
                    wv,
                    qbias,
                    kbias,
                    vbias,
                    wo: take(&mut mats, &b("attn_output.weight"))?,
                    // Phi-2 normalises once per layer and the FFN reads that same tensor.
                    ffn_norm: Vec::new(),
                    gate: Mat::F32 {
                        data: Vec::new(),
                        rows: 0,
                        cols: 0,
                    },
                    up: take(&mut mats, &b("ffn_up.weight"))?,
                    down: take(&mut mats, &b("ffn_down.weight"))?,
                });
                let ffn_norm = if arch == "stablelm" {
                    match (
                        f32s.remove(&b("ffn_norm.weight")),
                        f32s.remove(&b("ffn_norm.bias")),
                    ) {
                        (Some(w), Some(bias)) => Some((w, bias)),
                        _ => None,
                    }
                } else {
                    None
                };
                pls.push(Phi2Layer {
                    attn_norm_b,
                    ffn_norm,
                    wo_bias: take(&mut f32s, &b("attn_output.bias"))?,
                    up_bias: take(&mut f32s, &b("ffn_up.bias"))?,
                    down_bias: take(&mut f32s, &b("ffn_down.bias"))?,
                });
            }
            phi2 = Some(Phi2Arch {
                n_rot: match g.kv.get(&format!("{arch}.rope.dimension_count")) {
                    Some(Value::U(v)) => *v as usize,
                    _ => cfg.head_dim,
                },
                layers: pls,
                out_norm_b: take(&mut f32s, "output_norm.bias")?,
                out_bias: f32s.remove("output.bias"),
            });
        }
        for i in 0..cfg.n_layer {
            if is_phi2 || is_gemma || arch == "stablelm" {
                break;
            }
            let b = |s: &str| format!("blk.{i}.{s}");
            layers.push(Layer {
                attn_norm: take(&mut f32s, &b("attn_norm.weight"))?,
                wq: take(&mut mats, &b("attn_q.weight"))?,
                q_norm: f32s.remove(&b("attn_q_norm.weight")),
                wk: take(&mut mats, &b("attn_k.weight"))?,
                k_norm: f32s.remove(&b("attn_k_norm.weight")),
                wv: take(&mut mats, &b("attn_v.weight"))?,
                qbias: f32s.remove(&b("attn_q.bias")),
                kbias: f32s.remove(&b("attn_k.bias")),
                vbias: f32s.remove(&b("attn_v.bias")),
                wo: take(&mut mats, &b("attn_output.weight"))?,
                ffn_norm: take(&mut f32s, &b("ffn_norm.weight"))?,
                gate: take(&mut mats, &b("ffn_gate.weight"))?,
                up: take(&mut mats, &b("ffn_up.weight"))?,
                down: take(&mut mats, &b("ffn_down.weight"))?,
            });
        }

        for (i, l) in layers.iter().enumerate() {
            for (name, bias, rows) in [
                ("attn_q.bias", &l.qbias, l.wq.rows()),
                ("attn_k.bias", &l.kbias, l.wk.rows()),
                ("attn_v.bias", &l.vbias, l.wv.rows()),
            ] {
                if let Some(bias) = bias {
                    if bias.len() != rows {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!(
                                "blk.{i}.{name} has {} values, the projection has {rows} rows",
                                bias.len()
                            ),
                        ));
                    }
                }
            }
        }

        // A gguf can carry `rope.scaling` too: `linear` divides the position, `yarn` carries its own
        // frequency blend, and everything else is refused rather than run at the plain angles.
        let rope = rope_scaling_for(&g.kv, &arch)?;
        let resid_scaled = matches!(
            g.kv.get(&format!("{arch}.residual_scaling")),
            Some(crate::gguf::Value::Bool(true))
        );
        let resid_scale = if resid_scaled {
            1.0 / (cfg.n_layer as f32).sqrt()
        } else {
            1.0
        };
        let lora = match crate::config::get().lora {
            None => None,
            Some(path) => Some(
                crate::lora::Lora::load(path)
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?,
            ),
        };
        if lora.is_some() && (phi2.is_some() || gemma.is_some()) {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "LLM_RS_LORA is wired for llama/qwen dense blocks; phi2 and gemma are refused rather than \
                 loaded with an adapter that would never be applied",
            ));
        }
        Ok(Model {
            cfg,
            tok_embd,
            output,
            layers,
            out_norm,
            phi2,
            gemma,
            ds2,
            rope_pos_scale: rope.pos_scale,
            rope_yarn: rope.yarn,
            rope_llama3: None,
            resid_scale,
            lora,
        })
    }

    /// One decode step: returns logits for the next token.
    pub fn forward(&self, token: u32, pos: usize, kv: &mut Kv) -> Vec<f32> {
        self.forward_pooled(token, pos, kv, None)
    }

    /// The same step, also returning which experts the router picked, for `expert_cache::simulate`.
    ///
    /// Only a mixture model has routing; every other family returns an empty trace rather than an error,
    /// because a caller that asks a dense model for its routing has asked a question with the answer "none"
    /// and not made a mistake.
    pub fn forward_routing(
        &self,
        token: u32,
        pos: usize,
        kv: &mut Kv,
        pool: Option<&Pool>,
    ) -> (Vec<f32>, Vec<crate::expert_cache::ExpertId>) {
        if let Some(d) = &self.ds2 {
            let mut log = Vec::new();
            let out = d.forward_logging_public(token, pos, pool, Some(&mut log));
            return (out, log);
        }
        (self.forward_pooled(token, pos, kv, pool), Vec::new())
    }

    /// Same step, splitting every matmul across the pool when one is given.
    pub fn forward_pooled(
        &self,
        token: u32,
        pos: usize,
        kv: &mut Kv,
        pool: Option<&Pool>,
    ) -> Vec<f32> {
        if let Some(ga) = &self.gemma {
            return self.forward_gemma(token, pos, kv, pool, ga);
        }
        if let Some(pa) = &self.phi2 {
            return self.forward_phi2(token, pos, kv, pool, pa);
        }
        if let Some(d) = &self.ds2 {
            return d.forward_logging_public(token, pos, pool, None);
        }
        let c = &self.cfg;
        let q_dim = c.n_head * c.head_dim;
        let _kv_dim = c.n_head_kv * c.head_dim;

        #[inline]
        fn mm(m: &Mat, act: &ActQ8, pool: Option<&Pool>) -> Vec<f32> {
            let timed = phase::enabled();
            let t0 = std::time::Instant::now();
            let out = match pool {
                Some(p) => p.gemv_mat(m, act),
                // No pool: go through the backend seam so a device implementation can take over
                // without touching the layer code. The CPU backend calls this same `Mat::gemv`.
                None => crate::backend::active().gemv(m, act),
            };
            if timed {
                let ns = t0.elapsed().as_nanos();
                phase::add(&phase::MATMUL, ns);
                let bytes = m.read_bytes();
                phase::BYTES.fetch_add(bytes as u64, std::sync::atomic::Ordering::Relaxed);
                phase::CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let rows = m.rows();
                if rows < 1500 {
                    phase::add(&phase::SMALL_NS, ns);
                    phase::SMALL_B.fetch_add(bytes as u64, std::sync::atomic::Ordering::Relaxed);
                } else if rows < 4000 {
                    phase::add(&phase::MED_NS, ns);
                    phase::MED_B.fetch_add(bytes as u64, std::sync::atomic::Ordering::Relaxed);
                } else {
                    phase::add(&phase::LARGE_NS, ns);
                    phase::LARGE_B.fetch_add(bytes as u64, std::sync::atomic::Ordering::Relaxed);
                }
                match m {
                    Mat::Q4K(_) | Mat::Q4KV2(_) => phase::add(&phase::Q4, ns),
                    Mat::Q6K(_) | Mat::Q6KV2(_) => phase::add(&phase::Q6, ns),
                    _ => phase::add(&phase::OTH, ns),
                }
            }
            out
        }
        let mut x = self.tok_embd.row(token as usize);
        // Reused across heads and layers: the per token path should not allocate.
        let mut head_buf = vec![0f32; c.head_dim];
        let mut attn = vec![0f32; q_dim];
        let mut scores = vec![0f32; kv.ctx().min(pos + 1).max(1)];
        let rope_table = self.rope_table(pos as f32, c.head_dim, c.rope_base);

        for (li, layer) in self.layers.iter().enumerate() {
            let h = rmsnorm(&x, &layer.attn_norm, c.eps);
            let ha = quantize(&h);

            // One round trip for the three projections that share `ha`.
            let (mut q, mut k, mut v) = match pool {
                Some(p) => {
                    let g0 = std::time::Instant::now();
                    let mut outs = p.gemv_group(&[&layer.wq, &layer.wk, &layer.wv], &ha);
                    if phase::enabled() {
                        let ns = g0.elapsed().as_nanos();
                        phase::add(&phase::MATMUL, ns);
                        phase::add(&phase::Q4, ns);
                    }
                    let v = outs.pop().unwrap();
                    let k = outs.pop().unwrap();
                    let q = outs.pop().unwrap();
                    (q, k, v)
                }
                None => (
                    mm(&layer.wq, &ha, pool),
                    mm(&layer.wk, &ha, pool),
                    mm(&layer.wv, &ha, pool),
                ),
            };

            if let Some(l) = &self.lora {
                l.apply(li, "attn_q", &h, &mut q);
                l.apply(li, "attn_k", &h, &mut k);
                l.apply(li, "attn_v", &h, &mut v);
            }
            add_bias(&mut q, &layer.qbias);
            add_bias(&mut k, &layer.kbias);
            add_bias(&mut v, &layer.vbias);

            let attn_t0 = std::time::Instant::now();
            for hh in 0..c.n_head {
                let s = hh * c.head_dim;
                let head = &mut q[s..s + c.head_dim];
                if let Some(n) = &layer.q_norm {
                    rmsnorm_into(head, n, c.eps, &mut head_buf);
                    head.copy_from_slice(&head_buf);
                }
                rope_with_style(head, &rope_table, c.rope_interleaved);
            }
            for hh in 0..c.n_head_kv {
                let s = hh * c.head_dim;
                let head = &mut k[s..s + c.head_dim];
                if let Some(n) = &layer.k_norm {
                    rmsnorm_into(head, n, c.eps, &mut head_buf);
                    head.copy_from_slice(&head_buf);
                }
                rope_with_style(head, &rope_table, c.rope_interleaved);
            }

            kv.store(li, pos, &k, &v);
            if li + 1 == self.layers.len() {
                kv.set_len(pos + 1);
            }

            let group = c.n_head / c.n_head_kv;
            attn.iter_mut().for_each(|v| *v = 0.0);
            if scores.len() < pos + 1 {
                scores.resize(pos + 1, 0.0);
            }
            for hh in 0..c.n_head {
                let kvh = hh / group;
                let qh = &q[hh * c.head_dim..(hh + 1) * c.head_dim];
                let inv = 1.0 / (c.head_dim as f32).sqrt();
                let hd = c.head_dim;
                kv.scores(li, kvh, hd, Span::upto(pos), qh, &mut scores[..pos + 1]);
                for v in scores[..pos + 1].iter_mut() {
                    *v *= inv;
                }
                softmax_inplace(&mut scores[..pos + 1]);
                let out = &mut attn[hh * hd..(hh + 1) * hd];
                kv.accumulate(li, kvh, hd, 0, pos, &scores[..pos + 1], out);
            }

            if phase::enabled() {
                phase::add(&phase::ATTN, attn_t0.elapsed().as_nanos());
            }

            let mut ao = mm(&layer.wo, &quantize(&attn), pool);
            if let Some(l) = &self.lora {
                l.apply(li, "attn_output", &attn, &mut ao);
            }
            let rs = self.resid_scale;
            for i in 0..c.n_embd {
                x[i] += rs * ao[i];
            }

            let h2 = rmsnorm(&x, &layer.ffn_norm, c.eps);
            let ha2 = quantize(&h2);
            let (mut gate, mut up) = match pool {
                Some(p) => {
                    let g1 = std::time::Instant::now();
                    let mut outs = p.gemv_group(&[&layer.gate, &layer.up], &ha2);
                    if phase::enabled() {
                        let ns = g1.elapsed().as_nanos();
                        phase::add(&phase::MATMUL, ns);
                        phase::add(&phase::Q4, ns);
                    }
                    let up = outs.pop().unwrap();
                    (outs.pop().unwrap(), up)
                }
                None => (mm(&layer.gate, &ha2, pool), mm(&layer.up, &ha2, pool)),
            };
            if let Some(l) = &self.lora {
                l.apply(li, "ffn_gate", &h2, &mut gate);
                l.apply(li, "ffn_up", &h2, &mut up);
            }
            let act: Vec<f32> = gate.iter().zip(&up).map(|(g, u)| silu(*g) * u).collect();
            let mut down = mm(&layer.down, &quantize(&act), pool);
            if let Some(l) = &self.lora {
                l.apply(li, "ffn_down", &act, &mut down);
            }
            for i in 0..c.n_embd {
                x[i] += rs * down[i];
            }
        }

        let xf = rmsnorm(&x, &self.out_norm, c.eps);
        let last = quantize(&xf);
        // Diagnostic: the logits matrix runs 37% below its standalone rate inside the model.
        // Running it twice separates "the kernel is slow here" from "the first pass pays for
        // something" (page faults, TLB, a cold output buffer).
        let twice = {
            static TWICE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *TWICE.get_or_init(|| crate::config::get().logits_twice)
        };
        if twice {
            let t0 = std::time::Instant::now();
            let first = mm(self.lm(), &last, pool);
            let first_ms = t0.elapsed().as_secs_f64() * 1e3;
            let t1 = std::time::Instant::now();
            let second = mm(self.lm(), &last, pool);
            let second_ms = t1.elapsed().as_secs_f64() * 1e3;
            if phase::enabled() {
                eprintln!("logits pass 1 {first_ms:.2} ms, pass 2 {second_ms:.2} ms");
            }
            std::hint::black_box(&first);
            second
        } else {
            mm(self.lm(), &last, pool)
        }
    }

    /// The matrix the logits come from: a separate `output.weight` when the file has one, and the
    /// tied embedding otherwise.
    #[inline]
    /// Run the first `n_layer` layers and then the head, for a draft model that is a slice of this one.
    ///
    /// This is `forward` with the layer loop stopped early. It is its own method rather than a flag because a
    /// slice draft shares the cache with the target: it must write only the rows of the layers it ran, and a
    /// slice that filled every entry would leave the target reading keys it never computed.
    ///
    /// `n_layer` is clamped to the model's depth. The head is the target's own `out_norm` and `lm_head`, because
    /// a truncated stack has no head and inventing one would change the distribution the draft is approximating.
    /// The same early-stopped stack, starting from a caller-supplied embedding row instead of a
    /// token id. This is the seam an image path needs: everything below the embedding table is
    /// identical, so an injected vector travels exactly the path a real token would.
    pub fn forward_layers(&self, token: u32, pos: usize, n_layer: usize, kv: &mut Kv) -> Vec<f32> {
        self.forward_layers_embedding(self.tok_embd.row(token as usize), pos, n_layer, kv)
    }

    /// The embedding row for a token id, without running anything.
    pub fn embed(&self, token: u32) -> Vec<f32> {
        self.tok_embd.row(token as usize)
    }

    /// A full forward pass that starts from an embedding vector rather than a token id.
    ///
    /// Returns logits, like [`Model::forward`]. Feeding `embed(t)` here must reproduce
    /// `forward(t, ..)` bit for bit; a test asserts exactly that. The width check is explicit
    /// because a projector that does not match the text model must fail loudly, not truncate.
    pub fn forward_embedding(&self, x: Vec<f32>, pos: usize, kv: &mut Kv) -> Vec<f32> {
        assert_eq!(
            x.len(),
            self.cfg.n_embd,
            "embedding width {} does not match the model's {}",
            x.len(),
            self.cfg.n_embd
        );
        self.forward_layers_embedding(x, pos, self.layers.len(), kv)
    }

    /// Full forward pass writing KV through the pooled block cache.
    ///
    /// Supports the llama-style dense decoder all layers; the gemma, phi2 and
    /// ds2 bodies have their own caches and return an error here.
    /// Run one token for each sequence in `jobs` through the same layer loop, batching the
    /// matmuls when `mat_pool` has workers. Each token keeps its own KV table and position, and
    /// the arithmetic per token is unchanged, so outputs match [`Self::forward_blocks`] exactly.
    pub fn forward_blocks_batch(
        &self,
        jobs: &[(u32, usize)],
        kv_pool: &mut crate::kv_pool::KvPool,
        tables: &mut [&mut crate::kv_pool::BlockTable],
        mat_pool: Option<&Pool>,
    ) -> Result<Vec<Vec<f32>>, String> {
        if self.gemma.is_some() || self.phi2.is_some() || self.ds2.is_some() {
            return Err("forward_blocks supports llama-style decoders only".to_string());
        }
        if jobs.is_empty() {
            return Ok(Vec::new());
        }
        assert_eq!(jobs.len(), tables.len(), "one table per job");
        let c = &self.cfg;
        let n_layer = self.layers.len();
        let q_dim = c.n_head * c.head_dim;
        let inv = 1.0 / (c.head_dim as f32).sqrt();
        let group = c.n_head / c.n_head_kv;
        let rs = self.resid_scale;
        let ropes: Vec<Vec<(f32, f32)>> = jobs
            .iter()
            .map(|&(_, pos)| self.rope_table(pos as f32, c.head_dim, c.rope_base))
            .collect();
        let mut xs: Vec<Vec<f32>> = jobs
            .iter()
            .map(|&(tok, _)| self.tok_embd.row(tok as usize))
            .collect();
        let mut head_buf = vec![0f32; c.head_dim];

        for (li, layer) in self.layers.iter().enumerate().take(n_layer) {
            let hs: Vec<Vec<f32>> = xs
                .iter()
                .map(|x| rmsnorm(x, &layer.attn_norm, c.eps))
                .collect();
            let acts: Vec<ActQ8> = hs.iter().map(|h| quantize(h)).collect();
            let mut qkv = self.mm_batch_shared(&[&layer.wq, &layer.wk, &layer.wv], &acts, mat_pool);
            let mut vs = qkv.pop().expect("v output");
            let mut ks = qkv.pop().expect("k output");
            let mut qs = qkv.pop().expect("q output");
            for i in 0..jobs.len() {
                if let Some(l) = &self.lora {
                    l.apply(li, "attn_q", &hs[i], &mut qs[i]);
                    l.apply(li, "attn_k", &hs[i], &mut ks[i]);
                    l.apply(li, "attn_v", &hs[i], &mut vs[i]);
                }
                add_bias(&mut qs[i], &layer.qbias);
                add_bias(&mut ks[i], &layer.kbias);
                add_bias(&mut vs[i], &layer.vbias);
                for hh in 0..c.n_head {
                    let s = hh * c.head_dim;
                    let head = &mut qs[i][s..s + c.head_dim];
                    if let Some(nb) = &layer.q_norm {
                        rmsnorm_into(head, nb, c.eps, &mut head_buf);
                        head.copy_from_slice(&head_buf);
                    }
                    rope_with_style(head, &ropes[i], c.rope_interleaved);
                }
                for hh in 0..c.n_head_kv {
                    let s = hh * c.head_dim;
                    let head = &mut ks[i][s..s + c.head_dim];
                    if let Some(nb) = &layer.k_norm {
                        rmsnorm_into(head, nb, c.eps, &mut head_buf);
                        head.copy_from_slice(&head_buf);
                    }
                    rope_with_style(head, &ropes[i], c.rope_interleaved);
                }
                tables[i].store(kv_pool, li, jobs[i].1, &ks[i], &vs[i])?;
            }

            let mut attns = Vec::with_capacity(jobs.len());
            for i in 0..jobs.len() {
                let pos = jobs[i].1;
                let mut scores = vec![0f32; pos + 1];
                let mut attn = vec![0f32; q_dim];
                for hh in 0..c.n_head {
                    let kvh = hh / group;
                    let hd = c.head_dim;
                    let qh = &qs[i][hh * hd..(hh + 1) * hd];
                    kv_pool.scores(
                        tables[i],
                        li,
                        (kvh, hd),
                        Span::upto(pos),
                        qh,
                        &mut scores[..pos + 1],
                    );
                    for sc in scores[..pos + 1].iter_mut() {
                        *sc *= inv;
                    }
                    softmax_inplace(&mut scores[..pos + 1]);
                    let out = &mut attn[hh * hd..(hh + 1) * hd];
                    kv_pool.accumulate(
                        tables[i],
                        li,
                        (kvh, hd),
                        Span::upto(pos),
                        &scores[..pos + 1],
                        out,
                    );
                }
                attns.push(attn);
            }
            let attn_acts: Vec<ActQ8> = attns.iter().map(|a| quantize(a)).collect();
            let mut attn_out = self.mm_batch(&layer.wo, &attn_acts, mat_pool);
            for i in 0..jobs.len() {
                if let Some(l) = &self.lora {
                    l.apply(li, "attn_output", &attns[i], &mut attn_out[i]);
                }
                for j in 0..c.n_embd {
                    xs[i][j] += rs * attn_out[i][j];
                }
            }

            let hs2: Vec<Vec<f32>> = xs
                .iter()
                .map(|x| rmsnorm(x, &layer.ffn_norm, c.eps))
                .collect();
            let acts2: Vec<ActQ8> = hs2.iter().map(|h| quantize(h)).collect();
            let mut gu = self.mm_batch_shared(&[&layer.gate, &layer.up], &acts2, mat_pool);
            let mut up = gu.pop().expect("up output");
            let mut gate = gu.pop().expect("gate output");
            let mut down_acts = Vec::with_capacity(jobs.len());
            let mut down_raw = Vec::with_capacity(jobs.len());
            for i in 0..jobs.len() {
                if let Some(l) = &self.lora {
                    l.apply(li, "ffn_gate", &hs2[i], &mut gate[i]);
                    l.apply(li, "ffn_up", &hs2[i], &mut up[i]);
                }
                let act: Vec<f32> = gate[i]
                    .iter()
                    .zip(&up[i])
                    .map(|(g, u)| silu(*g) * u)
                    .collect();
                down_acts.push(quantize(&act));
                down_raw.push(act);
            }
            let mut down = self.mm_batch(&layer.down, &down_acts, mat_pool);
            for i in 0..jobs.len() {
                if let Some(l) = &self.lora {
                    l.apply(li, "ffn_down", &down_raw[i], &mut down[i]);
                }
                for j in 0..c.n_embd {
                    xs[i][j] += rs * down[i][j];
                }
            }
        }

        let norms: Vec<ActQ8> = xs
            .iter()
            .map(|x| quantize(&rmsnorm(x, &self.out_norm, c.eps)))
            .collect();
        Ok(self.mm_batch(self.lm(), &norms, mat_pool))
    }

    pub fn forward_blocks(
        &self,
        token: u32,
        pos: usize,
        pool: &mut crate::kv_pool::KvPool,
        table: &mut crate::kv_pool::BlockTable,
    ) -> Result<Vec<f32>, String> {
        if self.gemma.is_some() || self.phi2.is_some() || self.ds2.is_some() {
            return Err("forward_blocks supports llama-style decoders only".to_string());
        }
        let x = self.tok_embd.row(token as usize);
        let mut view = crate::kv_pool::PooledKv::new(pool, table);
        self.forward_layers_with(x, pos, self.layers.len(), &mut view)
    }

    pub fn forward_layers_embedding(
        &self,
        x: Vec<f32>,
        pos: usize,
        n_layer: usize,
        kv: &mut Kv,
    ) -> Vec<f32> {
        self.forward_layers_with(x, pos, n_layer, kv)
            .unwrap_or_else(|e| panic!("flat KV cache store failed: {e}"))
    }

    fn forward_layers_with<K: crate::kv_pool::KvBackend>(
        &self,
        mut x: Vec<f32>,
        pos: usize,
        n_layer: usize,
        kv: &mut K,
    ) -> Result<Vec<f32>, String> {
        let c = &self.cfg;
        let n = n_layer.min(self.layers.len());
        let q_dim = c.n_head * c.head_dim;
        let _kv_dim = c.n_head_kv * c.head_dim;
        let inv = 1.0 / (c.head_dim as f32).sqrt();
        let group = c.n_head / c.n_head_kv;

        let mut scores = Vec::new();
        let mut attn = vec![0f32; q_dim];
        // Sized like `forward` does: `rmsnorm_into` writes as many values as `out` holds, so an empty buffer
        // panics on the first QK-normed head. Qwen3 carries one, and every model with `attn_q_norm` hit this
        // path through `forward_layers` while `forward` kept working, which is why it survived.
        let mut head_buf = vec![0f32; c.head_dim];
        let rope_table = self.rope_table(pos as f32, c.head_dim, c.rope_base);

        for (li, layer) in self.layers.iter().enumerate().take(n) {
            let h = rmsnorm(&x, &layer.attn_norm, c.eps);
            let ha = quantize(&h);
            let mut q = layer.wq.gemv(&ha);
            let mut k = layer.wk.gemv(&ha);
            let mut v = layer.wv.gemv(&ha);
            if let Some(l) = &self.lora {
                l.apply(li, "attn_q", &h, &mut q);
                l.apply(li, "attn_k", &h, &mut k);
                l.apply(li, "attn_v", &h, &mut v);
            }
            add_bias(&mut q, &layer.qbias);
            add_bias(&mut k, &layer.kbias);
            add_bias(&mut v, &layer.vbias);

            for hh in 0..c.n_head {
                let s = hh * c.head_dim;
                let head = &mut q[s..s + c.head_dim];
                if let Some(nb) = &layer.q_norm {
                    rmsnorm_into(head, nb, c.eps, &mut head_buf);
                    head.copy_from_slice(&head_buf);
                }
                rope_with_style(head, &rope_table, c.rope_interleaved);
            }
            for hh in 0..c.n_head_kv {
                let s = hh * c.head_dim;
                let head = &mut k[s..s + c.head_dim];
                if let Some(nb) = &layer.k_norm {
                    rmsnorm_into(head, nb, c.eps, &mut head_buf);
                    head.copy_from_slice(&head_buf);
                }
                rope_with_style(head, &rope_table, c.rope_interleaved);
            }

            kv.store(li, pos, &k, &v)?;
            // Only the last layer this slice runs advances the cache, and only to `pos + 1`, so the target's
            // next pass starts where this one stopped.
            if li + 1 == n {
                kv.set_len(pos + 1);
            }

            attn.iter_mut().for_each(|v| *v = 0.0);
            if scores.len() < pos + 1 {
                scores.resize(pos + 1, 0.0);
            }
            for hh in 0..c.n_head {
                let kvh = hh / group;
                let qh = &q[hh * c.head_dim..(hh + 1) * c.head_dim];
                let hd = c.head_dim;
                kv.scores(li, (kvh, hd), Span::upto(pos), qh, &mut scores[..pos + 1]);
                for sc in scores[..pos + 1].iter_mut() {
                    *sc *= inv;
                }
                softmax_inplace(&mut scores[..pos + 1]);
                let out = &mut attn[hh * hd..(hh + 1) * hd];
                kv.accumulate(li, kvh, hd, 0, pos, &scores[..pos + 1], out);
            }

            let mut attn_out = layer.wo.gemv(&quantize(&attn));
            if let Some(l) = &self.lora {
                l.apply(li, "attn_output", &attn, &mut attn_out);
            }
            let rs = self.resid_scale;
            for i in 0..c.n_embd {
                x[i] += rs * attn_out[i];
            }

            let h2 = rmsnorm(&x, &layer.ffn_norm, c.eps);
            let ha2 = quantize(&h2);
            let (mut gate, mut up) = (layer.gate.gemv(&ha2), layer.up.gemv(&ha2));
            if let Some(l) = &self.lora {
                l.apply(li, "ffn_gate", &h2, &mut gate);
                l.apply(li, "ffn_up", &h2, &mut up);
            }
            let act: Vec<f32> = gate.iter().zip(&up).map(|(g, u)| silu(*g) * u).collect();
            let mut down = layer.down.gemv(&quantize(&act));
            if let Some(l) = &self.lora {
                l.apply(li, "ffn_down", &act, &mut down);
            }
            for i in 0..c.n_embd {
                x[i] += rs * down[i];
            }
        }

        let xf = rmsnorm(&x, &self.out_norm, c.eps);
        Ok(self.lm().gemv(&quantize(&xf)))
    }

    pub fn lm(&self) -> &Mat {
        self.output.as_ref().unwrap_or(&self.tok_embd)
    }

    /// One matmul with the phase accounting forward_pooled does, callable from any method.
    #[inline]
    fn mm1(&self, m: &Mat, act: &ActQ8, pool: Option<&Pool>) -> Vec<f32> {
        let timed = phase::enabled();
        let t0 = std::time::Instant::now();
        // One row through the pool costs a dispatch and a barrier per matrix, about 258 of them per
        // token, and measured 2,6x slower than the caller reading the row itself (spec 010). The
        // switch stays for the work that might make the pool worth it, not as a default.
        let out = match pool {
            Some(p) if crate::config::get().pool_batch1 => p.gemv_mat(m, act),
            _ => m.gemv(act),
        };
        if timed {
            let ns = t0.elapsed().as_nanos();
            phase::add(&phase::MATMUL, ns);
            phase::BYTES.fetch_add(m.read_bytes() as u64, std::sync::atomic::Ordering::Relaxed);
            phase::CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            match m {
                Mat::Q4K(_) | Mat::Q4KV2(_) => phase::add(&phase::Q4, ns),
                Mat::Q6K(_) | Mat::Q6KV2(_) => phase::add(&phase::Q6, ns),
                _ => phase::add(&phase::OTH, ns),
            }
        }
        out
    }

    /// One weight pass for a group of tokens when the pool can do it, otherwise one per token.
    /// The values are identical: the batched kernel keeps a separate accumulator per
    /// activation and the same accumulation order.
    fn mm_batch(&self, m: &Mat, acts: &[ActQ8], pool: Option<&Pool>) -> Vec<Vec<f32>> {
        let t0 = std::time::Instant::now();
        let r = self.mm_batch_inner(m, acts, pool);
        if phase::enabled() {
            phase::add(&phase::BATCH, t0.elapsed().as_nanos());
        }
        r
    }

    /// Several matrices that share the same activations: requantize the chunk once and reuse it.
    ///
    /// The attention block asks wq, wk and wv for the same [n, dim] activations, and the ffn block
    /// asks gate and up for the same ones again. Requantizing per matrix meant the same widening
    /// was done three times per block, 64 times per layer. The widening does not depend on the
    /// matrix, so it is hoisted here and each matrix walks the same widened chunk.
    fn mm_batch_shared(
        &self,
        mats: &[&Mat],
        acts: &[ActQ8],
        pool: Option<&Pool>,
    ) -> Vec<Vec<Vec<f32>>> {
        let wide: Vec<crate::q4k_v2::ActQ8K> = acts.iter().map(crate::q4k_v2::requantize).collect();
        mats.iter()
            .map(|m| self.mm_batch_from_wide(m, acts, &wide, pool))
            .collect()
    }

    fn mm_batch_from_wide(
        &self,
        m: &Mat,
        acts: &[ActQ8],
        wide: &[crate::q4k_v2::ActQ8K],
        pool: Option<&Pool>,
    ) -> Vec<Vec<f32>> {
        let n = acts.len();
        let mut out = Vec::with_capacity(n);
        let mut i = 0;
        while i < n {
            let rem = n - i;
            if let Some(p) = pool {
                let len = rem.min(4);
                if len >= 2 {
                    if let Some(v) = p.gemm_batch(m, &wide[i..i + len]) {
                        out.extend(v);
                        i += len;
                        continue;
                    }
                }
            }
            // Q4_K single-thread fused rows cover 2..=4 and 8 or 16; the 8/16 kernels are the
            // only wide ones with a lane-correct body, other widths fall back.
            if let Mat::Q4KV2(pack) = m {
                let mut len = rem.min(16);
                if len != 16 && len != 8 && rem > 8 {
                    len = 8;
                }
                if (2..=4).contains(&len) || len == 8 || len == 16 {
                    out.extend(crate::q4k_v2::gemm(pack, &wide[i..i + len]));
                    i += len;
                    continue;
                }
            }
            let len = rem.min(4);
            for a in &acts[i..i + len] {
                out.push(self.mm1(m, a, pool));
            }
            i += len;
        }
        out
    }

    fn mm_batch_inner(&self, m: &Mat, acts: &[ActQ8], pool: Option<&Pool>) -> Vec<Vec<f32>> {
        let mut out = Vec::with_capacity(acts.len());
        let mut i = 0;
        while i < acts.len() {
            let end = (i + 4).min(acts.len());
            let group = &acts[i..end];
            let mut done = false;
            if group.len() >= 2 {
                let wides: Vec<crate::q4k_v2::ActQ8K> =
                    group.iter().map(crate::q4k_v2::requantize).collect();
                if let Some(p) = pool {
                    if let Some(v) = p.gemm_batch(m, &wides) {
                        out.extend(v);
                        done = true;
                    }
                }
                // Without a worker pool the batched call used to give up here and run one
                // matvec per token, so two to four tokens walked the weights two to four times.
                // The fused wide kernel needs no pool, and using it is what makes batch decode
                // share a weight pass on a single thread.
                if !done {
                    match m {
                        Mat::Q4KV2(pack) => {
                            let len = wides.len();
                            if (2..=4).contains(&len) || len == 8 || len == 16 {
                                out.extend(crate::q4k_v2::gemm(pack, &wides));
                                done = true;
                            }
                        }
                        // The vocabulary projection is Q6_K and is a quarter of the weight
                        // traffic for a small model. Without a pool it ran once per slot, so
                        // eight slots streamed that matrix eight times per token.
                        Mat::Q6KV2(pack) if (2..=4).contains(&wides.len()) => {
                            let refs: Vec<&crate::q4k_v2::ActQ8K> = wides.iter().collect();
                            let cols = crate::q6k_v2::gemv4(pack, &refs);
                            let n = wides.len();
                            let mut per = vec![Vec::with_capacity(pack.rows); n];
                            for row in cols {
                                for k in 0..n {
                                    per[k].push(row[k]);
                                }
                            }
                            out.extend(per);
                            done = true;
                        }
                        _ => {}
                    }
                }
            }
            // The packed layouts above own their batched kernels. Everything else is a Q8
            // layout whose only batched path was this loop, one matvec per token: a five token
            // prompt on a T4 cost 2130 ms that way. One cuBLAS call for the whole group replaces
            // the loop when a device is present and returns None on every other build.
            // The module itself is behind `feature = "cuda"` and `unix`, so a build without
            // both has no `crate::cuda` to call: the aarch64 CI job caught this as
            // "cannot find `cuda` in the crate root" while every x86 build passed.
            #[cfg(all(feature = "cuda", unix))]
            if !done && group.len() >= 2 {
                if let Some(v) = crate::cuda::try_gemm_batch(m, group) {
                    out.extend(v);
                    done = true;
                }
            }
            if !done {
                for a in group {
                    out.push(self.mm1(m, a, pool));
                }
            }
            i = end;
        }
        out
    }

    /// Process a prompt in chunks, one weight matrix at a time across the whole chunk.
    ///
    /// The arithmetic per token is unchanged, so the logits are identical to calling
    /// `forward_pooled` once per token. What changes is the order: every token of the chunk
    /// uses a matrix before the next matrix is touched.
    ///
    /// This used to claim a chunk of eight reads the model once instead of eight times, and that
    /// prefill therefore costs 418 MB per token. Counting DRAM fills falsified it on 2026-12-05:
    /// a 54 token prompt moved 551,2 MB in total against a 397 MB model, and cutting the prompt to
    /// ten tokens still moved 411,8 MB. The weights already stream about once per prompt, so the
    /// chunk buys unpack amortisation at best, not traffic. Do not justify this loop with bytes.
    /// Whether a prompt of `need` tokens, starting at `used` in the cache, fits.
    ///
    /// The prompt is the one input that comes from outside the engine, and an over-long one used
    /// to write past a filled buffer and kill the process with an index panic. A caller can act
    /// on a message; it cannot act on a panic.
    pub fn check_prompt_fits(need: usize, used: usize, ctx: usize) -> Result<(), String> {
        if need == 0 {
            return Err("prompt is empty: there is nothing to prefill".to_string());
        }
        if used + need > ctx {
            return Err(format!(
                "prompt needs {} tokens and the context holds {ctx}, of which {used} are used",
                used + need
            ));
        }
        Ok(())
    }

    /// Write this layer's k and v into the cache, then run every head against the positions it is
    /// allowed to see. Shared by the blocks that differ only above and below attention.
    ///
    /// `softcap` is Gemma 2's, applied to the scores before the softmax; `window` is its sliding
    /// window, which limits the older layers to the last `window` positions.
    #[allow(clippy::too_many_arguments)]
    fn attend(
        &self,
        li: usize,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        kv: &mut Kv,
        attn: &mut [f32],
        scores: &mut Vec<f32>,
        pos: usize,
        softcap: Option<f32>,
        window: Option<usize>,
    ) {
        let c = &self.cfg;
        let _kv_dim = c.n_head_kv * c.head_dim;
        kv.store(li, pos, k, v);
        if li + 1 == self.layers.len() {
            kv.set_len(pos + 1);
        }
        let group = c.n_head / c.n_head_kv;
        let first = match window {
            Some(w) => (pos + 1).saturating_sub(w),
            None => 0,
        };
        attn.iter_mut().for_each(|v| *v = 0.0);
        if scores.len() < pos + 1 {
            scores.resize(pos + 1, 0.0);
        }
        let inv = 1.0 / (c.head_dim as f32).sqrt();
        let hd = c.head_dim;
        for hh in 0..c.n_head {
            let kvh = hh / group;
            let qh = &q[hh * hd..(hh + 1) * hd];
            kv.scores(
                li,
                kvh,
                hd,
                Span {
                    from: first,
                    to: pos,
                },
                qh,
                &mut scores[..pos + 1],
            );
            for v in scores[..pos + 1].iter_mut() {
                *v *= inv;
                if let Some(cap) = softcap {
                    *v = cap * (*v / cap).tanh();
                }
            }
            // Positions before the window still take part in the softmax: the reference caps
            // them, so they contribute nothing rather than shortening the denominator.
            for v in scores[..first].iter_mut() {
                *v = f32::NEG_INFINITY;
            }
            softmax_inplace(&mut scores[..pos + 1]);
            let out = &mut attn[hh * hd..(hh + 1) * hd];
            kv.accumulate(li, kvh, hd, first, pos, &scores[..pos + 1], out);
        }
    }

    /// Gemma's block: four RMS normalisations per layer, the embedding scaled by the square root
    /// of the hidden size, GeGLU, and, for Gemma 2, soft capped attention scores and logits with a
    /// sliding window on the even layers.
    fn forward_gemma(
        &self,
        token: u32,
        pos: usize,
        kv: &mut Kv,
        pool: Option<&Pool>,
        ga: &GemmaArch,
    ) -> Vec<f32> {
        let c = &self.cfg;
        let mut x = self.tok_embd.row(token as usize);
        for v in x.iter_mut() {
            *v *= ga.embed_scale;
        }
        let mut attn = vec![0f32; c.n_head * c.head_dim];
        let mut scores = vec![0f32; kv.ctx().min(pos + 1).max(1)];
        let mm = |m: &Mat, a: &ActQ8| match pool {
            Some(p) => p.gemv_mat(m, a),
            None => m.gemv(a),
        };

        for (li, layer) in self.layers.iter().enumerate() {
            let h = rmsnorm(&x, &layer.attn_norm, c.eps);
            let ha = quantize(&h);
            let mut q = mm(&layer.wq, &ha);
            let mut k = mm(&layer.wk, &ha);
            let v = mm(&layer.wv, &ha);
            for hh in 0..c.n_head {
                let s = hh * c.head_dim;
                rope_style(
                    &mut q[s..s + c.head_dim],
                    pos,
                    c.rope_base,
                    c.rope_interleaved,
                );
            }
            for hh in 0..c.n_head_kv {
                let s = hh * c.head_dim;
                rope_style(
                    &mut k[s..s + c.head_dim],
                    pos,
                    c.rope_base,
                    c.rope_interleaved,
                );
            }
            // Gemma 2 alternates: even layers are local, odd layers see the whole context.
            let window = match ga.window {
                Some(w) if li.is_multiple_of(2) => Some(w),
                _ => None,
            };
            self.attend(
                li,
                &q,
                &k,
                &v,
                kv,
                &mut attn,
                &mut scores,
                pos,
                ga.attn_cap,
                window,
            );
            let o = mm(&layer.wo, &quantize(&attn));
            match &ga.post_attn_norm {
                Some(norms) => {
                    let po = rmsnorm(&o, &norms[li], c.eps);
                    for (xi, p) in x.iter_mut().zip(&po) {
                        *xi += p;
                    }
                }
                None => {
                    for (xi, p) in x.iter_mut().zip(&o) {
                        *xi += p;
                    }
                }
            }

            let g = rmsnorm(&x, &layer.ffn_norm, c.eps);
            let hg = quantize(&g);
            let gate = mm(&layer.gate, &hg);
            let up = mm(&layer.up, &hg);
            let act: Vec<f32> = gate.iter().zip(&up).map(|(g, u)| gelu(*g) * u).collect();
            let d = mm(&layer.down, &quantize(&act));
            match &ga.post_ffw_norm {
                Some(norms) => {
                    let pd = rmsnorm(&d, &norms[li], c.eps);
                    for (xi, p) in x.iter_mut().zip(&pd) {
                        *xi += p;
                    }
                }
                None => {
                    for (xi, p) in x.iter_mut().zip(&d) {
                        *xi += p;
                    }
                }
            }
        }

        let xf = rmsnorm(&x, &self.out_norm, c.eps);
        let mut logits = mm(self.lm(), &quantize(&xf));
        if let Some(cap) = ga.logit_cap {
            for l in logits.iter_mut() {
                *l = cap * (*l / cap).tanh();
            }
        }
        logits
    }

    /// Phi-2's block: LayerNorm with a bias, a fused qkv split at load, GELU in a sequential FFN,
    /// and the FFN reading the same normalised tensor the attention saw.
    fn forward_phi2(
        &self,
        token: u32,
        pos: usize,
        kv: &mut Kv,
        pool: Option<&Pool>,
        pa: &Phi2Arch,
    ) -> Vec<f32> {
        let c = &self.cfg;
        let mut x = self.tok_embd.row(token as usize);
        let mut attn = vec![0f32; c.n_head * c.head_dim];
        let mut scores = vec![0f32; kv.ctx().min(pos + 1).max(1)];
        let mm = |m: &Mat, a: &ActQ8| {
            let timed = phase::enabled();
            let t0 = std::time::Instant::now();
            let out = match pool {
                Some(p) => p.gemv_mat(m, a),
                None => m.gemv(a),
            };
            if timed {
                let ns = t0.elapsed().as_nanos();
                phase::add(&phase::MATMUL, ns);
                phase::BYTES.fetch_add(m.read_bytes() as u64, std::sync::atomic::Ordering::Relaxed);
                phase::CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                match m {
                    Mat::Q4K(_) | Mat::Q4KV2(_) => phase::add(&phase::Q4, ns),
                    Mat::Q6K(_) | Mat::Q6KV2(_) => phase::add(&phase::Q6, ns),
                    _ => phase::add(&phase::OTH, ns),
                }
            }
            out
        };

        for (li, layer) in self.layers.iter().enumerate() {
            let pl = &pa.layers[li];
            // One normalisation per layer, shared by attention and the FFN.
            let xn = layernorm(&x, &layer.attn_norm, &pl.attn_norm_b, c.eps);
            let ha = quantize(&xn);
            let mut q = mm(&layer.wq, &ha);
            let mut k = mm(&layer.wk, &ha);
            let mut v = mm(&layer.wv, &ha);
            add_bias(&mut q, &layer.qbias);
            add_bias(&mut k, &layer.kbias);
            add_bias(&mut v, &layer.vbias);
            for hh in 0..c.n_head {
                let s = hh * c.head_dim;
                rope_partial(&mut q[s..s + c.head_dim], pos, c.rope_base, pa.n_rot);
            }
            for hh in 0..c.n_head_kv {
                let s = hh * c.head_dim;
                rope_partial(&mut k[s..s + c.head_dim], pos, c.rope_base, pa.n_rot);
            }

            self.attend(li, &q, &k, &v, kv, &mut attn, &mut scores, pos, None, None);

            let mut ao = mm(&layer.wo, &quantize(&attn));
            add_bias_opt(&mut ao, &pl.wo_bias);
            for (xi, a) in x.iter_mut().zip(&ao) {
                *xi += a;
            }

            // StableLM 3B normalises before the FFN; without that tensor the FFN reads the same
            // normalised input the attention used, which is the parallel residual layout.
            let ha2 = match &pl.ffn_norm {
                Some((w, bias)) => quantize(&layernorm(&x, w, bias, c.eps)),
                None => ha.clone(),
            };
            // StableLM keeps a gate and multiplies it with silu; Phi-2 has no gate and takes gelu on
            // the single projection. The tensor decides which block this is.
            let down = if layer.gate.rows() > 0 {
                let g = mm(&layer.gate, &ha2);
                let mut u = mm(&layer.up, &ha2);
                add_bias_opt(&mut u, &pl.up_bias);
                let act: Vec<f32> = g
                    .iter()
                    .zip(&u)
                    .map(|(a, b)| crate::model::silu(*a) * b)
                    .collect();
                mm(&layer.down, &quantize(&act))
            } else {
                let mut u = mm(&layer.up, &ha2);
                add_bias_opt(&mut u, &pl.up_bias);
                for v in u.iter_mut() {
                    *v = gelu(*v);
                }
                mm(&layer.down, &quantize(&u))
            };
            let mut down = down;
            add_bias_opt(&mut down, &pl.down_bias);
            for (xi, d) in x.iter_mut().zip(&down) {
                *xi += d;
            }
        }

        let xf = layernorm(&x, &self.out_norm, &pa.out_norm_b, c.eps);
        let mut logits = mm(self.lm(), &quantize(&xf));
        if let Some(b) = &pa.out_bias {
            for (l, b) in logits.iter_mut().zip(b) {
                *l += b;
            }
        }
        logits
    }

    pub fn prefill(
        &self,
        tokens: &[u32],
        kv: &mut Kv,
        pool: Option<&Pool>,
        batch: usize,
    ) -> Result<Vec<f32>, String> {
        let t_all = std::time::Instant::now();
        if self.phi2.is_some() || self.gemma.is_some() || self.ds2.is_some() {
            // The batched prefill paths are written for the Llama block. Phi-2 runs the same
            // single token step per position: correct, and slow only on long prompts.
            let mut logits = Vec::new();
            for (pos, &t) in tokens.iter().enumerate() {
                logits = self.forward_pooled(t, pos, kv, pool);
            }
            return Ok(logits);
        }
        let done = self.prefill_inner(tokens, kv, pool, batch, false);
        if phase::enabled() {
            phase::add(&phase::PREFILL, t_all.elapsed().as_nanos());
            phase::add(&phase::WAIT, crate::pool::take_wait_nanos() as u128);
        }
        done.map(|mut rows| rows.pop().unwrap_or_default())
    }

    /// The logits row for one hidden state.
    ///
    /// The head goes through the pooled gemv, the same dispatch `forward_pooled` uses, and not through `mm1`:
    /// measured on q4k, 130 head matvecs through `mm1` cost 1275 ms against 705 ms through this path, and the
    /// prefill tail is the only place that ever ran the head the slow way.
    fn head_row(&self, x: &[f32], pool: Option<&Pool>) -> Vec<f32> {
        let act = quantize(&rmsnorm(x, &self.out_norm, self.cfg.eps));
        let t0 = std::time::Instant::now();
        let out = match pool {
            Some(p) => p.gemv_mat(self.lm(), &act),
            None => self.lm().gemv(&act),
        };
        if phase::enabled() {
            phase::add(&phase::MATMUL, t0.elapsed().as_nanos());
            phase::BYTES.fetch_add(
                self.lm().read_bytes() as u64,
                std::sync::atomic::Ordering::Relaxed,
            );
            phase::CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        out
    }

    /// Prefill that keeps a row of logits for **every** position, not only the last.
    ///
    /// Verifying a draft needs the target's opinion at each drafted position, and [`Model::prefill`] keeps only
    /// the final row, so a speculative round had to call [`Model::forward`] once per position: the layer stack
    /// ran k+1 times for k+1 tokens, which is why speculation could not be faster than plain decoding. One pass
    /// over the batch runs the stack once. The head still runs once per position, because every position needs
    /// its own argmax and the head is one matvec per row.
    ///
    /// Rows come back for the final chunk only, so `batch` should be the number of tokens whose rows matter.
    /// That is the shape a caller verifying a draft wants.
    pub fn prefill_rows(
        &self,
        tokens: &[u32],
        kv: &mut Kv,
        pool: Option<&Pool>,
        batch: usize,
    ) -> Result<Vec<Vec<f32>>, String> {
        let t_all = std::time::Instant::now();
        let done = self.prefill_inner(tokens, kv, pool, batch.max(tokens.len()).max(1), true);
        if phase::enabled() {
            phase::add(&phase::PREFILL, t_all.elapsed().as_nanos());
            phase::add(&phase::WAIT, crate::pool::take_wait_nanos() as u128);
        }
        done
    }

    /// Push one matmul over `acts` into `group`, four activations at a time, without waiting.
    fn pipe_begin(&self, pool: &Pool, group: u8, m: &Mat, acts: &[ActQ8]) {
        let wide: Vec<crate::q4k_v2::ActQ8K> = acts.iter().map(crate::q4k_v2::requantize).collect();
        for sub in wide.chunks(4) {
            // A mat the pool cannot batch would silently shorten the row list and misalign every
            // stage after it, so the pipeline only runs where this holds.
            assert!(
                pool.gemm_batch_begin(group, m, sub),
                "the pipeline assumes every matmul can be batched"
            );
        }
    }

    /// The matmul side of one stage: everything that can be handed to the workers without waiting.
    fn pipe_dispatch(&self, st: &mut St, s: usize, pool: &Pool, group: u8) {
        let li = s / 4;
        let k = s % 4;
        let layer = &self.layers[li];
        let eps = self.cfg.eps;
        match k {
            0 => {
                st.acts =
                    st.x.iter()
                        .map(|xi| quantize(&rmsnorm(xi, &layer.attn_norm, eps)))
                        .collect();
                self.pipe_begin(pool, group, &layer.wq, &st.acts);
                self.pipe_begin(pool, group, &layer.wk, &st.acts);
                self.pipe_begin(pool, group, &layer.wv, &st.acts);
            }
            1 => self.pipe_begin(pool, group, &layer.wo, &st.attn_acts),
            2 => {
                st.acts2 =
                    st.x.iter()
                        .map(|xi| quantize(&rmsnorm(xi, &layer.ffn_norm, eps)))
                        .collect();
                self.pipe_begin(pool, group, &layer.gate, &st.acts2);
                self.pipe_begin(pool, group, &layer.up, &st.acts2);
            }
            _ => self.pipe_begin(pool, group, &layer.down, &st.mlp),
        }
    }

    /// The caller side of one stage: wait for its group, then do the work only the caller can do.
    fn pipe_finish(&self, st: &mut St, s: usize, pool: &Pool, group: u8, pc: &mut PCtx) {
        let li = s / 4;
        let k = s % 4;
        let layer = &self.layers[li];
        let c = &self.cfg;
        let out = pool.gemm_batch_end(group);
        match k {
            0 => {
                let n = st.n;
                let mut flat = out.into_iter();
                st.qs = (0..n).filter_map(|_| flat.next()).collect();
                st.ks = (0..n).filter_map(|_| flat.next()).collect();
                st.vs = (0..n).filter_map(|_| flat.next()).collect();
                add_bias_rows(&mut st.qs, &layer.qbias);
                add_bias_rows(&mut st.ks, &layer.kbias);
                add_bias_rows(&mut st.vs, &layer.vbias);
                st.attn = Vec::with_capacity(n);
                for b in 0..n {
                    let pos = st.base + b;
                    let q = &mut st.qs[b];
                    let kk = &mut st.ks[b];
                    for hh in 0..c.n_head {
                        let sl = hh * pc.hd..(hh + 1) * pc.hd;
                        if let Some(n) = &layer.q_norm {
                            rmsnorm_in_place(&mut q[sl.clone()], n, c.eps);
                        }
                        rope_with_style(&mut q[sl], &pc.rope[pos - pc.start], c.rope_interleaved);
                    }
                    for hh in 0..c.n_head_kv {
                        let sl = hh * pc.hd..(hh + 1) * pc.hd;
                        if let Some(n) = &layer.k_norm {
                            rmsnorm_in_place(&mut kk[sl.clone()], n, c.eps);
                        }
                        rope_with_style(&mut kk[sl], &pc.rope[pos - pc.start], c.rope_interleaved);
                    }
                    pc.kv.store(li, pos, kk, &st.vs[b]);
                    if li + 1 == self.layers.len() {
                        pc.kv.set_len(pos + 1);
                    }
                    let mut attn = vec![0f32; pc.q_dim];
                    for hh in 0..c.n_head {
                        let kvh = hh / pc.group;
                        let qh = &q[hh * pc.hd..(hh + 1) * pc.hd];
                        pc.kv.scores(
                            li,
                            kvh,
                            pc.hd,
                            Span::upto(pos),
                            qh,
                            &mut st.scores[..pos + 1],
                        );
                        for v in st.scores[..pos + 1].iter_mut() {
                            *v *= pc.inv;
                        }
                        softmax_inplace(&mut st.scores[..pos + 1]);
                        let dst = &mut attn[hh * pc.hd..(hh + 1) * pc.hd];
                        pc.kv
                            .accumulate(li, kvh, pc.hd, 0, pos, &st.scores[..pos + 1], dst);
                    }
                    st.attn.push(attn);
                }
                st.attn_acts = st.attn.iter().map(|a| quantize(a)).collect();
            }
            1 => {
                st.aos = out.into_iter().collect();
                let rs = self.resid_scale;
                for b in 0..st.n {
                    for i in 0..c.n_embd {
                        st.x[b][i] += rs * st.aos[b][i];
                    }
                }
            }
            2 => {
                let n = st.n;
                let mut flat = out.into_iter();
                st.gates = (0..n).filter_map(|_| flat.next()).collect();
                st.ups = (0..n).filter_map(|_| flat.next()).collect();
                let mut buf = vec![0f32; st.gates[0].len()];
                st.mlp = Vec::with_capacity(n);
                for b in 0..n {
                    silu_mul_in_place(&st.gates[b], &st.ups[b], &mut buf);
                    st.mlp.push(quantize(&buf));
                }
            }
            _ => {
                st.downs = out.into_iter().collect();
                let rs = self.resid_scale;
                for b in 0..st.n {
                    for i in 0..c.n_embd {
                        st.x[b][i] += rs * st.downs[b][i];
                    }
                }
            }
        }
    }

    /// The prompt pass with two chunks in flight.
    ///
    /// Chunk A runs one stage ahead of chunk B, so while the workers compute B's matmuls the caller is
    /// doing A's attention. The ordering is what makes it safe: A finishes stage `s` before B finishes
    /// `s`, and B's attention at a layer only reads KV positions at or before its own, all of which A
    /// has already written.
    fn prefill_piped(
        &self,
        tokens: &[u32],
        kv: &mut Kv,
        pool: &Pool,
        batch: usize,
    ) -> Result<Vec<f32>, String> {
        Self::check_prompt_fits(tokens.len(), kv.len(), kv.ctx())?;
        let c = &self.cfg;
        let hd = c.head_dim;
        let start = kv.len();
        let stages = self.layers.len() * 4;
        let batch = (batch.max(4)) & !3;
        let rope: Vec<Vec<(f32, f32)>> = (0..tokens.len())
            .map(|i| self.rope_table((start + i) as f32, hd, c.rope_base))
            .collect();
        let mut pc = PCtx {
            kv,
            rope: &rope,
            start,
            hd,
            q_dim: c.n_head * hd,
            group: c.n_head / c.n_head_kv,
            inv: 1.0 / (hd as f32).sqrt(),
        };
        let emb = |from: usize, n: usize| -> Vec<Vec<f32>> {
            tokens[from..from + n]
                .iter()
                .map(|t| self.tok_embd.row(*t as usize))
                .collect()
        };
        let mut cursor = 0;
        let mut logits: Vec<f32> = Vec::new();
        while cursor < tokens.len() {
            let n1 = batch.min(tokens.len() - cursor);
            let mut a = St::new(emb(cursor, n1), start + cursor, pc.kv.ctx());
            let n2 = batch.min(tokens.len() - cursor - n1);
            pool.set_group(0);
            self.pipe_dispatch(&mut a, 0, pool, 0);
            if n2 >= 4 {
                let mut b = St::new(emb(cursor + n1, n2), start + cursor + n1, pc.kv.ctx());
                for s in 0..stages - 1 {
                    self.pipe_dispatch(&mut b, s, pool, 1);
                    self.pipe_finish(&mut a, s, pool, 0, &mut pc);
                    self.pipe_dispatch(&mut a, s + 1, pool, 0);
                    self.pipe_finish(&mut b, s, pool, 1, &mut pc);
                }
                self.pipe_finish(&mut a, stages - 1, pool, 0, &mut pc);
                self.pipe_dispatch(&mut b, stages - 1, pool, 1);
                self.pipe_finish(&mut b, stages - 1, pool, 1, &mut pc);
                if cursor + n1 + n2 == tokens.len() {
                    let xf = rmsnorm(&b.x[b.n - 1], &self.out_norm, c.eps);
                    logits = self.mm1(self.lm(), &quantize(&xf), Some(pool));
                }
                cursor += n1 + n2;
            } else {
                for s in 1..stages {
                    self.pipe_finish(&mut a, s - 1, pool, 0, &mut pc);
                    self.pipe_dispatch(&mut a, s, pool, 0);
                }
                self.pipe_finish(&mut a, stages - 1, pool, 0, &mut pc);
                if cursor + n1 == tokens.len() {
                    let xf = rmsnorm(&a.x[a.n - 1], &self.out_norm, c.eps);
                    logits = self.mm1(self.lm(), &quantize(&xf), Some(pool));
                }
                cursor += n1;
            }
        }
        pool.set_group(0);
        Ok(logits)
    }

    fn prefill_inner(
        &self,
        tokens: &[u32],
        kv: &mut Kv,
        pool: Option<&Pool>,
        batch: usize,
        want_rows: bool,
    ) -> Result<Vec<Vec<f32>>, String> {
        Self::check_prompt_fits(tokens.len(), kv.len(), kv.ctx())?;
        // The piped prefill returns one row, so a caller that asked for every row takes the plain path.
        if crate::config::get().pipe && self.lora.is_none() && !want_rows {
            if let Some(p) = pool {
                let unit = (batch.max(4)) & !3;
                if tokens.len().is_multiple_of(unit) {
                    return self
                        .prefill_piped(tokens, kv, p, batch)
                        .map(|row| vec![row]);
                }
            }
        }
        let c = &self.cfg;
        let q_dim = c.n_head * c.head_dim;
        let _kv_dim = c.n_head_kv * c.head_dim;
        let group = c.n_head / c.n_head_kv;
        let hd = c.head_dim;
        let inv = 1.0 / (hd as f32).sqrt();
        let start = kv.len();
        let batch = batch.max(1);
        // One stage pool per prefill, not one per attention call: see `stage`.
        let stage_threads = crate::config::get()
            .attn_pool
            .unwrap_or_else(|| pool.map(|p| p.size()).unwrap_or(0));
        let stage = crate::stage::StagePool::new(stage_threads);
        // One table per position, shared by every head of every layer.
        let rope_tables: Vec<Vec<(f32, f32)>> = (0..tokens.len())
            .map(|i| self.rope_table((start + i) as f32, hd, c.rope_base))
            .collect();
        let mut rows_out: Vec<Vec<f32>> = Vec::new();
        let mut cursor = 0;

        while cursor < tokens.len() {
            let n = batch.min(tokens.len() - cursor);
            let chunk = &tokens[cursor..cursor + n];
            let mut x: Vec<Vec<f32>> = chunk
                .iter()
                .map(|t| self.tok_embd.row(*t as usize))
                .collect();

            for (li, layer) in self.layers.iter().enumerate() {
                // The half of the prompt pass that is not a kernel: rmsnorm, quantize and the
                // allocation of the result. Measured separately so "outside the kernels" is a
                // number with a name, not a remainder.
                let t_nq = std::time::Instant::now();
                let hs: Vec<Vec<f32>> = x
                    .iter()
                    .map(|xi| rmsnorm(xi, &layer.attn_norm, c.eps))
                    .collect();
                let acts: Vec<ActQ8> = hs.iter().map(|h| quantize(h)).collect();
                phase::add(&phase::NORM_QUANT, t_nq.elapsed().as_nanos());
                let mut shared = self
                    .mm_batch_shared(&[&layer.wq, &layer.wk, &layer.wv], &acts, pool)
                    .into_iter();
                let mut qs = shared.next().unwrap_or_default();
                let mut ks = shared.next().unwrap_or_default();
                let mut vs = shared.next().unwrap_or_default();
                if let Some(l) = &self.lora {
                    for b in 0..n {
                        l.apply(li, "attn_q", &hs[b], &mut qs[b]);
                        l.apply(li, "attn_k", &hs[b], &mut ks[b]);
                        l.apply(li, "attn_v", &hs[b], &mut vs[b]);
                    }
                }
                add_bias_rows(&mut qs, &layer.qbias);
                add_bias_rows(&mut ks, &layer.kbias);
                add_bias_rows(&mut vs, &layer.vbias);

                let t_av = phase::enabled().then(std::time::Instant::now);
                let mut attns = vec![vec![0f32; q_dim]; n];
                if let Some(t) = t_av {
                    phase::add(&phase::ATTVEC, t.elapsed().as_nanos());
                }
                // First walk the chunk one token at a time: the per head norms, rope and the
                // cache write are the only parts that depend on the token's place in the chunk.
                for b in 0..n {
                    let pos = start + cursor + b;
                    let q = &mut qs[b];
                    let k = &mut ks[b];
                    for hh in 0..c.n_head {
                        let s = hh * hd;
                        let head = &mut q[s..s + hd];
                        let t_rp = phase::enabled().then(std::time::Instant::now);
                        if let Some(n) = &layer.q_norm {
                            rmsnorm_in_place(head, n, c.eps);
                        }
                        rope_with_style(head, &rope_tables[cursor + b], c.rope_interleaved);
                        if let Some(t) = t_rp {
                            phase::add(&phase::ROPE, t.elapsed().as_nanos());
                        }
                    }
                    for hh in 0..c.n_head_kv {
                        let s = hh * hd;
                        let head = &mut k[s..s + hd];
                        let t_rp = phase::enabled().then(std::time::Instant::now);
                        if let Some(n) = &layer.k_norm {
                            rmsnorm_in_place(head, n, c.eps);
                        }
                        rope_with_style(head, &rope_tables[cursor + b], c.rope_interleaved);
                        if let Some(t) = t_rp {
                            phase::add(&phase::ROPE, t.elapsed().as_nanos());
                        }
                    }
                    let t_kv = phase::enabled().then(std::time::Instant::now);
                    kv.store(li, pos, k, &vs[b]);
                    if let Some(t) = t_kv {
                        phase::add(&phase::KVSTORE, t.elapsed().as_nanos());
                    }
                    if li + 1 == self.layers.len() {
                        kv.set_len(pos + 1);
                    }
                }
                // Once every row of the chunk is in the cache, a token's attention only reads
                // rows at or before its own position, so the order no longer matters. This goes
                // through the stage pool: a spawn per stage was measured and loses, a wake wins,
                // 49 ms to 33 ms of attention and 20 ms off the pass (spec 012).
                let t_attn = phase::enabled().then(std::time::Instant::now);
                let ctx = kv.ctx();
                // A shared borrow, taken once: attention only reads the cache.
                let kview: &Kv = &*kv;
                if stage.workers() > 0 && n > 1 {
                    let outs = crate::stage::SharedMut::new(&mut attns);
                    let qs_ref = &qs;
                    stage.run(n, &move |b| {
                        let mut scores = vec![0f32; ctx];
                        let out = unsafe { &mut *outs.slot(b) };
                        attn_one(
                            c.n_head,
                            group,
                            hd,
                            inv,
                            li,
                            start + cursor + b,
                            kview,
                            &qs_ref[b],
                            &mut scores,
                            out,
                        );
                    });
                } else {
                    let mut scores = vec![0f32; ctx];
                    for (b, out) in attns.iter_mut().enumerate() {
                        attn_one(
                            c.n_head,
                            group,
                            hd,
                            inv,
                            li,
                            start + cursor + b,
                            kview,
                            &qs[b],
                            &mut scores,
                            out,
                        );
                    }
                }
                if let Some(tt) = t_attn {
                    phase::add(&phase::ATTN, tt.elapsed().as_nanos());
                }

                let t_aq = phase::enabled().then(std::time::Instant::now);
                let attn_acts: Vec<ActQ8> = attns.iter().map(|a| quantize(a)).collect();
                if let Some(t) = t_aq {
                    phase::add(&phase::ATTNQ, t.elapsed().as_nanos());
                }
                let mut aos = self.mm_batch(&layer.wo, &attn_acts, pool);
                if let Some(l) = &self.lora {
                    for b in 0..n {
                        l.apply(li, "attn_output", &attns[b], &mut aos[b]);
                    }
                }
                let t_rs = phase::enabled().then(std::time::Instant::now);
                let rs = self.resid_scale;
                for b in 0..n {
                    for i in 0..c.n_embd {
                        x[b][i] += rs * aos[b][i];
                    }
                }
                if let Some(t) = t_rs {
                    phase::add(&phase::RESID, t.elapsed().as_nanos());
                }

                let t_nq2 = std::time::Instant::now();
                let hs2: Vec<Vec<f32>> = x
                    .iter()
                    .map(|xi| rmsnorm(xi, &layer.ffn_norm, c.eps))
                    .collect();
                let acts2: Vec<ActQ8> = hs2.iter().map(|h| quantize(h)).collect();
                phase::add(&phase::NORM_QUANT, t_nq2.elapsed().as_nanos());
                let mut shared2 = self
                    .mm_batch_shared(&[&layer.gate, &layer.up], &acts2, pool)
                    .into_iter();
                let mut gates = shared2.next().unwrap_or_default();
                let mut ups = shared2.next().unwrap_or_default();
                if let Some(l) = &self.lora {
                    for b in 0..n {
                        l.apply(li, "ffn_gate", &hs2[b], &mut gates[b]);
                        l.apply(li, "ffn_up", &hs2[b], &mut ups[b]);
                    }
                }
                let t_sl = phase::enabled().then(std::time::Instant::now);
                let mut mlp_acts: Vec<ActQ8> = Vec::with_capacity(n);
                let mut mlp_vecs: Vec<Vec<f32>> = if self.lora.is_some() {
                    Vec::with_capacity(n)
                } else {
                    Vec::new()
                };
                let mut act_buf = vec![0f32; gates[0].len()];
                for b in 0..n {
                    silu_mul_in_place(&gates[b], &ups[b], &mut act_buf);
                    if self.lora.is_some() {
                        mlp_vecs.push(act_buf.clone());
                    }
                    mlp_acts.push(quantize(&act_buf));
                }
                if let Some(t) = t_sl {
                    phase::add(&phase::SILU, t.elapsed().as_nanos());
                }
                let mut downs = self.mm_batch(&layer.down, &mlp_acts, pool);
                if let Some(l) = &self.lora {
                    for b in 0..n {
                        l.apply(li, "ffn_down", &mlp_vecs[b], &mut downs[b]);
                    }
                }
                let t_rs2 = phase::enabled().then(std::time::Instant::now);
                for b in 0..n {
                    for i in 0..c.n_embd {
                        x[b][i] += rs * downs[b][i];
                    }
                }
                if let Some(t) = t_rs2 {
                    phase::add(&phase::RESID, t.elapsed().as_nanos());
                }
            }

            if want_rows {
                for xi in &x {
                    rows_out.push(self.head_row(xi, pool));
                }
            } else if cursor + n == tokens.len() {
                rows_out.push(self.head_row(&x[n - 1], pool));
            }
            cursor += n;
        }
        Ok(rows_out)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    /// A two-layer Llama small enough to run in a test, built by hand so the slice tests do not need a file.
    fn tiny_llama() -> Model {
        tiny_llama_sized(8, 2, 4, 8)
    }

    /// The same hand-built model at a width the batch kernels accept: they quantize activations in super blocks
    /// of 256, so an 8-wide model can only exercise the one-position path.
    pub(crate) fn tiny_llama_sized(
        n_embd: usize,
        n_head: usize,
        head_dim: usize,
        n_ffn: usize,
    ) -> Model {
        fn mat(rows: usize, cols: usize, seed: u32) -> Mat {
            let mut st = seed;
            let mut data = Vec::with_capacity(rows * cols);
            for _ in 0..rows * cols {
                st = st.wrapping_mul(1103515245).wrapping_add(12345);
                data.push(((st >> 16) as f32 / 32768.0 - 1.0) * 0.1);
            }
            Mat::F32 { data, rows, cols }
        }
        let n_layer = 2usize;
        let vocab = 16usize;
        let mut layers = Vec::new();
        for li in 0..n_layer {
            let s = (li as u32 + 1) * 100;
            layers.push(Layer {
                attn_norm: vec![1.0; n_embd],
                wq: mat(n_head * head_dim, n_embd, s),
                q_norm: None,
                wk: mat(head_dim, n_embd, s + 1),
                k_norm: None,
                wv: mat(head_dim, n_embd, s + 2),
                qbias: None,
                kbias: None,
                vbias: None,
                wo: mat(n_embd, n_head * head_dim, s + 3),
                ffn_norm: vec![1.0; n_embd],
                gate: mat(n_ffn, n_embd, s + 4),
                up: mat(n_ffn, n_embd, s + 5),
                down: mat(n_embd, n_ffn, s + 6),
            });
        }
        Model {
            cfg: Config {
                n_layer,
                n_head,
                n_head_kv: 1,
                head_dim,
                v_dim: head_dim,
                n_embd,
                n_ffn,
                eps: 1e-6,
                rope_base: 10_000.0,
                rope_interleaved: false,
                vocab,
                ctx: 16,
                sliding_window: 0,
                windowed: Vec::new(),
            },
            tok_embd: mat(vocab, n_embd, 7),
            output: None,
            layers,
            out_norm: vec![1.0; n_embd],
            phi2: None,
            gemma: None,
            ds2: None,
            rope_pos_scale: 1.0,
            rope_yarn: None,
            rope_llama3: None,
            resid_scale: 1.0,
            lora: None,
        }
    }

    /// `prefill_rows` must return the row each position would have produced on its own. Verification compares a
    /// draft against these rows, so a row shifted by one position would accept the wrong token and still look
    /// like a working run: the numbers agree and the text is wrong.
    #[test]
    fn prefill_rows_matches_one_forward_per_position() {
        let m = tiny_llama_sized(256, 4, 64, 256);
        let c = &m.cfg;
        let tokens = [3u32, 5, 7, 11];
        let mut kv_serial = Kv::half(
            c.n_layer,
            16,
            c.n_head_kv * c.head_dim,
            c.n_head_kv * c.head_dim,
        );
        let mut serial = Vec::new();
        for (pos, t) in tokens.iter().enumerate() {
            serial.push(m.forward(*t, pos, &mut kv_serial));
        }

        let mut kv_batched = Kv::half(
            c.n_layer,
            16,
            c.n_head_kv * c.head_dim,
            c.n_head_kv * c.head_dim,
        );
        let rows = m
            .prefill_rows(&tokens, &mut kv_batched, None, tokens.len())
            .expect("rows");
        assert_eq!(rows.len(), tokens.len(), "one row per position");
        for (pos, (one, many)) in serial.iter().zip(rows.iter()).enumerate() {
            assert_eq!(one.len(), many.len());
            let worst = one
                .iter()
                .zip(many)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            assert!(worst < 1e-4, "position {pos} moved by {worst}");
            assert_eq!(
                crate::speculative::argmax(one),
                crate::speculative::argmax(many),
                "position {pos} picked a different token"
            );
        }

        // The prompt path still gets one row, and it is the last one the batch would have produced.
        let mut kv_plain = Kv::half(
            c.n_layer,
            16,
            c.n_head_kv * c.head_dim,
            c.n_head_kv * c.head_dim,
        );
        let last = m
            .prefill(&tokens, &mut kv_plain, None, tokens.len())
            .expect("prefill");
        let diff = last
            .iter()
            .zip(rows.last().expect("a last row"))
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(
            diff < 1e-4,
            "prefill drifted from the batched last row by {diff}"
        );
    }

    /// `forward_layers` with the model's full depth must be `forward`, bit for bit. Anything less means the two
    /// passes disagree and a draft is approximating a different function than the target verifies against.
    #[test]
    fn a_slice_at_full_depth_is_the_whole_forward() {
        let m = tiny_llama();
        let c = &m.cfg;
        for pos in 0..4 {
            let full = {
                let mut kv = Kv::half(
                    c.n_layer,
                    16,
                    c.n_head_kv * c.head_dim,
                    c.n_head_kv * c.head_dim,
                );
                // fill the prefix so attention has something to read
                for p in 0..pos {
                    m.forward(7, p, &mut kv);
                }
                m.forward(7, pos, &mut kv)
            };
            let sliced = {
                let mut kv = Kv::half(
                    c.n_layer,
                    16,
                    c.n_head_kv * c.head_dim,
                    c.n_head_kv * c.head_dim,
                );
                for p in 0..pos {
                    m.forward(7, p, &mut kv);
                }
                m.forward_layers(7, pos, c.n_layer, &mut kv)
            };
            assert_eq!(full.len(), sliced.len());
            let worst = full
                .iter()
                .zip(&sliced)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            assert!(
                worst == 0.0,
                "pos {pos}: slice at full depth differs by {worst:e}"
            );
        }
    }

    /// A shallower slice must actually be shallower: same shapes, different numbers. A slice that ignored
    /// `n_layer` would pass the test above and fail this one.
    #[test]
    fn a_shallower_slice_is_a_different_function() {
        let m = tiny_llama();
        let c = &m.cfg;
        if c.n_layer < 2 {
            return;
        }
        let mut kv1 = Kv::half(
            c.n_layer,
            16,
            c.n_head_kv * c.head_dim,
            c.n_head_kv * c.head_dim,
        );
        let a = m.forward_layers(7, 0, 1, &mut kv1);
        let mut kv2 = Kv::half(
            c.n_layer,
            16,
            c.n_head_kv * c.head_dim,
            c.n_head_kv * c.head_dim,
        );
        let b = m.forward_layers(7, 0, c.n_layer, &mut kv2);
        let worst = a
            .iter()
            .zip(&b)
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, f32::max);
        assert!(
            worst > 1e-4,
            "one layer and {} layers gave the same logits",
            c.n_layer
        );
        // and the cache only advanced for the layers it ran
        assert_eq!(kv1.len(), 1, "the cache advances to pos + 1");
    }
    /// A tiny deterministic source, so the two kernels see the same numbers without a crate.
    /// Every caller is an aarch64 test, so on x86 it would be dead code.
    #[cfg(target_arch = "aarch64")]
    fn lcg(seed: &mut u32) -> f32 {
        *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (*seed >> 8) as f32 / 16_777_216.0 - 0.5
    }

    /// The value half of attention: eight cached rows folded into one output. Lengths include one
    /// that is not a multiple of four, so the scalar tail after the loop is covered too.
    #[test]
    #[cfg(target_arch = "aarch64")]
    fn neon_axpy8_matches_the_scalar_loop() {
        if !std::arch::is_aarch64_feature_detected!("fp16") {
            return;
        }
        let (stride, base) = (40usize, 2usize);
        let mut seed = 0x2468_ace0u32;
        let v: Vec<u16> = (0..stride * 10)
            .map(|i| super::f32_to_f16((i as f32 * 0.031).cos()))
            .collect();
        for n in [1usize, 3, 4, 7, 16, 37] {
            let w: [f32; 8] = std::array::from_fn(|_| lcg(&mut seed));
            let mut want: Vec<f32> = (0..n).map(|_| lcg(&mut seed)).collect();
            let mut got = want.clone();
            super::axpy8_f16_scalar(&mut want, w, &v, stride, base, n);
            unsafe { super::axpy8_f16_neon(&mut got, w, &v, stride, base, n) };
            for i in 0..n {
                assert!(
                    (want[i] - got[i]).abs() < 1e-4,
                    "n={n} i={i}: scalar {} neon {}",
                    want[i],
                    got[i]
                );
            }
        }
    }

    /// The single-position pair, which is the tail of the score loop and the whole decode path.
    #[test]
    #[cfg(target_arch = "aarch64")]
    fn neon_dot_and_axpy_match_the_scalar_loop() {
        if !std::arch::is_aarch64_feature_detected!("fp16") {
            return;
        }
        let mut seed = 0x1357_9bdfu32;
        for n in [1usize, 3, 4, 7, 16, 37] {
            let a: Vec<f32> = (0..n).map(|_| lcg(&mut seed)).collect();
            let b: Vec<u16> = (0..n)
                .map(|i| super::f32_to_f16((i as f32 * 0.017).sin()))
                .collect();
            let want: f32 = a
                .iter()
                .zip(&b)
                .map(|(x, y)| x * super::f16_to_f32_scalar(*y))
                .sum();
            let got = unsafe { super::dot_f16_neon(&a, &b) };
            assert!((want - got).abs() < 1e-4, "n={n}: scalar {want} neon {got}");

            let mut wo: Vec<f32> = (0..n).map(|_| lcg(&mut seed)).collect();
            let mut wg = wo.clone();
            for (o, s) in wo.iter_mut().zip(&b) {
                *o += 0.25 * super::f16_to_f32_scalar(*s);
            }
            unsafe { super::axpy_f16_neon(&mut wg, 0.25, &b) };
            for i in 0..n {
                assert!(
                    (wo[i] - wg[i]).abs() < 1e-4,
                    "n={n} i={i}: scalar {} neon {}",
                    wo[i],
                    wg[i]
                );
            }
        }
    }

    #[test]
    #[cfg(target_arch = "aarch64")]
    fn neon_dot8_matches_the_scalar_loop() {
        if !std::arch::is_aarch64_feature_detected!("fp16") {
            return;
        }
        let stride = 40;
        let base = 2;
        let mut seed = 0x1234_5678u32;
        for n in [1usize, 3, 4, 7, 16, 37] {
            let q: Vec<f32> = (0..n)
                .map(|_| {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (seed >> 8) as f32 / 16_777_216.0 - 0.5
                })
                .collect();
            let k: Vec<u16> = (0..stride * 10)
                .map(|i| super::f32_to_f16((i as f32 * 0.017).sin()))
                .collect();
            let want = super::dot8_f16_scalar(&q, &k, stride, base, n);
            let got = unsafe { super::dot8_f16_neon(&q, &k, stride, base, n) };
            for lane in 0..8 {
                assert!(
                    (want[lane] - got[lane]).abs() < 1e-4,
                    "n={n} lane={lane}: scalar {} neon {}",
                    want[lane],
                    got[lane]
                );
            }
        }
    }

    use super::*;

    #[test]
    fn a_prompt_that_does_not_fit_is_refused_not_panicked() {
        // The engine used to write past the end of the score buffer here: a 1200 word prompt
        // was an index panic at 4096 in a 4096 entry buffer.
        assert!(Model::check_prompt_fits(0, 0, 4096).is_err(), "empty");
        assert!(Model::check_prompt_fits(4097, 0, 4096).is_err(), "too long");
        assert!(
            Model::check_prompt_fits(100, 4000, 4096).is_err(),
            "no room left"
        );
        assert!(
            Model::check_prompt_fits(96, 4000, 4096).is_ok(),
            "fits exactly"
        );
        assert!(Model::check_prompt_fits(1, 0, 4096).is_ok(), "one token");
    }

    /// The two layouts rotate by the same angle per pair, so they agree at position 0 and differ
    /// everywhere else. That is why a wrong choice looks correct on a single token prompt: the
    /// Llama files were rotated with the half split layout for a day and matched on one token.
    #[test]
    fn the_two_rope_layouts_agree_only_at_zero() {
        let v: Vec<f32> = (0..8).map(|i| i as f32 + 1.0).collect();
        let mut neox = v.clone();
        rope_style(&mut neox, 0, 10_000.0, false);
        let mut interleaved = v.clone();
        rope_style(&mut interleaved, 0, 10_000.0, true);
        for (a, b) in neox.iter().zip(&interleaved) {
            assert!((a - b).abs() < 1e-6, "position zero must be the identity");
        }
        for (a, b) in neox.iter().zip(&v) {
            assert!((a - b).abs() < 1e-6);
        }

        let mut neox = v.clone();
        rope_style(&mut neox, 1, 10_000.0, false);
        let mut interleaved = v.clone();
        rope_style(&mut interleaved, 1, 10_000.0, true);
        assert!(
            neox.iter()
                .zip(&interleaved)
                .any(|(a, b)| (a - b).abs() > 1e-3),
            "from position one the layouts must differ"
        );

        // The interleaved form rotates adjacent values.
        let mut want = v.clone();
        for i in 0..4usize {
            let theta = 1.0f32 / 10_000f32.powf((2 * i) as f32 / 8.0);
            let (s, c) = theta.sin_cos();
            let (x, y) = (v[2 * i], v[2 * i + 1]);
            want[2 * i] = x * c - y * s;
            want[2 * i + 1] = x * s + y * c;
        }
        for (a, b) in interleaved.iter().zip(&want) {
            assert!((a - b).abs() < 1e-6, "{a} vs {b}");
        }
    }

    /// Qwen2 puts a bias on q, k and v and Llama does not; llama.cpp's rope table splits the same
    /// way, consecutive pairs for Llama and the Mistral family, offset pairs for the Qwen family.
    /// Qwen2 puts a bias on q, k and v and Llama does not; llama.cpp's rope table splits the same
    /// way, consecutive pairs for Llama and offset pairs for the Qwen family.
    #[test]
    fn the_rope_layout_and_the_supported_list_agree() {
        assert!(rope_is_interleaved("llama"));
        assert!(rope_is_interleaved("mistral"));
        assert!(!rope_is_interleaved("qwen2"));
        assert!(!rope_is_interleaved("qwen3"));

        assert!(!rope_is_interleaved("phi2"));

        for arch in [
            "qwen3",
            "qwen2",
            "llama",
            "mistral",
            "phi2",
            "gemma",
            "gemma2",
            "deepseek2",
        ] {
            assert!(super::supported_arch(arch), "{arch}");
        }
        for arch in ["phi3", ""] {
            assert!(!super::supported_arch(arch), "{arch}");
        }
    }

    #[test]
    fn a_bias_is_added_to_every_row() {
        let mut rows = vec![vec![1.0f32, 2.0], vec![3.0, 4.0]];
        add_bias_rows(&mut rows, &Some(vec![0.5, -0.5]));
        assert_eq!(rows, vec![vec![1.5f32, 1.5], vec![3.5, 3.5]]);
        // Absent bias leaves the rows alone.
        add_bias_rows(&mut rows, &None);
        assert_eq!(rows, vec![vec![1.5f32, 1.5], vec![3.5, 3.5]]);

        let mut flat = vec![1.0f32, 2.0, 3.0, 4.0];
        add_bias_flat(&mut flat, 2, &Some(vec![10.0, 20.0]));
        assert_eq!(flat, vec![11.0f32, 22.0, 13.0, 24.0]);
    }

    #[test]
    fn rmsnorm_scales_to_unit_rms() {
        let x = vec![3f32, 4.0, 0.0, 0.0];
        let w = vec![1f32; 4];
        let y = rmsnorm(&x, &w, 0.0);
        let rms = (y.iter().map(|v| v * v).sum::<f32>() / 4.0).sqrt();
        assert!((rms - 1.0).abs() < 1e-5, "rms = {rms}");
    }

    #[test]
    fn rope_preserves_norm() {
        let mut v = vec![1f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let before: f32 = v.iter().map(|a| a * a).sum();
        rope(&mut v, 3, 1e6);
        let after: f32 = v.iter().map(|a| a * a).sum();
        assert!((before - after).abs() < 1e-3, "{before} vs {after}");
    }

    #[test]
    fn softmax_sums_to_one() {
        let mut s = vec![1f32, 2.0, 3.0];
        softmax_inplace(&mut s);
        let sum: f32 = s.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6);
    }

    #[test]
    fn store_f16_agrees_with_the_scalar_conversion_up_to_one_ulp() {
        let src: Vec<f32> = (0..5003)
            .map(|i| ((i as f32) - 2500.0) / 97.0 * (1.0 + (i % 7) as f32 * 0.25))
            .collect();
        let mut got = vec![0u16; src.len()];
        store_f16(&mut got, &src);
        let mut exact = 0;
        for (i, x) in src.iter().enumerate() {
            let want = f32_to_f16(*x);
            let diff = got[i].abs_diff(want);
            assert!(diff <= 1, "i{i}: {want:#06x} vs {:#06x}", got[i]);
            assert_eq!(got[i] & 0x8000, want & 0x8000, "sign at {i}");
            if diff == 0 {
                exact += 1;
            }
        }
        // Rounding only differs on ties, which are rare but not absent in this range.
        assert!(
            exact > src.len() * 999 / 1000,
            "exact {exact}/{}",
            src.len()
        );
    }

    #[test]
    fn silu_mul_agrees_with_the_scalar_formula() {
        let gate: Vec<f32> = (0..1027).map(|i| (i as f32 - 500.0) / 37.0).collect();
        let up: Vec<f32> = (0..1027).map(|i| ((i % 19) as f32 - 9.0) / 4.0).collect();
        let mut out = vec![0f32; gate.len()];
        silu_mul_in_place(&gate, &up, &mut out);
        for i in 0..gate.len() {
            let want = silu(gate[i]) * up[i];
            let tol = 1e-5 * up[i].abs().max(1.0);
            assert!((out[i] - want).abs() < tol, "i{i}: {want} vs {}", out[i]);
        }
    }

    #[test]
    fn rmsnorm_matches_the_scalar_definition() {
        for n in [128usize, 1024, 7] {
            let x0: Vec<f32> = (0..n).map(|i| (i as f32 - 3.0) / 11.0).collect();
            let w: Vec<f32> = (0..n).map(|i| 0.5 + (i % 5) as f32 / 4.0).collect();
            let eps = 1e-6;
            let mut got = x0.clone();
            rmsnorm_in_place(&mut got, &w, eps);
            let sum: f32 = x0.iter().map(|v| v * v).sum();
            let scale = 1.0 / (sum / n as f32 + eps).sqrt();
            for i in 0..n {
                let want = x0[i] * scale * w[i];
                assert!(
                    (got[i] - want).abs() < 1e-6 * want.abs().max(1.0),
                    "n{n} i{i}"
                );
            }
        }
    }

    #[test]
    fn silu_matches_formula() {
        assert!((silu(0.0) - 0.0).abs() < 1e-6);
        assert!((silu(1.0) - 0.7310586).abs() < 1e-4);
    }

    #[test]
    fn layernorm_subtracts_the_mean_and_adds_the_bias() {
        let out = layernorm(&[1.0, 2.0, 3.0], &[1.0, 1.0, 1.0], &[0.5, -0.5, 0.0], 0.0);
        let s = (2.0f32 / 3.0).sqrt().recip();
        assert!((out[0] - (0.5 - s)).abs() < 1e-6, "{out:?}");
        assert!((out[1] + 0.5).abs() < 1e-6, "{out:?}");
        assert!((out[2] - s).abs() < 1e-6, "{out:?}");
    }

    #[test]
    fn gelu_matches_the_tanh_form() {
        assert_eq!(gelu(0.0), 0.0);
        assert!((gelu(1.0) - 0.841_191_9).abs() < 1e-5);
        assert!((gelu(-1.0) + 0.158_808_f32).abs() < 1e-5);
    }

    /// `forward_layers` must agree with `forward` when a layer carries a QK norm.
    ///
    /// `forward_layers` allocated `head_buf` as an empty `Vec` while `forward` allocated `head_dim` values.
    /// `rmsnorm_into` writes as many values as the destination holds, so it wrote nothing and `copy_from_slice`
    /// panicked on the first normalised head. Every Qwen3 file carries `attn_q_norm`, so the layered path panicked
    /// on exactly the model it was written for, while `forward` kept working and no test compared the two.
    ///
    /// The fixture gives the heads a norm and keeps `n_head * head_dim == n_embd`, so a shape mistake cannot stand
    /// in for the allocation mistake: the only way this passes is a sized buffer.
    #[test]
    fn forward_layers_agrees_with_forward_under_qk_norm() {
        let mut m = tiny_llama();
        for l in m.layers.iter_mut() {
            l.q_norm = Some(vec![1.0; m.cfg.head_dim]);
            l.k_norm = Some(vec![1.0; m.cfg.head_dim]);
        }
        let mut kv_a = Kv::half(
            m.cfg.n_layer,
            4,
            m.cfg.n_head_kv * m.cfg.head_dim,
            m.cfg.n_head_kv * m.cfg.head_dim,
        );
        let a = m.forward(3, 0, &mut kv_a);
        let mut kv_b = Kv::half(
            m.cfg.n_layer,
            4,
            m.cfg.n_head_kv * m.cfg.head_dim,
            m.cfg.n_head_kv * m.cfg.head_dim,
        );
        let b = m.forward_layers(3, 0, m.cfg.n_layer, &mut kv_b);
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(&b) {
            assert!((x - y).abs() < 1e-4, "{x} vs {y}");
        }
    }

    /// A QK norm that is present has to move the answer, or the two paths can agree while both skip it.
    ///
    /// The test above compares `forward_layers` with `forward`, so a change that drops the norm from both leaves it
    /// green: agreement proves the two paths match, not that either one applies the norm. Two tokens because one
    /// key makes the softmax a constant, and a non-uniform weight because a uniform scale cancels inside the norm.
    #[test]
    fn a_qk_norm_in_the_engine_moves_the_logits() {
        let hd = tiny_llama().cfg.head_dim;
        let w: Vec<f32> = (0..hd).map(|i| 0.2 + i as f32 * 0.31).collect();
        let logits = |m: &Model| {
            let kvw = m.cfg.n_head_kv * m.cfg.head_dim;
            let mut kv = Kv::half(m.cfg.n_layer, 8, kvw, kvw);
            let _ = m.forward(3, 0, &mut kv);
            m.forward(5, 1, &mut kv)
        };
        let base = logits(&tiny_llama());
        for (name, q, k) in [
            ("q_norm", Some(w.clone()), None),
            ("k_norm", None, Some(w.clone())),
        ] {
            let mut m = tiny_llama();
            for l in m.layers.iter_mut() {
                l.q_norm = q.clone();
                l.k_norm = k.clone();
            }
            let got = logits(&m);
            let moved = base
                .iter()
                .zip(&got)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            assert!(
                moved > 1e-3,
                "{name} moved the engine's logits by only {moved}, so it is not applied"
            );
        }
    }

    #[test]
    fn partial_rope_rotates_only_the_head_prefix() {
        let before = vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8];
        let mut v = before.clone();
        rope_partial(&mut v, 3, 10_000.0, 4);
        assert_eq!(&v[4..], &before[4..], "values past n_rot must not move");
        let mut want = before[..4].to_vec();
        rope_style(&mut want, 3, 10_000.0, false);
        for (a, b) in v[..4].iter().zip(&want) {
            assert!((a - b).abs() < 1e-6, "{a} vs {b}");
        }
    }

    /// A value half wider than the key half must actually be read at its own stride.
    ///
    /// The allocation check alone is not enough: a store or a read that still uses `kv_dim` leaves the wider half
    /// mostly zeros and produces a different output, so the check is that the model's own numbers change when the
    /// value width changes. A cache built with equal widths must be bit-identical to `KvCache::new`.
    #[test]
    fn embedding_seam_reproduces_the_token_path_bit_for_bit() {
        let m = tiny_llama();
        let c = &m.cfg;
        let mut kv_token = Kv::half(
            c.n_layer,
            16,
            c.n_head_kv * c.head_dim,
            c.n_head_kv * c.head_dim,
        );
        let mut kv_embed = Kv::half(
            c.n_layer,
            16,
            c.n_head_kv * c.head_dim,
            c.n_head_kv * c.head_dim,
        );
        let token = 3u32;
        let by_token = m.forward(token, 0, &mut kv_token);
        let by_embed = m.forward_embedding(m.embed(token), 0, &mut kv_embed);
        assert_eq!(by_token.len(), by_embed.len());
        assert_eq!(
            by_token, by_embed,
            "the seam must not change a single value"
        );
    }

    #[test]
    fn an_injected_vector_changes_the_logits_and_stays_finite() {
        let m = tiny_llama();
        let c = &m.cfg;
        let mut kv_text = Kv::half(
            c.n_layer,
            16,
            c.n_head_kv * c.head_dim,
            c.n_head_kv * c.head_dim,
        );
        let mut kv_image = Kv::half(
            c.n_layer,
            16,
            c.n_head_kv * c.head_dim,
            c.n_head_kv * c.head_dim,
        );
        let text_only = m.forward(3, 0, &mut kv_text);
        let mut picture = m.embed(3);
        for v in picture.iter_mut() {
            *v += 0.5;
        }
        let injected = m.forward_embedding(picture, 0, &mut kv_image);
        assert!(injected.iter().all(|v| v.is_finite()));
        assert_ne!(
            text_only, injected,
            "an injected vector must move the logits"
        );
    }

    #[test]
    fn the_seam_rejects_a_wrong_width() {
        let m = tiny_llama();
        let c = &m.cfg;
        let mut kv = Kv::half(
            c.n_layer,
            16,
            c.n_head_kv * c.head_dim,
            c.n_head_kv * c.head_dim,
        );
        let wrong = vec![0.0f32; c.n_embd + 1];
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            m.forward_embedding(wrong, 0, &mut kv);
        }));
        assert!(
            caught.is_err(),
            "a mismatched width must be refused, not truncated"
        );
    }

    #[test]
    fn a_wider_value_half_changes_what_the_model_reads() {
        let m = tiny_llama();
        let c = &m.cfg;
        let ctx = 16;
        let k_w = c.n_head_kv * c.head_dim;

        // equal widths: the same numbers `new` produced before `with_widths` existed
        let mut kv_same = Kv::Half(KvCache::with_widths(c.n_layer, ctx, k_w, k_w));
        m.forward(1, 0, &mut kv_same);
        let same = m.forward(2, 1, &mut kv_same);
        let mut kv_ref = Kv::half(c.n_layer, ctx, k_w, k_w);
        m.forward(1, 0, &mut kv_ref);
        assert_eq!(
            same,
            m.forward(2, 1, &mut kv_ref),
            "equal widths must agree"
        );

        // The output check is not the gate, and finding that out cost the first two versions of this test: with
        // `pos = 0` or `pos = 1` a wrong stride still lands on bytes the read happens to want. What the stride
        // actually controls is **where the write lands**, so this checks the cache itself.
        let mut kv_wide = Kv::Half(KvCache::with_widths(c.n_layer, ctx, k_w, k_w * 2));
        m.forward(1, 0, &mut kv_wide);
        m.forward(2, 1, &mut kv_wide);
        // row 0 of layer 0 holds the first four value numbers, and the rest of its row must be untouched zeros
        // rather than the start of row 1: a store at the wrong stride would smear row 1 into row 0's tail.
        let wide = kv_wide.as_half().expect("this test builds the f16 cache");
        let row0 = &wide.v[0..k_w * 2];
        let row1 = &wide.v[k_w * 2..k_w * 4];
        assert!(
            row1.iter().any(|b| *b != 0),
            "row 1 was never written at the wider stride"
        );
        assert!(
            row0[k_w..].iter().all(|b| *b == 0),
            "row 0's tail was overwritten: the store is still using kv_dim"
        );
    }

    /// `attention.value_length` is read, and a missing key means "same as the keys" rather than an error.
    ///
    /// This is the loader rule that had no test: the field was read, then thrown away by a fallback, and nothing
    /// noticed. These four cases are what a loader has to get right, and each is a value that would otherwise be
    /// silently wrong.
    #[test]
    fn a_value_width_is_read_or_defaulted() {
        assert_eq!(
            value_width(None, 128),
            Ok(128),
            "absent means same as the keys"
        );
        assert_eq!(
            value_width(Some(&Value::U(256)), 128),
            Ok(256),
            "present is used"
        );
        assert!(
            value_width(Some(&Value::U(0)), 128).is_err(),
            "zero is refused"
        );
        assert!(
            value_width(Some(&Value::F(256.0)), 128).is_err(),
            "a float is refused rather than truncated: an alpha read as an integer is how a scale went wrong before"
        );
    }

    /// Every read and write of the V half indexes with a value stride, not the key stride.
    ///
    /// This is a source check because the alternative is a behavioural test per family, and there are four families
    /// sharing `KvCache`. It catches the thing that actually went wrong twice: a site copied from the K line above
    /// it, still using `kv_dim`, which compiles and reads fine and is wrong. Each `kv.v[` must be followed, on the
    /// same statement, by a `v_dim` or a variable computed from one.
    #[test]
    fn every_v_site_indexes_with_a_value_stride() {
        let src = include_str!("model.rs");
        let mut bad = Vec::new();
        for (n, line) in src.lines().enumerate() {
            // skip this test's own text, which necessarily contains the pattern it looks for
            if line.trim_start().starts_with("//") || line.contains("if !line.contains") {
                continue;
            }
            if !line.contains("kv.v[") {
                continue;
            }
            // the store form writes the slice and the stride on the same line; the read form takes its base from
            // `v_layer_base` or `vb`, both of which are derivatives of `v_dim`
            // `kv_dim` contains the substring `v_dim`, so a plain `contains` accepted the bug it was written to
            // catch. Blank out the key spelling first, then look for the value one.
            let val = line.replace("kv_dim", "").replace("pc.kv.", "");
            let ok = val.contains("v_dim")
                || val.contains("v_layer_base")
                || val.contains("vbase")
                || val.contains("vb..vb")
                || val.contains("vfirst");
            if !ok {
                bad.push(format!("{}: {}", n + 1, line.trim()));
            }
        }
        assert!(
            bad.is_empty(),
            "V sites using the key stride:\n{}",
            bad.join("\n")
        );
    }
}

/// Microseconds the last integer prefill spent quantising activations and in attention.
pub static SPLIT_US: [std::sync::atomic::AtomicU64; 2] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];

thread_local! {
    /// Nanoseconds inside the batched GEMM calls of the current thread, for the prefill breakdown.
    pub static GEMM_NS: std::cell::Cell<u128> = const { std::cell::Cell::new(0) };
}

/// Every matrix of the model unpacked for the batched integer kernel.
///
/// `None` means the matrix is not Q4_K, and those keep the old per token path. Building this costs one
/// pass over the weights and four times their size in memory.
#[cfg(target_arch = "x86_64")]
pub struct I8Layer {
    pub wq: Option<crate::gemm_i8::Repacked>,
    pub wk: Option<crate::gemm_i8::Repacked>,
    pub wv: Option<crate::gemm_i8::Repacked>,
    pub wo: Option<crate::gemm_i8::Repacked>,
    pub gate: Option<crate::gemm_i8::Repacked>,
    pub up: Option<crate::gemm_i8::Repacked>,
    pub down: Option<crate::gemm_i8::Repacked>,
}

/// On a target without the integer kernel the struct still exists, so the callers keep one shape,
/// but it holds nothing and no pass can claim to use it.
#[cfg(not(target_arch = "x86_64"))]
pub struct I8Layer {}

pub struct I8Weights {
    pub layers: Vec<I8Layer>,
    pub bytes: usize,
    /// How many matrices the integer kernel could not take, and so ran the old per token path.
    pub fell_back: usize,
}

#[cfg(not(target_arch = "x86_64"))]
impl I8Weights {
    pub fn build(_m: &Model) -> Self {
        Self {
            layers: Vec::new(),
            bytes: 0,
            fell_back: 0,
        }
    }
}

#[cfg(target_arch = "x86_64")]
impl I8Weights {
    pub fn build(m: &Model) -> Self {
        fn one(mat: &Mat) -> Option<crate::gemm_i8::Repacked> {
            match mat {
                Mat::Q4KV2(p) => Some(crate::gemm_i8::Repacked::new(p)),
                // Six bit matrices are expanded once here rather than run per token at every pass.
                other => {
                    let f = other.to_f32().map(|w| {
                        crate::gemm_i8::Repacked::from_f32(&w, other.rows(), other.cols())
                    });
                    if f.is_none() {
                        eprintln!(
                            "int8: no expansion for {} ({}x{})",
                            other.kind_name(),
                            other.rows(),
                            other.cols()
                        );
                    }
                    f
                }
            }
        }
        let mut bytes = 0;
        let mut fell_back = 0;
        let layers: Vec<I8Layer> = m
            .layers
            .iter()
            .map(|l| {
                let row = I8Layer {
                    wq: one(&l.wq),
                    wk: one(&l.wk),
                    wv: one(&l.wv),
                    wo: one(&l.wo),
                    gate: one(&l.gate),
                    up: one(&l.up),
                    down: one(&l.down),
                };
                for r in [
                    &row.wq, &row.wk, &row.wv, &row.wo, &row.gate, &row.up, &row.down,
                ]
                .into_iter()
                {
                    match r {
                        Some(rep) => bytes += rep.bytes(),
                        None => fell_back += 1,
                    }
                }
                row
            })
            .collect();
        Self {
            layers,
            bytes,
            fell_back,
        }
    }
}

impl Model {
    /// Whole prompt through one layer at a time, every matrix as a single batched integer GEMM.
    ///
    /// The old pass reads a weight row once per four tokens and hands the work to the pool in chunks;
    /// this reads it once per prompt and splits the output rows across threads instead. Attention and
    /// the norms stay on the caller, in the same order as before, so the only arithmetic that changes
    /// is the summation order inside a matmul.
    ///
    /// Every buffer here is flat and reused across layers. Anything allocated per token per matrix
    /// costs more than the arithmetic: a first version of this allocated a vector per token per
    /// matmul and ran at a third of the kernel speed for that reason alone.
    #[cfg(target_arch = "x86_64")]
    pub fn prefill_i8(
        &self,
        i8: &I8Weights,
        tokens: &[u32],
        kv: &mut KvCache,
        threads: usize,
    ) -> Result<Vec<f32>, String> {
        let t_pass = std::time::Instant::now();
        let c = &self.cfg;
        let n = tokens.len();
        if n == 0 {
            return Err("empty prompt".into());
        }
        let start = kv.len;
        if start + n > kv.ctx {
            return Err(format!(
                "prompt of {n} does not fit: {} used of {}",
                start, kv.ctx
            ));
        }
        let pad = n.div_ceil(8) * 8;
        let embd = c.n_embd;
        let q_dim = c.n_head * c.head_dim;
        let kv_dim = c.n_head_kv * c.head_dim;
        let group = c.n_head / c.n_head_kv;
        let inv = 1.0 / (c.head_dim as f32).sqrt();

        // Activation buffers, quantised in place for the padded token count.
        let mut acts: Vec<ActQ8> = vec![ActQ8::default(); pad];
        let mut wide: Vec<crate::q4k_v2::ActQ8K> = Vec::with_capacity(pad);
        let mut scratch = Vec::new();

        // The per-32 form is only read by a matrix the tile cannot take, so it is only built when
        // this model actually has one.
        let need_act8 = i8.fell_back > 0;
        let quant_all = |xs: &[f32],
                         rows: usize,
                         act: &mut Vec<ActQ8>,
                         wide: &mut Vec<crate::q4k_v2::ActQ8K>| {
            wide.clear();
            (0..pad).for_each(|b| {
                let lo = b.min(n - 1) * rows;
                let a = &xs[lo..lo + rows];
                wide.push(crate::q4k_v2::quantize_k(a));
                if need_act8 {
                    act[b] = quantize(a);
                }
            });
        };

        let mut x = vec![0f32; n * embd];
        for (b, t) in tokens.iter().enumerate() {
            let row = self.tok_embd.row(*t as usize);
            x[b * embd..b * embd + embd].copy_from_slice(&row);
        }

        let mut h = vec![0f32; n * embd];
        let mut q = Vec::new();
        let mut k = Vec::new();
        let mut v = Vec::new();
        let mut attn = vec![0f32; n * q_dim];
        let (mut t_quant, mut t_attn) = (0f64, 0f64);
        // The integer path is the one being tuned, so its epilogue gets clocks too: the residual
        // adds, the gated activation, and the quantise of the finished attention vector.
        let (mut t_res, mut t_silu, mut t_attnq) = (0f64, 0f64, 0f64);
        // The rotation depends only on the position, so the table is built once per prompt
        // instead of a `powf` and a `sin_cos` per pair per head per layer: 5,2 million of them.
        let rope_tables: Vec<Vec<(f32, f32)>> = (0..n)
            .map(|i| self.rope_table((start + i) as f32, c.head_dim, c.rope_base))
            .collect();
        let mut gate = Vec::new();
        let mut up = Vec::new();
        for (li, layer) in self.layers.iter().enumerate() {
            let w = &i8.layers[li];

            h.copy_from_slice(&x[..n * embd]);
            for b in 0..n {
                rmsnorm_in_place(&mut h[b * embd..b * embd + embd], &layer.attn_norm, c.eps);
            }
            let tq = std::time::Instant::now();
            quant_all(&h, embd, &mut acts, &mut wide);
            t_quant += tq.elapsed().as_secs_f64();
            let views: Vec<crate::q4k_v2::ActView> = wide.iter().map(|a| a.view()).collect();

            let run_into = |m: &Mat,
                            rep: Option<&crate::gemm_i8::Repacked>,
                            views: &[crate::q4k_v2::ActView],
                            act: &[ActQ8],
                            out: &mut Vec<f32>| {
                let rows = m.rows();
                // No `clear` and no zero fill: every row of the buffer is written below, so the
                // memset was 300 MB of work per pass that nobody read.
                if out.len() != pad * rows {
                    out.resize(pad * rows, 0.0);
                }
                let t0 = std::time::Instant::now();
                match rep {
                    Some(r) => unsafe {
                        crate::gemm_i8::matmul_threaded(r, views, out, r.rows, threads)
                    },
                    None => {
                        // A matrix the integer kernel cannot take still has to keep up, so the token
                        // rows are split the same way the tile splits output rows. One matrix per
                        // layer falls back here, and doing it serially swallowed the whole win.
                        let base = out.as_mut_ptr() as usize;
                        let slice = pad.div_ceil(threads.max(1));
                        std::thread::scope(|sc| {
                            for w in 0..threads.max(1) {
                                let lo = w * slice;
                                if lo >= pad {
                                    break;
                                }
                                let hi = (lo + slice).min(pad);
                                sc.spawn(move || {
                                    for (off, a) in act[lo..hi].iter().enumerate() {
                                        let b = lo + off;
                                        let row = m.gemv(a);
                                        unsafe {
                                            std::ptr::copy_nonoverlapping(
                                                row.as_ptr(),
                                                (base as *mut f32).add(b * rows),
                                                rows,
                                            );
                                        }
                                    }
                                });
                            }
                        });
                    }
                }
                GEMM_NS.with(|cc| cc.set(cc.get() + t0.elapsed().as_nanos()));
                if phase::enabled() {
                    phase::add(&phase::MATMUL, t0.elapsed().as_nanos());
                }
            };
            // The matrices that share one set of activations share one set of workers too: q, k and
            // v arrive together, and so do the gate and up halves of the feed forward.
            let run_many =
                |items: &mut [(&Mat, Option<&crate::gemm_i8::Repacked>, &mut Vec<f32>)],
                 views: &[crate::q4k_v2::ActView],
                 acts: &[ActQ8]| {
                    let mut done = false;
                    if threads > 1 && items.iter().all(|(_, rep, _)| rep.is_some()) {
                        for (m, _, out) in items.iter_mut() {
                            let rows = m.rows();
                            if out.len() != pad * rows {
                                out.resize(pad * rows, 0.0);
                            }
                        }
                        let band: Vec<(&crate::gemm_i8::Repacked, *mut f32, usize)> = items
                            .iter()
                            .map(|(m, rep, out)| {
                                let rep = rep.expect("a layer listed for the batch was repacked");
                                (rep, out.as_ptr() as *mut f32, m.rows())
                            })
                            .collect();
                        let t0 = std::time::Instant::now();
                        unsafe {
                            crate::gemm_i8::matmul_many_threaded(&band, views, threads);
                        }
                        GEMM_NS.with(|cc| cc.set(cc.get() + t0.elapsed().as_nanos()));
                        if phase::enabled() {
                            phase::add(&phase::MATMUL, t0.elapsed().as_nanos());
                        }
                        done = true;
                    }
                    if !done {
                        for (m, rep, out) in items.iter_mut() {
                            run_into(m, *rep, views, acts, out);
                        }
                    }
                };
            run_many(
                &mut [
                    (&layer.wq, w.wq.as_ref(), &mut q),
                    (&layer.wk, w.wk.as_ref(), &mut k),
                    (&layer.wv, w.wv.as_ref(), &mut v),
                ],
                &views,
                &acts,
            );

            // Head norms, rotation and the cache write, token by token. Split the same way the
            // attention block below is split: a token writes only its own rows of q, k, v and its
            // own slot in the cache, so no two workers touch the same byte and no lock is needed.
            // This was the largest serial block in the pass, 60 ms of 267 on three workers, and it
            // did not get smaller when workers were added.
            let qr = layer.wq.rows();
            let kr = layer.wk.rows();
            add_bias_flat(&mut q, qr, &layer.qbias);
            add_bias_flat(&mut k, kr, &layer.kbias);
            add_bias_flat(&mut v, kr, &layer.vbias);
            let kvbase = li * kv.ctx() * kv_dim;
            let per_tok = n.div_ceil(threads.max(1));
            // Every slice below is cut from n, never from the length of another slice, so a padded
            // buffer cannot shift an offset and a short last chunk cannot index past the rope table.
            let mut jobs: Vec<TokenChunk<'_>> = Vec::new();
            {
                let mut qrest: &mut [f32] = &mut q;
                let mut krest: &mut [f32] = &mut k;
                let mut vrest: &mut [f32] = &mut v;
                let first = kvbase + start * kv_dim;
                let vfirst = li * kv.ctx() * kv.v_dim + start * kv.v_dim;
                let mut kcache: &mut [u16] = &mut kv.k[first..];
                let mut vcache: &mut [u16] = &mut kv.v[vfirst..];
                let mut lo = 0usize;
                while lo < n {
                    let cnt = per_tok.min(n - lo);
                    let (qj, qtail) = qrest.split_at_mut(cnt * qr);
                    qrest = qtail;
                    let (kj, ktail) = krest.split_at_mut(cnt * kr);
                    krest = ktail;
                    let (vj, vtail) = vrest.split_at_mut(cnt * kr);
                    vrest = vtail;
                    let (kkj, ktail) = kcache.split_at_mut(cnt * kv_dim);
                    kcache = ktail;
                    let (vvj, vtail) = vcache.split_at_mut(cnt * kv.v_dim);
                    vcache = vtail;
                    jobs.push((qj, kj, vj, kkj, vvj, lo));
                    lo += cnt;
                }
            }
            let tables = &rope_tables;
            std::thread::scope(|sc| {
                for (qj, kj, vj, kcache, vcache, lo) in jobs {
                    sc.spawn(move || {
                        let ph = phase::enabled();
                        let (mut tn, mut tk) = (0u128, 0u128);
                        let cnt = qj.len() / qr;
                        for b in 0..cnt {
                            let tok = lo + b;
                            // One pass per head, norm then rotation, as before: splitting them
                            // reloads the same q and k rows twice and cost 6 to 12 percent.
                            let t0 = if ph {
                                Some(std::time::Instant::now())
                            } else {
                                None
                            };
                            for hh in 0..c.n_head {
                                let sl = b * qr + hh * c.head_dim;
                                let qh = &mut qj[sl..sl + c.head_dim];
                                if let Some(n) = &layer.q_norm {
                                    rmsnorm_in_place(qh, n, c.eps);
                                }
                                rope_with_style(qh, &tables[tok], c.rope_interleaved);
                            }
                            for hh in 0..c.n_head_kv {
                                let sl = b * kr + hh * c.head_dim;
                                let kh = &mut kj[sl..sl + c.head_dim];
                                if let Some(n) = &layer.k_norm {
                                    rmsnorm_in_place(kh, n, c.eps);
                                }
                                rope_with_style(kh, &tables[tok], c.rope_interleaved);
                            }
                            let t2 = if ph {
                                Some(std::time::Instant::now())
                            } else {
                                None
                            };
                            let base = b * kv_dim;
                            store_f16(
                                &mut kcache[base..base + kv_dim],
                                &kj[b * kr..b * kr + kv_dim],
                            );
                            store_f16(
                                &mut vcache[base..base + kv_dim],
                                &vj[b * kr..b * kr + kv_dim],
                            );
                            if let (Some(t0), Some(t2)) = (t0, t2) {
                                tn += (t2 - t0).as_nanos();
                                tk += (std::time::Instant::now() - t2).as_nanos();
                            }
                        }
                        if ph {
                            // fused norm + rotation of q and k
                            phase::add(&phase::NORMH, tn);
                            phase::add(&phase::KVSTORE, tk);
                        }
                    });
                }
            });

            // The head sums accumulate into the buffer, so it starts from zero for every layer.
            attn.fill(0f32);
            let ta = std::time::Instant::now();
            // The token range is split across threads: a token only reads cache positions up to its
            // own, which are all written by now, so the ranges never touch a value being written and
            // the whole block needs no unsafe and no shared scratch.
            let kref: &[u16] = &kv.k;
            let vref: &[u16] = &kv.v;
            let qref: &[f32] = &q;
            let ctx = kv.ctx;
            let per = n.div_ceil(threads.max(1));
            let hd = c.head_dim;
            let n_head = c.n_head;
            let layer_base0 = li * ctx * kv_dim;
            std::thread::scope(|sc| {
                for (wi, chunk) in attn.chunks_mut(per * q_dim).enumerate() {
                    let lo = wi * per;
                    sc.spawn(move || {
                        let mut sbuf0 = vec![0f32; ctx];
                        let mut sbuf1 = vec![0f32; ctx];
                        let mut done = 0usize;
                        let mut rest = chunk;
                        while rest.len() >= 2 * q_dim {
                            let b0 = lo + done;
                            let pos0 = start + b0;
                            let pos1 = pos0 + 1;
                            let (pair, tail) = rest.split_at_mut(2 * q_dim);
                            let (o0, o1) = pair.split_at_mut(q_dim);
                            for hh in 0..n_head {
                                let kvh = hh / group;
                                let base = layer_base0 + kvh * hd;
                                let at = b0 * qr + hh * hd;
                                let q0 = &qref[at..at + hd];
                                let q1 = &qref[at + qr..at + qr + hd];
                                let mut t = 0;
                                while t + 8 <= pos0 + 1 {
                                    let (s0, s1) =
                                        unsafe { dot8x2_f16(q0, q1, &kref[base..], kv_dim, t, hd) };
                                    sbuf0[t..t + 8].copy_from_slice(&s0);
                                    sbuf1[t..t + 8].copy_from_slice(&s1);
                                    t += 8;
                                }
                                while t <= pos0 {
                                    let kb = base + t * kv_dim;
                                    sbuf0[t] = dot_f16(q0, &kref[kb..kb + hd]);
                                    sbuf1[t] = dot_f16(q1, &kref[kb..kb + hd]);
                                    t += 1;
                                }
                                let kb = base + pos1 * kv_dim;
                                sbuf1[pos1] = dot_f16(q1, &kref[kb..kb + hd]);
                                for sv in sbuf0[..pos0 + 1].iter_mut() {
                                    *sv *= inv;
                                }
                                for sv in sbuf1[..pos1 + 1].iter_mut() {
                                    *sv *= inv;
                                }
                                softmax_inplace(&mut sbuf0[..pos0 + 1]);
                                softmax_inplace(&mut sbuf1[..pos1 + 1]);
                                let dst0 = &mut o0[hh * hd..hh * hd + hd];
                                let dst1 = &mut o1[hh * hd..hh * hd + hd];
                                let mut t = 0;
                                while t + 8 <= pos0 + 1 {
                                    let mut w0 = [0f32; 8];
                                    let mut w1 = [0f32; 8];
                                    w0.copy_from_slice(&sbuf0[t..t + 8]);
                                    w1.copy_from_slice(&sbuf1[t..t + 8]);
                                    unsafe {
                                        axpy8x2_f16(
                                            dst0,
                                            w0,
                                            dst1,
                                            w1,
                                            &vref[base..],
                                            kv_dim,
                                            t,
                                            hd,
                                        )
                                    };
                                    t += 8;
                                }
                                while t <= pos0 {
                                    let vb = base + t * kv_dim;
                                    axpy_f16(dst0, sbuf0[t], &vref[vb..vb + hd]);
                                    axpy_f16(dst1, sbuf1[t], &vref[vb..vb + hd]);
                                    t += 1;
                                }
                                let vb = base + pos1 * kv_dim;
                                axpy_f16(dst1, sbuf1[pos1], &vref[vb..vb + hd]);
                            }
                            done += 2;
                            rest = tail;
                        }
                        if rest.len() >= q_dim {
                            let b0 = lo + done;
                            let pos0 = start + b0;
                            let o0 = &mut rest[..q_dim];
                            for hh in 0..n_head {
                                let kvh = hh / group;
                                let base = layer_base0 + kvh * hd;
                                let at = b0 * qr + hh * hd;
                                let q0 = &qref[at..at + hd];
                                let mut t = 0;
                                while t + 8 <= pos0 + 1 {
                                    let s8 = dot8_f16(q0, &kref[base..], kv_dim, t, hd);
                                    sbuf0[t..t + 8].copy_from_slice(&s8);
                                    t += 8;
                                }
                                while t <= pos0 {
                                    let kb = base + t * kv_dim;
                                    sbuf0[t] = dot_f16(q0, &kref[kb..kb + hd]);
                                    t += 1;
                                }
                                for sv in sbuf0[..pos0 + 1].iter_mut() {
                                    *sv *= inv;
                                }
                                softmax_inplace(&mut sbuf0[..pos0 + 1]);
                                let dst0 = &mut o0[hh * hd..hh * hd + hd];
                                let mut t = 0;
                                while t + 8 <= pos0 + 1 {
                                    let mut wv = [0f32; 8];
                                    wv.copy_from_slice(&sbuf0[t..t + 8]);
                                    axpy8_f16(dst0, wv, &vref[base..], kv_dim, t, hd);
                                    t += 8;
                                }
                                while t <= pos0 {
                                    let vb = base + t * kv_dim;
                                    axpy_f16(dst0, sbuf0[t], &vref[vb..vb + hd]);
                                    t += 1;
                                }
                            }
                        }
                    });
                }
            });

            t_attn += ta.elapsed().as_secs_f64();
            let tq = std::time::Instant::now();
            quant_all(&attn, q_dim, &mut acts, &mut wide);
            t_quant += tq.elapsed().as_secs_f64();
            t_attnq += tq.elapsed().as_secs_f64();
            let views: Vec<crate::q4k_v2::ActView> = wide.iter().map(|a| a.view()).collect();
            run_into(&layer.wo, w.wo.as_ref(), &views, &acts, &mut scratch);
            let tr = std::time::Instant::now();
            let rs = self.resid_scale;
            for b in 0..n {
                for i in 0..embd {
                    x[b * embd + i] += rs * scratch[b * embd + i];
                }
            }
            t_res += tr.elapsed().as_secs_f64();

            h.copy_from_slice(&x[..n * embd]);
            for b in 0..n {
                rmsnorm_in_place(&mut h[b * embd..b * embd + embd], &layer.ffn_norm, c.eps);
            }
            quant_all(&h, embd, &mut acts, &mut wide);
            let views: Vec<crate::q4k_v2::ActView> = wide.iter().map(|a| a.view()).collect();
            run_many(
                &mut [
                    (&layer.gate, w.gate.as_ref(), &mut gate),
                    (&layer.up, w.up.as_ref(), &mut up),
                ],
                &views,
                &acts,
            );
            let hidden = layer.gate.rows();
            if scratch.len() != n * hidden {
                scratch.resize(n * hidden, 0.0);
            }
            let ts = std::time::Instant::now();
            silu_mul_in_place(
                &gate[..n * hidden],
                &up[..n * hidden],
                &mut scratch[..n * hidden],
            );
            t_silu += ts.elapsed().as_secs_f64();
            quant_all(&scratch, hidden, &mut acts, &mut wide);
            let views: Vec<crate::q4k_v2::ActView> = wide.iter().map(|a| a.view()).collect();
            run_into(&layer.down, w.down.as_ref(), &views, &acts, &mut gate);
            let tr = std::time::Instant::now();
            for b in 0..n {
                for i in 0..embd {
                    x[b * embd + i] += rs * gate[b * embd + i];
                }
            }
            t_res += tr.elapsed().as_secs_f64();
        }
        kv.len = start + n;

        let xf = rmsnorm(&x[(n - 1) * embd..n * embd], &self.out_norm, c.eps);
        SPLIT_US[0].store((t_quant * 1e6) as u64, std::sync::atomic::Ordering::Relaxed);
        SPLIT_US[1].store((t_attn * 1e6) as u64, std::sync::atomic::Ordering::Relaxed);
        if phase::enabled() {
            // The integer path has no per-call counters of its own: without these three the phase
            // report describes the float path and says nothing about the one being optimised.
            phase::add(&phase::NORM_QUANT, (t_quant * 1e9) as u128);
            phase::add(&phase::ATTN, (t_attn * 1e9) as u128);
            phase::add(&phase::RESID, (t_res * 1e9) as u128);
            phase::add(&phase::SILU, (t_silu * 1e9) as u128);
            phase::add(&phase::ATTNQ, (t_attnq * 1e9) as u128);
            phase::add(
                &phase::PREFILL,
                (std::time::Instant::now() - t_pass).as_nanos(),
            );
        }
        let last = quantize(&xf);
        Ok(self.lm().gemv(&last))
    }
    /// The integer prefill when the cache is f16 and the caller asked for it, the general prefill
    /// otherwise. Three binaries call prefill and none of them should spell this out.
    pub fn prefill_best(
        &self,
        i8: Option<&I8Weights>,
        tokens: &[u32],
        kv: &mut Kv,
        pool: Option<&Pool>,
        batch: usize,
    ) -> Result<Vec<f32>, String> {
        #[cfg(target_arch = "x86_64")]
        if self.lora.is_none() {
            if let (Some(w), Kv::Half(c)) = (i8, &mut *kv) {
                let t = std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(4);
                return self.prefill_i8(w, tokens, c, t);
            }
        }
        self.prefill(tokens, kv, pool, batch)
    }

    /// The integer prefill needs AVX-512, which this target does not have. Say so once, plainly,
    /// instead of returning numbers from a kernel that was never compiled.
    #[cfg(not(target_arch = "x86_64"))]
    pub fn prefill_i8(
        &self,
        _i8: &I8Weights,
        _tokens: &[u32],
        _kv: &mut KvCache,
        _threads: usize,
    ) -> Result<Vec<f32>, String> {
        Err("int8 prefill needs AVX-512; unset LLM_RS_I8 and the float path runs instead".into())
    }
}

/// Two tokens' scores against the same eight cache rows.
///
/// The cache row is the thing being fetched, so sharing it between two queries halves the loads the
/// attention pass makes. Sixteen values per instruction, eight rows per call, the same shape as
/// [`dot8_f16_avx512`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c,fma")]
unsafe fn dot8x2_f16(
    q0: &[f32],
    q1: &[f32],
    k: &[u16],
    stride: usize,
    base: usize,
    n: usize,
) -> ([f32; 8], [f32; 8]) {
    use std::arch::x86_64::*;
    let mut a0 = [_mm512_setzero_ps(); 8];
    let mut a1 = [_mm512_setzero_ps(); 8];
    let mut i = 0;
    while i + 16 <= n {
        let v0 = _mm512_loadu_ps(q0.as_ptr().add(i));
        let v1 = _mm512_loadu_ps(q1.as_ptr().add(i));
        for lane in 0..8 {
            let src = k.as_ptr().add((base + lane) * stride + i);
            let kv = _mm512_cvtph_ps(_mm256_loadu_si256(src as *const __m256i));
            a0[lane] = _mm512_fmadd_ps(v0, kv, a0[lane]);
            a1[lane] = _mm512_fmadd_ps(v1, kv, a1[lane]);
        }
        i += 16;
    }
    let (mut o0, mut o1) = ([0f32; 8], [0f32; 8]);
    for lane in 0..8 {
        o0[lane] = _mm512_reduce_add_ps(a0[lane]);
        o1[lane] = _mm512_reduce_add_ps(a1[lane]);
    }
    while i < n {
        for lane in 0..8 {
            let src = (base + lane) * stride + i;
            let kv = f16_to_f32_scalar(k[src]);
            o0[lane] += q0[i] * kv;
            o1[lane] += q1[i] * kv;
        }
        i += 1;
    }
    (o0, o1)
}

/// The weighted sum for two tokens against the same eight cache rows.
///
/// Eight arguments on purpose: the body is the register layout, and bundling them into a struct
/// would move the same values through memory once per call.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn axpy8x2_f16(
    out0: &mut [f32],
    w0: [f32; 8],
    out1: &mut [f32],
    w1: [f32; 8],
    v: &[u16],
    stride: usize,
    base: usize,
    n: usize,
) {
    use std::arch::x86_64::*;
    let mut s0 = [_mm512_setzero_ps(); 8];
    let mut s1 = [_mm512_setzero_ps(); 8];
    for lane in 0..8 {
        s0[lane] = _mm512_set1_ps(w0[lane]);
        s1[lane] = _mm512_set1_ps(w1[lane]);
    }
    let mut i = 0;
    while i + 16 <= n {
        let mut acc0 = _mm512_loadu_ps(out0.as_ptr().add(i));
        let mut acc1 = _mm512_loadu_ps(out1.as_ptr().add(i));
        for lane in 0..8 {
            let src = v.as_ptr().add((base + lane) * stride + i);
            let kv = _mm512_cvtph_ps(_mm256_loadu_si256(src as *const __m256i));
            acc0 = _mm512_fmadd_ps(s0[lane], kv, acc0);
            acc1 = _mm512_fmadd_ps(s1[lane], kv, acc1);
        }
        _mm512_storeu_ps(out0.as_mut_ptr().add(i), acc0);
        _mm512_storeu_ps(out1.as_mut_ptr().add(i), acc1);
        i += 16;
    }
    while i < n {
        for lane in 0..8 {
            let kv = f16_to_f32_scalar(v[(base + lane) * stride + i]);
            out0[i] += w0[lane] * kv;
            out1[i] += w1[lane] * kv;
        }
        i += 1;
    }
}

/// Eight scores, sixteen values per instruction.
///
/// The AVX2 version converts eight halves per load; this one converts sixteen and holds eight full
/// width accumulators, which halves the instruction count per value. With 128 wide heads the inner
/// loop is eight iterations instead of sixteen.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c,fma")]
unsafe fn dot8_f16_avx512(q: &[f32], k: &[u16], stride: usize, base: usize, n: usize) -> [f32; 8] {
    use std::arch::x86_64::*;
    let mut acc = [_mm512_setzero_ps(); 8];
    let mut i = 0;
    while i + 16 <= n {
        let qv = _mm512_loadu_ps(q.as_ptr().add(i));
        for (lane, a) in acc.iter_mut().enumerate() {
            let src = k.as_ptr().add((base + lane) * stride + i);
            let kv = _mm512_cvtph_ps(_mm256_loadu_si256(src as *const __m256i));
            *a = _mm512_fmadd_ps(qv, kv, *a);
        }
        i += 16;
    }
    let mut out = [0f32; 8];
    for (lane, a) in acc.iter().enumerate() {
        out[lane] = _mm512_reduce_add_ps(*a);
    }
    while i < n {
        for (lane, o) in out.iter_mut().enumerate() {
            let src = (base + lane) * stride + i;
            *o += q[i] * f16_to_f32_scalar(k[src]);
        }
        i += 1;
    }
    out
}

/// The same widening for the weighted sum over the cache.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c,fma")]
unsafe fn axpy8_f16_avx512(
    out: &mut [f32],
    w: [f32; 8],
    v: &[u16],
    stride: usize,
    base: usize,
    n: usize,
) {
    use std::arch::x86_64::*;
    let mut wv = [_mm512_setzero_ps(); 8];
    for (lane, x) in wv.iter_mut().enumerate() {
        *x = _mm512_set1_ps(w[lane]);
    }
    let mut i = 0;
    while i + 16 <= n {
        let mut acc = _mm512_loadu_ps(out.as_ptr().add(i));
        for (lane, wt) in wv.iter().enumerate() {
            let src = v.as_ptr().add((base + lane) * stride + i);
            let kv = _mm512_cvtph_ps(_mm256_loadu_si256(src as *const __m256i));
            acc = _mm512_fmadd_ps(*wt, kv, acc);
        }
        _mm512_storeu_ps(out.as_mut_ptr().add(i), acc);
        i += 16;
    }
    while i < n {
        for (lane, wt) in w.iter().enumerate() {
            out[i] += wt * f16_to_f32_scalar(v[(base + lane) * stride + i]);
        }
        i += 1;
    }
}

#[cfg(test)]
mod kv_truncate_tests {
    use super::*;

    /// A tiny deterministic source, so the two layouts see the same numbers without a crate.
    fn lcg(seed: &mut u64) -> f32 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*seed >> 33) as f32 / (1u64 << 31) as f32) - 1.0
    }

    /// The packed cache is a quantisation, so it cannot equal f16. What it must not do is change the
    /// answer: scores and the weighted value sum have to stay inside the error the packing implies,
    /// which is one INT8 step for the keys and one Q4 step for the values.
    #[test]
    fn packed_cache_tracks_the_f16_cache() {
        let (layers, ctx, dim) = (2usize, 12usize, 128usize);
        let mut half = Kv::half(layers, ctx, dim, dim);
        let mut packed = Kv::packed(layers, ctx, dim, dim, dim).expect("128 divides 128");
        let mut seed = 7u64;
        let mut worst_score = 0f32;
        let mut worst_value = 0f32;
        for pos in 0..8 {
            let k: Vec<f32> = (0..dim).map(|_| lcg(&mut seed)).collect();
            let v: Vec<f32> = (0..dim).map(|_| lcg(&mut seed)).collect();
            half.store(0, pos, &k, &v);
            packed.store(0, pos, &k, &v);
            let q: Vec<f32> = (0..dim).map(|_| lcg(&mut seed)).collect();
            let mut sa = vec![0f32; pos + 1];
            let mut sb = vec![0f32; pos + 1];
            half.scores(0, 0, dim, Span::upto(pos), &q, &mut sa);
            packed.scores(0, 0, dim, Span::upto(pos), &q, &mut sb);
            for (a, b) in sa.iter().zip(sb.iter()) {
                let err = (a - b).abs() / a.abs().max(1.0);
                worst_score = worst_score.max(err);
            }
            // a softmax-shaped weight vector, so the value sum sees the weights a model would pass
            let mut w = vec![0f32; pos + 1];
            for (t, x) in w.iter_mut().enumerate() {
                *x = ((t as f32) - (pos as f32)).exp();
            }
            let sum: f32 = w.iter().sum();
            for x in w.iter_mut() {
                *x /= sum;
            }
            let mut va = vec![0f32; dim];
            let mut vb = vec![0f32; dim];
            half.accumulate(0, 0, dim, 0, pos, &w, &mut va);
            packed.accumulate(0, 0, dim, 0, pos, &w, &mut vb);
            // Per component the sum can be near zero by cancellation, so the error is measured
            // against the row's own magnitude instead of each component.
            let num: f32 = va
                .iter()
                .zip(vb.iter())
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f32>()
                .sqrt();
            let den: f32 = va.iter().map(|a| a * a).sum::<f32>().sqrt();
            worst_value = worst_value.max(num / den.max(1e-6));
            assert_eq!(half.len(), packed.len());
        }
        println!("worst score error {worst_score:.4}, worst value error {worst_value:.4}");
        assert!(
            worst_score < 0.02,
            "int8 keys moved a score by {worst_score:.4}"
        );
        // Q4_0 keeps one scale per 32 values, so a row of uniform noise quantises to a step of
        // |max|/8 and a sum of such rows lands about 0.18 away relative to its own length. The
        // bound here only catches a packing that is wrong, not one that is lossy: whether the loss
        // survives into the tokens is answered on a real model, not on uniform noise.
        assert!(
            worst_value < 0.25,
            "Q4 values moved a sum by {worst_value:.4}"
        );
    }

    /// The end-to-end check the unit tests cannot make: the same tiny model, the same tokens, one
    /// run on f16 and one on the packed cache, must pick the same next token at every position.
    #[test]
    fn the_packed_cache_reaches_the_same_token_as_f16() {
        let m = super::tests::tiny_llama_sized(256, 4, 64, 256);
        let c = &m.cfg;
        let dim = c.n_head_kv * c.head_dim;
        let mut half = Kv::half(c.n_layer, 64, dim, dim);
        let mut packed = Kv::packed(c.n_layer, 64, dim, dim, c.head_dim).expect("64 is one head");
        let tokens = [3u32, 5, 7, 11, 13, 17, 19, 23, 29, 31];
        let top = |v: &[f32]| {
            v.iter()
                .enumerate()
                .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, x)| {
                    if *x > bv {
                        (i, *x)
                    } else {
                        (bi, bv)
                    }
                })
                .0
        };
        let mut same = 0;
        let mut worst = 0f32;
        for (pos, t) in tokens.iter().enumerate() {
            let a = m.forward(*t, pos, &mut half);
            let b = m.forward(*t, pos, &mut packed);
            if top(&a) == top(&b) {
                same += 1;
            }
            let scale = a.iter().fold(0f32, |mx, v| mx.max(v.abs())).max(1.0);
            for (x, y) in a.iter().zip(&b) {
                worst = worst.max((x - y).abs() / scale);
            }
        }
        println!(
            "packed vs f16: {same}/{} same argmax, worst logit move {worst:.4} of the peak",
            tokens.len()
        );
        assert_eq!(
            same,
            tokens.len(),
            "the packed cache picked a different token"
        );
        assert!(worst < 0.25, "logits moved {worst:.4} of the peak");
    }

    #[test]
    fn truncate_moves_the_end_back_and_never_forward() {
        let mut c = KvCache::new(2, 16, 8);
        c.len = 8;
        c.truncate(4);
        assert_eq!(c.len, 4);
        c.truncate(9);
        assert_eq!(c.len, 4);
        c.truncate(0);
        assert_eq!(c.len, 0);
    }

    /// A startup budget is asked before the prompt is stored, so it must not read the length: the
    /// old call printed 0.0 MB for a cache that later costs hundreds.
    #[test]
    fn bytes_at_sizes_the_cache_before_it_holds_anything() {
        let m = super::tests::tiny_llama_sized(256, 4, 64, 256);
        let c = &m.cfg;
        let dim = c.n_head_kv * c.head_dim;
        let ctx = 64usize;
        let half = Kv::half(c.n_layer, ctx, dim, dim);
        let packed = Kv::packed(c.n_layer, ctx, dim, dim, c.head_dim).expect("64 is one head");
        for kv in [&half, &packed] {
            assert_eq!(kv.bytes_used(c.n_layer), 0, "an empty cache holds nothing");
            assert!(
                kv.bytes_at(c.n_layer, ctx) > 0,
                "a full cache has to have a size"
            );
            assert_eq!(kv.bytes_at(c.n_layer, 0), 0, "no tokens cannot cost bytes");
        }
        assert_eq!(
            half.bytes_at(c.n_layer, ctx),
            ctx * c.n_layer * dim * 2 * 2,
            "f16 holds k and v at two bytes each"
        );
        assert!(
            packed.bytes_at(c.n_layer, ctx) * 2 < half.bytes_at(c.n_layer, ctx),
            "the packed cache is meant to be well under half the f16 size"
        );
    }
}

#[cfg(test)]
mod slab_read_tests {
    use super::*;

    /// A slab read has to return exactly what the row reads return, in the same order: it replaces
    /// them without touching the arithmetic.
    #[test]
    fn one_slab_read_matches_the_row_reads() {
        // No env lookups in this crate outside config.rs, so the test keeps its scratch under
        // the crate's own target directory.
        let dir = std::path::Path::new("target/slab-test");
        std::fs::create_dir_all(dir).unwrap();
        let path = dir.join("rows.bin");
        let rows = 4usize;
        let row_bytes = 8usize;
        let mut want = Vec::new();
        for r in 0..rows {
            for b in 0..row_bytes {
                want.push((r * 16 + b) as u8);
            }
        }
        std::fs::write(&path, &want).unwrap();
        // Ten bytes of padding in front, so a wrong offset shows up.
        let mut padded = vec![0xAAu8; 10];
        padded.extend_from_slice(&want);
        std::fs::write(&path, &padded).unwrap();

        let f = FileMat {
            file: std::sync::Arc::new(std::fs::File::open(&path).unwrap()),
            map: None,
            offset: 10,
            row_bytes,
            rows,
            cols: row_bytes,
            kind: "Q8_0".to_string(),
        };
        let slab = f.read_slab().expect("slab");
        assert_eq!(slab, want, "slab must be the matrix bytes, in row order");
        let mut row = Vec::new();
        for r in 0..rows {
            f.read_row(r, &mut row).unwrap();
            assert_eq!(&row[..], &want[r * row_bytes..(r + 1) * row_bytes]);
        }
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn a_row_offset_overflow_is_refused() {
        let path =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("target/row-offset-test.bin");
        std::fs::create_dir_all(path.parent().expect("fixture parent")).unwrap();
        std::fs::write(&path, [0u8]).unwrap();
        let f = FileMat {
            file: std::sync::Arc::new(std::fs::File::open(&path).unwrap()),
            map: None,
            offset: u64::MAX,
            row_bytes: 1,
            rows: 1,
            cols: 1,
            kind: "Q8_0".to_string(),
        };
        let mut row = Vec::new();
        let err = f
            .read_row(1, &mut row)
            .expect_err("row offset must not wrap");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(err.to_string().contains("row offset"), "{err}");
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn a_row_offset_rejects_stride_multiplication_overflow() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("target/row-offset-stride-test.bin");
        std::fs::create_dir_all(path.parent().expect("fixture parent")).unwrap();
        std::fs::write(&path, [0u8]).unwrap();
        let f = FileMat {
            file: std::sync::Arc::new(std::fs::File::open(&path).unwrap()),
            map: None,
            offset: 0,
            row_bytes: 2,
            rows: usize::MAX,
            cols: 1,
            kind: "Q8_0".to_string(),
        };
        let mut row = Vec::new();
        let err = f
            .read_row(usize::MAX, &mut row)
            .expect_err("stride multiplication must not wrap");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn a_matrix_past_the_cap_refuses_the_slab() {
        let dir = std::path::Path::new("target/slab-test");
        std::fs::create_dir_all(dir).unwrap();
        let path = dir.join("cap.bin");
        std::fs::write(&path, [1u8, 2, 3, 4]).unwrap();
        let f = FileMat {
            file: std::sync::Arc::new(std::fs::File::open(&path).unwrap()),
            map: None,
            offset: 0,
            row_bytes: 1,
            rows: (FileMat::SLAB_MAX_BYTES as usize) + 1,
            cols: 1,
            kind: "Q8_0".to_string(),
        };
        assert!(f.read_slab().is_none());
        let _ = std::fs::remove_file(&path);
    }
}

#[cfg(test)]
mod f16_tests {
    use super::*;

    /// Subnormals are where this went wrong: 0x0001 read back as 16.0 and 0x00fc as 4032.0, so a
    /// cache row holding a small key came back thousands of times too large and poisoned the
    /// accumulation.
    #[test]
    fn half_round_trip_keeps_small_values_small() {
        for v in [
            0.0f32, 1.0, -1.0, 0.001, 123.456, -0.0, 3.0e-8, 1.5e-5, 65504.0,
        ] {
            let back = f16_to_f32_scalar(f32_to_f16(v));
            assert!(
                // A subnormal has a spacing of 6e-8, so the tolerance carries that floor.
                (back - v).abs() <= v.abs() * 1e-2 + 6.1e-8,
                "{v} came back as {back}"
            );
        }
        assert_eq!(f16_to_f32_scalar(0x0001), 5.9604645e-8);
        assert!((f16_to_f32_scalar(0x00fc) - 1.5e-5).abs() < 1e-7);
    }
}

#[cfg(test)]
mod mv_t_tests {
    use super::*;

    /// Deterministic values, so a failure is reproducible.
    fn vals(n: usize, seed: u64) -> Vec<f32> {
        let mut s = (seed << 1) | 1;
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((s >> 33) as f32) / ((1u64 << 31) as f32) - 0.5
            })
            .collect()
    }

    fn f32_mat(rows: usize, cols: usize, seed: u64) -> Mat {
        Mat::F32 {
            data: vals(rows * cols, seed),
            rows,
            cols,
        }
    }

    /// The definition, written out independently of the implementation.
    #[test]
    fn mv_t_is_the_transpose_product() {
        let (rows, cols) = (5usize, 3usize);
        let m = f32_mat(rows, cols, 7);
        let data = match &m {
            Mat::F32 { data, .. } => data.clone(),
            _ => unreachable!(),
        };
        let y = vals(rows, 9);
        let got = m.mv_t(&y);
        for i in 0..cols {
            let mut want = 0f32;
            for r in 0..rows {
                want += data[r * cols + i] * y[r];
            }
            assert!(
                (got[i] - want).abs() < 1e-6,
                "col {i}: {} vs {want}",
                got[i]
            );
        }
    }

    /// The adjoint identity, `<W^T y, x> = <y, W x>`, which has to hold whatever the layout is. This is
    /// the property a backward pass relies on, and it fails if a row is dropped or an index is off.
    #[test]
    fn mv_t_is_the_adjoint_of_mv() {
        let (rows, cols) = (4usize, 6usize);
        let m = f32_mat(rows, cols, 11);
        let x = vals(cols, 13);
        let y = vals(rows, 17);
        let mut inner_lhs = 0f32;
        for (a, b) in m.mv_t(&y).iter().zip(&x) {
            inner_lhs += a * b;
        }
        // The exact f32 product, not `gemv`: that one quantises the activation to int8, and the
        // adjoint identity only holds for the exact product.
        let data = match &m {
            Mat::F32 { data, .. } => data.clone(),
            _ => unreachable!(),
        };
        let mut inner_rhs = 0f32;
        for r in 0..rows {
            let mut acc = 0f32;
            for i in 0..cols {
                acc += data[r * cols + i] * x[i];
            }
            inner_rhs += acc * y[r];
        }
        assert!(
            (inner_lhs - inner_rhs).abs() < 1e-5,
            "adjoint broken: {inner_lhs} vs {inner_rhs}"
        );
    }
    /// A file that says nothing about scaling rotates at the plain angles, and `none` says the same thing in
    /// words: llama.cpp writes it for a conversion that applied no scaling.
    #[test]
    fn a_gguf_without_rope_scaling_is_not_scaled() {
        let kv = BTreeMap::new();
        assert_eq!(
            rope_scaling_for(&kv, "llama").expect("no block").pos_scale,
            1.0
        );
        let mut kv = BTreeMap::new();
        kv.insert(
            "llama.rope.scaling.type".to_string(),
            Value::Str("none".to_string()),
        );
        assert_eq!(rope_scaling_for(&kv, "llama").expect("none").pos_scale, 1.0);
    }

    /// `linear` divides the position by the factor, and the key is namespaced: the block under another arch
    /// must not reach this file.
    #[test]
    fn a_gguf_linear_scale_divides_the_position() {
        let mut kv = BTreeMap::new();
        kv.insert(
            "qwen3.rope.scaling.type".to_string(),
            Value::Str("linear".to_string()),
        );
        kv.insert("qwen3.rope.scaling.factor".to_string(), Value::F(2.0));
        assert_eq!(
            rope_scaling_for(&kv, "qwen3").expect("linear").pos_scale,
            0.5
        );
        assert_eq!(
            rope_scaling_for(&kv, "llama")
                .expect("other arch")
                .pos_scale,
            1.0
        );
    }

    /// A factor that would divide by zero, flip the sign or be NaN is an error, not a silent 1.0.
    #[test]
    fn a_gguf_linear_scale_without_a_usable_factor_is_an_error() {
        for factor in [
            None,
            Some(0.0),
            Some(-2.0),
            Some(f64::NAN),
            Some(f64::INFINITY),
        ] {
            let mut kv = BTreeMap::new();
            kv.insert(
                "llama.rope.scaling.type".to_string(),
                Value::Str("linear".to_string()),
            );
            if let Some(f) = factor {
                kv.insert("llama.rope.scaling.factor".to_string(), Value::F(f));
            }
            let e = rope_scaling_for(&kv, "llama").expect_err("must be refused");
            assert_eq!(e.kind(), io::ErrorKind::InvalidData, "factor {factor:?}");
        }
    }

    /// A gguf `yarn` block reaches the `Yarn` table with the keys llama.cpp writes, and the missing
    /// original length falls back to the file's trained context instead of zero.
    #[test]
    fn a_gguf_yarn_scale_builds_the_reference_table() {
        let mut kv = BTreeMap::new();
        kv.insert(
            "llama.rope.scaling.type".to_string(),
            Value::Str("yarn".to_string()),
        );
        kv.insert("llama.rope.scaling.factor".to_string(), Value::F(2.0));
        kv.insert("llama.context_length".to_string(), Value::U(4096));
        let r = rope_scaling_for(&kv, "llama").expect("yarn");
        assert_eq!(r.pos_scale, 1.0, "yarn is not a position division");
        let yarn = r.yarn.expect("yarn has to reach the model");
        assert_eq!(yarn.orig_ctx, 4096.0);
        assert_eq!(yarn.beta_fast, 32.0);
        assert_eq!(yarn.beta_slow, 1.0);
        assert!((yarn.attn_factor - (0.1 * 2f32.ln() + 1.0)).abs() < 1e-6);
        let want = Yarn {
            factor: 2.0,
            orig_ctx: 4096.0,
            beta_fast: 32.0,
            beta_slow: 1.0,
            attn_factor: yarn.attn_factor,
        };
        assert_eq!(
            yarn.table_at(7.0, 8, 1_000_000.0),
            want.table_at(7.0, 8, 1_000_000.0)
        );
    }

    /// Scaling kinds this engine has no blend for. Loading one at the plain angles is the failure this
    /// refusal exists to stop, so the message names the kind.
    #[test]
    fn a_gguf_unapplied_rope_scale_is_refused_by_name() {
        for kind in ["llama3", "dynamic", "mystery"] {
            let mut kv = BTreeMap::new();
            kv.insert(
                "llama.rope.scaling.type".to_string(),
                Value::Str(kind.to_string()),
            );
            kv.insert("llama.rope.scaling.factor".to_string(), Value::F(8.0));
            let e = rope_scaling_for(&kv, "llama").expect_err("must be refused");
            assert_eq!(e.kind(), io::ErrorKind::Unsupported, "{kind}");
            assert!(
                e.to_string().contains(kind),
                "the message must name {kind}: {e}"
            );
        }
    }
    /// A linear factor turns whole positions into halves, so the table has to rotate at a fractional position.
    /// Two rotations of a half are one rotation of a whole: that identity holds only if the fraction survives
    /// the angle, and truncating it turns the half into a no-op.
    #[test]
    fn a_half_position_rotates_to_between_its_neighbours() {
        let start: Vec<f32> = vec![1.0, 0.0, 0.3, 0.7, 0.5, 0.5, 0.2, 0.9];
        let mut twice = start.clone();
        rope_style_at(&mut twice, 0.5, 10_000.0, false);
        assert_ne!(
            twice, start,
            "a rotation by half a position must move the vector"
        );
        rope_style_at(&mut twice, 0.5, 10_000.0, false);
        let mut once = start.clone();
        rope_style(&mut once, 1, 10_000.0, false);
        let worst = twice
            .iter()
            .zip(&once)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(worst < 1e-6, "0.5 + 0.5 must land on 1.0, off by {worst}");
    }

    /// A one-layer llama file written by hand: the rule above can be tested without a file, and a rule the
    /// loader never calls would pass those tests and still rotate every gguf at the plain angles.
    fn write_gguf_llama(path: &str, scaling: Option<(&str, f64)>) {
        // 256 is the smallest hidden size this engine's Q4_K path accepts, so the fixture pays for it in bytes
        // rather than fighting the loader with a shape it refuses.
        const N: usize = 256;
        fn vals(seed: u32, n: usize) -> Vec<f32> {
            let mut st = seed;
            (0..n)
                .map(|_| {
                    st = st.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (st >> 8) as f32 / 16_777_216.0 - 0.5
                })
                .collect()
        }
        let embd = vals(1, N * N);
        let out = vals(2, N * N);
        let norm = vec![1.0f32; N];
        let blocks = [
            "blk.0.attn_norm.weight",
            "blk.0.attn_q.weight",
            "blk.0.attn_k.weight",
            "blk.0.attn_v.weight",
            "blk.0.attn_output.weight",
            "blk.0.ffn_norm.weight",
            "blk.0.ffn_gate.weight",
            "blk.0.ffn_up.weight",
            "blk.0.ffn_down.weight",
        ];
        let rows: Vec<Vec<f32>> = (3..3 + blocks.len() as u32)
            .map(|s| vals(s, N * N))
            .collect();
        let mut ts = vec![
            ("token_embd.weight", &[256, 256][..], embd.as_slice()),
            ("output.weight", &[256, 256][..], out.as_slice()),
            ("output_norm.weight", &[256][..], norm.as_slice()),
        ];
        for (i, name) in blocks.iter().enumerate() {
            if name.contains("norm") {
                ts.push((name, &[256][..], norm.as_slice()));
            } else {
                ts.push((name, &[256, 256][..], rows[i].as_slice()));
            }
        }
        let tensors: Vec<_> = ts
            .iter()
            .map(|(name, dims, data)| crate::gguf_write::Tensor {
                name,
                dims,
                data,
                quantised: None,
            })
            .collect();

        let mut meta: Vec<(&str, Value)> = vec![
            ("general.architecture", Value::Str("llama".to_string())),
            ("llama.embedding_length", Value::U(256)),
            ("llama.attention.head_count", Value::U(2)),
            ("llama.attention.head_count_kv", Value::U(2)),
            ("llama.rope.dimension_count", Value::U(128)),
            ("llama.block_count", Value::U(1)),
            ("llama.feed_forward_length", Value::U(256)),
            ("llama.context_length", Value::U(256)),
            ("llama.attention.layer_norm_rms_epsilon", Value::F(1e-6)),
            ("llama.rope.freq_base", Value::F(10_000.0)),
        ];
        if let Some((kind, factor)) = scaling {
            meta.push(("llama.rope.scaling.type", Value::Str(kind.to_string())));
            meta.push(("llama.rope.scaling.factor", Value::F(factor)));
        }
        crate::gguf_write::write(
            path,
            &crate::gguf_write::File_ {
                metadata: &meta,
                tensors: &tensors,
            },
        )
        .expect("write the fixture");
    }

    fn kv_for(m: &Model) -> Kv {
        let c = &m.cfg;
        Kv::half(
            c.n_layer,
            16,
            c.n_head_kv * c.head_dim,
            c.n_head_kv * c.head_dim,
        )
    }

    /// The logits after three consecutive positions, no gaps: a gap leaves zero keys in the cache and the
    /// softmax then reads entries that were never written, which would make any two runs differ for a reason
    /// that has nothing to do with rope.
    fn prefill(m: &Model, tokens: [u32; 3]) -> Vec<f32> {
        let mut kv = kv_for(m);
        let mut out = Vec::new();
        for (pos, t) in tokens.iter().enumerate() {
            out = m.forward(*t, pos, &mut kv);
        }
        out
    }

    #[test]
    fn pooled_blocks_match_flat_forward() {
        let m = crate::model::tests::tiny_llama_sized(256, 4, 64, 256);
        let c = &m.cfg;
        let mut flat = kv_for(&m);
        let mut pool = crate::kv_pool::KvPool::new(
            c.n_layer,
            c.n_head_kv * c.head_dim,
            c.n_head_kv * c.head_dim,
            crate::kv_pool::BLOCK_TOKENS,
            4,
        );
        let mut table = crate::kv_pool::BlockTable::new();
        for (pos, t) in [3u32, 5, 7].into_iter().enumerate() {
            let a = m.forward(t, pos, &mut flat);
            let b = m
                .forward_blocks(t, pos, &mut pool, &mut table)
                .expect("pooled forward");
            assert_eq!(a, b, "position {pos}");
        }
    }

    /// The loader has to reach the angles, not just carry a field. Three files whose only differences are the
    /// scaling block must behave in exactly two ways: `none` and no block agree to the bit, and `linear 2`
    /// moves the logits, because half the position is a different rotation.
    ///
    /// This is the wiring half of the proof. The arithmetic of `1/factor` is on `rope_scaling_for` above, and
    /// the exact angles are on the HuggingFace gate, which can place one token at position 6 and another at 3.
    #[test]
    fn a_gguf_linear_scale_reaches_the_angles() {
        // `/tmp` rather than the temp-dir helper: the hotpath gate forbids environment reads outside
        // config.rs, and a test has no business being the exception.
        let dir = std::path::Path::new("/tmp");
        let tag = std::process::id();
        let plain = dir.join(format!("rope-plain-{tag}.gguf"));
        let silent = dir.join(format!("rope-none-{tag}.gguf"));
        let scaled = dir.join(format!("rope-scaled-{tag}.gguf"));
        let (pa, pn, ps) = (
            plain.to_str().unwrap(),
            silent.to_str().unwrap(),
            scaled.to_str().unwrap(),
        );
        write_gguf_llama(pa, None);
        write_gguf_llama(pn, Some(("none", 1.0)));
        write_gguf_llama(ps, Some(("linear", 2.0)));

        let a = Model::load(pa, true).expect("no block");
        let n = Model::load(pn, true).expect("none");
        let b = Model::load(ps, true).expect("linear 2");
        assert_eq!(a.rope_pos_scale, 1.0);
        assert_eq!(n.rope_pos_scale, 1.0);
        assert_eq!(b.rope_pos_scale, 0.5);

        let tokens = [5u32, 7, 9];
        let la = prefill(&a, tokens);
        let ln = prefill(&n, tokens);
        let lb = prefill(&b, tokens);

        assert_eq!(la, ln, "`none` has to be the plain table to the bit");
        let moved = la
            .iter()
            .zip(&lb)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(
            moved > 1e-3,
            "a factor of 2 has to move the logits; with the loader ignoring the block it stays 0, got {moved}"
        );

        let _ = std::fs::remove_file(&plain);
        let _ = std::fs::remove_file(&silent);
        let _ = std::fs::remove_file(&scaled);
    }

    /// `LLM_RS_LORA` is loaded into dense models, so every forward path has to see the same update:
    /// decode, embedding seam, and batch prefill. A missing `.lora` on one path would leave the
    /// batch and single-token answers different and make adapter evals lie about which path ran.
    #[test]
    fn dense_lora_is_applied_on_decode_embed_and_prefill() {
        use crate::lora::{Lora, Update};
        let n = 256usize;
        let base = crate::model::tests::tiny_llama_sized(n, 4, 64, n);
        let mut with = crate::model::tests::tiny_llama_sized(n, 4, 64, n);
        let updates = [
            "attn_q",
            "attn_k",
            "attn_v",
            "attn_output",
            "ffn_gate",
            "ffn_up",
            "ffn_down",
        ]
        .iter()
        .map(|tag| Update {
            name: format!("blk.0.{tag}"),
            rank: 1,
            d_in: n,
            d_out: n,
            scale: 1.0,
            a: vec![0.01; n],
            b: vec![0.02; n],
        })
        .collect();
        with.lora = Some(Lora { updates });
        let kvw = |c: &crate::model::Config| c.n_head_kv * c.head_dim;
        let kv_for = |m: &Model| {
            let c = &m.cfg;
            Kv::half(c.n_layer, 16, kvw(c), kvw(c))
        };

        let mut kb = kv_for(&base);
        let mut kw = kv_for(&with);
        let b = base.forward(3, 0, &mut kb);
        let w = with.forward(3, 0, &mut kw);
        let moved = b
            .iter()
            .zip(&w)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(moved > 1e-3, "LoRA did not move decode logits: {moved}");

        let mut ke = kv_for(&with);
        let seam = with.forward_embedding(with.embed(3), 0, &mut ke);
        assert_eq!(
            w, seam,
            "the embedding seam must match the token path with LoRA"
        );

        let tokens = [3u32, 5, 7];
        let mut kp = kv_for(&with);
        let batch = with
            .prefill(&tokens, &mut kp, None, 1)
            .expect("tiny prefill");
        let mut ks = kv_for(&with);
        let _ = with.forward(3, 0, &mut ks);
        let _ = with.forward(5, 1, &mut ks);
        let serial = with.forward(7, 2, &mut ks);
        assert_eq!(batch.len(), serial.len());
        let diff = batch
            .iter()
            .zip(&serial)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(
            diff < 1e-4,
            "LoRA prefill differs from serial decode by {diff}"
        );
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod f16_vec_tests {
    use crate::model::{f32_to_f16, f32_to_f16_vec};

    /// The vector path replaced a hand-written scalar converter, so it has to agree with it bit
    /// for bit, including the rounding tie, the subnormal tail and the values that overflow to
    /// infinity. A speedup that changes the weights is not a speedup.
    #[test]
    fn vector_conversion_matches_the_scalar_one_bit_for_bit() {
        if !std::arch::is_x86_feature_detected!("f16c") {
            eprintln!("no f16c on this machine: the vector path was not exercised");
            return;
        }
        let mut xs = vec![
            0.0f32,
            -0.0,
            1.0,
            -1.0,
            0.5,
            1e-8,
            -1e-8,
            6.1e-5,
            3.0e-5,
            5.96e-8,
            65504.0,
            65520.0,
            1e9,
            -1e9,
            f32::INFINITY,
            f32::NEG_INFINITY,
            0.333_333_34,
        ];
        // every representable rounding tie around .5 in the mantissa, plus a deterministic spread
        let mut st = 12345u64;
        for _ in 0..5000 {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1);
            xs.push((st >> 33) as f32 / 3.0e9 - 1.0);
        }
        let mut got = Vec::new();
        f32_to_f16_vec(&xs, &mut got);
        let want: Vec<u16> = xs.iter().map(|x| f32_to_f16(*x)).collect();
        assert_eq!(got.len(), want.len());
        for (i, (a, b)) in got.iter().zip(want.iter()).enumerate() {
            assert_eq!(
                a, b,
                "value {i} = {} converted to {a:#06x}, scalar says {b:#06x}",
                xs[i]
            );
        }
        // NaN carries a payload, so compare it by class rather than by bits
        for x in [f32::NAN, -f32::NAN] {
            let mut one = Vec::new();
            f32_to_f16_vec(&[x], &mut one);
            assert_eq!(one[0] & 0x7c00, 0x7c00, "NaN must stay NaN");
        }
    }
}
