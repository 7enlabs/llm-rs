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

/// The operations a model step needs from a device.
///
/// Deliberately narrow: a matrix-vector product, the same product for several activations, the
/// number of rows, and a sync point. Attention and SSM run on the caller for now because they are
/// written against host slices; a device backend that owns those buffers will add its own
/// methods rather than being forced into today's signatures.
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
        m.gemv(act)
    }

    fn gemv_batch(&self, m: &Mat, acts: &[ActQ8]) -> Option<Vec<Vec<f32>>> {
        Some(acts.iter().map(|a| m.gemv(a)).collect())
    }

    fn sync(&self) {}
}

/// The backend this build runs on.
///
/// Returns a trait object so a future device backend can be selected at runtime without touching
/// the model code. Today it is always [`Cpu`].
pub fn active() -> &'static dyn Backend {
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

    #[test]
    fn active_backend_is_the_cpu_one() {
        assert_eq!(active().name(), "cpu");
    }
}
