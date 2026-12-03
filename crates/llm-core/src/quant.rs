//! Activation quantization to int8, one scale per 32 values.
//!
//! This mirrors what the assembly engine does before every matmul: activations
//! never stay in f32 through the dot product.

pub const QK: usize = 32;

#[derive(Debug, Clone, Default)]
pub struct ActQ8 {
    /// Quantized values, 32 per block.
    pub q: Vec<i8>,
    /// One scale per block.
    pub d: Vec<f32>,
    /// Integer sum of each block, so kernels that need the activation sum
    /// (Q4_K subtracts a min term) never recompute it per row.
    pub sum: Vec<i32>,
    /// One scale per 256 values, built on first use. The Q4_K integer scale kernel
    /// needs it, and the same activation feeds several matrices, so caching it here
    /// saves rebuilding it once per matrix.
    pub wide: std::sync::OnceLock<crate::q4k_v2::ActQ8K>,
}

impl ActQ8 {
    /// One scale per 256 values, built once and shared by every matrix that uses
    /// this activation.
    pub fn wide(&self) -> &crate::q4k_v2::ActQ8K {
        self.wide
            .get_or_init(|| crate::q4k_v2::requantize(self))
    }

    pub fn blocks(&self) -> usize {
        self.d.len()
    }
}

/// Quantize to int8 with a symmetric scale per block of 32.
pub fn quantize(x: &[f32]) -> ActQ8 {
    let nb = x.len().div_ceil(QK);
    let mut q = vec![0i8; nb * QK];
    let mut d = vec![0f32; nb];
    let mut sum = vec![0i32; nb];
    for b in 0..nb {
        let start = b * QK;
        let end = (start + QK).min(x.len());
        let mut maxabs = 0f32;
        for v in &x[start..end] {
            let a = v.abs();
            if a > maxabs {
                maxabs = a;
            }
        }
        let scale = if maxabs > 0.0 { maxabs / 127.0 } else { 0.0 };
        d[b] = scale;
        if scale > 0.0 {
            let mut s = 0i32;
            for i in start..end {
                let v = (x[i] / scale).round().clamp(-127.0, 127.0) as i8;
                q[i] = v;
                s += v as i32;
            }
            sum[b] = s;
        }
    }
    ActQ8 { q, d, sum, wide: std::sync::OnceLock::new() }
}

/// Dequantize back to f32, used by tests and by fallback paths.
pub fn dequantize(a: &ActQ8) -> Vec<f32> {
    let mut out = vec![0f32; a.q.len()];
    for (i, v) in a.q.iter().enumerate() {
        out[i] = *v as f32 * a.d[i / QK];
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_error_is_bounded_by_half_a_step() {
        let x: Vec<f32> = (0..256).map(|i| ((i as f32) * 0.37).sin() * 3.0).collect();
        let a = quantize(&x);
        let y = dequantize(&a);
        assert_eq!(a.blocks(), 8);
        for i in 0..x.len() {
            let step = a.d[i / QK];
            assert!(
                (x[i] - y[i]).abs() <= step * 0.5 + 1e-6,
                "value {i}: {} vs {} (step {step})",
                x[i],
                y[i]
            );
        }
    }

    #[test]
    fn all_zero_block_gets_zero_scale() {
        let a = quantize(&[0f32; 32]);
        assert_eq!(a.d[0], 0.0);
        assert!(a.q.iter().all(|v| *v == 0));
    }

    #[test]
    fn full_range_value_maps_to_127() {
        let mut x = vec![0f32; 32];
        x[0] = -5.0;
        let a = quantize(&x);
        assert_eq!(a.q[0], -127);
    }
}
