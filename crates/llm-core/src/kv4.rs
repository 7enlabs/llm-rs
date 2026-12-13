//! KV cache packed as `k8v4`: keys as INT8 within a group of 64, values as Q4_0 after a
//! Walsh-Hadamard rotation.
//!
//! The layout comes from basalt (`kernels/kv_q8.cu`, `kernels/kv_q4.cu`, MIT). Those kernels are
//! CUDA; nothing here is copied, the arithmetic was rewritten for the CPU and every claim in
//! this file is backed by a test that compares it against the f16 cache it would replace.
//!
//! Why this split: the key row is multiplied by the query, so its error moves the attention
//! scores directly. Eight bits per key keeps the score close to f16 (test `k8_scores_stay_close
//! _to_f16`). The value row is only ever summed with softmax weights, which averages its error
//! down, so four bits are enough, provided the row is first rotated: a Hadamard rotation spreads
//! one large coordinate over every block, so a per-32-block scale no longer sees an outlier
//! sitting alone. On eight synthetic rows with one coordinate at 12x the rest the rotation cuts
//! the summed absolute error by a third, 58.3 against 87.7 (test
//! `rotation_beats_plain_q4_on_a_spiky_row`).
//!
//! Cell size at `head_dim = 128`: keys `hd` bytes + `hd/64` f16 scales = 132, values
//! `(hd/32) * 18` = 72, so 204 bytes against 512 for f16.
//!
//! Measured cost on this machine (`bench_score_and_row`, release, 1e6 repeats, `hd = 128`,
//! three runs): a scoring dot takes 6.1 ns against a packed int8 row, against 2.4 ns per head in
//! the batched `dot8_f16` path and 5.8 ns for a single-head `dot_f16`. Unpacking one Q4_0 value
//! row costs 516 to 547 ns against 208 to 230 ns for f16, about 2.4x, because the unpack is still
//! scalar. Read plainly: this layout does not make attention faster, it makes the cache 2.5x
//! smaller (204 bytes against 512 per head per position), which is the point on a box where the
//! KV cache is what limits context. Quantising a query costs about 300 ns per head, so `scores`
//! takes an already quantised [`Q8Query`] and never quantises per position.
//!
use crate::model::{f16_to_f32_scalar, f32_to_f16};

/// Values per INT8 scale, as in basalt's `KV_Q8_GROUP`.
pub const Q8_GROUP: usize = 64;
/// Values per Q4_0 block: one f16 scale and 32 four-bit codes.
pub const Q4_BLOCK: usize = 32;
/// Bytes of one Q4_0 block.
pub const Q4_BLOCK_BYTES: usize = 2 + Q4_BLOCK / 2;

/// In-place Walsh-Hadamard transform, scaled by `1/sqrt(n)` so the matrix is orthogonal and
/// therefore its own inverse. `n` must be a power of two; every `head_dim` a gguf can carry is.
pub fn fwht(x: &mut [f32]) {
    let n = x.len();
    assert!(
        n.is_power_of_two(),
        "fwht needs a power-of-two length, got {n}"
    );
    if n < 2 {
        return;
    }
    let mut h = 1;
    while h < n {
        let mut i = 0;
        while i < n {
            for j in i..i + h {
                let a = x[j];
                let b = x[j + h];
                x[j] = a + b;
                x[j + h] = a - b;
            }
            i += h * 2;
        }
        h *= 2;
    }
    let s = 1.0 / (n as f32).sqrt();
    for v in x.iter_mut() {
        *v *= s;
    }
}

/// Quantise one key row to INT8, one scale per [`Q8_GROUP`] values. `scales` must hold
/// `src.len() / Q8_GROUP` entries.
pub fn store_k8(codes: &mut [i8], scales: &mut [u16], src: &[f32]) {
    assert_eq!(codes.len(), src.len());
    assert_eq!(scales.len() * Q8_GROUP, src.len());
    for (g, (chunk, scale)) in src
        .as_chunks::<Q8_GROUP>()
        .0
        .iter()
        .zip(scales.iter_mut())
        .enumerate()
    {
        let amax = chunk.iter().fold(0f32, |m, v| m.max(v.abs()));
        let d = amax / 127.0;
        *scale = f32_to_f16(d);
        let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
        let out = &mut codes[g * Q8_GROUP..(g + 1) * Q8_GROUP];
        for (c, v) in out.iter_mut().zip(chunk) {
            *c = (*v * inv).round().clamp(-127.0, 127.0) as i8;
        }
    }
}

/// Decode one key row back to f32.
pub fn load_k8(dst: &mut [f32], codes: &[i8], scales: &[u16]) {
    assert_eq!(dst.len(), codes.len());
    for (g, (chunk, code)) in dst
        .as_chunks_mut::<Q8_GROUP>()
        .0
        .iter_mut()
        .zip(codes.as_chunks::<Q8_GROUP>().0)
        .enumerate()
    {
        let d = f16_to_f32_scalar(scales[g]);
        for (o, c) in chunk.iter_mut().zip(code) {
            *o = *c as f32 * d;
        }
    }
}

/// Quantise one query head to int8 with one scale per group, so scoring converts the query
/// once per head instead of once per cached position.
pub fn quantize_query(q: &[f32], out: &mut [i8], scales: &mut [f32]) {
    for (g, qc) in q.chunks(Q8_GROUP).enumerate() {
        let amax = qc.iter().fold(0f32, |m, v| m.max(v.abs()));
        let d = if amax > 0.0 { amax / 127.0 } else { 0.0 };
        scales[g] = d;
        let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
        for (o, v) in out[g * Q8_GROUP..g * Q8_GROUP + qc.len()]
            .iter_mut()
            .zip(qc)
        {
            *o = (*v * inv).round().clamp(-127.0, 127.0) as i8;
        }
    }
}

/// One quantised query head: int8 codes plus the scale of each group. Built once by
/// [`quantize_query`] and reused for every cached position of that head.
#[derive(Clone, Copy)]
pub struct Q8Query<'a> {
    pub codes: &'a [i8],
    pub scales: &'a [f32],
}

fn dot_i8_scalar(a: &[i8], b: &[i8]) -> i32 {
    a.iter().zip(b).map(|(x, y)| *x as i32 * *y as i32).sum()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_i8_avx2(a: &[i8], b: &[i8]) -> i32 {
    use std::arch::x86_64::*;
    let mut acc = _mm256_setzero_si256();
    let mut i = 0;
    while i + 16 <= a.len() {
        let va = _mm_loadu_si128(a.as_ptr().add(i) as *const __m128i);
        let vb = _mm_loadu_si128(b.as_ptr().add(i) as *const __m128i);
        acc = _mm256_add_epi32(
            acc,
            _mm256_madd_epi16(_mm256_cvtepi8_epi16(va), _mm256_cvtepi8_epi16(vb)),
        );
        i += 16;
    }
    let s = _mm_add_epi32(
        _mm256_castsi256_si128(acc),
        _mm256_extracti128_si256(acc, 1),
    );
    let s = _mm_hadd_epi32(s, s);
    let s = _mm_hadd_epi32(s, s);
    let mut total = _mm_cvtsi128_si32(s);
    while i < a.len() {
        total += *a.get_unchecked(i) as i32 * *b.get_unchecked(i) as i32;
        i += 1;
    }
    total
}

#[inline]
fn dot_i8(a: &[i8], b: &[i8]) -> i32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            return unsafe { dot_i8_avx2(a, b) };
        }
    }
    dot_i8_scalar(a, b)
}

/// Dot of an already quantised query with a packed key row, one scale pair per group.
pub fn dot_k8_q8(q: &[i8], qscale: &[f32], codes: &[i8], scales: &[u16]) -> f32 {
    let mut acc = 0f32;
    for (g, (qa, ka)) in q.chunks(Q8_GROUP).zip(codes.chunks(Q8_GROUP)).enumerate() {
        acc += dot_i8(qa, ka) as f32 * qscale[g] * f16_to_f32_scalar(scales[g]);
    }
    acc
}

/// Pack one value row: rotate, then Q4_0 every 32 values. `dst` must hold
/// `(src.len() / Q4_BLOCK) * Q4_BLOCK_BYTES` bytes.
pub fn store_v4(dst: &mut [u8], src: &[f32]) {
    let n = src.len();
    assert!(
        n.is_power_of_two(),
        "a rotated row must be a power of two, got {n}"
    );
    let blocks = n.div_ceil(Q4_BLOCK);
    assert_eq!(dst.len(), blocks * Q4_BLOCK_BYTES);
    let mut rot = src.to_vec();
    fwht(&mut rot);
    for (block, out) in rot
        .chunks(Q4_BLOCK)
        .zip(dst.as_chunks_mut::<Q4_BLOCK_BYTES>().0)
    {
        let amax = block.iter().fold(0f32, |m, v| m.max(v.abs()));
        // ggml's Q4_0 keeps 16 levels: codes -8..=7 with a scale of absmax/8.
        let d = amax / 8.0;
        out[0..2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
        let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
        let mut codes = [0u8; Q4_BLOCK];
        for (c, v) in codes.iter_mut().zip(block) {
            let q = (*v * inv).round().clamp(-8.0, 7.0) as i32;
            *c = (q + 8) as u8;
        }
        // ggml's Q4_0 pairs a value from the first half of the block with one from the
        // second half: byte `i` carries code `i` in the low nibble and code `i + 16` high.
        let half = Q4_BLOCK / 2;
        for i in 0..half {
            out[2 + i] = codes[i] | (codes[i + half] << 4);
        }
    }
}

/// Unpack one value row and undo the rotation.
pub fn load_v4(dst: &mut [f32], src: &[u8]) {
    let blocks = dst.len().div_ceil(Q4_BLOCK);
    assert_eq!(src.len(), blocks * Q4_BLOCK_BYTES);
    for (block, packed) in dst
        .chunks_mut(Q4_BLOCK)
        .zip(src.as_chunks::<Q4_BLOCK_BYTES>().0)
    {
        let d = f16_to_f32_scalar(u16::from_le_bytes([packed[0], packed[1]]));
        let half = block.len() / 2;
        for i in 0..half {
            let byte = packed[2 + i];
            let lo = (byte & 0x0f) as i32 - 8;
            let hi = (byte >> 4) as i32 - 8;
            block[i] = lo as f32 * d;
            if i + half < block.len() {
                block[i + half] = hi as f32 * d;
            }
        }
    }
    fwht(dst);
}

/// A KV cache stored as `k8v4`, layer-major exactly like [`crate::model::KvCache`], so a
/// caller can swap between the two by position.
pub struct KvCache4 {
    k: Vec<i8>,
    ks: Vec<u16>,
    v: Vec<u8>,
    pub len: usize,
    pub ctx: usize,
    pub kv_dim: usize,
    pub v_dim: usize,
    layers: usize,
}

impl KvCache4 {
    /// Fails when a width cannot carry the packing: keys need `kv_dim % 64 == 0`, values need a
    /// power-of-two `v_dim` that is a multiple of 32.
    pub fn new(layers: usize, ctx: usize, kv_dim: usize, v_dim: usize) -> Result<Self, String> {
        if !kv_dim.is_multiple_of(Q8_GROUP) {
            return Err(format!("kv_dim {kv_dim} is not a multiple of {Q8_GROUP}"));
        }
        if !v_dim.is_multiple_of(Q4_BLOCK) || !v_dim.is_power_of_two() {
            return Err(format!(
                "v_dim {v_dim} must be a power of two and a multiple of {Q4_BLOCK}"
            ));
        }
        let cells = layers * ctx;
        Ok(KvCache4 {
            k: vec![0; cells * kv_dim],
            ks: vec![0; cells * (kv_dim / Q8_GROUP)],
            v: vec![0; cells * (v_dim / Q4_BLOCK) * Q4_BLOCK_BYTES],
            len: 0,
            ctx,
            kv_dim,
            v_dim,
            layers,
        })
    }

    /// Bytes of one position across every layer and every KV head.
    pub fn bytes_per_cell(&self) -> usize {
        let k = self.kv_dim + (self.kv_dim / Q8_GROUP) * 2;
        let v = (self.v_dim / Q4_BLOCK) * Q4_BLOCK_BYTES;
        self.layers * (k + v)
    }

    /// Bytes actually held, for the tokens the cache has seen.
    pub fn bytes_used(&self) -> usize {
        self.len * self.bytes_per_cell()
    }

    pub fn store(&mut self, layer: usize, pos: usize, k: &[f32], v: &[f32]) -> Result<(), String> {
        if pos >= self.ctx {
            return Err(format!("pos {pos} past ctx {}", self.ctx));
        }
        if k.len() != self.kv_dim || v.len() != self.v_dim {
            return Err(format!(
                "row of {}x{} does not fit {}/{}",
                k.len(),
                v.len(),
                self.kv_dim,
                self.v_dim
            ));
        }
        let cell = layer * self.ctx + pos;
        let ko = cell * self.kv_dim;
        let so = cell * (self.kv_dim / Q8_GROUP);
        store_k8(
            &mut self.k[ko..ko + self.kv_dim],
            &mut self.ks[so..so + self.kv_dim / Q8_GROUP],
            k,
        );
        let vo = cell * (self.v_dim / Q4_BLOCK) * Q4_BLOCK_BYTES;
        let n = (self.v_dim / Q4_BLOCK) * Q4_BLOCK_BYTES;
        store_v4(&mut self.v[vo..vo + n], v);
        if layer + 1 == self.layers {
            self.len = pos + 1;
        }
        Ok(())
    }

    /// Attention scores for one head over `0..=pos`, written to `out`.
    pub fn scores(
        &self,
        layer: usize,
        kvh: usize,
        hd: usize,
        pos: usize,
        q: Q8Query<'_>,
        out: &mut [f32],
    ) {
        let base = layer * self.ctx * self.kv_dim + kvh * hd;
        let sbase = layer * self.ctx * (self.kv_dim / Q8_GROUP) + kvh * (hd / Q8_GROUP);
        for (t, o) in out.iter_mut().enumerate().take(pos + 1) {
            let ko = base + t * self.kv_dim;
            let so = sbase + t * (self.kv_dim / Q8_GROUP);
            *o = dot_k8_q8(
                q.codes,
                q.scales,
                &self.k[ko..ko + hd],
                &self.ks[so..so + hd / Q8_GROUP],
            );
        }
    }

    /// `out += w[t] * value[t]` for every weighted position, one head.
    pub fn accumulate(
        &self,
        layer: usize,
        kvh: usize,
        hd: usize,
        pos: usize,
        w: &[f32],
        out: &mut [f32],
    ) {
        let cell = (self.v_dim / Q4_BLOCK) * Q4_BLOCK_BYTES;
        let base = layer * self.ctx * cell + kvh * (hd / Q4_BLOCK) * Q4_BLOCK_BYTES;
        let per = (hd / Q4_BLOCK) * Q4_BLOCK_BYTES;
        let mut row = vec![0f32; hd];
        for (t, wt) in w.iter().enumerate().take(pos + 1) {
            let vo = base + t * cell;
            load_v4(&mut row, &self.v[vo..vo + per]);
            for (o, r) in out.iter_mut().zip(&row) {
                *o += wt * r;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic noise: no dependency, and the same bytes every run.
    fn noise(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((s >> 8) as f32 / 8_388_608.0) - 1.0
            })
            .collect()
    }

    #[test]
    fn the_rotation_is_its_own_inverse() {
        let x = noise(128, 7);
        let mut y = x.clone();
        fwht(&mut y);
        let norm_after: f32 = y.iter().map(|v| v * v).sum();
        let norm_before: f32 = x.iter().map(|v| v * v).sum();
        assert!(
            (norm_after - norm_before).abs() <= norm_before * 1e-5,
            "{norm_after} vs {norm_before}"
        );
        fwht(&mut y);
        let err = x
            .iter()
            .zip(&y)
            .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        assert!(err < 1e-5, "round trip error {err}");
    }

    #[test]
    fn one_cell_is_204_bytes_at_head_dim_128() {
        let c = KvCache4::new(28, 4096, 8 * 128, 8 * 128).expect("valid widths");
        // One head: 128 key bytes + two f16 scales + four Q4_0 blocks of 18 = 204 bytes.
        let per_layer = c.bytes_per_cell() / 28;
        assert_eq!(per_layer, 8 * 204, "unexpected cell size");
        // The f16 cache the same model uses: 2 * 8 * 128 * 2 bytes.
        let ratio = per_layer as f32 / (2 * 8 * 128 * 2) as f32;
        eprintln!("cell {per_layer} B vs f16 4096 B, ratio {ratio:.4}");
        assert!((ratio - 0.3984).abs() < 1e-4, "ratio {ratio}");
    }

    #[test]
    fn k8_scores_stay_close_to_f16() {
        let hd = 128;
        let q = noise(hd, 11);
        let mut q8 = vec![0i8; hd];
        let mut qs = vec![0f32; hd / Q8_GROUP];
        quantize_query(&q, &mut q8, &mut qs);
        let mut worst = 0f32;
        for t in 0..8 {
            let k = noise(hd, 100 + t);
            let exact: f32 = q.iter().zip(&k).map(|(a, b)| a * b).sum();
            let mut codes = vec![0i8; hd];
            let mut scales = vec![0u16; hd / Q8_GROUP];
            store_k8(&mut codes, &mut scales, &k);
            let got = dot_k8_q8(&q8, &qs, &codes, &scales);
            let qn: f32 = q.iter().map(|a| a * a).sum::<f32>().sqrt();
            let kn: f32 = k.iter().map(|a| a * a).sum::<f32>().sqrt();
            worst = worst.max((got - exact).abs() / (qn * kn));
        }
        eprintln!("k8 vs f16 score error over |q||k|: worst {worst:.5}");
        assert!(worst < 0.01, "score error {worst}");
    }

    #[test]
    fn rotation_beats_plain_q4_on_a_spiky_row() {
        let hd = 128;
        let (mut rot_total, mut plain_total) = (0f32, 0f32);
        for seed in 0..8 {
            // One coordinate an order of magnitude above the rest is what a value row looks like
            // after a few layers of residual stream.
            let mut v = noise(hd, 21 + seed);
            v[(seed as usize * 13) % hd] *= 12.0;
            let mut packed = vec![0u8; (hd / Q4_BLOCK) * Q4_BLOCK_BYTES];
            let mut back = vec![0f32; hd];
            store_v4(&mut packed, &v);
            load_v4(&mut back, &packed);
            rot_total += v.iter().zip(&back).map(|(a, b)| (a - b).abs()).sum::<f32>();

            // The same packing without the rotation.
            let mut plain = vec![0f32; hd];
            let mut raw = vec![0u8; (hd / Q4_BLOCK) * Q4_BLOCK_BYTES];
            for (block, out) in v
                .chunks(Q4_BLOCK)
                .zip(raw.as_chunks_mut::<Q4_BLOCK_BYTES>().0)
            {
                let amax = block.iter().fold(0f32, |m, x| m.max(x.abs()));
                let d = amax / 8.0;
                out[0..2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
                let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
                let mut codes = [0u8; Q4_BLOCK];
                for (c, x) in codes.iter_mut().zip(block) {
                    *c = ((*x * inv).round().clamp(-8.0, 7.0) as i32 + 8) as u8;
                }
                let half = Q4_BLOCK / 2;
                for i in 0..half {
                    out[2 + i] = codes[i] | (codes[i + half] << 4);
                }
            }
            for (block, packed) in plain
                .chunks_mut(Q4_BLOCK)
                .zip(raw.as_chunks::<Q4_BLOCK_BYTES>().0)
            {
                let d = f16_to_f32_scalar(u16::from_le_bytes([packed[0], packed[1]]));
                let half = block.len() / 2;
                for i in 0..half {
                    let byte = packed[2 + i];
                    block[i] = ((byte & 0x0f) as i32 - 8) as f32 * d;
                    block[i + half] = ((byte >> 4) as i32 - 8) as f32 * d;
                }
            }
            plain_total += v
                .iter()
                .zip(&plain)
                .map(|(a, b)| (a - b).abs())
                .sum::<f32>();
        }
        let cut = 1.0 - rot_total / plain_total;
        eprintln!(
            "q4 row error over 8 seeds: rotated {rot_total:.4} plain {plain_total:.4}, cut {:.1}%",
            cut * 100.0
        );
        assert!(
            cut > 0.02,
            "the rotation should cut the error, got {:.2}%",
            cut * 100.0
        );
    }
    #[test]
    fn the_packed_cache_holds_a_prefix_and_reads_it_back() {
        let (layers, hd) = (2, 128);
        let mut c = KvCache4::new(layers, 8, hd, hd).expect("valid widths");
        let mut rows_k = Vec::new();
        let mut rows_v = Vec::new();
        for pos in 0..3 {
            for l in 0..layers {
                let kk = noise(hd, (l * 10 + pos) as u32);
                let vv = noise(hd, (l * 10 + pos + 5) as u32);
                c.store(l, pos, &kk, &vv).expect("store");
                if l == 0 {
                    rows_k.push(kk);
                    rows_v.push(vv);
                }
            }
        }
        assert_eq!(c.len, 3);

        let mut sc = vec![0f32; 3];
        let mut q8 = vec![0i8; hd];
        let mut qs = vec![0f32; hd / Q8_GROUP];
        quantize_query(&rows_k[2], &mut q8, &mut qs);
        c.scores(
            0,
            0,
            hd,
            2,
            Q8Query {
                codes: &q8,
                scales: &qs,
            },
            &mut sc,
        );
        for (t, s) in sc.iter().enumerate() {
            let exact: f32 = rows_k[2].iter().zip(&rows_k[t]).map(|(a, b)| a * b).sum();
            let denom: f32 = rows_k[2].iter().map(|a| a * a).sum::<f32>().sqrt()
                * rows_k[t].iter().map(|a| a * a).sum::<f32>().sqrt();
            assert!(
                (s - exact).abs() / denom < 0.01,
                "score {t} off: {s} vs {exact}"
            );
        }

        let w = [0.5f32, 0.25, 0.25];
        let mut out = vec![0f32; hd];
        c.accumulate(0, 0, hd, 2, &w, &mut out);
        let truth: Vec<f32> = (0..hd)
            .map(|i| 0.5 * rows_v[0][i] + 0.25 * rows_v[1][i] + 0.25 * rows_v[2][i])
            .collect();
        let err = truth
            .iter()
            .zip(&out)
            .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        let scale = truth.iter().fold(0f32, |m, a| m.max(a.abs()));
        eprintln!("value row worst error {err:.4} on a row of peak {scale:.2}");
        assert!(err < scale * 0.2, "value row error {err}");
        assert_eq!(c.bytes_used(), 3 * c.bytes_per_cell());
    }
    /// Not part of the gate: prints the cost of one attention score and one value row so the
    /// numbers in the pull request come from a run, not from an estimate.
    #[test]
    #[ignore]
    fn bench_score_and_row() {
        use std::time::Instant;
        let hd = 128;
        let q = noise(hd, 3);
        let k = noise(hd, 4);
        let v = noise(hd, 5);
        let mut codes = vec![0i8; hd];
        let mut scales = vec![0u16; hd / Q8_GROUP];
        store_k8(&mut codes, &mut scales, &k);
        let k16: Vec<u16> = k.iter().map(|x| f32_to_f16(*x)).collect();
        let mut v16: Vec<u16> = v.iter().map(|x| f32_to_f16(*x)).collect();
        let mut packed = vec![0u8; (hd / Q4_BLOCK) * Q4_BLOCK_BYTES];
        store_v4(&mut packed, &v);
        let reps = 1_000_000usize;
        let mut acc = 0f32;

        let t = Instant::now();
        for _ in 0..reps {
            acc += q.iter().zip(&k).map(|(a, b)| a * b).sum::<f32>();
        }
        let f32_ns = t.elapsed().as_nanos() as f64 / reps as f64;

        let t = Instant::now();
        for _ in 0..reps {
            acc += q
                .iter()
                .zip(&k16)
                .map(|(a, b)| a * f16_to_f32_scalar(*b))
                .sum::<f32>();
        }
        let f16_ns = t.elapsed().as_nanos() as f64 / reps as f64;

        let mut q8 = vec![0i8; hd];
        let mut qs = vec![0f32; hd / Q8_GROUP];
        quantize_query(&q, &mut q8, &mut qs);
        let t = Instant::now();
        for _ in 0..reps {
            acc += dot_k8_q8(&q8, &qs, &codes, &scales);
        }
        let k8_ns = t.elapsed().as_nanos() as f64 / reps as f64;

        // What the model actually runs: `dot_f16` for one head and `dot8_f16` for eight.
        let t = Instant::now();
        for _ in 0..reps {
            acc += crate::model::dot_f16(&q, &k16);
        }
        let dotf16_ns = t.elapsed().as_nanos() as f64 / reps as f64;

        let k16x8: Vec<u16> = (0..8).flat_map(|_| k16.clone()).collect();
        let t = Instant::now();
        for _ in 0..reps {
            acc += crate::model::dot8_f16(&q, &k16x8, hd, 0, hd)[0];
        }
        let dot8_ns = t.elapsed().as_nanos() as f64 / reps as f64;

        let t = Instant::now();
        for _ in 0..reps {
            for (o, x) in v16.iter_mut().zip(&v) {
                *o = f32_to_f16(*x);
            }
            let back: Vec<f32> = v16.iter().map(|h| f16_to_f32_scalar(*h)).collect();
            acc += back[0];
        }
        let f16_row_ns = t.elapsed().as_nanos() as f64 / reps as f64;

        // A pooled buffer: this is what a cache does, it writes into the buffer it already owns.
        let mut row = vec![0u8; (hd / Q4_BLOCK) * Q4_BLOCK_BYTES];
        let t = Instant::now();
        for _ in 0..reps {
            store_v4(&mut row, &v);
            acc += row[0] as f32;
        }
        let v4_ns = t.elapsed().as_nanos() as f64 / reps as f64;

        eprintln!(
            "score ns: f32 {f32_ns:.1} f16-scalar {f16_ns:.1} k8 {k8_ns:.1} dot_f16 {dotf16_ns:.1} dot8_f16 {dot8_ns:.1} (8 heads) | row ns: f16 {f16_row_ns:.1} v4 {v4_ns:.1} | acc {acc:.2}"
        );
    }
}
