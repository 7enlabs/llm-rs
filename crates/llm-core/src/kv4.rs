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
//! down, so four bits are enough, provided each block is first rotated: a Hadamard rotation
//! spreads one large coordinate over its own 32 values, so the block scale no longer spends all
//! its range on that outlier. The rotation must stay inside the block, because a scale is per
//! block and a caller unpacks one head's slice at a time (`a_wide_row_round_trips_head_by_head`
//! fails above 50% if it does not). On eight synthetic rows with one coordinate at 12x the rest
//! the rotation cuts the summed absolute error by 41.5%, 51.3 against 87.7 (test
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
    let ones = _mm256_set1_epi16(1);
    let mut acc = _mm256_setzero_si256();
    let mut i = 0;
    while i + 32 <= a.len() {
        let va = _mm256_loadu_si256(a.as_ptr().add(i) as *const __m256i);
        let vb = _mm256_loadu_si256(b.as_ptr().add(i) as *const __m256i);
        let pa = _mm256_abs_epi8(va);
        let sb = _mm256_sign_epi8(vb, va);
        let pairs = _mm256_maddubs_epi16(pa, sb);
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(pairs, ones));
        i += 32;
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

/// Dot of an already quantised query with a packed key row, one scale pair per group.
pub fn dot_k8_q8(q: &[i8], qscale: &[f32], codes: &[i8], scales: &[u16]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            return unsafe { dot_k8_q8_avx2(q, qscale, codes, scales) };
        }
    }
    let mut acc = 0f32;
    for (g, (qa, ka)) in q.chunks(Q8_GROUP).zip(codes.chunks(Q8_GROUP)).enumerate() {
        acc += dot_i8_scalar(qa, ka) as f32 * qscale[g] * f16_to_f32_scalar(scales[g]);
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_k8_q8_avx2(q: &[i8], qscale: &[f32], codes: &[i8], scales: &[u16]) -> f32 {
    let mut acc = 0f32;
    for (g, (qa, ka)) in q.chunks(Q8_GROUP).zip(codes.chunks(Q8_GROUP)).enumerate() {
        acc += dot_i8_avx2(qa, ka) as f32 * qscale[g] * f16_to_f32_scalar(scales[g]);
    }
    acc
}

/// Eight positions' scores in one pass. `q` is unpacked into registers once per group and reused
/// across the eight key rows, which are `kstride` int8 codes apart; scales live at the same
/// position in `ks` with stride `kstride / Q8_GROUP`.
pub fn dot8_k8_q8(
    q: Q8Query<'_>,
    k: &[i8],
    ks: &[u16],
    kstride: usize,
    kbase: usize,
    n: usize,
) -> [f32; 8] {
    assert!(
        n.is_multiple_of(Q8_GROUP)
            && kstride.is_multiple_of(Q8_GROUP)
            && kbase.is_multiple_of(Q8_GROUP),
        "batched k8 scoring needs Q8_GROUP-aligned n, stride and base"
    );
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        return unsafe { dot8_k8_q8_avx2(q, k, ks, kstride, kbase, n) };
    }
    let sstride = kstride / Q8_GROUP;
    let sbase = kbase / Q8_GROUP;
    let groups = n / Q8_GROUP;
    let mut out = [0f32; 8];
    for (lane, o) in out.iter_mut().enumerate() {
        let kp = kbase + lane * kstride;
        let sp = sbase + lane * sstride;
        *o = dot_k8_q8(q.codes, q.scales, &k[kp..kp + n], &ks[sp..sp + groups]);
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot8_k8_q8_avx2(
    q: Q8Query<'_>,
    k: &[i8],
    ks: &[u16],
    kstride: usize,
    kbase: usize,
    n: usize,
) -> [f32; 8] {
    use std::arch::x86_64::*;
    let ones = _mm256_set1_epi16(1);
    let sstride = kstride / Q8_GROUP;
    let sbase = kbase / Q8_GROUP;
    let groups = n / Q8_GROUP;
    let mut out = [0f32; 8];
    for g in 0..groups {
        let qp = q.codes.as_ptr().add(g * Q8_GROUP);
        let q0 = _mm256_loadu_si256(qp as *const __m256i);
        let q1 = _mm256_loadu_si256(qp.add(32) as *const __m256i);
        let pa0 = _mm256_abs_epi8(q0);
        let pa1 = _mm256_abs_epi8(q1);
        let qs = *q.scales.get_unchecked(g);
        for (lane, o) in out.iter_mut().enumerate() {
            let kp = k.as_ptr().add(kbase + lane * kstride + g * Q8_GROUP);
            let k0 = _mm256_loadu_si256(kp as *const __m256i);
            let k1 = _mm256_loadu_si256(kp.add(32) as *const __m256i);
            let p0 = _mm256_maddubs_epi16(pa0, _mm256_sign_epi8(k0, q0));
            let p1 = _mm256_maddubs_epi16(pa1, _mm256_sign_epi8(k1, q1));
            let acc = _mm256_add_epi32(_mm256_madd_epi16(p0, ones), _mm256_madd_epi16(p1, ones));
            let s = _mm_add_epi32(
                _mm256_castsi256_si128(acc),
                _mm256_extracti128_si256(acc, 1),
            );
            let s = _mm_hadd_epi32(s, s);
            let s = _mm_hadd_epi32(s, s);
            let dot = _mm_cvtsi128_si32(s);
            let sc = f16_to_f32_scalar(*ks.get_unchecked(sbase + lane * sstride + g));
            *o += dot as f32 * qs * sc;
        }
    }
    out
}

/// Pack one value row: rotate each 32-value block, then Q4_0 it. `dst` must hold
/// `(src.len() / Q4_BLOCK) * Q4_BLOCK_BYTES` bytes.
///
/// The rotation stays inside a block on purpose. Q4_0 keeps one scale per 32 values, so spreading
/// one large coordinate over its own block is all the precision that scale can spend; mixing across
/// blocks would only make a caller's slice (one head, say) unreadable without the rest of the row.
pub fn store_v4(dst: &mut [u8], src: &[f32]) {
    let n = src.len();
    assert!(
        n.is_multiple_of(Q4_BLOCK),
        "a packed row must be a multiple of {Q4_BLOCK}, got {n}"
    );
    let blocks = n.div_ceil(Q4_BLOCK);
    assert_eq!(dst.len(), blocks * Q4_BLOCK_BYTES);
    let mut rot = src.to_vec();
    for block in rot.chunks_mut(Q4_BLOCK) {
        fwht(block);
    }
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

/// Unpack one value row without undoing the rotation. Any slice aligned to `Q4_BLOCK` unpacks on
/// its own.
///
/// The rotation is linear and every block is rotated the same way, so a caller that sums many
/// weighted rows can sum in the rotated space and undo the rotation once at the end instead of once
/// per row. Same arithmetic, and it takes the transform off the per-position path.
fn load_v4_rot(dst: &mut [f32], src: &[u8]) {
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
}

/// Unpack one value row and undo the rotation.
pub fn load_v4(dst: &mut [f32], src: &[u8]) {
    load_v4_rot(dst, src);
    for block in dst.chunks_mut(Q4_BLOCK) {
        fwht(block);
    }
}

/// A KV cache stored as `k8v4`, layer-major exactly like [`crate::model::KvCache`], so a
/// caller can swap between the two by position.
#[derive(Debug)]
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
    /// Fails when a width cannot carry the packing. Every head must be a whole number of
    /// `Q8_GROUP` keys and of `Q4_BLOCK` values, and `kv_dim`/`v_dim` must be whole heads: a head
    /// of 96 values would pass a `kv_dim` check but score a row of 96 against one 64-value scale,
    /// which reads the wrong numbers instead of failing. Phi-3's head is 96 wide, so this check is
    /// the one that keeps the packed layout off it.
    pub fn new(
        layers: usize,
        ctx: usize,
        kv_dim: usize,
        v_dim: usize,
        head_dim: usize,
    ) -> Result<Self, String> {
        if head_dim == 0 || !kv_dim.is_multiple_of(head_dim) || !v_dim.is_multiple_of(head_dim) {
            return Err(format!(
                "kv_dim {kv_dim} and v_dim {v_dim} are not whole heads of {head_dim}"
            ));
        }
        if !head_dim.is_multiple_of(Q8_GROUP) || !head_dim.is_multiple_of(Q4_BLOCK) {
            return Err(format!(
                "head_dim {head_dim} is not a multiple of {Q8_GROUP} and {Q4_BLOCK}"
            ));
        }
        if !v_dim.is_multiple_of(Q4_BLOCK) {
            return Err(format!("v_dim {v_dim} is not a multiple of {Q4_BLOCK}"));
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

    /// Attention scores for one head over `from..=pos`, written to `out[from..=pos]`. Positions
    /// before `from` are left alone, the same as the f16 cache, so a sliding window costs nothing
    /// for the positions it masks.
    #[allow(clippy::too_many_arguments)]
    pub fn scores(
        &self,
        layer: usize,
        kvh: usize,
        hd: usize,
        from: usize,
        pos: usize,
        q: Q8Query<'_>,
        out: &mut [f32],
    ) {
        let base = layer * self.ctx * self.kv_dim + kvh * hd;
        let sbase = layer * self.ctx * (self.kv_dim / Q8_GROUP) + kvh * (hd / Q8_GROUP);
        let mut t = from;
        while t + 8 <= pos + 1 {
            let s = dot8_k8_q8(
                q,
                &self.k,
                &self.ks,
                self.kv_dim,
                base + t * self.kv_dim,
                hd,
            );
            out[t..t + 8].copy_from_slice(&s);
            t += 8;
        }
        while t <= pos {
            let ko = base + t * self.kv_dim;
            let so = sbase + t * (self.kv_dim / Q8_GROUP);
            out[t] = dot_k8_q8(
                q.codes,
                q.scales,
                &self.k[ko..ko + hd],
                &self.ks[so..so + hd / Q8_GROUP],
            );
            t += 1;
        }
    }

    /// Quantise an f32 query and score it, using a stack buffer for the usual head widths so
    /// the per-head call does not allocate.
    #[allow(clippy::too_many_arguments)]
    pub fn scores_f32(
        &self,
        layer: usize,
        kvh: usize,
        hd: usize,
        from: usize,
        pos: usize,
        q: &[f32],
        out: &mut [f32],
    ) {
        assert_eq!(q.len(), hd, "query len {} for head {hd}", q.len());
        const STACK_HD: usize = 512;
        if hd <= STACK_HD {
            let mut codes = [0i8; STACK_HD];
            let mut scales = [0f32; STACK_HD / Q8_GROUP];
            quantize_query(q, &mut codes[..hd], &mut scales[..hd / Q8_GROUP]);
            self.scores(
                layer,
                kvh,
                hd,
                from,
                pos,
                Q8Query {
                    codes: &codes[..hd],
                    scales: &scales[..hd / Q8_GROUP],
                },
                out,
            );
        } else {
            let mut codes = vec![0i8; hd];
            let mut scales = vec![0f32; hd / Q8_GROUP];
            quantize_query(q, &mut codes, &mut scales);
            self.scores(
                layer,
                kvh,
                hd,
                from,
                pos,
                Q8Query {
                    codes: &codes,
                    scales: &scales,
                },
                out,
            );
        }
    }

    /// `out += w[t] * value[t]` for `from..=pos`, one head. The caller passes the mask it already
    /// applied, so a window that dropped the old positions as `-inf` (weight exactly zero) can also
    /// skip their rows instead of unpacking rows whose weight adds nothing.
    ///
    /// `out` must be zero on entry: the rows are stored rotated, so the sum is un-rotated once at
    /// the end, which is only the same as rotating the increment when there was nothing there yet.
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
        let cell = (self.v_dim / Q4_BLOCK) * Q4_BLOCK_BYTES;
        let base = layer * self.ctx * cell + kvh * (hd / Q4_BLOCK) * Q4_BLOCK_BYTES;
        let per = (hd / Q4_BLOCK) * Q4_BLOCK_BYTES;
        let out = &mut out[..hd];
        debug_assert!(
            out.iter().all(|v| *v == 0.0),
            "accumulate needs a zeroed out; the single un-rotation at the end assumes it"
        );
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            unsafe {
                let mut t = from;
                while t + 8 <= pos + 1 {
                    let mut w8 = [0f32; 8];
                    for (k, slot) in w8.iter_mut().enumerate() {
                        *slot = *w.get_unchecked(t + k);
                    }
                    accumulate8_rows_avx2(out, &w8, &self.v, base + t * cell, cell, per);
                    t += 8;
                }
                if t <= pos {
                    accumulate_rows_avx2(out, w, t, pos, &self.v, base, cell, per);
                }
            }
            for block in out.chunks_mut(Q4_BLOCK) {
                fwht(block);
            }
            return;
        }
        let mut row = vec![0f32; hd];
        for (t, wt) in w.iter().enumerate().take(pos + 1).skip(from) {
            let vo = base + t * cell;
            load_v4_rot(&mut row, &self.v[vo..vo + per]);
            for (o, r) in out.iter_mut().zip(&row) {
                *o += wt * r;
            }
        }
        // Rows are stored rotated, so the weighted sum is rotated too. Undo it once here instead of
        // once per position: the transform is linear, so the two orders agree.
        for block in out.chunks_mut(Q4_BLOCK) {
            fwht(block);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn accumulate8_rows_avx2(
    out: &mut [f32],
    w: &[f32; 8],
    rows: &[u8],
    base: usize,
    cell: usize,
    per: usize,
) {
    use std::arch::x86_64::*;
    let mask = _mm_set1_epi8(0x0f);
    let eight = _mm256_set1_epi32(8);
    for b in 0..per / Q4_BLOCK_BYTES {
        let o = out.as_mut_ptr().add(b * Q4_BLOCK);
        let mut a0 = _mm256_loadu_ps(o);
        let mut a1 = _mm256_loadu_ps(o.add(8));
        let mut a2 = _mm256_loadu_ps(o.add(16));
        let mut a3 = _mm256_loadu_ps(o.add(24));
        for (lane, wt) in w.iter().enumerate() {
            let packed = rows.as_ptr().add(base + lane * cell + b * Q4_BLOCK_BYTES);
            let d = f16_to_f32_scalar(u16::from_le_bytes([*packed, *packed.add(1)]));
            let dv = _mm256_set1_ps(d * wt);
            let bytes = _mm_loadu_si128(packed.add(2) as *const __m128i);
            let lo = _mm_and_si128(bytes, mask);
            let hi = _mm_and_si128(_mm_srli_epi16(bytes, 4), mask);
            let lo0 = _mm256_sub_epi32(_mm256_cvtepu8_epi32(lo), eight);
            let lo1 = _mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(lo, 8)), eight);
            let hi0 = _mm256_sub_epi32(_mm256_cvtepu8_epi32(hi), eight);
            let hi1 = _mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(hi, 8)), eight);
            a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(lo0), dv, a0);
            a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(lo1), dv, a1);
            a2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(hi0), dv, a2);
            a3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(hi1), dv, a3);
        }
        _mm256_storeu_ps(o, a0);
        _mm256_storeu_ps(o.add(8), a1);
        _mm256_storeu_ps(o.add(16), a2);
        _mm256_storeu_ps(o.add(24), a3);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn accumulate_rows_avx2(
    out: &mut [f32],
    w: &[f32],
    from: usize,
    pos: usize,
    rows: &[u8],
    base: usize,
    cell: usize,
    per: usize,
) {
    use std::arch::x86_64::*;
    let mask = _mm_set1_epi8(0x0f);
    let eight = _mm256_set1_epi32(8);
    for (t, wt) in w.iter().enumerate().take(pos + 1).skip(from) {
        let packed_row = rows.as_ptr().add(base + t * cell);
        for b in 0..per / Q4_BLOCK_BYTES {
            let packed = packed_row.add(b * Q4_BLOCK_BYTES);
            let d = f16_to_f32_scalar(u16::from_le_bytes([*packed, *packed.add(1)]));
            let dv = _mm256_set1_ps(d * wt);
            let bytes = _mm_loadu_si128(packed.add(2) as *const __m128i);
            let lo = _mm_and_si128(bytes, mask);
            let hi = _mm_and_si128(_mm_srli_epi16(bytes, 4), mask);
            let o = out.as_mut_ptr().add(b * Q4_BLOCK);
            let lo0 = _mm256_sub_epi32(_mm256_cvtepu8_epi32(lo), eight);
            let lo1 = _mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(lo, 8)), eight);
            let hi0 = _mm256_sub_epi32(_mm256_cvtepu8_epi32(hi), eight);
            let hi1 = _mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(hi, 8)), eight);
            let a0 = _mm256_loadu_ps(o);
            let a1 = _mm256_loadu_ps(o.add(8));
            let a2 = _mm256_loadu_ps(o.add(16));
            let a3 = _mm256_loadu_ps(o.add(24));
            _mm256_storeu_ps(o, _mm256_fmadd_ps(_mm256_cvtepi32_ps(lo0), dv, a0));
            _mm256_storeu_ps(o.add(8), _mm256_fmadd_ps(_mm256_cvtepi32_ps(lo1), dv, a1));
            _mm256_storeu_ps(o.add(16), _mm256_fmadd_ps(_mm256_cvtepi32_ps(hi0), dv, a2));
            _mm256_storeu_ps(o.add(24), _mm256_fmadd_ps(_mm256_cvtepi32_ps(hi1), dv, a3));
        }
    }
}

#[cfg(test)]
mod tests;
