//! The three pieces a training loop needs around the gradients: a loss that ignores padding, an
//! optimiser, and a schedule.

use super::cross_entropy;

/// Mean cross entropy over the tokens the mask marks live, and the gradient of that same average on each
/// token's logits.
///
/// Padding must not contribute: a sequence padded to a batch length would otherwise train the model to
/// predict the pad token, and the loss would drift with the batch composition rather than with the model.
pub fn masked_loss(logits: &[Vec<f32>], targets: &[usize], mask: &[bool]) -> (f32, Vec<Vec<f32>>) {
    assert_eq!(logits.len(), mask.len(), "one mask entry per token");
    assert_eq!(targets.len(), mask.len(), "one target per token");
    let live = mask.iter().filter(|m| **m).count();
    let mut dlogits = vec![vec![0f32; logits[0].len()]; logits.len()];
    if live == 0 {
        return (0.0, dlogits);
    }
    let inv = 1.0 / live as f32;
    let mut total = 0f32;
    for (i, (l, m)) in logits.iter().zip(mask).enumerate() {
        if !m {
            continue;
        }
        let (loss, g) = cross_entropy(l, targets[i]);
        total += loss;
        for (slot, gv) in dlogits[i].iter_mut().zip(g) {
            *slot = gv * inv;
        }
    }
    (total * inv, dlogits)
}

/// Values in one packed block: sixty-four bytes of codes and one f32 scale, so 128 moments cost 68 B
/// instead of 512 B.
const Q4_BLOCK: usize = 128;

/// The sixteen magnitudes a packed `v` code can take, `2^((c-15)/3)`: five octaves in steps of 1.26.
fn q4_levels() -> &'static [f32; 16] {
    static LEVELS: std::sync::OnceLock<[f32; 16]> = std::sync::OnceLock::new();
    LEVELS.get_or_init(|| {
        let mut a = [0f32; 16];
        for (k, slot) in a.iter_mut().enumerate() {
            *slot = 2f32.powf((k as f32 - 15.0) / 3.0);
        }
        a
    })
}

/// The code whose level sits closest to `ratio`, found by four halvings. The distance is compared as a
/// ratio rather than a difference: a block of second moments spans five octaves, and a linear distance
/// would spend every tie on the largest level and bias the block upwards.
fn nearest_level(ratio: f32) -> u8 {
    let lv = q4_levels();
    let (mut lo, mut hi) = (0usize, 15usize);
    while lo < hi {
        let mid = (lo + hi) / 2;
        if lv[mid] < ratio {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    // `lo` is the first level at or above the ratio; the one below can still be closer.
    if lo > 0 && ratio / lv[lo - 1] < lv[lo] / ratio {
        return lo as u8 - 1;
    }
    lo as u8
}

/// One block of moments held at four bits a code.
#[derive(Clone, Copy)]
struct Q4Block {
    /// The largest magnitude in the block; zero means every code decodes to zero.
    scale: f32,
    codes: [u8; Q4_BLOCK / 2],
}

impl Q4Block {
    const ZERO: Q4Block = Q4Block {
        scale: 0.0,
        codes: [0u8; Q4_BLOCK / 2],
    };

    fn get(&self, i: usize) -> u8 {
        let b = self.codes[i / 2];
        if i.is_multiple_of(2) {
            b & 0x0F
        } else {
            b >> 4
        }
    }

    fn put(&mut self, i: usize, code: u8) {
        let b = &mut self.codes[i / 2];
        *b = if i.is_multiple_of(2) {
            (*b & 0xF0) | code
        } else {
            (*b & 0x0F) | (code << 4)
        };
    }

    /// A signed linear grid, `(code - 7.5) * scale / 7.5`, so the block's largest value lands on code 0 or
    /// 15 and packing what `load` wrote reproduces the same scale. `m` is a running mean of gradients: it
    /// carries a direction, so the grid has to hold zero exactly and stay uniform around it.
    fn store(&mut self, xs: &[f32]) {
        let absmax = xs.iter().fold(0f32, |a, x| a.max(x.abs()));
        self.scale = absmax;
        self.codes = [0u8; Q4_BLOCK / 2];
        if absmax == 0.0 {
            return;
        }
        let k = 7.5 / absmax;
        for (i, x) in xs.iter().enumerate() {
            self.put(i, ((x * k) + 7.5).round().clamp(0.0, 15.0) as u8);
        }
    }

    fn load(&self, out: &mut [f32]) {
        let step = self.scale / 7.5;
        for (i, o) in out.iter_mut().enumerate() {
            *o = (self.get(i) as f32 - 7.5) * step;
        }
    }

    /// The geometric grid, for `v` held as its square root. `v` only ever enters the update under a square
    /// root, so a relative error there is the error on the step; a linear grid narrow enough to be useful
    /// near the top would round every small coordinate to zero, and those are the ones the adaptive scale
    /// exists to lift.
    fn store_magnitude(&mut self, xs: &[f32]) {
        let absmax = xs.iter().fold(0f32, |a, x| a.max(x.abs()));
        self.scale = absmax;
        self.codes = [0u8; Q4_BLOCK / 2];
        if absmax == 0.0 {
            return;
        }
        let inv = 1.0 / absmax;
        for (i, x) in xs.iter().enumerate() {
            self.put(i, nearest_level((x * inv).clamp(0.0, 1.0)));
        }
    }

    fn load_magnitude(&self, out: &mut [f32]) {
        let lv = q4_levels();
        for (i, o) in out.iter_mut().enumerate() {
            *o = self.scale * lv[self.get(i) as usize];
        }
    }
}

/// AdamW: the update is `p -= lr * (m_hat / (sqrt(v_hat) + eps) + wd * p)`.
///
/// The decoupled weight decay is what makes it Adam**W**: the penalty is not folded into the gradient, so
/// it stays independent of the adaptive scale.
pub struct AdamW {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub wd: f32,
    pub step_count: u32,
    n: usize,
    /// The moments as f32, eight bytes a parameter. Empty when the moments are packed.
    m: Vec<f32>,
    v: Vec<f32>,
    /// The moments packed, 1.06 B a parameter. `v` is held as its square root.
    m4: Vec<Q4Block>,
    v4: Vec<Q4Block>,
}

impl AdamW {
    pub fn new(n: usize, lr: f32) -> Self {
        Self {
            lr,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            wd: 0.0,
            step_count: 0,
            n,
            m: vec![0f32; n],
            v: vec![0f32; n],
            m4: Vec::new(),
            v4: Vec::new(),
        }
    }

    /// The same optimiser holding its moments at four bits: 1.06 B a parameter instead of 8, paid for by
    /// re-quantising both blocks every step.
    pub fn new_4bit(n: usize, lr: f32) -> Self {
        let mut s = Self::new(0, lr);
        s.n = n;
        s.m = Vec::new();
        s.v = Vec::new();
        s.m4 = vec![Q4Block::ZERO; s.blocks()];
        s.v4 = vec![Q4Block::ZERO; s.blocks()];
        s
    }

    fn blocks(&self) -> usize {
        self.n.div_ceil(Q4_BLOCK)
    }

    /// True when the moments are packed, so a report can say which trade this run made.
    pub fn packed(&self) -> bool {
        !self.m4.is_empty()
    }

    /// Bytes the moments hold per parameter: 8 for f32, 1.0625 for packed (both moments, 68 B per 128).
    pub fn bytes_per_param(&self) -> f32 {
        if self.packed() {
            2.0 * (Q4_BLOCK / 2 + 4) as f32 / Q4_BLOCK as f32
        } else {
            8.0
        }
    }

    /// The two moment arrays and the step clock, for a checkpoint. A packed optimiser unpacks here, so the
    /// file keeps one format: the f32 arrays older readers already know.
    pub fn state(&self) -> (std::borrow::Cow<'_, [f32]>, std::borrow::Cow<'_, [f32]>) {
        use std::borrow::Cow;
        if self.m4.is_empty() {
            return (Cow::Borrowed(&self.m), Cow::Borrowed(&self.v));
        }
        let mut m = vec![0f32; self.n];
        let mut v = vec![0f32; self.n];
        self.load_moments(&mut m, &mut v);
        (Cow::Owned(m), Cow::Owned(v))
    }

    /// Write the packed moments to f32 buffers, squaring `v` back up out of its stored root.
    fn load_moments(&self, m: &mut [f32], v: &mut [f32]) {
        for (i, blk) in self.m4.iter().enumerate() {
            let at = i * Q4_BLOCK;
            let len = (self.n - at).min(Q4_BLOCK);
            blk.load(&mut m[at..at + len]);
            let root = &mut v[at..at + len];
            self.v4[i].load_magnitude(root);
            for x in root.iter_mut() {
                *x *= *x;
            }
        }
    }

    /// Pack f32 moments to four bits, freeing seven bytes a parameter. A run resumed from a checkpoint
    /// comes back with f32 moments, because the file does not say which mode wrote it; call this after
    /// `restore` when the memory matters more than the last bits of the moments.
    pub fn compress(&mut self) {
        if self.packed() {
            return;
        }
        let (m, v) = (std::mem::take(&mut self.m), std::mem::take(&mut self.v));
        self.m4 = vec![Q4Block::ZERO; self.blocks()];
        self.v4 = vec![Q4Block::ZERO; self.blocks()];
        let mut root = [0f32; Q4_BLOCK];
        for (i, chunk) in m.chunks(Q4_BLOCK).enumerate() {
            self.m4[i].store(chunk);
        }
        for (i, chunk) in v.chunks(Q4_BLOCK).enumerate() {
            let root = &mut root[..chunk.len()];
            for (slot, x) in root.iter_mut().zip(chunk) {
                *slot = x.max(0.0).sqrt();
            }
            self.v4[i].store_magnitude(root);
        }
    }

    /// Rebuild an optimiser from a checkpoint. `n` must match the moment lengths.
    pub fn restore(n: usize, lr: f32, step_count: u32, m: Vec<f32>, v: Vec<f32>) -> Option<Self> {
        if m.len() != n || v.len() != n {
            return None;
        }
        let mut s = Self::new(n, lr);
        s.step_count = step_count;
        s.m = m;
        s.v = v;
        Some(s)
    }

    pub fn step(&mut self, p: &mut [f32], g: &[f32]) {
        debug_assert_eq!(p.len(), self.n);
        debug_assert_eq!(p.len(), g.len());
        self.begin_step();
        self.step_slice(0, p, g);
    }

    /// Advance the step clock once for a model update delivered through `step_slice`.
    pub fn begin_step(&mut self) {
        self.step_count += 1;
    }

    /// One slice of a model update: `p` and `g` start at `offset` in the flat parameter order.
    /// A caller walks a model tensor by tensor after one `begin_step`, which avoids a flat copy
    /// of the weights and of the gradients (2.4 GB each on a 0.6B f32 model).
    pub fn step_slice(&mut self, offset: usize, p: &mut [f32], g: &[f32]) {
        debug_assert_eq!(p.len(), g.len());
        if self.m4.is_empty() {
            self.step_f32_at(offset, p, g);
        } else {
            self.step_4bit_at(offset, p, g);
        }
    }

    fn step_f32_at(&mut self, offset: usize, p: &mut [f32], g: &[f32]) {
        let t = self.step_count as f32;
        let c1 = 1.0 - self.beta1.powf(t);
        let c2 = 1.0 - self.beta2.powf(t);
        for i in 0..p.len() {
            let k = offset + i;
            self.m[k] = self.beta1 * self.m[k] + (1.0 - self.beta1) * g[i];
            self.v[k] = self.beta2 * self.v[k] + (1.0 - self.beta2) * g[i] * g[i];
            let m_hat = self.m[k] / c1;
            let v_hat = self.v[k] / c2;
            p[i] -= self.lr * (m_hat / (v_hat.sqrt() + self.eps) + self.wd * p[i]);
        }
    }

    /// The same update with both moments unpacked a block at a time, so only 68 B of each moment is live
    /// per 128 parameters instead of 1 KB. `v` is carried as its square root, which is the form the packed
    /// grid stores and the form the update divides by, so the square root is taken once per block.
    fn step_4bit_at(&mut self, offset: usize, p: &mut [f32], g: &[f32]) {
        let t = self.step_count as f32;
        let c1 = 1.0 - self.beta1.powf(t);
        let c2 = 1.0 - self.beta2.powf(t);
        let (inv_c1, inv_c2) = (1.0 / c1, 1.0 / c2);
        let root_c2 = inv_c2.sqrt();
        let (beta1, beta2, lr, wd, eps) = (self.beta1, self.beta2, self.lr, self.wd, self.eps);
        let mut mbuf = [0f32; Q4_BLOCK];
        let mut vbuf = [0f32; Q4_BLOCK];
        let mut done = 0usize;
        while done < p.len() {
            let global = offset + done;
            let blk = global / Q4_BLOCK;
            let in_blk = global % Q4_BLOCK;
            let valid = (self.n - blk * Q4_BLOCK).min(Q4_BLOCK);
            let take = (valid - in_blk).min(p.len() - done);
            let m = &mut mbuf[..valid];
            let root = &mut vbuf[..valid];
            self.m4[blk].load(m);
            self.v4[blk].load_magnitude(root);
            for j in 0..take {
                let b = in_blk + j;
                let gj = g[done + j];
                m[b] = beta1 * m[b] + (1.0 - beta1) * gj;
                let v = beta2 * root[b] * root[b] + (1.0 - beta2) * gj * gj;
                root[b] = v.sqrt();
                let update = (m[b] * inv_c1) / (root[b] * root_c2 + eps);
                p[done + j] -= lr * (update + wd * p[done + j]);
            }
            self.m4[blk].store(m);
            self.v4[blk].store_magnitude(root);
            done += take;
        }
    }
}

/// Scale every tensor by one factor when the global L2 norm of all gradients exceeds `max_norm`.
///
/// Returns the norm before clipping. Clipping one tensor at a time would change the direction of the
/// update; the point of the global norm is that the direction is preserved and only its length is capped.
pub fn clip_global_norm(grads: &mut [Vec<f32>], max_norm: f32) -> f32 {
    let mut total = 0f64;
    for g in grads.iter() {
        for v in g.iter() {
            total += (*v as f64) * (*v as f64);
        }
    }
    let norm = total.sqrt() as f32;
    if norm > max_norm && max_norm > 0.0 {
        let scale = max_norm / norm;
        for g in grads.iter_mut() {
            for v in g.iter_mut() {
                *v *= scale;
            }
        }
    }
    norm
}

/// Linear warmup then cosine decay to `floor`.
pub fn lr_at(step: u32, warmup: u32, total: u32, base: f32, floor: f32) -> f32 {
    if step < warmup {
        return base * (step + 1) as f32 / warmup.max(1) as f32;
    }
    let span = total.saturating_sub(warmup).max(1) as f32;
    let progress = ((step - warmup) as f32 / span).min(1.0);
    floor + (base - floor) * 0.5 * (1.0 + (std::f32::consts::PI * progress).cos())
}

#[cfg(test)]
mod optim_tests {
    use super::super::support::vals;
    use super::*;

    /// Padding is ignored: the same live tokens in a longer batch give the same loss and the same
    /// gradient on those tokens, and zero on the padded ones.
    #[test]
    fn padded_tokens_do_not_move_the_loss() {
        let a = vec![vals(5, 300, -2.0, 2.0), vals(5, 301, -2.0, 2.0)];
        let b = vec![
            vals(5, 300, -2.0, 2.0),
            vals(5, 301, -2.0, 2.0),
            vals(5, 302, -2.0, 2.0), // padding
        ];
        let (la, ga) = masked_loss(&a, &[1, 3], &[true, true]);
        let (lb, gb) = masked_loss(&b, &[1, 3, 0], &[true, true, false]);
        assert!((la - lb).abs() < 1e-6, "{la} vs {lb}");
        for i in 0..2 {
            for (k, (x, y)) in ga[i].iter().zip(&gb[i]).enumerate() {
                assert!((x - y).abs() < 1e-6, "token {i} elem {k}");
            }
        }
        for (i, g) in gb[2].iter().enumerate() {
            assert_eq!(*g, 0.0, "padded token {i} must get no gradient");
        }
    }

    /// All-masked batch is a defined zero, not a panic or a NaN.
    #[test]
    fn an_all_masked_batch_is_zero() {
        let (l, g) = masked_loss(&[vals(3, 310, -1.0, 1.0)], &[0], &[false]);
        assert_eq!(l, 0.0);
        assert!(g[0].iter().all(|v| *v == 0.0));
    }

    /// AdamW on a quadratic: each coordinate should walk to its own target and stay there.
    #[test]
    fn adamw_minimises_a_quadratic() {
        let target = vals(6, 320, -1.0, 1.0);
        let mut p = vec![0f32; 6];
        let mut opt = AdamW::new(6, 0.05);
        for _ in 0..2000 {
            let g: Vec<f32> = p.iter().zip(&target).map(|(a, b)| a - b).collect();
            opt.step(&mut p, &g);
        }
        for i in 0..6 {
            assert!(
                (p[i] - target[i]).abs() < 1e-3,
                "coord {i}: {} vs {}",
                p[i],
                target[i]
            );
        }
    }

    /// Weight decay pulls towards zero even when the gradient is zero, and does not touch the adaptive
    /// scale: after one step from `p = 1` with `g = 0`, `p` must be `1 - lr*wd*p`.
    #[test]
    fn weight_decay_is_decoupled() {
        let mut opt = AdamW::new(1, 0.1);
        opt.wd = 0.5;
        let mut p = vec![1.0f32];
        opt.step(&mut p, &[0.0]);
        // m and v are zero, so the adaptive term is 0/(0+eps) = 0 and only decay acts.
        assert!((p[0] - (1.0 - 0.1 * 0.5)).abs() < 1e-6, "p = {}", p[0]);
    }

    /// Clipping preserves direction and caps the norm.
    #[test]
    fn clipping_preserves_direction() {
        let mut g = vec![vec![3.0f32, 4.0f32], vec![0.0]];
        let before = 5.0f32;
        let reported = clip_global_norm(&mut g, 1.0);
        assert!((reported - before).abs() < 1e-6, "reported {reported}");
        let after = (g[0][0] * g[0][0] + g[0][1] * g[0][1]).sqrt();
        assert!((after - 1.0).abs() < 1e-6, "norm after {after}");
        assert!(
            (g[0][0] / g[0][1] - 3.0 / 4.0).abs() < 1e-6,
            "direction changed"
        );
        // Below the cap, nothing moves.
        let mut small = vec![vec![0.3f32, 0.4f32]];
        clip_global_norm(&mut small, 1.0);
        assert!((small[0][0] - 0.3).abs() < 1e-7 && (small[0][1] - 0.4).abs() < 1e-7);
    }

    /// Warmup rises, decay falls, both ends land where they should.
    #[test]
    fn the_schedule_warms_up_then_decays() {
        let (warmup, total, base, floor) = (10u32, 110u32, 1.0f32, 0.1f32);
        assert!(
            (lr_at(0, warmup, total, base, floor) - 0.1).abs() < 1e-6,
            "first warmup step"
        );
        assert!(
            (lr_at(warmup - 1, warmup, total, base, floor) - base).abs() < 1e-6,
            "end of warmup"
        );
        let mid = lr_at(warmup, warmup, total, base, floor);
        assert!((mid - base).abs() < 1e-6, "decay must start at base");
        let mut prev = mid;
        for s in warmup..total {
            let cur = lr_at(s, warmup, total, base, floor);
            assert!(cur <= prev + 1e-7, "lr rose at step {s}: {cur} > {prev}");
            prev = cur;
        }
        assert!(
            (lr_at(total, warmup, total, base, floor) - floor).abs() < 1e-6,
            "must reach the floor"
        );
    }

    /// A packed block keeps every value within half a step of where it was, and repacking what it decoded
    /// reproduces the same grid and the same codes: the scale comes from the block's own largest value,
    /// which lands on the extreme code, so a checkpoint round trip cannot drift it.
    #[test]
    fn a_packed_block_holds_its_values() {
        let xs = vals(Q4_BLOCK, 330, -3.0, 3.0);
        let mut b = Q4Block::ZERO;
        b.store(&xs);
        let mut back = vec![0f32; xs.len()];
        b.load(&mut back);
        let absmax = xs.iter().fold(0f32, |a, x| a.max(x.abs()));
        for (x, y) in xs.iter().zip(&back) {
            assert!((x - y).abs() <= absmax / 15.0 + 1e-6, "{x} -> {y}");
        }
        let mut again = Q4Block::ZERO;
        again.store(&back);
        assert_eq!(again.codes, b.codes, "codes moved on a repack");
        assert!(
            (again.scale - b.scale).abs() <= b.scale * 1e-6,
            "scale {} became {}",
            b.scale,
            again.scale
        );
    }

    /// The magnitude grid holds a thirty-fold spread inside one block, the five octaves its sixteen levels
    /// cover: the small coordinates survive, which a linear grid of the same width could not do without
    /// zeroing them. A value below the smallest level lands on that level, which is why the floor is one
    /// thirty-second of the block, not zero.
    #[test]
    fn the_magnitude_grid_keeps_small_values() {
        let mut xs = vec![0f32; Q4_BLOCK];
        for (i, x) in xs.iter_mut().enumerate() {
            let t = i as f32 / (Q4_BLOCK - 1) as f32;
            *x = 1.0 - t * (1.0 - 1.0 / 30.0);
        }
        let mut b = Q4Block::ZERO;
        b.store_magnitude(&xs);
        let mut back = vec![0f32; xs.len()];
        b.load_magnitude(&mut back);
        for (x, y) in xs.iter().zip(&back) {
            let rel = (x - y).abs() / x;
            assert!(rel <= 0.15, "{x} -> {y} ({rel})");
        }
        // Below the floor every value lands on the smallest level, not on zero.
        let mut tiny = vec![0f32; Q4_BLOCK];
        tiny[0] = 1.0;
        tiny[1] = 1e-4;
        let mut c = Q4Block::ZERO;
        c.store_magnitude(&tiny);
        c.load_magnitude(&mut back);
        assert!((back[1] - 1.0 / 32.0).abs() < 1e-6, "{}", back[1]);
        // Zero stays zero, which is what makes an untouched block cost nothing to decode.
        let mut zero = Q4Block::ZERO;
        zero.store_magnitude(&[0.0; Q4_BLOCK]);
        zero.load_magnitude(&mut back);
        assert!(back.iter().all(|v| *v == 0.0));
    }

    /// Four-bit moments walk the same quadratic to the same place; the grid costs a little precision, not
    /// the result. `Q4_BLOCK + 5` so the last block is a partial one.
    #[test]
    fn four_bit_moments_minimise_a_quadratic() {
        let target = vals(Q4_BLOCK + 5, 331, -1.0, 1.0);
        let mut p = vec![0f32; target.len()];
        let mut opt = AdamW::new_4bit(target.len(), 0.05);
        for _ in 0..2000 {
            let g: Vec<f32> = p.iter().zip(&target).map(|(a, b)| a - b).collect();
            opt.step(&mut p, &g);
        }
        for i in 0..target.len() {
            assert!(
                (p[i] - target[i]).abs() < 5e-3,
                "coord {i}: {} vs {}",
                p[i],
                target[i]
            );
        }
    }

    /// The two representations stay on one trajectory: after two hundred steps the packed run is within a
    /// hundredth of the exact one, which is the size of the error the grid is allowed to add.
    #[test]
    fn packing_the_moments_keeps_the_trajectory() {
        let target = vals(64, 332, -1.0, 1.0);
        let (mut a, mut b) = (vec![0f32; 64], vec![0f32; 64]);
        let mut exact = AdamW::new(64, 0.05);
        let mut packed = AdamW::new_4bit(64, 0.05);
        for _ in 0..200 {
            let ga: Vec<f32> = a.iter().zip(&target).map(|(x, t)| x - t).collect();
            let gb: Vec<f32> = b.iter().zip(&target).map(|(x, t)| x - t).collect();
            exact.step(&mut a, &ga);
            packed.step(&mut b, &gb);
        }
        let drift = a
            .iter()
            .zip(&b)
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, f32::max);
        assert!(
            drift < 0.02,
            "the packed run drifted {drift} from the exact one"
        );
    }

    /// A packed optimiser answers with the f32 moments a checkpoint holds, and `compress` turns a restored
    /// one back into the packed form: 7 B fewer a parameter, same order of magnitude in the moments.
    #[test]
    fn a_packed_optimiser_reports_f32_moments() {
        let mut p = vals(200, 333, -1.0, 1.0);
        let mut opt = AdamW::new_4bit(200, 0.05);
        for _ in 0..10 {
            let g: Vec<f32> = p.iter().map(|x| -*x).collect();
            opt.step(&mut p, &g);
        }
        assert!((opt.bytes_per_param() - 1.0625).abs() < 1e-6);
        let (m, v) = opt.state();
        assert_eq!(m.len(), 200);
        assert!(v.iter().all(|x| *x >= 0.0));
        let mut back = AdamW::restore(200, 0.05, opt.step_count, m.to_vec(), v.to_vec()).unwrap();
        assert!(!back.packed());
        back.compress();
        assert!(back.packed());
        let (m2, v2) = back.state();
        let top = m.iter().fold(0f32, |a, x| a.max(x.abs()));
        for (x, y) in m.iter().zip(m2.iter()) {
            assert!((x - y).abs() <= top / 15.0 + 1e-6, "{x} -> {y}");
        }
        for (x, y) in v.iter().zip(v2.iter()) {
            assert!((x - y).abs() <= x * 0.30 + 1e-9, "{x} -> {y}");
        }
    }

    /// A step delivered as aligned slices gives the same weights as one full step, for both moment
    /// layouts: `step_slice` is the path the in-place model step uses.
    #[test]
    fn stepping_in_slices_matches_one_full_step() {
        for packed in [false, true] {
            let n = 384usize;
            let mut p_full: Vec<f32> = (0..n).map(|i| (i as f32) * 0.01 - 1.0).collect();
            let mut p_sl = p_full.clone();
            let g: Vec<f32> = (0..n).map(|i| ((i * 7) % 11) as f32 * 0.1 - 0.5).collect();
            let mut a = if packed {
                AdamW::new_4bit(n, 1e-3)
            } else {
                AdamW::new(n, 1e-3)
            };
            let mut b = if packed {
                AdamW::new_4bit(n, 1e-3)
            } else {
                AdamW::new(n, 1e-3)
            };
            a.step(&mut p_full, &g);
            b.begin_step();
            for start in (0..n).step_by(128) {
                let end = (start + 128).min(n);
                b.step_slice(start, &mut p_sl[start..end], &g[start..end]);
            }
            for i in 0..n {
                assert_eq!(
                    p_full[i].to_bits(),
                    p_sl[i].to_bits(),
                    "index {i} packed={packed}"
                );
            }
        }
    }
}
