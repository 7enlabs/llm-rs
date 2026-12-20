//! Fixed-size KV blocks shared by sequences.
//!
//! One sequence still owns one logical position range, but its cache is a list of blocks from a
//! pool instead of one up-front `ctx`-sized allocation. Block size is 16 because the attention
//! kernels advance eight cache rows at a time and 16 keeps every block a multiple of that loop.
//! The f16 layout is byte-for-byte the flat [`crate::model::KvCache`] layout, only split into
//! blocks, so equality can be tested before the scheduler uses it.

use crate::model::{store_f16, Kv, KvCache, Span};

/// Tokens per block. Attention reads eight rows at a time, a block of 16 is two full groups.
pub const BLOCK_TOKENS: usize = 16;

/// Pool of f16 key/value blocks. A block holds every layer's rows for `block_tokens` positions.
pub struct KvPool {
    layers: usize,
    block_tokens: usize,
    kv_dim: usize,
    v_dim: usize,
    k: Vec<u16>,
    v: Vec<u16>,
    free: Vec<usize>,
    live: Vec<bool>,
}

impl KvPool {
    /// `blocks` is the hard capacity; no block is allocated after construction.
    pub fn new(
        layers: usize,
        kv_dim: usize,
        v_dim: usize,
        block_tokens: usize,
        blocks: usize,
    ) -> Self {
        assert!(layers > 0 && kv_dim > 0 && v_dim > 0 && block_tokens > 0);
        let cell_k = layers * block_tokens * kv_dim;
        let cell_v = layers * block_tokens * v_dim;
        KvPool {
            layers,
            block_tokens,
            kv_dim,
            v_dim,
            k: vec![0; blocks * cell_k],
            v: vec![0; blocks * cell_v],
            // Pop from the back so a freed block is handed out again before a fresh one.
            free: (0..blocks).rev().collect(),
            live: vec![false; blocks],
        }
    }

    pub fn block_tokens(&self) -> usize {
        self.block_tokens
    }

    pub fn capacity(&self) -> usize {
        self.live.len()
    }

    pub fn blocks_in_use(&self) -> usize {
        self.live.iter().filter(|b| **b).count()
    }

    pub fn layers(&self) -> usize {
        self.layers
    }

    pub fn kv_dim(&self) -> usize {
        self.kv_dim
    }

    pub fn v_dim(&self) -> usize {
        self.v_dim
    }

    /// Copy the first `len` positions of a flat f16 cache into this table's blocks.
    ///
    /// A caller that restored a saved prefix hands it here instead of prefilling it again. The
    /// two layouts hold the same bytes, so this is a block-wise copy, not a conversion.
    pub fn import(
        &mut self,
        table: &mut BlockTable,
        cache: &KvCache,
        len: usize,
    ) -> Result<(), String> {
        if len > cache.len || len > cache.ctx {
            return Err(format!(
                "import {len} positions from a cache holding {}",
                cache.len
            ));
        }
        if cache.kv_dim != self.kv_dim || cache.v_dim != self.v_dim {
            return Err(format!(
                "cache widths {}x{} do not match pool {}x{}",
                cache.kv_dim, cache.v_dim, self.kv_dim, self.v_dim
            ));
        }
        let k_layer_stride = cache
            .ctx
            .checked_mul(cache.kv_dim)
            .ok_or("cache K shape overflow")?;
        let v_layer_stride = cache
            .ctx
            .checked_mul(cache.v_dim)
            .ok_or("cache V shape overflow")?;
        if k_layer_stride == 0
            || cache.k.len() / k_layer_stride != self.layers
            || cache.v.len() / v_layer_stride != self.layers
            || !cache.k.len().is_multiple_of(k_layer_stride)
            || !cache.v.len().is_multiple_of(v_layer_stride)
        {
            return Err(format!(
                "cache layer count does not match pool {}",
                self.layers
            ));
        }
        for pos in 0..len {
            let need = pos / self.block_tokens + 1;
            while table.blocks.len() < need {
                let id = self
                    .alloc()
                    .ok_or_else(|| "KV pool exhausted".to_string())?;
                table.blocks.push(id);
            }
            let id = table.blocks[pos / self.block_tokens];
            let slot = pos % self.block_tokens;
            for layer in 0..self.layers {
                let kb = layer * cache.ctx * cache.kv_dim + pos * cache.kv_dim;
                let vb = layer * cache.ctx * cache.v_dim + pos * cache.v_dim;
                let kd = (id * self.layers + layer) * self.block_tokens * self.kv_dim
                    + slot * self.kv_dim;
                let vd =
                    (id * self.layers + layer) * self.block_tokens * self.v_dim + slot * self.v_dim;
                self.k[kd..kd + self.kv_dim].copy_from_slice(&cache.k[kb..kb + self.kv_dim]);
                self.v[vd..vd + self.v_dim].copy_from_slice(&cache.v[vb..vb + self.v_dim]);
            }
            table.len = pos + 1;
        }
        Ok(())
    }

    /// Copy the first `len` positions of a table back into a flat f16 cache.
    ///
    /// `cache` must be sized for at least `len` positions; `cache.len` is a viewable length, not
    /// capacity, so the check reads the buffer. Needed because the scheduler keeps prompt KV in
    /// blocks while a saved session file is a flat cache.
    pub fn export(
        &self,
        table: &BlockTable,
        cache: &mut KvCache,
        len: usize,
    ) -> Result<(), String> {
        // `cache.len` is a viewable length, not capacity: a fresh cache has len 0 and still holds
        // `ctx` positions per layer. Derive the layer count from the buffer to size the check.
        let layers = cache
            .k
            .len()
            .checked_div(cache.ctx * cache.kv_dim)
            .unwrap_or(0);
        let capacity = if layers == 0 { 0 } else { cache.ctx };
        if len > table.len || len > capacity || len * layers * cache.kv_dim > cache.k.len() {
            return Err(format!(
                "export {len} positions from a table of {} into a cache of {capacity}",
                table.len
            ));
        }
        if cache.kv_dim != self.kv_dim || cache.v_dim != self.v_dim {
            return Err(format!(
                "cache widths {}x{} do not match pool {}x{}",
                cache.kv_dim, cache.v_dim, self.kv_dim, self.v_dim
            ));
        }
        for pos in 0..len {
            let id = table.blocks[pos / self.block_tokens];
            let slot = pos % self.block_tokens;
            for layer in 0..self.layers {
                let kb = layer * cache.ctx * cache.kv_dim + pos * cache.kv_dim;
                let vb = layer * cache.ctx * cache.v_dim + pos * cache.v_dim;
                let ks = (id * self.layers + layer) * self.block_tokens * self.kv_dim
                    + slot * self.kv_dim;
                let vs =
                    (id * self.layers + layer) * self.block_tokens * self.v_dim + slot * self.v_dim;
                cache.k[kb..kb + self.kv_dim].copy_from_slice(&self.k[ks..ks + self.kv_dim]);
                cache.v[vb..vb + self.v_dim].copy_from_slice(&self.v[vs..vs + self.v_dim]);
            }
        }
        cache.len = len;
        Ok(())
    }

    /// Copy one layer's rows for `table` into caller buffers, position by position.
    ///
    /// `k_out` and `v_out` hold at least `table.len * kv_dim` slots. This is the read side of
    /// [`KvPool::export`] for a caller that streams one layer at a time into a session file.
    pub fn copy_layer(
        &self,
        table: &BlockTable,
        layer: usize,
        k_out: &mut [u16],
        v_out: &mut [u16],
    ) {
        let n = table.len.min(k_out.len() / self.kv_dim);
        for pos in 0..n {
            let id = table.blocks[pos / self.block_tokens];
            let slot = pos % self.block_tokens;
            let ks =
                (id * self.layers + layer) * self.block_tokens * self.kv_dim + slot * self.kv_dim;
            let vs =
                (id * self.layers + layer) * self.block_tokens * self.v_dim + slot * self.v_dim;
            let kd = pos * self.kv_dim;
            let vd = pos * self.v_dim;
            k_out[kd..kd + self.kv_dim].copy_from_slice(&self.k[ks..ks + self.kv_dim]);
            v_out[vd..vd + self.v_dim].copy_from_slice(&self.v[vs..vs + self.v_dim]);
        }
    }

    pub fn alloc(&mut self) -> Option<usize> {
        let id = self.free.pop()?;
        debug_assert!(!self.live[id]);
        self.live[id] = true;
        Some(id)
    }

    pub fn dealloc(&mut self, id: usize) {
        assert!(
            id < self.live.len() && self.live[id],
            "block {id} is not live"
        );
        self.live[id] = false;
        self.free.push(id);
    }

    fn k_block(&self, id: usize, layer: usize) -> &[u16] {
        let stride = self.block_tokens * self.kv_dim;
        let start = (id * self.layers + layer) * stride;
        &self.k[start..start + stride]
    }

    fn v_block(&self, id: usize, layer: usize) -> &[u16] {
        let stride = self.block_tokens * self.v_dim;
        let start = (id * self.layers + layer) * stride;
        &self.v[start..start + stride]
    }

    /// Store one position's key and value in the block and slot the table names.
    fn store(&mut self, id: usize, layer: usize, slot: usize, k: &[f32], v: &[f32]) {
        assert!(self.live[id], "block {id} is not live");
        assert!(slot < self.block_tokens);
        assert_eq!(k.len(), self.kv_dim);
        assert_eq!(v.len(), self.v_dim);
        let kbase =
            (id * self.layers + layer) * self.block_tokens * self.kv_dim + slot * self.kv_dim;
        let vbase = (id * self.layers + layer) * self.block_tokens * self.v_dim + slot * self.v_dim;
        store_f16(&mut self.k[kbase..kbase + self.kv_dim], k);
        store_f16(&mut self.v[vbase..vbase + self.v_dim], v);
    }

    /// Scores of `q` against every cached position named by `span` of one sequence.
    pub fn scores(
        &self,
        table: &BlockTable,
        layer: usize,
        head: (usize, usize),
        span: Span,
        q: &[f32],
        out: &mut [f32],
    ) {
        let (kvh, hd) = head;
        let off = kvh * hd;
        let mut t = span.from;
        while t <= span.to {
            let id = table.blocks[t / self.block_tokens];
            let slot = t % self.block_tokens;
            let row = &self.k_block(id, layer)[slot * self.kv_dim + off..][..hd];
            out[t] = crate::model::dot_f16(q, row);
            t += 1;
        }
    }

    /// Weighted sum of cached values in `span` into `out`, in the same eight-token groups and
    /// arithmetic order as the flat cache so the two stay bit-identical.
    pub fn accumulate(
        &self,
        table: &BlockTable,
        layer: usize,
        head: (usize, usize),
        span: Span,
        w: &[f32],
        out: &mut [f32],
    ) {
        let (kvh, hd) = head;
        let off = kvh * hd;
        let end = span.to + 1;
        let mut t = span.from;
        while t < end {
            if t + 8 <= end {
                let id = table.blocks[t / self.block_tokens];
                let slot = t % self.block_tokens;
                if slot + 8 <= self.block_tokens {
                    let w8: [f32; 8] = w[t..t + 8].try_into().expect("slice is 8 weights");
                    let rows = &self.v_block(id, layer)[off..];
                    crate::model::axpy8_f16(out, w8, rows, self.v_dim, slot, hd);
                    t += 8;
                    continue;
                }
                // A group that straddles two blocks is gathered into eight tight rows; this keeps
                // the kernel and the summation order identical to the flat cache.
                let mut tmp = vec![0u16; 8 * hd];
                for lane in 0..8 {
                    let pos = t + lane;
                    let lid = table.blocks[pos / self.block_tokens];
                    let lslot = pos % self.block_tokens;
                    let row = &self.v_block(lid, layer)[lslot * self.v_dim + off..][..hd];
                    tmp[lane * hd..(lane + 1) * hd].copy_from_slice(row);
                }
                let w8: [f32; 8] = w[t..t + 8].try_into().expect("slice is 8 weights");
                crate::model::axpy8_f16(out, w8, &tmp, hd, 0, hd);
                t += 8;
            } else {
                let id = table.blocks[t / self.block_tokens];
                let slot = t % self.block_tokens;
                let row = &self.v_block(id, layer)[slot * self.v_dim + off..][..hd];
                crate::model::axpy_f16(out, w[t], row);
                t += 1;
            }
        }
    }
}

/// Logical positions to pool blocks for one sequence.
pub struct BlockTable {
    blocks: Vec<usize>,
    len: usize,
}

impl BlockTable {
    pub fn new() -> Self {
        BlockTable {
            blocks: Vec::new(),
            len: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn blocks(&self) -> &[usize] {
        &self.blocks
    }

    /// Store position `pos` and advance the length. `pos == len` is a normal append; the caller
    /// may write any already allocated slot for a rewrite, but not past one block.
    pub fn store(
        &mut self,
        pool: &mut KvPool,
        layer: usize,
        pos: usize,
        k: &[f32],
        v: &[f32],
    ) -> Result<(), String> {
        if pos > self.len {
            return Err(format!("store at {pos} skips length {}", self.len));
        }
        let need_blocks = pos / pool.block_tokens + 1;
        while self.blocks.len() < need_blocks {
            let id = pool
                .alloc()
                .ok_or_else(|| "KV pool exhausted".to_string())?;
            self.blocks.push(id);
        }
        let id = self.blocks[pos / pool.block_tokens];
        pool.store(id, layer, pos % pool.block_tokens, k, v);
        self.len = self.len.max(pos + 1);
        Ok(())
    }

    /// Lower the length, returning blocks that no live position uses.
    pub fn truncate(&mut self, pool: &mut KvPool, len: usize) {
        self.len = len.min(self.len);
        let keep = self.len.div_ceil(pool.block_tokens);
        while self.blocks.len() > keep {
            let id = self.blocks.pop().expect("checked by len comparison");
            pool.dealloc(id);
        }
    }

    /// Return every block; the table is empty afterwards.
    pub fn clear(&mut self, pool: &mut KvPool) {
        self.truncate(pool, 0);
    }
}

impl Default for BlockTable {
    fn default() -> Self {
        Self::new()
    }
}

/// Cache access the decoder needs, so one forward body can run against the flat
/// cache or the pooled block cache.
pub trait KvBackend {
    fn store(&mut self, layer: usize, pos: usize, k: &[f32], v: &[f32]) -> Result<(), String>;
    fn set_len(&mut self, len: usize);
    fn scores(&self, layer: usize, head: (usize, usize), span: Span, q: &[f32], out: &mut [f32]);
    #[allow(clippy::too_many_arguments)]
    fn accumulate(
        &self,
        layer: usize,
        kvh: usize,
        hd: usize,
        from: usize,
        pos: usize,
        w: &[f32],
        out: &mut [f32],
    );
}

impl KvBackend for Kv {
    fn store(&mut self, layer: usize, pos: usize, k: &[f32], v: &[f32]) -> Result<(), String> {
        Kv::store(self, layer, pos, k, v);
        Ok(())
    }

    fn set_len(&mut self, len: usize) {
        Kv::set_len(self, len);
    }

    fn scores(&self, layer: usize, head: (usize, usize), span: Span, q: &[f32], out: &mut [f32]) {
        Kv::scores(self, layer, head.0, head.1, span, q, out);
    }

    fn accumulate(
        &self,
        layer: usize,
        kvh: usize,
        hd: usize,
        from: usize,
        pos: usize,
        w: &[f32],
        out: &mut [f32],
    ) {
        Kv::accumulate(self, layer, kvh, hd, from, pos, w, out);
    }
}

/// A `KvPool` plus one sequence's block table, seen as a `KvBackend`.
pub struct PooledKv<'a> {
    pool: &'a mut KvPool,
    table: &'a mut BlockTable,
}

impl<'a> PooledKv<'a> {
    pub fn new(pool: &'a mut KvPool, table: &'a mut BlockTable) -> Self {
        Self { pool, table }
    }
}

impl KvBackend for PooledKv<'_> {
    fn store(&mut self, layer: usize, pos: usize, k: &[f32], v: &[f32]) -> Result<(), String> {
        self.table.store(self.pool, layer, pos, k, v)
    }

    fn set_len(&mut self, _len: usize) {}

    fn scores(&self, layer: usize, head: (usize, usize), span: Span, q: &[f32], out: &mut [f32]) {
        self.pool.scores(self.table, layer, head, span, q, out);
    }

    fn accumulate(
        &self,
        layer: usize,
        kvh: usize,
        hd: usize,
        from: usize,
        pos: usize,
        w: &[f32],
        out: &mut [f32],
    ) {
        self.pool
            .accumulate(self.table, layer, (kvh, hd), Span { from, to: pos }, w, out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::Kv;

    fn values(seed: usize) -> Vec<f32> {
        (0..8)
            .map(|i| ((seed * 31 + i * 17) % 29) as f32 / 7.0 - 2.0)
            .collect()
    }

    #[test]
    fn import_rejects_cache_with_different_layer_count() {
        let mut pool = KvPool::new(2, 4, 4, BLOCK_TOKENS, 4);
        let mut table = BlockTable::new();
        let mut cache = KvCache::new(1, 32, 4);
        cache.len = 8;
        assert!(pool.import(&mut table, &cache, 8).is_err());
        assert_eq!(pool.blocks_in_use(), 0);
    }

    #[test]
    fn import_and_export_round_trip_the_flat_f16_cache() {
        let (layers, ctx, kv_dim) = (2, 40, 8);
        let mut flat = KvCache::new(layers, ctx, kv_dim);
        flat.len = 35;
        for pos in 0..35 {
            for layer in 0..layers {
                let k = values(pos * 10 + layer);
                let v = values(pos * 10 + layer + 3);
                let kb = layer * ctx * kv_dim + pos * kv_dim;
                crate::model::store_f16(&mut flat.k[kb..kb + kv_dim], &k);
                crate::model::store_f16(&mut flat.v[kb..kb + kv_dim], &v);
            }
        }
        let mut pool = KvPool::new(layers, kv_dim, kv_dim, BLOCK_TOKENS, 4);
        let mut table = BlockTable::new();
        pool.import(&mut table, &flat, 35).expect("import");
        assert_eq!(table.len(), 35);
        assert_eq!(pool.blocks_in_use(), 3);
        let mut back = KvCache::new(layers, ctx, kv_dim);
        pool.export(&table, &mut back, 35).expect("export");
        assert_eq!(back.len, 35);
        assert_eq!(back.k, flat.k);
        assert_eq!(back.v, flat.v);
        table.clear(&mut pool);
        assert_eq!(pool.blocks_in_use(), 0);
        // A restored prefix longer than the source cache is refused, not truncated.
        assert!(pool.import(&mut table, &flat, flat.len + 1).is_err());
    }

    #[test]
    fn blocks_match_flat_f16_cache_bytes() {
        let (layers, ctx, kv_dim, v_dim) = (2, 40, 8, 8);
        let mut pool = KvPool::new(layers, kv_dim, v_dim, BLOCK_TOKENS, 4);
        let mut table = BlockTable::new();
        let mut flat = Kv::half(layers, ctx, kv_dim, v_dim);
        for pos in 0..35 {
            for layer in 0..layers {
                let k = values(pos * 10 + layer);
                let v = values(pos * 10 + layer + 3);
                flat.store(layer, pos, &k, &v);
                table.store(&mut pool, layer, pos, &k, &v).unwrap();
                let Kv::Half(c) = &flat else { unreachable!() };
                let kb = layer * c.ctx * c.kv_dim + pos * c.kv_dim;
                let vb = layer * c.ctx * c.v_dim + pos * c.v_dim;
                let id = table.blocks()[pos / BLOCK_TOKENS];
                let slot = pos % BLOCK_TOKENS;
                assert_eq!(
                    pool.k_block(id, layer)[slot * kv_dim..][..kv_dim],
                    c.k[kb..kb + kv_dim]
                );
                assert_eq!(
                    pool.v_block(id, layer)[slot * v_dim..][..v_dim],
                    c.v[vb..vb + v_dim]
                );
            }
        }
        assert_eq!(table.len(), 35);
        assert_eq!(table.blocks().len(), 3);
        // Attention scores agree with the flat cache on the same query.
        let q: Vec<f32> = (0..8).map(|i| i as f32 * 0.25 - 1.0).collect();
        let mut a = vec![0f32; 35];
        let mut b = vec![0f32; 35];
        flat.scores(0, 0, 8, Span::upto(34), &q, &mut a);
        pool.scores(&table, 0, (0, 8), Span::upto(34), &q, &mut b);
        assert_eq!(a, b);
        // Weighted sum agrees too.
        let w: Vec<f32> = (0..35).map(|i| (i as f32).sin()).collect();
        let mut va = vec![0f32; 8];
        let mut vb = vec![0f32; 8];
        flat.accumulate(0, 0, 8, 4, 34, &w, &mut va);
        pool.accumulate(&table, 0, (0, 8), Span { from: 4, to: 34 }, &w, &mut vb);
        assert_eq!(va, vb);
    }

    #[test]
    fn alloc_reuses_freed_block_and_oom_leaves_table_short() {
        let mut pool = KvPool::new(1, 4, 4, BLOCK_TOKENS, 2);
        let mut t = BlockTable::new();
        for pos in 0..32 {
            t.store(&mut pool, 0, pos, &[1.0; 4], &[1.0; 4]).unwrap();
        }
        assert_eq!(t.blocks().len(), 2);
        assert_eq!(pool.blocks_in_use(), 2);
        let err = t.store(&mut pool, 0, 32, &[1.0; 4], &[1.0; 4]).unwrap_err();
        assert!(err.contains("exhausted"), "{err}");
        assert_eq!(t.len(), 32);
        t.truncate(&mut pool, 16);
        assert_eq!(t.blocks().len(), 1);
        assert_eq!(pool.blocks_in_use(), 1);
        let reused = pool.alloc().unwrap();
        assert_eq!(reused, 1);
    }

    #[test]
    fn truncate_inside_block_keeps_block_and_clear_returns_all() {
        let mut pool = KvPool::new(1, 4, 4, BLOCK_TOKENS, 3);
        let mut t = BlockTable::new();
        for pos in 0..20 {
            t.store(&mut pool, 0, pos, &[1.0; 4], &[1.0; 4]).unwrap();
        }
        t.truncate(&mut pool, 10);
        assert_eq!(t.len(), 10);
        assert_eq!(t.blocks().len(), 1);
        assert_eq!(pool.blocks_in_use(), 1);
        t.clear(&mut pool);
        assert!(t.is_empty());
        assert_eq!(pool.blocks_in_use(), 0);
    }
}
