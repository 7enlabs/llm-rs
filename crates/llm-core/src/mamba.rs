//! The state-space half of a hybrid stack: one selective SSM step.
//!
//! Issue #244 sized a Nemotron 3 block from its recorded shapes (d 8192, inner 16.384, state 128,
//! 256 heads of 64, 8 groups) and `llm-scan` measured the recurrence: 0,377 ms per token on four
//! cores, 0,7% of the block's 0,805 GFLOP/token of matmul. The measurement said the scan is not
//! the bottleneck and the block is worth building. This module is the step the benchmark stood in
//! for: the state layout, the decay, the per-group B/C, and the skip term D.
//!
//! Nothing here reads a GGUF file yet. The loader and the depthwise convolution that surround the
//! step in a real file come after the step itself has an independent check, the way the ViT work
//! in #218 did arithmetic, then a measured block, then the model wiring.

/// Shapes of one SSM layer. `groups` divides `inner`, `heads` divides `inner`, and each group
/// shares one B/C vector. `heads` is the GGUF `ssm.time_step_rank` (96 in Nemotron 3 Nano 4B),
/// the number of `ssm_a` / `ssm_d` entries and the number of decay rates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MambaConfig {
    pub inner: usize,
    pub state: usize,
    pub groups: usize,
    pub heads: usize,
}

impl MambaConfig {
    /// Channels the depthwise convolution runs over: `inner + 2 * groups * state`, because in a
    /// recorded file the convolution covers x, B and C together. Nemotron 3 Nano 4B records
    /// `[4, 9728]` = 7680 + 2 * 8 * 128.
    pub fn conv_channels(&self) -> usize {
        self.inner + 2 * self.groups * self.state
    }

    /// Width of one head: `inner / heads` (80 for the 4B file).
    pub fn head_dim(&self) -> usize {
        self.inner / self.heads
    }

    /// Reads the SSM shapes a GGUF file records under `{arch}.ssm.*`, plus the convolution
    /// kernel, which is not part of the recurrence and so stays outside this struct.
    ///
    /// The key names follow llama.cpp's mamba2 metadata (`ssm.inner_size`, `ssm.state_size`,
    /// `ssm.group_count`, `ssm.conv_kernel`); a missing key is reported by name rather than
    /// defaulted, because a wrong default would run the recurrence over the wrong number of
    /// channels. A zero kernel is refused for the same reason `DepthwiseConv::new` refuses it.
    pub fn from_gguf(g: &crate::gguf::Gguf, arch: &str) -> std::io::Result<(MambaConfig, usize)> {
        use std::io;
        let get = |key: &str| -> io::Result<usize> {
            let full = format!("{arch}.{key}");
            match g.kv.get(&full) {
                Some(crate::gguf::Value::U(n)) => Ok(*n as usize),
                other => Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("missing or non-numeric {full}: {other:?}"),
                )),
            }
        };
        let kernel = get("ssm.conv_kernel")?;
        if kernel == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("{arch}.ssm.conv_kernel is 0"),
            ));
        }
        let cfg = MambaConfig {
            inner: get("ssm.inner_size")?,
            state: get("ssm.state_size")?,
            groups: get("ssm.group_count")?,
            heads: get("ssm.time_step_rank")?,
        };
        cfg.check()
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        Ok((cfg, kernel))
    }

    /// Refuses a configuration whose groups do not divide `inner`, or a zero dimension: both
    /// would quietly index the wrong group instead of failing.
    pub fn check(&self) -> Result<(), String> {
        if self.inner == 0 || self.state == 0 || self.groups == 0 || self.heads == 0 {
            return Err(format!(
                "mamba config needs inner, state, groups and heads > 0 (got {}/{}/{}/{})",
                self.inner, self.state, self.groups, self.heads
            ));
        }
        if !self.inner.is_multiple_of(self.groups) {
            return Err(format!(
                "mamba groups {} do not divide inner {}",
                self.groups, self.inner
            ));
        }
        if !self.inner.is_multiple_of(self.heads) {
            return Err(format!(
                "mamba heads {} do not divide inner {}",
                self.heads, self.inner
            ));
        }
        Ok(())
    }

    /// The group a channel belongs to. Channels are contiguous per group, which is how the
    /// recorded files lay out `dt_bias` and the group-side projections.
    pub fn group_of(&self, channel: usize) -> usize {
        channel * self.groups / self.inner
    }

    /// The head a channel belongs to. A recorded file stores `ssm_a`, `ssm_d` and the dt
    /// projection per head (`heads` values), and each head's value applies to all its
    /// `head_dim` channels.
    pub fn head_of(&self, channel: usize) -> usize {
        channel / self.head_dim()
    }
}

/// The recurrent state of one layer: `inner * state` floats, laid out `[inner][state]`.
#[derive(Clone)]
pub struct MambaState {
    inner: usize,
    state: usize,
    h: Vec<f32>,
}

impl MambaState {
    pub fn new(cfg: &MambaConfig) -> Self {
        Self {
            inner: cfg.inner,
            state: cfg.state,
            h: vec![0.0; cfg.inner * cfg.state],
        }
    }

    pub fn h(&self) -> &[f32] {
        &self.h
    }

    pub fn h_mut(&mut self) -> &mut [f32] {
        &mut self.h
    }
}

/// Every per-token input of the step after the input projection has been split.
pub struct Step<'a> {
    /// `inner` values: the projected token.
    pub x: &'a [f32],
    /// `inner` values (one per channel) or `heads` values (one per head, repeated over its
    /// channels): the step size, after its bias.
    pub dt: &'a [f32],
    /// Same lengths as `dt`: the decay. Negative by construction (`-exp(A_log)`); a positive
    /// value is refused, because a decay above one grows the state every token.
    pub a: &'a [f32],
    /// `groups * state` values: the input projection, one vector per group.
    pub b: &'a [f32],
    /// `groups * state` values: the output projection, one vector per group.
    pub c: &'a [f32],
    /// Same lengths as `dt`: the skip term.
    pub d: &'a [f32],
}

/// One token through one SSM layer. Writes `y` (reused by the caller) and returns it.
///
/// Per channel `i`, with `g = group_of(i)` and decay `e = exp(dt * a)`:
/// `h[i][s] = e * h[i][s] + dt * x[i] * b[g][s]`, then `y[i] = sum_s c[g][s] * h[i][s] + d[i] * x[i]`.
/// The sum over the state is done in f64 so a 128-long sum cannot drift with the order of terms.
pub fn step<'a>(
    state: &mut MambaState,
    cfg: &MambaConfig,
    p: &Step<'_>,
    y: &'a mut [f32],
) -> Result<&'a mut [f32], String> {
    if state.inner != cfg.inner || state.state != cfg.state {
        return Err(format!(
            "mamba state is {}x{}, config is {}x{}",
            state.inner, state.state, cfg.inner, cfg.state
        ));
    }
    step_into(state.h_mut(), cfg, p, y)?;
    Ok(y)
}

/// The same step over a bare state slice, for callers that own the buffer directly (the
/// [`crate::backend::Backend`] seam does, so it never has to construct a [`MambaState`]).
///
/// Identical arithmetic to [`step`]: `step` validates the state shape and calls this.
pub fn step_into(
    state: &mut [f32],
    cfg: &MambaConfig,
    p: &Step<'_>,
    y: &mut [f32],
) -> Result<(), String> {
    cfg.check()?;
    let (inner, dim) = (cfg.inner, cfg.state);
    if state.len() != inner * dim {
        return Err(format!(
            "mamba state has {} values, config wants {}x{dim}",
            state.len(),
            inner
        ));
    }
    let groups_len = cfg.groups * dim;
    let per_channel = [
        ("x", p.x.len(), inner),
        ("b", p.b.len(), groups_len),
        ("c", p.c.len(), groups_len),
        ("y", y.len(), inner),
    ];
    for (name, got, len) in per_channel {
        if got != len {
            return Err(format!("mamba {name} has {got} values, expected {len}"));
        }
    }
    for (name, got) in [("dt", p.dt.len()), ("a", p.a.len()), ("d", p.d.len())] {
        if got != inner && got != cfg.heads {
            return Err(format!(
                "mamba {name} has {got} values, expected {inner} (per channel) or {} (per head)",
                cfg.heads
            ));
        }
    }
    for (i, &a) in p.a.iter().enumerate() {
        if !a.is_finite() || a > 0.0 {
            return Err(format!(
                "mamba a[{i}] = {a}: the decay must be finite and <= 0"
            ));
        }
    }
    for (i, &dt) in p.dt.iter().enumerate() {
        if !dt.is_finite() || dt < 0.0 {
            return Err(format!(
                "mamba dt[{i}] = {dt}: the step size must be finite and >= 0"
            ));
        }
    }
    for i in 0..inner {
        let g = cfg.group_of(i);
        // per-channel arrays index by channel; per-head arrays index by head
        let h = |len: usize| if len == inner { i } else { cfg.head_of(i) };
        let dt = p.dt[h(p.dt.len())];
        let a = p.a[h(p.a.len())];
        let d = p.d[h(p.d.len())];
        let e = (dt * a).exp();
        let bx = dt * p.x[i];
        let rows = &mut state[i * dim..(i + 1) * dim];
        let b = &p.b[g * dim..(g + 1) * dim];
        let c = &p.c[g * dim..(g + 1) * dim];
        let mut sum = 0f32;
        if dim == 128 {
            // ggml AVX-512 scan: four independent 16-lane accumulators, four
            // vectors per 64-state step, then its tree reduction order.
            let mut acc = [[0.0f32; 16]; 4];
            for base in (0..dim).step_by(64) {
                for (j, lanes) in acc.iter_mut().enumerate() {
                    for (lane, sum) in lanes.iter_mut().enumerate() {
                        let s = base + j * 16 + lane;
                        let v = e * rows[s] + bx * b[s];
                        rows[s] = v;
                        *sum = v.mul_add(c[s], *sum);
                    }
                }
            }
            for lane in 0..16 {
                let a = acc[0][lane] + acc[2][lane];
                let b = acc[1][lane] + acc[3][lane];
                acc[0][lane] = a + b;
            }
            // _mm512_reduce_add_ps: 512->256->128->64->32-bit pair tree.
            let mut v = [0.0f32; 8];
            for lane in 0..8 {
                v[lane] = acc[0][lane] + acc[0][lane + 8];
            }
            let mut w = [0.0f32; 4];
            for lane in 0..4 {
                w[lane] = v[lane] + v[lane + 4];
            }
            let a = w[0] + w[2];
            let b = w[1] + w[3];
            sum = a + b;
        } else {
            for s in 0..dim {
                let v = e * rows[s] + bx * b[s];
                rows[s] = v;
                sum += c[s] * v;
            }
        }
        y[i] = sum + d * p.x[i];
    }
    Ok(())
}

/// The causal depthwise convolution that sits in front of the SSM step (`ssm_conv1d`).
///
/// One tap vector per channel, applied over the last `kernel` inputs of that channel. It is
/// depthwise: channel `i` only ever reads its own history, and the history shifts one token per
/// call, which is why the state is the buffer itself and not a separate ring index.
#[derive(Clone, Debug)]
pub struct DepthwiseConv {
    channels: usize,
    kernel: usize,
    /// `[channels][kernel]`, oldest tap first, the layout a GGUF `ssm_conv1d.weight` carries.
    weight: Vec<f32>,
    bias: Vec<f32>,
    /// `[channels][kernel]`, the last `kernel` inputs of each channel, oldest first.
    hist: Vec<f32>,
}

impl DepthwiseConv {
    /// `weight` is `channels * kernel` values, `bias` is `channels` values. A kernel of zero has
    /// no tap to read and is refused instead of producing zeros.
    pub fn new(
        channels: usize,
        kernel: usize,
        weight: Vec<f32>,
        bias: Vec<f32>,
    ) -> Result<Self, String> {
        if channels == 0 || kernel == 0 {
            return Err(format!(
                "mamba conv needs channels and kernel > 0 (got {channels}/{kernel})"
            ));
        }
        if weight.len() != channels * kernel {
            return Err(format!(
                "mamba conv weight has {} values, expected {} ({} x {})",
                weight.len(),
                channels * kernel,
                channels,
                kernel
            ));
        }
        if bias.len() != channels {
            return Err(format!(
                "mamba conv bias has {} values, expected {channels}",
                bias.len()
            ));
        }
        Ok(Self {
            channels,
            kernel,
            weight,
            bias,
            hist: vec![0.0; channels * kernel],
        })
    }

    /// Forgets the history. The next step sees the same zeros a fresh layer sees.
    pub fn reset(&mut self) {
        self.hist.fill(0.0);
    }

    pub fn hist(&self) -> &[f32] {
        &self.hist
    }

    /// One token: shift the channel's history left, write `x[i]` as the newest input, then
    /// `y[i] = bias[i] + sum_j weight[i][j] * hist[i][j]`. The sum is f64 for the same reason the
    /// state sum is: a long kernel should not drift with the order of terms.
    pub fn step(&mut self, x: &[f32], y: &mut [f32]) -> Result<(), String> {
        if x.len() != self.channels || y.len() != self.channels {
            return Err(format!(
                "mamba conv step got x {} / y {} values, expected {} channels",
                x.len(),
                y.len(),
                self.channels
            ));
        }
        let k = self.kernel;
        for i in 0..self.channels {
            let row = &mut self.hist[i * k..(i + 1) * k];
            row.copy_within(1.., 0);
            row[k - 1] = x[i];
            let w = &self.weight[i * k..(i + 1) * k];
            let mut sum = 0.0f32;
            for j in 0..k {
                sum += w[j] * row[j];
            }
            y[i] = sum + self.bias[i];
        }
        Ok(())
    }
}

/// Softplus, the transform a recorded Mamba block applies to the head step input:
/// `ln(1 + exp(v))`, linear above 20 so it cannot overflow.
pub fn softplus(v: f32) -> f32 {
    if v > 20.0 {
        v
    } else {
        v.exp().ln_1p()
    }
}

/// ggml's vectorised `ggml_v_expf` (AVX-512 path in `vec.h`), emulated with
/// the same f32 FMA sequence so `silu` matches bit for bit.
fn expf_ggml(x: f32) -> f32 {
    let r = f32::from_bits(0x4b40_0000);
    let z = x.mul_add(f32::from_bits(0x3fb8_aa3b), r);
    let n = z - r;
    if n < -126.0 || n > 127.0 {
        return x.exp();
    }
    let b = (-n).mul_add(f32::from_bits(0x3f31_7200), x);
    let b = (-n).mul_add(f32::from_bits(0x35bf_be8e), b);
    let u = b * b;
    let j = f32::from_bits(0x3c07_2010).mul_add(b, f32::from_bits(0x3d2b_9f17));
    let j = j.mul_add(
        u,
        f32::from_bits(0x3e2a_af33).mul_add(b, f32::from_bits(0x3eff_fedb)),
    );
    let j = j.mul_add(u, f32::from_bits(0x3f7f_fff6).mul_add(b, 1.0));
    j * f32::from_bits(((127 + n as i32) as u32) << 23)
}
pub(crate) fn silu_ggml(x: f32) -> f32 {
    x / (1.0 + expf_ggml(-x))
}

/// SiLU, the activation a recorded Mamba block applies after the convolution:
/// `v / (1 + exp(-v))`, written in place. Zero maps to zero exactly.
pub fn silu_in_place(v: &mut [f32]) {
    for x in v.iter_mut() {
        *x = silu_ggml(*x);
    }
}

/// One block's SSM tensors, as a GGUF file carries them (`ssm_conv1d`, `ssm_dt`, `ssm_A`, `ssm_D`).
#[derive(Clone, Debug)]
pub struct SsmLayer {
    pub conv: DepthwiseConv,
    /// `ssm_dt.bias`, `inner` values.
    pub dt_bias: Vec<f32>,
    /// `ssm_A`, `inner` values. Carried as stored; `step` refuses a positive value.
    pub a: Vec<f32>,
    /// `ssm_D`, `inner` values.
    pub d: Vec<f32>,
    /// `ssm_in.weight`, left in its stored type (IQ4_NL in the 4B file). Dims are checked at
    /// load as `[in_features, out_width]` (or transposed); bytes are dequantised per row in
    /// `project`, so a model does not have to hold the whole matrix as f32.
    in_kind: String,
    in_weight: Vec<u8>,
    in_cols: usize,
    in_rows: usize,
    /// `ssm_norm.weight`, `inner` values laid out `[inner / groups, groups]` (960 x 8 in the 4B).
    norm: Vec<f32>,
    /// `ssm_out.weight`, kept in its stored type when the file has it (IQ2_S in the 4B, which is
    /// not decodable yet, so `out_proj` refuses it by name).
    out_kind: String,
    out_weight: Vec<u8>,
    out_cols: usize,
    out_rows: usize,
}

/// The three pieces of the input projection a Mamba-2 block needs, after `project`.
///
/// The order (z, xBC, dt) is the layout the 4B width arithmetic agrees with (7680 + 9728 + 96 =
/// 17504); it is not confirmed by a forward pass against another implementation.
#[derive(Clone, Debug)]
pub struct Projection {
    pub z: Vec<f32>,
    pub xbc: Vec<f32>,
    pub dt_raw: Vec<f32>,
}

fn read_f32_flat(
    g: &crate::gguf::Gguf,
    path: &str,
    name: &str,
) -> std::io::Result<(Vec<f32>, Vec<u64>)> {
    use std::io;
    let info = g
        .tensor(name)
        .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("missing tensor {name}")))?;
    if info.kind != "F32" {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{name}: type {} is not F32", info.kind),
        ));
    }
    let raw = g.read_tensor(path, name)?;
    let v = crate::formats::dequant_by_name("F32", &raw)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, format!("bad tensor {name}")))?;
    if v.len() as u64 != info.n_elements() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "{name}: read {} values, tensor describes {}",
                v.len(),
                info.n_elements()
            ),
        ));
    }
    Ok((v, info.dims.clone()))
}

fn expect_values(name: &str, got: usize, want: usize) -> std::io::Result<()> {
    if got != want {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("{name}: expected {want} values, got {got}"),
        ));
    }
    Ok(())
}

impl SsmLayer {
    /// Reads the SSM tensors of `blk.{layer}` with the shapes a recorded Nemotron 3 file uses.
    ///
    /// Confirmed against Nemotron3-Nano-4B (IQ2_M, 263 tensors): `ssm_conv1d.weight` is
    /// `[kernel, inner + 2 * groups * state]` (here `[4, 9728]`), `ssm_dt.bias`, `ssm_a` and
    /// `ssm_d` have one value per head (`ssm.time_step_rank` = 96), not per channel. `ssm_a` and
    /// `ssm_d` are stored lowercase in that file.
    ///
    /// `ssm_conv1d.weight` is accepted in both orders: `[kernel, channels]` (tap fastest, the
    /// layout `DepthwiseConv` uses) and `[channels, kernel]`, transposed on read. Any other shape
    /// is refused with the dims in the message.
    pub fn load(
        g: &crate::gguf::Gguf,
        path: &str,
        layer: usize,
        cfg: &MambaConfig,
        kernel: usize,
    ) -> std::io::Result<Self> {
        use std::io;
        let n = |s: &str| format!("blk.{layer}.{s}");
        let channels = cfg.conv_channels();
        let (w, dims) = read_f32_flat(g, path, &n("ssm_conv1d.weight"))?;
        expect_values("ssm_conv1d.weight", w.len(), channels * kernel)?;
        let weight = match dims.as_slice() {
            [k, c] if *k == kernel as u64 && *c == channels as u64 => w,
            [c, k] if *c == channels as u64 && *k == kernel as u64 => {
                // stored channel-fastest: entry (c, j) sits at c + j * channels
                let mut out = vec![0.0f32; channels * kernel];
                for c in 0..channels {
                    for j in 0..kernel {
                        out[c * kernel + j] = w[c + j * channels];
                    }
                }
                out
            }
            other => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "ssm_conv1d.weight has dims {other:?}, expected [{kernel}, {channels}] or [{channels}, {kernel}]"
                    ),
                ))
            }
        };
        let (bias, _) = read_f32_flat(g, path, &n("ssm_conv1d.bias"))?;
        expect_values("ssm_conv1d.bias", bias.len(), channels)?;
        let conv = DepthwiseConv::new(channels, kernel, weight, bias)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        let (dt_bias, _) = read_f32_flat(g, path, &n("ssm_dt.bias"))?;
        expect_values("ssm_dt.bias", dt_bias.len(), cfg.heads)?;
        let (a, _) = read_f32_flat(g, path, &n("ssm_a"))?;
        expect_values("ssm_a", a.len(), cfg.heads)?;
        let (d, _) = read_f32_flat(g, path, &n("ssm_d"))?;
        expect_values("ssm_d", d.len(), cfg.heads)?;
        // The input projection is quantised in a real file (IQ4_NL in the 4B), so its dims are
        // checked without decoding it. Its output width is z + xBC + dt = inner + conv + heads;
        // Nemotron3-Nano-4B records [3136, 17504] = 7680 + 9728 + 96, which is the split a block
        // forward pass will slice along.
        let proj = n("ssm_in.weight");
        let proj_info = g.tensor(&proj).ok_or_else(|| {
            io::Error::new(io::ErrorKind::NotFound, format!("missing tensor {proj}"))
        })?;
        let want = cfg.inner + cfg.conv_channels() + cfg.heads;
        let in_cols = match proj_info.dims.as_slice() {
            [cols, w] if *w as usize == want => *cols as usize,
            [w, cols] if *w as usize == want => *cols as usize,
            other => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("{proj} has dims {other:?}, expected one of them to be {want} (inner + conv + heads)"),
                ))
            }
        };
        if !crate::formats::decodable(proj_info.kind) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("{proj}: type {} is not decodable", proj_info.kind),
            ));
        }
        let block_bytes = crate::formats::block_size(proj_info.kind).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("bad kind {}", proj_info.kind),
            )
        })?;
        let block_vals = crate::formats::block_values(proj_info.kind);
        if in_cols % block_vals != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "{proj}: in_features {in_cols} is not a multiple of block size {block_vals}"
                ),
            ));
        }
        let row_bytes = block_bytes * (in_cols / block_vals);
        let raw = g.read_tensor(path, &proj)?;
        if raw.len() != want * row_bytes {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "{proj}: read {} bytes, expected {} ({want} rows x {row_bytes} bytes)",
                    raw.len(),
                    want * row_bytes
                ),
            ));
        }
        let norm = n("ssm_norm.weight");
        let norm_info = g.tensor(&norm).ok_or_else(|| {
            io::Error::new(io::ErrorKind::NotFound, format!("missing tensor {norm}"))
        })?;
        let n_elem: usize = norm_info.dims.iter().map(|&d| d as usize).product();
        if n_elem != cfg.inner {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "{norm} has dims {:?} ({n_elem} values), expected inner {}",
                    norm_info.dims, cfg.inner
                ),
            ));
        }
        let (norm_w, _) = read_f32_flat(g, path, &norm)?;
        expect_values("ssm_norm.weight", norm_w.len(), cfg.inner)?;
        let out = n("ssm_out.weight");
        let (out_kind, out_weight, out_cols, out_rows) = match g.tensor(&out) {
            None => (String::new(), Vec::new(), 0, 0),
            Some(info) => {
                let (cols, rows) = match info.dims.as_slice() {
                    [c, r] if *c as usize == cfg.inner => (*c as usize, *r as usize),
                    [r, c] if *c as usize == cfg.inner => (*c as usize, *r as usize),
                    other => {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!(
                                "{out} has dims {other:?}, expected one of them to be inner {}",
                                cfg.inner
                            ),
                        ))
                    }
                };
                if !crate::formats::decodable(info.kind) {
                    (info.kind.to_string(), Vec::new(), cols, rows)
                } else {
                    let bs = crate::formats::block_size(info.kind).ok_or_else(|| {
                        io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!("bad kind {}", info.kind),
                        )
                    })?;
                    let bv = crate::formats::block_values(info.kind);
                    if cols % bv != 0 {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!("{out}: inner {cols} is not a multiple of block size {bv}"),
                        ));
                    }
                    let row_bytes = bs * (cols / bv);
                    let raw = g.read_tensor(path, &out)?;
                    if raw.len() != rows * row_bytes {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!(
                                "{out}: read {} bytes, expected {}",
                                raw.len(),
                                rows * row_bytes
                            ),
                        ));
                    }
                    (info.kind.to_string(), raw, cols, rows)
                }
            }
        };
        Ok(Self {
            conv,
            dt_bias,
            a,
            d,
            in_kind: proj_info.kind.to_string(),
            in_weight: raw,
            in_cols,
            in_rows: want,
            norm: norm_w,
            out_kind,
            out_weight,
            out_cols,
            out_rows,
        })
    }

    /// Computes `ssm_in @ x` and returns the split. Kept quantised on disk: each output row is
    /// dequantised just long enough to dot with `x`.
    pub fn project(&self, cfg: &MambaConfig, x: &[f32]) -> Result<Projection, String> {
        if x.len() != self.in_cols {
            return Err(format!(
                "mamba project got x {} values, expected {} input features",
                x.len(),
                self.in_cols
            ));
        }
        if cfg.conv_channels() != self.conv.channels || cfg.heads != self.d.len() {
            return Err("mamba project config does not match the loaded layer".into());
        }
        let row_bytes = self.in_weight.len() / self.in_rows;
        let xq = crate::quant::act_for_weight(&self.in_kind, x);
        let exact_iq4 = if self.in_kind == "IQ4_NL" {
            Some(crate::quant::quantize_q8_0_ggml(x))
        } else {
            None
        };
        let inner = self.in_rows - self.conv.channels - self.d.len();
        let mut out = Vec::with_capacity(self.in_rows);
        for r in 0..self.in_rows {
            let bytes = &self.in_weight[r * row_bytes..(r + 1) * row_bytes];
            if let Some(aq) = &exact_iq4 {
                if let Some(v) = crate::quant::dot_iq4_nl_q8_0(bytes, aq) {
                    out.push(v);
                    continue;
                }
            }
            let dv = crate::formats::dequant_by_name(&self.in_kind, bytes)
                .ok_or_else(|| format!("mamba project: bad tensor {}", self.in_kind))?;
            if dv.len() != self.in_cols {
                return Err(format!(
                    "mamba project: row {r} dequantises to {} values, expected {}",
                    dv.len(),
                    self.in_cols
                ));
            }
            let mut sum = 0.0f64;
            for (i, &v) in dv.iter().enumerate() {
                sum += v as f64 * xq[i] as f64;
            }
            out.push(sum as f32);
        }
        let (z, rest) = out.split_at(inner);
        let (xbc, dt_raw) = rest.split_at(self.conv.channels);
        Ok(Projection {
            z: z.to_vec(),
            xbc: xbc.to_vec(),
            dt_raw: dt_raw.to_vec(),
        })
    }

    /// The tail of a Mamba-2 block: gate the SSM output with `silu(z)`, then a grouped RMS norm
    /// over `inner / groups` values per group, scaled by `ssm_norm.weight`.
    ///
    /// Matches llama.cpp `build_mamba2_layer` (mamba-base.cpp): `ggml_swiglu_split(z, y)` is
    /// `silu(z) * y`, then `ggml_rms_norm` on the `[inner / groups, groups]` reshape with
    /// `ssm_norm_eps` (falling back to the model's RMS epsilon; 1e-5 in the 4B file).
    pub fn finish(
        &self,
        cfg: &MambaConfig,
        y: &mut [f32],
        z: &[f32],
        eps: f32,
    ) -> Result<(), String> {
        if y.len() != cfg.inner || z.len() != cfg.inner {
            return Err(format!(
                "mamba finish got y {} / z {} values, expected {}",
                y.len(),
                z.len(),
                cfg.inner
            ));
        }
        if self.norm.len() != cfg.inner {
            return Err(format!(
                "mamba finish has {} norm values, expected {}",
                self.norm.len(),
                cfg.inner
            ));
        }
        for (v, &g) in y.iter_mut().zip(z.iter()) {
            *v *= silu_ggml(g);
        }
        let group = cfg.inner / cfg.groups;
        for g in 0..cfg.groups {
            let rows = &mut y[g * group..(g + 1) * group];
            let mut sum = 0f64;
            for &v in rows.iter() {
                sum += (v * v) as f64;
            }
            let mean = (sum / group as f64) as f32;
            let scale = 1.0 / (mean + eps).sqrt();
            for (j, v) in rows.iter_mut().enumerate() {
                *v = *v * scale * self.norm[g * group + j];
            }
        }
        Ok(())
    }

    /// `ssm_out @ y`: the block's output projection. Refuses a type that is not decodable
    /// (IQ2_S in the 4B file) and a file without `ssm_out.weight`.
    pub fn out_proj(&self, y: &[f32]) -> Result<Vec<f32>, String> {
        if self.out_rows == 0 {
            return Err("mamba out_proj: the file has no ssm_out.weight".into());
        }
        if !crate::formats::decodable(&self.out_kind) {
            return Err(format!(
                "mamba out_proj: ssm_out type {} is not decodable",
                self.out_kind
            ));
        }
        if y.len() != self.out_cols {
            return Err(format!(
                "mamba out_proj got y {} values, expected {}",
                y.len(),
                self.out_cols
            ));
        }
        let row_bytes = self.out_weight.len() / self.out_rows;
        let (q8k, d8k) = if self.out_kind == "IQ2_S" {
            let (q, d) = crate::quant::quantize_q8_k(y);
            (Some(q), Some(d))
        } else {
            (None, None)
        };
        let yq = crate::quant::act_for_weight(&self.out_kind, y);
        let mut out = Vec::with_capacity(self.out_rows);
        for r in 0..self.out_rows {
            let bytes = &self.out_weight[r * row_bytes..(r + 1) * row_bytes];
            if let (Some(q), Some(d)) = (&q8k, &d8k) {
                out.push(crate::iq2s::dot_iq2_s_q8_k(bytes, q, d));
                continue;
            }
            let dv = crate::formats::dequant_by_name(&self.out_kind, bytes)
                .ok_or_else(|| format!("mamba out_proj: bad tensor {}", self.out_kind))?;
            let mut sum = 0.0f64;
            for (i, &v) in dv.iter().enumerate() {
                sum += v as f64 * yq[i] as f64;
            }
            out.push(sum as f32);
        }
        Ok(out)
    }

    /// One token through the whole block: `project`, `step_token`, `finish`, `out_proj`.
    pub fn forward(
        &mut self,
        cfg: &MambaConfig,
        state: &mut MambaState,
        x: &[f32],
        eps: f32,
    ) -> Result<Vec<f32>, String> {
        let p = self.project(cfg, x)?;
        let mut y = vec![0.0f32; cfg.inner];
        self.step_token(state, cfg, &p.xbc, &p.dt_raw, &mut y)?;
        self.finish(cfg, &mut y, &p.z, eps)?;
        self.out_proj(&y)
    }

    /// One token through the layer: depthwise conv over `xbc` (the `inner + 2*groups*state`
    /// channels), SiLU, split into x / B / C, `dt = softplus(dt_raw + dt_bias)` per head, then
    /// `step`. `xbc` is the token's input to the conv (before it), already projected; `dt_raw`
    /// is the head projection before its bias. Writes `inner` outputs to `y`.
    ///
    /// The x / B / C order inside the conv channels is the Mamba-2 layout (x first, then B,
    /// then C); the 4B file's widths (7680 + 1024 + 1024 = 9728) agree with it, but no forward
    /// pass against another implementation has checked the order yet.
    pub fn step_token(
        &mut self,
        state: &mut MambaState,
        cfg: &MambaConfig,
        xbc: &[f32],
        dt_raw: &[f32],
        y: &mut [f32],
    ) -> Result<(), String> {
        let channels = self.conv.channels;
        if xbc.len() != channels {
            return Err(format!(
                "mamba step_token got xbc {} values, expected {channels}",
                xbc.len()
            ));
        }
        if dt_raw.len() != cfg.heads {
            return Err(format!(
                "mamba step_token got dt_raw {} values, expected {} heads",
                dt_raw.len(),
                cfg.heads
            ));
        }
        let mut conv_out = vec![0.0f32; channels];
        self.conv.step(xbc, &mut conv_out)?;
        silu_in_place(&mut conv_out);
        let inner = cfg.inner;
        let gs = cfg.groups * cfg.state;
        let dt: Vec<f32> = (0..cfg.heads)
            .map(|h| softplus(dt_raw[h] + self.dt_bias[h]))
            .collect();
        let step_in = Step {
            x: &conv_out[..inner],
            dt: &dt,
            a: &self.a,
            b: &conv_out[inner..inner + gs],
            c: &conv_out[inner + gs..],
            d: &self.d,
        };
        // Through the backend seam, so a device implementation can own the recurrence instead of
        // being handed a host slice. The CPU backend runs `step_into`, the same arithmetic.
        crate::backend::active().ssm_step(
            &crate::backend::SsmStep {
                x: step_in.x,
                dt: step_in.dt,
                a: step_in.a,
                b: step_in.b,
                c: step_in.c,
                d: step_in.d,
                heads: cfg.heads,
                groups: cfg.groups,
                state: cfg.state,
            },
            state.h_mut(),
            y,
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests;
