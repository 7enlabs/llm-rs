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
    cfg.check()?;
    let (inner, dim) = (cfg.inner, cfg.state);
    if state.inner != inner || state.state != dim {
        return Err(format!(
            "mamba state is {}x{}, config is {inner}x{dim}",
            state.inner, state.state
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
        let rows = &mut state.h[i * dim..(i + 1) * dim];
        let b = &p.b[g * dim..(g + 1) * dim];
        let c = &p.c[g * dim..(g + 1) * dim];
        let mut sum = 0f64;
        for s in 0..dim {
            let v = e * rows[s] + bx * b[s];
            rows[s] = v;
            sum += c[s] as f64 * v as f64;
        }
        y[i] = sum as f32 + d * p.x[i];
    }
    Ok(y)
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
            let mut sum = self.bias[i] as f64;
            for j in 0..k {
                sum += w[j] as f64 * row[j] as f64;
            }
            y[i] = sum as f32;
        }
        Ok(())
    }
}

/// SiLU, the activation a recorded Mamba block applies after the convolution:
/// `v / (1 + exp(-v))`, written in place. Zero maps to zero exactly.
pub fn silu_in_place(v: &mut [f32]) {
    for x in v.iter_mut() {
        *x = *x / (1.0 + (-*x).exp());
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
        let info = g.tensor(&proj).ok_or_else(|| {
            io::Error::new(io::ErrorKind::NotFound, format!("missing tensor {proj}"))
        })?;
        let want = cfg.inner + cfg.conv_channels() + cfg.heads;
        if !info.dims.iter().any(|&d| d as usize == want) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("{proj} has dims {:?}, expected one of them to be {want} (inner + conv + heads)", info.dims),
            ));
        }
        let norm = n("ssm_norm.weight");
        let info = g.tensor(&norm).ok_or_else(|| {
            io::Error::new(io::ErrorKind::NotFound, format!("missing tensor {norm}"))
        })?;
        let n_elem: usize = info.dims.iter().map(|&d| d as usize).product();
        if n_elem != cfg.inner {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "{norm} has dims {:?} ({n_elem} values), expected inner {}",
                    info.dims, cfg.inner
                ),
            ));
        }
        Ok(Self {
            conv,
            dt_bias,
            a,
            d,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> MambaConfig {
        MambaConfig {
            inner: 2,
            state: 2,
            groups: 1,
            heads: 2,
        }
    }

    #[test]
    fn first_step_matches_hand_arithmetic() {
        let c = cfg();
        let mut st = MambaState::new(&c);
        let x = [2.0, -1.0];
        let dt = [0.5, 1.0];
        let a = [-1.0, -2.0];
        let b = [1.0, 2.0];
        let cc = [3.0, 0.5];
        let d = [0.25, 0.0];
        let mut y = [0.0; 2];
        let p = Step {
            x: &x,
            dt: &dt,
            a: &a,
            b: &b,
            c: &cc,
            d: &d,
        };
        step(&mut st, &c, &p, &mut y).unwrap();
        // channel 0: decay e=exp(-0.5), h = 0 + 0.5*2*b = b, y = 3*1 + 0.5*2*0.25
        let want0 = 0.5 * 2.0;
        assert!((st.h()[0] - want0 * b[0]).abs() < 1e-6);
        assert!((st.h()[1] - want0 * b[1]).abs() < 1e-6);
        let want_y0 = 3.0 * want0 * b[0] + 0.5 * want0 * b[1] + 0.25 * 2.0;
        assert!((y[0] - want_y0).abs() < 1e-5, "{} {}", y[0], want_y0);
        // channel 1: decay e=exp(-2), h = 0 + 1*(-1)*b
        let want1 = -1.0;
        assert!((st.h()[2] - want1 * b[0]).abs() < 1e-6);
        let want_y1 = 3.0 * want1 * b[0] + 0.5 * want1 * b[1];
        assert!((y[1] - want_y1).abs() < 1e-5);
    }

    #[test]
    fn zero_input_decays_the_state_without_adding() {
        let c = cfg();
        let mut st = MambaState::new(&c);
        st.h[0] = 1.0;
        st.h[1] = 2.0;
        st.h[2] = 3.0;
        st.h[3] = 4.0;
        let x = [0.0, 0.0];
        let dt = [0.5, 1.0];
        let a = [-1.0, -1.0];
        let b = [0.0, 0.0];
        let cc = [0.0, 0.0];
        let d = [0.0, 0.0];
        let mut y = [9.0; 2];
        let p = Step {
            x: &x,
            dt: &dt,
            a: &a,
            b: &b,
            c: &cc,
            d: &d,
        };
        step(&mut st, &c, &p, &mut y).unwrap();
        assert!((st.h()[0] - (-0.5f32).exp()).abs() < 1e-6);
        assert!((st.h()[2] - 3.0 * (-1.0f32).exp()).abs() < 1e-6);
        assert_eq!(y, [0.0, 0.0]);
    }

    #[test]
    fn a_group_shares_its_b_and_c_vectors() {
        let c = MambaConfig {
            inner: 4,
            state: 1,
            groups: 2,
            heads: 4,
        };
        let mut st = MambaState::new(&c);
        let x = [1.0, 1.0, 1.0, 1.0];
        let dt = [1.0; 4];
        let a = [0.0; 4];
        let b = [1.0, 10.0];
        let cc = [1.0, 2.0];
        let d = [0.0; 4];
        let mut y = [0.0; 4];
        let p = Step {
            x: &x,
            dt: &dt,
            a: &a,
            b: &b,
            c: &cc,
            d: &d,
        };
        step(&mut st, &c, &p, &mut y).unwrap();
        // channels 0,1 are group 0; channels 2,3 are group 1
        assert_eq!(y, [1.0, 1.0, 20.0, 20.0]);
    }

    #[test]
    fn the_skip_term_passes_the_input_through() {
        let c = cfg();
        let mut st = MambaState::new(&c);
        let x = [3.0, 4.0];
        let dt = [0.0; 2];
        let a = [-1.0; 2];
        let b = [0.0; 2];
        let cc = [0.0; 2];
        let d = [2.0, -1.0];
        let mut y = [0.0; 2];
        let p = Step {
            x: &x,
            dt: &dt,
            a: &a,
            b: &b,
            c: &cc,
            d: &d,
        };
        step(&mut st, &c, &p, &mut y).unwrap();
        assert_eq!(y, [6.0, -4.0]);
    }

    #[test]
    fn shapes_and_signs_are_refused() {
        let c = cfg();
        let mut st = MambaState::new(&c);
        let mut y = [0.0; 2];
        let (x, dt, a, b, cc, d) = (
            [0.0f32; 2],
            [0.5f32; 2],
            [-1.0f32; 2],
            [1.0f32; 2],
            [1.0f32; 2],
            [0.0f32; 2],
        );
        let bad = Step {
            x: &x[..1],
            dt: &dt,
            a: &a,
            b: &b,
            c: &cc,
            d: &d,
        };
        assert!(step(&mut st, &c, &bad, &mut y).is_err());
        let positive = [0.1f32, -1.0];
        let p = Step {
            x: &x,
            dt: &dt,
            a: &positive,
            b: &b,
            c: &cc,
            d: &d,
        };
        let err = step(&mut st, &c, &p, &mut y).unwrap_err();
        assert!(err.contains("decay"), "{err}");
        let bad_cfg = MambaConfig {
            inner: 3,
            state: 2,
            groups: 2,
            heads: 1,
        };
        assert!(bad_cfg.check().is_err());
    }

    #[test]
    fn per_head_parameters_repeat_over_the_head_channels() {
        // inner 4, heads 2: channels 0-1 use head 0, channels 2-3 use head 1
        let c = MambaConfig {
            inner: 4,
            state: 1,
            groups: 1,
            heads: 2,
        };
        assert_eq!(
            (c.head_of(0), c.head_of(1), c.head_of(2), c.head_of(3)),
            (0, 0, 1, 1)
        );
        let x = [1.0, 2.0, 3.0, 4.0];
        let dt_h = [0.5, 1.0];
        let a_h = [-1.0, -2.0];
        let d_h = [0.1, 0.2];
        let b = [2.0];
        let cc = [1.0];
        let mut y_head = [0.0; 4];
        let mut st_head = MambaState::new(&c);
        let p = Step {
            x: &x,
            dt: &dt_h,
            a: &a_h,
            b: &b,
            c: &cc,
            d: &d_h,
        };
        step(&mut st_head, &c, &p, &mut y_head).unwrap();
        // spelling the same head values out per channel gives the same numbers
        let dt = [0.5, 0.5, 1.0, 1.0];
        let a = [-1.0, -1.0, -2.0, -2.0];
        let d = [0.1, 0.1, 0.2, 0.2];
        let mut y_flat = [0.0; 4];
        let mut st_flat = MambaState::new(&c);
        let q = Step {
            x: &x,
            dt: &dt,
            a: &a,
            b: &b,
            c: &cc,
            d: &d,
        };
        step(&mut st_flat, &c, &q, &mut y_flat).unwrap();
        assert_eq!(y_head, y_flat);
        assert_eq!(st_head.h(), st_flat.h());
        // channel 0: h = 0.5*1*2 = 1, y = 1 + 0.1*1; channel 2: h = 1*3*2 = 6, y = 6 + 0.2*3
        assert!((y_head[0] - 1.1).abs() < 1e-5, "{}", y_head[0]);
        assert!((y_head[2] - 6.6).abs() < 1e-5, "{}", y_head[2]);
    }

    #[test]
    fn a_second_token_builds_on_the_first() {
        let c = cfg();
        let mut st = MambaState::new(&c);
        let x = [1.0, 1.0];
        let dt = [1.0, 1.0];
        let a = [0.0, 0.0];
        let b = [1.0, 1.0];
        let cc = [1.0, 0.0];
        let d = [0.0, 0.0];
        let mut y1 = [0.0; 2];
        let mut y2 = [0.0; 2];
        let p = Step {
            x: &x,
            dt: &dt,
            a: &a,
            b: &b,
            c: &cc,
            d: &d,
        };
        step(&mut st, &c, &p, &mut y1).unwrap();
        step(&mut st, &c, &p, &mut y2).unwrap();
        assert_eq!(y1, [1.0, 1.0]);
        assert_eq!(y2, [2.0, 2.0]);
    }

    #[test]
    fn conv_reads_the_last_kernel_inputs_oldest_first() {
        // one channel, kernel 3, weight [1, 2, 3] oldest tap first, no bias
        let mut c = DepthwiseConv::new(1, 3, vec![1.0, 2.0, 3.0], vec![0.0]).unwrap();
        let mut y = [0.0; 1];
        // t=0: hist [0,0,5] -> 15
        c.step(&[5.0], &mut y).unwrap();
        assert_eq!(y, [15.0]);
        // t=1: hist [0,5,7] -> 2*5 + 3*7 = 31
        c.step(&[7.0], &mut y).unwrap();
        assert_eq!(y, [31.0]);
        // t=2: hist [5,7,11] -> 5 + 14 + 33 = 52
        c.step(&[11.0], &mut y).unwrap();
        assert_eq!(y, [52.0]);
        // the extra-old input (5) leaves after three steps: t=3 hist [7,11,2] -> 7+22+6
        c.step(&[2.0], &mut y).unwrap();
        assert_eq!(y, [35.0]);
    }

    #[test]
    fn conv_channels_never_read_each_other() {
        // two channels, kernel 2: channel 0 weight [1,0], channel 1 weight [0,10], no bias
        let mut c = DepthwiseConv::new(2, 2, vec![1.0, 0.0, 0.0, 10.0], vec![0.0, 0.0]).unwrap();
        let mut y = [0.0; 2];
        c.step(&[3.0, 4.0], &mut y).unwrap();
        // channel 0 reads its previous input (0) with tap 1; channel 1 reads its current input
        assert_eq!(y, [0.0, 40.0]);
        c.step(&[5.0, 6.0], &mut y).unwrap();
        assert_eq!(y, [3.0, 60.0]);
    }

    #[test]
    fn conv_adds_its_bias_and_reset_forgets_history() {
        let mut c = DepthwiseConv::new(1, 2, vec![1.0, 1.0], vec![0.5]).unwrap();
        let mut y = [0.0; 1];
        c.step(&[2.0], &mut y).unwrap();
        assert_eq!(y, [2.5]);
        c.step(&[4.0], &mut y).unwrap();
        assert_eq!(y, [6.5]);
        c.reset();
        assert_eq!(c.hist(), &[0.0, 0.0]);
        c.step(&[4.0], &mut y).unwrap();
        assert_eq!(y, [4.5]);
    }

    #[test]
    fn conv_refuses_bad_shapes() {
        assert!(DepthwiseConv::new(0, 2, vec![], vec![]).is_err());
        assert!(DepthwiseConv::new(1, 0, vec![], vec![0.0]).is_err());
        assert!(DepthwiseConv::new(2, 2, vec![1.0; 3], vec![0.0; 2]).is_err());
        assert!(DepthwiseConv::new(2, 2, vec![1.0; 4], vec![0.0; 1]).is_err());
        let mut c = DepthwiseConv::new(2, 2, vec![1.0; 4], vec![0.0; 2]).unwrap();
        let mut y = [0.0; 2];
        assert!(c.step(&[1.0], &mut y).is_err());
        assert!(c.step(&[1.0, 2.0], &mut [0.0; 1]).is_err());
    }

    #[test]
    fn silu_maps_zero_to_zero_and_matches_the_formula() {
        let mut v = [0.0f32, 1.0, -1.0, 2.5];
        silu_in_place(&mut v);
        assert_eq!(v[0], 0.0);
        assert!((v[1] - 0.731_058_6).abs() < 1e-6, "{}", v[1]);
        assert!((v[2] - -0.268_941_4).abs() < 1e-6, "{}", v[2]);
        let want = 2.5 / (1.0 + (-2.5f32).exp());
        assert!((v[3] - want).abs() < 1e-6);
    }

    fn scratch_gguf(name: &str) -> String {
        let d = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join("mamba-tests");
        std::fs::create_dir_all(&d).unwrap();
        d.join(name).to_str().unwrap().to_string()
    }

    /// Shapes of the fixture: inner 2, state 2, groups 1 -> 6 conv channels; 2 heads.
    fn ssm_cfg() -> MambaConfig {
        MambaConfig {
            inner: 2,
            state: 2,
            groups: 1,
            heads: 2,
        }
    }

    /// Writes a minimal Nemotron-H-like file with one SSM block, using the shapes the real
    /// Nemotron3-Nano-4B file records: conv channels = inner + 2 * groups * state (6 here), and
    /// ssm_a / ssm_d / ssm_dt.bias sized per head (2 here).
    fn write_ssm_file(name: &str, transpose: bool) -> String {
        use crate::gguf::Value;
        use crate::gguf_write::{write, File_, Tensor};
        let path = scratch_gguf(name);
        let (channels, kernel, heads) = (6usize, 3usize, 2usize);
        // weight[channel][tap] = channel*10 + tap
        let mut w = vec![0.0f32; channels * kernel];
        for c in 0..channels {
            for j in 0..kernel {
                w[c * kernel + j] = (c * 10 + j) as f32;
            }
        }
        let w_data: Vec<f32> = if transpose {
            // store channel-fastest: entry (c, j) at c + j*channels
            let mut out = vec![0.0f32; channels * kernel];
            for c in 0..channels {
                for j in 0..kernel {
                    out[c + j * channels] = w[c * kernel + j];
                }
            }
            out
        } else {
            w
        };
        let dims: [u64; 2] = if transpose {
            [channels as u64, kernel as u64]
        } else {
            [kernel as u64, channels as u64]
        };
        let mut bias = vec![0.0f32; channels];
        bias[0] = 1.0;
        let dt = [0.1f32, 0.2];
        let a = [-1.0f32, -2.0];
        let d = [0.0f32, 1.0];
        let meta = [("general.architecture", Value::Str("nemotron_h".into()))];
        let tensors = [
            Tensor {
                name: "blk.0.ssm_conv1d.weight",
                dims: &dims,
                data: &w_data,
                quantised: None,
            },
            Tensor {
                name: "blk.0.ssm_conv1d.bias",
                dims: &[channels as u64],
                data: &bias,
                quantised: None,
            },
            Tensor {
                name: "blk.0.ssm_dt.bias",
                dims: &[heads as u64],
                data: &dt,
                quantised: None,
            },
            Tensor {
                name: "blk.0.ssm_a",
                dims: &[1, heads as u64],
                data: &a,
                quantised: None,
            },
            Tensor {
                name: "blk.0.ssm_d",
                dims: &[1, heads as u64],
                data: &d,
                quantised: None,
            },
            Tensor {
                name: "blk.0.ssm_in.weight",
                dims: &[3, 10],
                data: &[0.0f32; 30],
                quantised: None,
            },
            Tensor {
                name: "blk.0.ssm_norm.weight",
                dims: &[1, 2],
                data: &[0.0f32; 2],
                quantised: None,
            },
        ];
        write(
            &path,
            &File_ {
                metadata: &meta,
                tensors: &tensors,
            },
        )
        .unwrap();
        path
    }

    fn conv_step(c: &mut DepthwiseConv, x: [f32; 6]) -> [f32; 6] {
        let mut y = [0.0; 6];
        c.step(&x, &mut y).unwrap();
        y
    }

    #[test]
    fn a_file_with_ssm_tensors_loads_its_layer() {
        let path = write_ssm_file("one.gguf", false);
        let g = crate::gguf::Gguf::open(&path).unwrap();
        let mut l = SsmLayer::load(&g, &path, 0, &ssm_cfg(), 3).unwrap();
        // channel 0 weight [0,1,2], bias 1: hist [0,0,1] -> 2*1 + 1 = 3; other channels see zeros
        assert_eq!(
            conv_step(&mut l.conv, [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            [3.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        );
        // c0 hist [0,1,0] -> 1*1 + bias 1 = 2
        assert_eq!(
            conv_step(&mut l.conv, [0.0; 6]),
            [2.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        );
        assert_eq!(l.dt_bias, [0.1, 0.2]);
        assert_eq!(l.a, [-1.0, -2.0]);
        assert_eq!(l.d, [0.0, 1.0]);
    }

    #[test]
    fn the_transposed_conv_layout_lands_the_same_weights() {
        let path = write_ssm_file("transposed.gguf", true);
        let g = crate::gguf::Gguf::open(&path).unwrap();
        let mut l = SsmLayer::load(&g, &path, 0, &ssm_cfg(), 3).unwrap();
        assert_eq!(
            conv_step(&mut l.conv, [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            [3.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        );
        assert_eq!(
            conv_step(&mut l.conv, [0.0; 6]),
            [2.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        );
    }

    #[test]
    fn a_missing_ssm_tensor_is_named() {
        use crate::gguf::Value;
        use crate::gguf_write::{write, File_, Tensor};
        let path = scratch_gguf("missing.gguf");
        let data = [1.0f32; 18];
        let tensors = [Tensor {
            name: "blk.0.ssm_conv1d.weight",
            dims: &[3, 6],
            data: &data,
            quantised: None,
        }];
        write(
            &path,
            &File_ {
                metadata: &[("general.architecture", Value::Str("nemotron_h".into()))],
                tensors: &tensors,
            },
        )
        .unwrap();
        let g = crate::gguf::Gguf::open(&path).unwrap();
        let err = SsmLayer::load(&g, &path, 0, &ssm_cfg(), 3).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::NotFound);
        assert!(err.to_string().contains("ssm_conv1d.bias"), "{err}");
    }

    #[test]
    fn a_conv_weight_with_the_wrong_dims_is_refused() {
        use crate::gguf::Value;
        use crate::gguf_write::{write, File_, Tensor};
        let path = scratch_gguf("baddims.gguf");
        let data = [1.0f32; 18];
        let tensors = [Tensor {
            name: "blk.0.ssm_conv1d.weight",
            dims: &[18],
            data: &data,
            quantised: None,
        }];
        write(
            &path,
            &File_ {
                metadata: &[("general.architecture", Value::Str("nemotron_h".into()))],
                tensors: &tensors,
            },
        )
        .unwrap();
        let g = crate::gguf::Gguf::open(&path).unwrap();
        let err = SsmLayer::load(&g, &path, 0, &ssm_cfg(), 3).unwrap_err();
        assert!(err.to_string().contains("dims"), "{err}");
    }

    #[test]
    fn a_projection_without_the_z_xbc_dt_width_is_refused() {
        use crate::gguf::Value;
        use crate::gguf_write::{write, File_, Tensor};
        let path = scratch_gguf("badproj.gguf");
        let w = [0.0f32; 18];
        let b = [0.0f32; 6];
        let dt = [0.0f32; 2];
        let a = [-1.0f32; 2];
        let d = [1.0f32; 2];
        let tensors = [
            Tensor {
                name: "blk.0.ssm_conv1d.weight",
                dims: &[3, 6],
                data: &w,
                quantised: None,
            },
            Tensor {
                name: "blk.0.ssm_conv1d.bias",
                dims: &[6],
                data: &b,
                quantised: None,
            },
            Tensor {
                name: "blk.0.ssm_dt.bias",
                dims: &[2],
                data: &dt,
                quantised: None,
            },
            Tensor {
                name: "blk.0.ssm_a",
                dims: &[2],
                data: &a,
                quantised: None,
            },
            Tensor {
                name: "blk.0.ssm_d",
                dims: &[2],
                data: &d,
                quantised: None,
            },
            Tensor {
                name: "blk.0.ssm_in.weight",
                dims: &[3, 9],
                data: &[0.0f32; 27],
                quantised: None,
            },
            Tensor {
                name: "blk.0.ssm_norm.weight",
                dims: &[1, 2],
                data: &[0.0f32; 2],
                quantised: None,
            },
        ];
        write(
            &path,
            &File_ {
                metadata: &[("general.architecture", Value::Str("nemotron_h".into()))],
                tensors: &tensors,
            },
        )
        .unwrap();
        let g = crate::gguf::Gguf::open(&path).unwrap();
        let err = SsmLayer::load(&g, &path, 0, &ssm_cfg(), 3).unwrap_err();
        assert!(err.to_string().contains("inner + conv + heads"), "{err}");
    }

    fn write_meta_file(name: &str, meta: &[(&str, crate::gguf::Value)]) -> String {
        use crate::gguf_write::{write, File_};
        let path = scratch_gguf(name);
        write(
            &path,
            &File_ {
                metadata: meta,
                tensors: &[],
            },
        )
        .unwrap();
        path
    }

    #[test]
    fn the_ssm_shapes_come_from_the_metadata() {
        use crate::gguf::Value;
        let path = write_meta_file(
            "meta.gguf",
            &[
                ("general.architecture", Value::Str("nemotron_h".into())),
                ("nemotron_h.ssm.conv_kernel", Value::U(4)),
                ("nemotron_h.ssm.inner_size", Value::U(16)),
                ("nemotron_h.ssm.state_size", Value::U(8)),
                ("nemotron_h.ssm.group_count", Value::U(2)),
                ("nemotron_h.ssm.time_step_rank", Value::U(8)),
            ],
        );
        let g = crate::gguf::Gguf::open(&path).unwrap();
        let (cfg, kernel) = MambaConfig::from_gguf(&g, "nemotron_h").unwrap();
        assert_eq!(
            cfg,
            MambaConfig {
                inner: 16,
                state: 8,
                groups: 2,
                heads: 8
            }
        );
        assert_eq!(kernel, 4);
    }

    #[test]
    fn a_missing_ssm_shape_key_is_named_and_bad_shapes_are_refused() {
        use crate::gguf::Value;
        let path = write_meta_file(
            "meta-missing.gguf",
            &[
                ("nemotron_h.ssm.conv_kernel", Value::U(4)),
                ("nemotron_h.ssm.inner_size", Value::U(16)),
                ("nemotron_h.ssm.state_size", Value::U(8)),
            ],
        );
        let g = crate::gguf::Gguf::open(&path).unwrap();
        let err = MambaConfig::from_gguf(&g, "nemotron_h").unwrap_err();
        assert!(err.to_string().contains("ssm.group_count"), "{err}");

        let path = write_meta_file(
            "meta-bad.gguf",
            &[
                ("nemotron_h.ssm.conv_kernel", Value::U(4)),
                ("nemotron_h.ssm.inner_size", Value::U(7)),
                ("nemotron_h.ssm.state_size", Value::U(8)),
                ("nemotron_h.ssm.group_count", Value::U(2)),
                ("nemotron_h.ssm.time_step_rank", Value::U(1)),
            ],
        );
        let g = crate::gguf::Gguf::open(&path).unwrap();
        let err = MambaConfig::from_gguf(&g, "nemotron_h").unwrap_err();
        assert!(err.to_string().contains("do not divide"), "{err}");

        let path = write_meta_file(
            "meta-zero.gguf",
            &[("nemotron_h.ssm.conv_kernel", Value::U(0))],
        );
        let g = crate::gguf::Gguf::open(&path).unwrap();
        assert!(MambaConfig::from_gguf(&g, "nemotron_h").is_err());
    }
}
