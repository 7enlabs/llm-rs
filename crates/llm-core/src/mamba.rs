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

/// Shapes of one SSM layer. `groups` divides `inner`; each group shares one B/C vector.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MambaConfig {
    pub inner: usize,
    pub state: usize,
    pub groups: usize,
}

impl MambaConfig {
    /// Refuses a configuration whose groups do not divide `inner`, or a zero dimension: both
    /// would quietly index the wrong group instead of failing.
    pub fn check(&self) -> Result<(), String> {
        if self.inner == 0 || self.state == 0 || self.groups == 0 {
            return Err(format!(
                "mamba config needs inner, state and groups > 0 (got {}/{}/{})",
                self.inner, self.state, self.groups
            ));
        }
        if !self.inner.is_multiple_of(self.groups) {
            return Err(format!(
                "mamba groups {} do not divide inner {}",
                self.groups, self.inner
            ));
        }
        Ok(())
    }

    /// The group a channel belongs to. Channels are contiguous per group, which is how the
    /// recorded files lay out `dt_bias` and the group-side projections.
    pub fn group_of(&self, channel: usize) -> usize {
        channel * self.groups / self.inner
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
    /// `inner` values: the step size of each channel, after its bias.
    pub dt: &'a [f32],
    /// `inner` values: the decay of each channel. Negative by construction (`-exp(A_log)`);
    /// a positive value is refused, because a decay above one grows the state every token.
    pub a: &'a [f32],
    /// `groups * state` values: the input projection, one vector per group.
    pub b: &'a [f32],
    /// `groups * state` values: the output projection, one vector per group.
    pub c: &'a [f32],
    /// `inner` values: the skip term.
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
    let want = [
        ("x", p.x.len(), inner),
        ("dt", p.dt.len(), inner),
        ("a", p.a.len(), inner),
        ("d", p.d.len(), inner),
        ("b", p.b.len(), cfg.groups * dim),
        ("c", p.c.len(), cfg.groups * dim),
        ("y", y.len(), inner),
    ];
    for (name, got, len) in want {
        if got != len {
            return Err(format!("mamba {name} has {got} values, expected {len}"));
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
        let e = (p.dt[i] * p.a[i]).exp();
        let bx = p.dt[i] * p.x[i];
        let rows = &mut state.h[i * dim..(i + 1) * dim];
        let b = &p.b[g * dim..(g + 1) * dim];
        let c = &p.c[g * dim..(g + 1) * dim];
        let mut sum = 0f64;
        for s in 0..dim {
            let v = e * rows[s] + bx * b[s];
            rows[s] = v;
            sum += c[s] as f64 * v as f64;
        }
        y[i] = sum as f32 + p.d[i] * p.x[i];
    }
    Ok(y)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> MambaConfig {
        MambaConfig {
            inner: 2,
            state: 2,
            groups: 1,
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
        };
        assert!(bad_cfg.check().is_err());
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
}
