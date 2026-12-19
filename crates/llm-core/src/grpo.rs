//! Offline GRPO / RLVR: cache format, group advantages, clipped surrogate and gradients.
//!
//! The layout follows Megatron-LM's `calculate_grpo_loss` for the parts that fit an offline
//! trainer: group-relative scalar advantage, asymmetric PPO clipping, and the k3 KL estimator
//! against a frozen reference. Entropy bonus, packed sequences, packed advantages and the
//! off-policy inference-policy importance weight are not implemented here.
//!
//! File layout (little endian), one `cache` file:
//!
//! ```text
//! MAGIC           9 bytes "LLMGRPO3\n"
//! f32 sampling temperature the rollouts were drawn at
//! per group:
//!   u32 prompt_len, then prompt_len x u32 ids
//!   u32 rollout_count
//!   per rollout:
//!     u32 gen_len, then gen_len x u32 sampled ids
//!     gen_len x f32 old log-probabilities
//!     f32 reward
//!     u32 process_len, then process_len x f32 per-token process advantages
//! footer: u64 group count   (written last; a cut-short write fails the check)
//! ```
//!
//! `process_len` is either 0 (plain outcome-reward GRPO) or `gen_len` (dense token credit
//! added to the group advantage). Older "LLMGRPO2\n" caches decode with no process advantages.

pub const MAGIC: &[u8; 9] = b"LLMGRPO3\n";
pub const MAGIC_V2: &[u8; 9] = b"LLMGRPO2\n";

/// One sampled completion for a shared prompt.
#[derive(Debug, Clone, PartialEq)]
pub struct Rollout {
    pub sampled: Vec<u32>,
    /// Log-probability the rollout policy gave each sampled token, at the sampling temperature.
    pub logprobs: Vec<f32>,
    pub reward: f32,
    /// Optional per-token process credit, same length as `sampled` when non-empty. It is added
    /// to the scalar group advantage at that token (step-verifier / dense reward shaping).
    pub process_advantages: Vec<f32>,
}

/// All rollouts generated for one prompt. Rewards are compared inside this group.
#[derive(Debug, Clone, PartialEq)]
pub struct Group {
    pub prompt: Vec<u32>,
    pub rollouts: Vec<Rollout>,
}

/// How scalar rewards become per-rollout advantages.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Advantage {
    /// `(r - mean) / std` inside the group, zero when every reward is equal.
    GroupNorm,
    /// `r - mean` inside the group, the Dr. GRPO mean-only baseline.
    Mean,
}

impl Advantage {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "grpo" | "group" => Ok(Self::GroupNorm),
            "mean" | "dr" => Ok(Self::Mean),
            other => Err(format!("unknown advantage {other:?}; use grpo or mean")),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::GroupNorm => "grpo",
            Self::Mean => "mean",
        }
    }
}

/// Loss hyperparameters. Defaults match Megatron-LM's RL config: symmetric 0.01 clip and
/// `kl_beta = 0.001`; temperature is applied to logits exactly as it was during sampling.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Config {
    pub clip_low: f32,
    pub clip_high: f32,
    pub kl_beta: f32,
    pub temperature: f32,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            clip_low: 0.01,
            clip_high: 0.01,
            kl_beta: 0.001,
            temperature: 1.0,
        }
    }
}

impl Config {
    pub fn check(&self) -> Result<(), String> {
        if !(0.0..1.0).contains(&self.clip_low) {
            return Err(format!("clip_low {} must be in [0, 1)", self.clip_low));
        }
        if !(self.clip_high.is_finite() && self.clip_high >= 0.0) {
            return Err(format!(
                "clip_high {} must be finite and >= 0",
                self.clip_high
            ));
        }
        if !(self.kl_beta.is_finite() && self.kl_beta >= 0.0) {
            return Err(format!("kl_beta {} must be finite and >= 0", self.kl_beta));
        }
        if !(self.temperature.is_finite() && self.temperature > 0.0) {
            return Err(format!(
                "temperature {} must be finite and > 0",
                self.temperature
            ));
        }
        Ok(())
    }
}

/// Serialise groups to the binary layout described in the module docs.
pub fn encode(groups: &[Group], temperature: f32) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&temperature.to_le_bytes());
    for g in groups {
        out.extend_from_slice(&(g.prompt.len() as u32).to_le_bytes());
        for id in &g.prompt {
            out.extend_from_slice(&id.to_le_bytes());
        }
        out.extend_from_slice(&(g.rollouts.len() as u32).to_le_bytes());
        for r in &g.rollouts {
            out.extend_from_slice(&(r.sampled.len() as u32).to_le_bytes());
            for id in &r.sampled {
                out.extend_from_slice(&id.to_le_bytes());
            }
            for lp in &r.logprobs {
                out.extend_from_slice(&lp.to_le_bytes());
            }
            out.extend_from_slice(&r.reward.to_le_bytes());
            out.extend_from_slice(&(r.process_advantages.len() as u32).to_le_bytes());
            for a in &r.process_advantages {
                out.extend_from_slice(&a.to_le_bytes());
            }
        }
    }
    out.extend_from_slice(&(groups.len() as u64).to_le_bytes());
    out
}

fn take<'a>(bytes: &'a [u8], at: &mut usize, n: usize) -> Result<&'a [u8], String> {
    if *at + n > bytes.len() {
        return Err(format!(
            "cache ends at byte {} with {} bytes needed",
            bytes.len(),
            n
        ));
    }
    let s = &bytes[*at..*at + n];
    *at += n;
    Ok(s)
}

fn u32_at(bytes: &[u8], at: &mut usize) -> Result<u32, String> {
    let s = take(bytes, at, 4)?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn f32_at(bytes: &[u8], at: &mut usize) -> Result<f32, String> {
    let s = take(bytes, at, 4)?;
    Ok(f32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

/// Parse the cache. The footer count must equal the number of groups in the body, and every
/// rollout must carry one log-probability per sampled token. A cut-short file is refused.
pub fn decode(bytes: &[u8]) -> Result<(Vec<Group>, f32), String> {
    if bytes.len() < 9 {
        return Err("llm-grpo cache is too short".into());
    }
    let magic = &bytes[..9];
    if magic != MAGIC && magic != MAGIC_V2 {
        return Err("not an llm-grpo cache (bad magic)".into());
    }
    let v3 = magic == MAGIC;
    if bytes.len() < 9 + 12 {
        return Err("llm-grpo cache is too short".into());
    }
    let t0 = 9;
    let temperature = f32::from_bits(u32::from_le_bytes([
        bytes[t0],
        bytes[t0 + 1],
        bytes[t0 + 2],
        bytes[t0 + 3],
    ]));
    if !(temperature.is_finite() && temperature > 0.0) {
        return Err(format!(
            "cache sampling temperature {temperature} must be finite and > 0"
        ));
    }
    let body_end = bytes.len() - 8;
    let mut at = magic.len() + 4;
    let mut groups = Vec::new();
    while at < body_end {
        let plen = u32_at(bytes, &mut at)? as usize;
        if plen == 0 {
            return Err("group prompt_len must be at least 1".into());
        }
        if plen > (body_end.saturating_sub(at)) / 4 {
            return Err("prompt length runs past the footer".into());
        }
        let mut prompt = Vec::with_capacity(plen);
        for _ in 0..plen {
            prompt.push(u32_at(bytes, &mut at)?);
        }
        let rcount = u32_at(bytes, &mut at)? as usize;
        if rcount > (body_end.saturating_sub(at)) / 4 {
            return Err("rollout count runs past the footer".into());
        }
        let mut rollouts = Vec::with_capacity(rcount);
        for _ in 0..rcount {
            let gen_len = u32_at(bytes, &mut at)? as usize;
            if gen_len > (body_end.saturating_sub(at)) / 4 {
                return Err("rollout length runs past the footer".into());
            }
            let mut sampled = Vec::with_capacity(gen_len);
            for _ in 0..gen_len {
                sampled.push(u32_at(bytes, &mut at)?);
            }
            let mut logprobs = Vec::with_capacity(gen_len);
            for _ in 0..gen_len {
                logprobs.push(f32_at(bytes, &mut at)?);
            }
            let reward = f32_at(bytes, &mut at)?;
            if !reward.is_finite() {
                return Err("rollout reward is not finite".into());
            }
            let mut process_advantages = Vec::new();
            if v3 {
                let plen = u32_at(bytes, &mut at)? as usize;
                if plen != 0 && plen != gen_len {
                    return Err(format!(
                        "rollout has {plen} process advantages for {gen_len} tokens"
                    ));
                }
                if plen > (body_end.saturating_sub(at)) / 4 {
                    return Err("process advantage list runs past the footer".into());
                }
                for _ in 0..plen {
                    let a = f32_at(bytes, &mut at)?;
                    if !a.is_finite() {
                        return Err("rollout process advantage is not finite".into());
                    }
                    process_advantages.push(a);
                }
            }
            rollouts.push(Rollout {
                sampled,
                logprobs,
                reward,
                process_advantages,
            });
        }
        if at > body_end {
            return Err("cache group runs past the footer".into());
        }
        groups.push(Group { prompt, rollouts });
    }
    let footer = u64::from_le_bytes(
        bytes[body_end..]
            .try_into()
            .map_err(|_| "cache has no footer count".to_string())?,
    );
    if footer != groups.len() as u64 {
        return Err(format!(
            "cache footer says {footer} groups but the body has {}",
            groups.len()
        ));
    }
    Ok((groups, temperature))
}

/// Group-relative advantages. `GroupNorm` is the usual GRPO standardization; `Mean` is the
/// Dr. GRPO baseline. A group whose rewards all match gets all-zero advantages instead of NaN.
pub fn advantages(rewards: &[f32], kind: Advantage) -> Vec<f32> {
    let n = rewards.len();
    if n == 0 {
        return Vec::new();
    }
    let mean = rewards.iter().map(|&r| r as f64).sum::<f64>() / n as f64;
    if let Advantage::Mean = kind {
        return rewards.iter().map(|&r| (r as f64 - mean) as f32).collect();
    }
    let var = rewards
        .iter()
        .map(|&r| {
            let d = r as f64 - mean;
            d * d
        })
        .sum::<f64>()
        / n as f64;
    let sd = var.sqrt();
    if sd < 1e-6 {
        return vec![0.0; n];
    }
    rewards
        .iter()
        .map(|&r| ((r as f64 - mean) / sd) as f32)
        .collect()
}

fn logprob_of(row: &[f32], token: u32, temperature: f32) -> f32 {
    let inv = 1.0 / temperature;
    let mut max = f32::NEG_INFINITY;
    for &x in row {
        let v = x * inv;
        if v > max {
            max = v;
        }
    }
    let sum: f64 = row.iter().map(|&x| ((x * inv - max) as f64).exp()).sum();
    ((row[token as usize] * inv - max) as f64 - sum.ln()) as f32
}

/// Log-probability of one token under a single logits row at `temperature`.
pub fn token_logprob(row: &[f32], token: u32, temperature: f32) -> Result<f32, String> {
    if !(temperature.is_finite() && temperature > 0.0) {
        return Err(format!("temperature {temperature} must be finite and > 0"));
    }
    if token as usize >= row.len() {
        return Err(format!(
            "sampled token {token} is outside the vocabulary ({})",
            row.len()
        ));
    }
    Ok(logprob_of(row, token, temperature))
}

/// Log-probability of each sampled token under `logits`, at the sampling temperature.
/// `logits` is the forward output on `prompt + sampled`; the row that predicts sampled token `i`
/// is `prompt_len + i - 1`.
pub fn logprobs_from_logits(
    logits: &[Vec<f32>],
    prompt_len: usize,
    sampled: &[u32],
    temperature: f32,
) -> Result<Vec<f32>, String> {
    if prompt_len == 0 {
        return Err("prompt_len must be at least 1".into());
    }
    if !(temperature.is_finite() && temperature > 0.0) {
        return Err(format!("temperature {temperature} must be finite and > 0"));
    }
    let mut out = Vec::with_capacity(sampled.len());
    for (i, &token) in sampled.iter().enumerate() {
        let at = prompt_len + i - 1;
        let Some(row) = logits.get(at) else {
            return Err(format!(
                "logits have {} rows, need row {at} for sampled token {i}",
                logits.len()
            ));
        };
        if token as usize >= row.len() {
            return Err(format!(
                "sampled token {token} is outside the vocabulary ({})",
                row.len()
            ));
        }
        out.push(logprob_of(row, token, temperature));
    }
    Ok(out)
}

/// Weighted sums over one rollout's tokens, plus the gradient with respect to the logits.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RolloutStats {
    pub loss: f32,
    /// Weighted k3 KL sum.
    pub kl: f32,
    /// Weighted sum of `pi / pi_old` ratios.
    pub ratio: f32,
    pub tokens: usize,
}

/// Number of rollouts in `group` that carry at least one response token. Groups train with a
/// per-sample token mean, so this is the sample count that divides the group's losses.
pub fn nonempty_rollouts(group: &Group) -> usize {
    group
        .rollouts
        .iter()
        .filter(|r| !r.sampled.is_empty())
        .count()
}

/// Loss weight for one rollout: per-token mean inside the rollout, then equal weight per
/// non-empty rollout. Empty rollouts weigh zero instead of shifting the other denominators.
pub fn sample_weight(rollout: &Rollout, nonempty: usize) -> f32 {
    if rollout.sampled.is_empty() || nonempty == 0 {
        0.0
    } else {
        1.0 / (nonempty as f32 * rollout.sampled.len() as f32)
    }
}

/// Clipped policy-gradient loss + k3 KL for one rollout, and the gradient in `Model::backward`'s
/// logits layout. `weight` normally is `1 / (nonempty_rollouts * rollout_tokens)`, so every rollout
/// contributes equally to the group's loss and gradient regardless of its length, and within a
/// rollout the tokens average. Positions predicting the prompt stay zero.
///
/// `pg = -min(ratio * A, clamp(ratio) * A)` with `ratio = exp(cur - old)`;
/// `kl = exp(ref - cur) - (ref - cur) - 1` (Megatron-LM's k3 estimator).
pub fn rollout_loss_and_grad(
    logits: &[Vec<f32>],
    prompt_len: usize,
    rollout: &Rollout,
    reference: Option<&[f32]>,
    advantage: f32,
    cfg: &Config,
    weight: f32,
) -> Result<(RolloutStats, Vec<Vec<f32>>), String> {
    cfg.check()?;
    if !weight.is_finite() {
        return Err("loss weight is not finite".into());
    }
    if prompt_len == 0 {
        return Err("prompt_len must be at least 1".into());
    }
    if rollout.logprobs.len() != rollout.sampled.len() {
        return Err(format!(
            "rollout has {} sampled tokens but {} old log-probabilities",
            rollout.sampled.len(),
            rollout.logprobs.len()
        ));
    }
    if !rollout.process_advantages.is_empty()
        && rollout.process_advantages.len() != rollout.sampled.len()
    {
        return Err(format!(
            "rollout has {} process advantages for {} sampled tokens",
            rollout.process_advantages.len(),
            rollout.sampled.len()
        ));
    }
    if rollout.process_advantages.iter().any(|a| !a.is_finite()) {
        return Err("rollout process advantages contain a non-finite number".into());
    }
    if cfg.kl_beta > 0.0 {
        match reference {
            Some(r) if r.len() == rollout.sampled.len() => {}
            Some(r) => {
                return Err(format!(
                    "reference has {} log-probabilities for {} tokens",
                    r.len(),
                    rollout.sampled.len()
                ));
            }
            None => return Err("kl_beta > 0 requires reference log-probabilities".into()),
        }
    }
    let vocab = logits.first().map(Vec::len).unwrap_or(0);
    let mut dlogits = vec![vec![0f32; vocab]; logits.len()];
    if rollout.sampled.is_empty() {
        return Ok((
            RolloutStats {
                loss: 0.0,
                kl: 0.0,
                ratio: 0.0,
                tokens: 0,
            },
            dlogits,
        ));
    }
    let n = rollout.sampled.len();
    let mut loss = 0f64;
    let mut kl_sum = 0f64;
    let mut ratio_sum = 0f64;
    for i in 0..n {
        let at = prompt_len + i - 1;
        let Some(row) = logits.get(at) else {
            return Err(format!(
                "logits have {} rows, need row {at} for sampled token {i}",
                logits.len()
            ));
        };
        let token = rollout.sampled[i];
        if token as usize >= row.len() {
            return Err(format!(
                "sampled token {token} is outside the vocabulary ({})",
                row.len()
            ));
        }
        let cur = logprob_of(row, token, cfg.temperature);
        let old = rollout.logprobs[i];
        if !old.is_finite() {
            return Err(format!("old log-probability at token {i} is not finite"));
        }
        let ratio = (cur - old).clamp(-20.0, 20.0).exp();
        let clamped = ratio.clamp(1.0 - cfg.clip_low, 1.0 + cfg.clip_high);
        let a = advantage as f64 + rollout.process_advantages.get(i).copied().unwrap_or(0.0) as f64;
        let (surrogate, dcur_pg) = if a == 0.0 {
            (0.0, 0.0)
        } else {
            let plain = ratio as f64 * a;
            let clipped = clamped as f64 * a;
            if plain <= clipped {
                (plain, -(ratio as f64) * a)
            } else {
                (clipped, 0.0)
            }
        };
        let pg = -surrogate;
        let mut dcur = dcur_pg;
        let mut kl = 0f64;
        if cfg.kl_beta > 0.0 {
            let ref_lp = reference.expect("checked above")[i];
            if !ref_lp.is_finite() {
                return Err(format!(
                    "reference log-probability at token {i} is not finite"
                ));
            }
            let raw = (ref_lp - cur) as f64;
            let diff = raw.clamp(-20.0, 20.0);
            let term = diff.exp() - diff - 1.0;
            kl = term;
            // The clamped diff is constant in `cur` outside [-20, 20], so the clamped loss has no
            // gradient there; only the in-range branch differentiates the k3 term.
            if raw > -20.0 && raw < 20.0 {
                dcur += cfg.kl_beta as f64 * (1.0 - diff.exp());
            }
            kl_sum += weight as f64 * term;
        }
        loss += weight as f64 * (pg + cfg.kl_beta as f64 * kl);
        ratio_sum += weight as f64 * ratio as f64;
        if dcur != 0.0 {
            let inv = 1.0 / cfg.temperature as f64;
            let mut max = f32::NEG_INFINITY;
            for &x in row {
                let v = x * (1.0 / cfg.temperature);
                if v > max {
                    max = v;
                }
            }
            let sum: f64 = row
                .iter()
                .map(|&x| ((x * (1.0 / cfg.temperature) - max) as f64).exp())
                .sum();
            for (j, &x) in row.iter().enumerate() {
                let p = ((x * (1.0 / cfg.temperature) - max) as f64).exp() / sum;
                let delta = if j == token as usize { 1.0 } else { 0.0 };
                let g = weight as f64 * dcur * inv * (delta - p);
                dlogits[at][j] = g as f32;
            }
        }
    }
    Ok((
        RolloutStats {
            loss: loss as f32,
            kl: kl_sum as f32,
            ratio: ratio_sum as f32,
            tokens: n,
        },
        dlogits,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rollout() -> Rollout {
        Rollout {
            sampled: vec![11, 12],
            logprobs: vec![-0.3, -0.7],
            reward: 1.0,
            process_advantages: Vec::new(),
        }
    }

    fn group() -> Group {
        Group {
            prompt: vec![5, 6, 7],
            rollouts: vec![
                rollout(),
                Rollout {
                    sampled: vec![13],
                    logprobs: vec![-0.2],
                    reward: 0.0,
                    process_advantages: Vec::new(),
                },
            ],
        }
    }

    #[test]
    fn the_cache_round_trips_ids_logprobs_and_rewards_exactly() {
        let g = group();
        let bytes = encode(std::slice::from_ref(&g), 0.7);
        let (back, temperature) = decode(&bytes).expect("decode");
        assert_eq!(temperature.to_bits(), 0.7f32.to_bits());
        assert_eq!(back.len(), 1);
        assert_eq!(back[0], g);
        for (a, b) in back[0].rollouts[0]
            .logprobs
            .iter()
            .zip(g.rollouts[0].logprobs.iter())
        {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    #[test]
    fn a_cut_short_or_mismatched_cache_is_rejected() {
        let bytes = encode(&[group()], 1.0);
        assert!(decode(&bytes[..bytes.len() - 1]).is_err());
        let mut wrong = bytes;
        wrong[8] ^= 1;
        assert!(decode(&wrong).is_err());
        let mut bad = group();
        bad.rollouts[0].logprobs.pop();
        let bytes = encode(&[bad], 1.0);
        assert!(decode(&bytes).is_err());
    }

    #[test]
    fn process_advantages_shift_only_their_own_token_gradient() {
        let cfg = Config {
            kl_beta: 0.0,
            ..Config::default()
        };
        let logits = vec![vec![0.0f32, 0.0], vec![0.0f32, 0.0], vec![0.0f32, 0.0]];
        let p = Rollout {
            sampled: vec![0, 0],
            logprobs: vec![-std::f32::consts::LN_2, -std::f32::consts::LN_2],
            reward: 0.0,
            process_advantages: vec![1.0, 0.0],
        };
        let (st, g) = rollout_loss_and_grad(&logits, 1, &p, None, 0.0, &cfg, 1.0).expect("loss");
        // token 0 has advantage 1, token 1 has 0: loss = -1, gradient only on row 0.
        assert!((st.loss + 1.0).abs() < 1e-6, "loss {}", st.loss);
        assert!((g[0][0] + 0.5).abs() < 1e-6, "g {:?}", g[0]);
        assert!((g[0][1] - 0.5).abs() < 1e-6, "g {:?}", g[0]);
        assert!(g[1].iter().all(|x| *x == 0.0));
        assert!(g[2].iter().all(|x| *x == 0.0));
    }

    #[test]
    fn a_cache_round_trips_dense_process_advantages_and_accepts_v2() {
        let mut g = group();
        g.rollouts[0].process_advantages = vec![0.25, -0.5];
        let bytes = encode(std::slice::from_ref(&g), 1.0);
        assert_eq!(&bytes[..9], b"LLMGRPO3\n");
        let (back, _) = decode(&bytes).unwrap();
        assert_eq!(back[0], g);
        // A malformed list length is refused rather than truncated or ignored.
        let mut bad = g.clone();
        bad.rollouts[0].process_advantages.pop();
        assert!(decode(&encode(&[bad], 1.0)).is_err());
        // Legacy v2 caches decode with no process advantages.
        let old = g.rollouts[0].clone();
        let mut v2 = b"LLMGRPO2\n".to_vec();
        v2.extend_from_slice(&1.0f32.to_le_bytes());
        v2.extend_from_slice(&(1u32).to_le_bytes());
        v2.extend_from_slice(&7u32.to_le_bytes());
        v2.extend_from_slice(&(1u32).to_le_bytes());
        v2.extend_from_slice(&(old.sampled.len() as u32).to_le_bytes());
        for id in &old.sampled {
            v2.extend_from_slice(&id.to_le_bytes());
        }
        for lp in &old.logprobs {
            v2.extend_from_slice(&lp.to_le_bytes());
        }
        v2.extend_from_slice(&old.reward.to_le_bytes());
        v2.extend_from_slice(&(1u64).to_le_bytes());
        let (back, _) = decode(&v2).unwrap();
        assert_eq!(back.len(), 1);
        assert_eq!(back[0].prompt, vec![7]);
        assert_eq!(back[0].rollouts[0].sampled, old.sampled);
        assert!(back[0].rollouts[0].process_advantages.is_empty());
    }

    fn uniform_rollout(n: usize) -> Rollout {
        Rollout {
            sampled: vec![0; n],
            logprobs: vec![-std::f32::consts::LN_2; n],
            reward: 0.0,
            process_advantages: Vec::new(),
        }
    }

    fn grad_mass(dlogits: &[Vec<f32>]) -> f32 {
        dlogits
            .iter()
            .flat_map(|r| r.iter())
            .map(|x| x.abs())
            .sum::<f32>()
    }

    #[test]
    fn per_sample_mean_gives_every_rollout_equal_group_mass_regardless_of_length() {
        let cfg = Config {
            kl_beta: 0.0,
            ..Config::default()
        };
        // Zero logits at temperature 1 put ratio at 1 and p at 0.5, so every token carries the
        // same per-token signal; only the length weighting differs.
        let logits = vec![vec![0.0f32, 0.0]; 8];
        let short = uniform_rollout(1);
        let long = uniform_rollout(3);
        let g = Group {
            prompt: vec![5],
            rollouts: vec![short.clone(), long.clone()],
        };
        let nonempty = nonempty_rollouts(&g);
        assert_eq!(nonempty, 2);

        let (s_loss, s_grad) = rollout_loss_and_grad(
            &logits,
            1,
            &short,
            None,
            1.0,
            &cfg,
            sample_weight(&short, nonempty),
        )
        .expect("short rollout");
        let (l_loss, l_grad) = rollout_loss_and_grad(
            &logits,
            1,
            &long,
            None,
            1.0,
            &cfg,
            sample_weight(&long, nonempty),
        )
        .expect("long rollout");

        // Equal share of the group loss: half each, not 25/75 as a token-shared weight gives.
        let (s_loss, l_loss) = (s_loss.loss, l_loss.loss);
        assert!((s_loss - l_loss).abs() < 1e-6, "{s_loss} vs {l_loss}");
        assert!((s_loss + 0.5).abs() < 1e-6, "{s_loss}");
        // Equal total gradient magnitude per rollout.
        let (sm, lm) = (grad_mass(&s_grad), grad_mass(&l_grad));
        assert!((sm - lm).abs() < 1e-6, "{sm} vs {lm}");
    }

    #[test]
    fn equal_length_rollouts_keep_the_old_token_shared_denominator() {
        let cfg = Config {
            kl_beta: 0.0,
            ..Config::default()
        };
        let logits = vec![vec![0.0f32, 0.0]; 8];
        let a = uniform_rollout(2);
        let b = uniform_rollout(2);
        let g = Group {
            prompt: vec![5],
            rollouts: vec![a.clone(), b.clone()],
        };
        let nonempty = nonempty_rollouts(&g);
        let total: usize = g.rollouts.iter().map(|r| r.sampled.len()).sum();
        for r in [&a, &b] {
            let new = sample_weight(r, nonempty);
            let old = 1.0 / total as f32;
            assert!((new - old).abs() < 1e-7, "{new} vs {old}");
        }
        let (_, ga) =
            rollout_loss_and_grad(&logits, 1, &a, None, 1.0, &cfg, sample_weight(&a, nonempty))
                .expect("a");
        let (_, gb) =
            rollout_loss_and_grad(&logits, 1, &b, None, 1.0, &cfg, sample_weight(&b, nonempty))
                .expect("b");
        for (ra, rb) in ga.iter().zip(gb.iter()) {
            for (x, y) in ra.iter().zip(rb.iter()) {
                assert!((x - y).abs() < 1e-7);
            }
        }
    }

    #[test]
    fn an_empty_rollout_weighs_nothing_instead_of_shifting_the_mean() {
        let g = Group {
            prompt: vec![5],
            rollouts: vec![uniform_rollout(0), uniform_rollout(2), uniform_rollout(3)],
        };
        assert_eq!(nonempty_rollouts(&g), 2);
        assert_eq!(sample_weight(&g.rollouts[0], nonempty_rollouts(&g)), 0.0);
        let w = sample_weight(&g.rollouts[1], nonempty_rollouts(&g));
        assert!((w - 0.25).abs() < 1e-7, "{w}");
        let all_empty = Group {
            prompt: vec![5],
            rollouts: vec![uniform_rollout(0)],
        };
        assert_eq!(nonempty_rollouts(&all_empty), 0);
        assert_eq!(sample_weight(&all_empty.rollouts[0], 0), 0.0);
    }

    #[test]
    fn group_norm_has_zero_mean_and_unit_variance() {
        let a = advantages(&[1.0, 0.0, 0.0, 1.0], Advantage::GroupNorm);
        assert_eq!(a, vec![1.0, -1.0, -1.0, 1.0]);
        let b = advantages(&[2.0, 2.0, 2.0], Advantage::GroupNorm);
        assert_eq!(b, vec![0.0, 0.0, 0.0]);
        let c = advantages(&[2.0, 4.0], Advantage::Mean);
        assert_eq!(c, vec![-1.0, 1.0]);
    }

    #[test]
    fn logprobs_match_the_temperature_scaled_softmax() {
        let logits = vec![vec![0.0f32, 0.0], vec![0.0f32, 0.0], vec![0.0f32, 0.0]];
        let lp = logprobs_from_logits(&logits, 2, &[0], 1.0).expect("lp");
        assert!((lp[0] + std::f32::consts::LN_2).abs() < 1e-6);
        let cold = logprobs_from_logits(&logits, 2, &[0], 0.5).expect("lp");
        assert!((cold[0] + std::f32::consts::LN_2).abs() < 1e-6);
        let hot = logprobs_from_logits(&logits, 2, &[0], 2.0).expect("lp");
        assert!((hot[0] + std::f32::consts::LN_2).abs() < 1e-6);
        assert!(logprobs_from_logits(&logits, 2, &[2], 1.0).is_err());
    }

    fn tiny_case(advantage: f32, ref_lp: Option<f32>, cfg: Config) -> (f32, Vec<Vec<f32>>) {
        let logits = vec![vec![0.0f32, 0.0], vec![0.0f32, 0.0], vec![0.0f32, 0.0]];
        let p = Rollout {
            sampled: vec![0],
            logprobs: vec![-std::f32::consts::LN_2],
            reward: 0.0,
            process_advantages: Vec::new(),
        };
        let r = ref_lp.map(|v| vec![v]);
        let (st, g) = rollout_loss_and_grad(&logits, 2, &p, r.as_deref(), advantage, &cfg, 1.0)
            .expect("loss");
        (st.loss, g)
    }

    #[test]
    fn ratio_one_has_loss_minus_advantage_and_the_expected_logit_gradient() {
        let cfg = Config {
            kl_beta: 0.0,
            ..Config::default()
        };
        let (loss, g) = tiny_case(1.0, None, cfg);
        assert!((loss + 1.0).abs() < 1e-6, "loss {loss}");
        assert!(g[0].iter().all(|x| *x == 0.0));
        assert!((g[1][0] + 0.5).abs() < 1e-6, "g {:?}", g[1]);
        assert!((g[1][1] - 0.5).abs() < 1e-6, "g {:?}", g[1]);
        assert!(g[2].iter().all(|x| *x == 0.0));
    }

    #[test]
    fn clipping_above_and_below_stops_the_policy_gradient() {
        let cfg = Config {
            kl_beta: 0.0,
            ..Config::default()
        };
        let logits = vec![vec![0.0f32, 0.0], vec![0.0f32, 0.0], vec![0.0f32, 0.0]];
        let cur = -std::f32::consts::LN_2;
        // ratio = exp(cur - old) = exp(0.2), above the upper clip.
        let above = Rollout {
            sampled: vec![0],
            logprobs: vec![cur - 0.2],
            reward: 0.0,
            process_advantages: Vec::new(),
        };
        let (st, g) =
            rollout_loss_and_grad(&logits, 2, &above, None, 1.0, &cfg, 1.0).expect("loss");
        assert!((st.loss + 1.01).abs() < 1e-6, "loss {}", st.loss);
        assert!(g[1].iter().all(|x| *x == 0.0));
        let (st2, g2) =
            rollout_loss_and_grad(&logits, 2, &above, None, -1.0, &cfg, 1.0).expect("loss");
        assert!((st2.loss - 0.2f32.exp()).abs() < 1e-6, "loss {}", st2.loss);
        assert!(g2[1].iter().any(|x| *x != 0.0));

        // ratio = exp(-0.2), below the lower clip.
        let below = Rollout {
            sampled: vec![0],
            logprobs: vec![cur + 0.2],
            reward: 0.0,
            process_advantages: Vec::new(),
        };
        let (st3, g3) =
            rollout_loss_and_grad(&logits, 2, &below, None, 1.0, &cfg, 1.0).expect("loss");
        assert!(
            (st3.loss + (-0.2f32).exp()).abs() < 1e-6,
            "loss {}",
            st3.loss
        );
        assert!(g3[1].iter().any(|x| *x != 0.0));
        let (st4, g4) =
            rollout_loss_and_grad(&logits, 2, &below, None, -1.0, &cfg, 1.0).expect("loss");
        assert!((st4.loss - 0.99).abs() < 1e-6, "loss {}", st4.loss);
        assert!(g4[1].iter().all(|x| *x == 0.0));
    }

    #[test]
    fn kl_k3_loss_and_gradient_match_the_formula() {
        let cfg = Config {
            kl_beta: 0.001,
            ..Config::default()
        };
        let cur = -std::f32::consts::LN_2;
        let ref_lp = cur + 0.1;
        let (loss, g) = tiny_case(0.0, Some(ref_lp), cfg);
        let want = 0.001 * (0.1f32.exp() - 0.1 - 1.0);
        assert!((loss - want).abs() < 1e-6, "loss {loss} want {want}");
        let d = 0.001 * (1.0 - 0.1f32.exp());
        assert!((g[1][0] - d * 0.5).abs() < 1e-7, "g {:?}", g[1]);
        assert!((g[1][1] + d * 0.5).abs() < 1e-7, "g {:?}", g[1]);
    }

    #[test]
    fn the_gradient_matches_finite_differences_for_a_non_trivial_step() {
        let cfg = Config {
            kl_beta: 0.002,
            ..Config::default()
        };
        let base = vec![
            vec![0.3f32, -0.2, 0.5],
            vec![-0.4f32, 0.1, 0.2],
            vec![0.0f32, 0.0, 0.0],
        ];
        let p = Rollout {
            sampled: vec![1],
            logprobs: vec![-1.0],
            reward: 0.0,
            process_advantages: Vec::new(),
        };
        let ref_lp = [-1.2f32];
        let (_, want) =
            rollout_loss_and_grad(&base, 2, &p, Some(&ref_lp), 0.7, &cfg, 0.25).expect("grad");
        let eps = 1e-3f32;
        for row in 0..base.len() {
            for col in 0..base[row].len() {
                let mut plus = base.clone();
                let mut minus = base.clone();
                plus[row][col] += eps;
                minus[row][col] -= eps;
                let lp = rollout_loss_and_grad(&plus, 2, &p, Some(&ref_lp), 0.7, &cfg, 0.25)
                    .expect("plus")
                    .0
                    .loss;
                let lm = rollout_loss_and_grad(&minus, 2, &p, Some(&ref_lp), 0.7, &cfg, 0.25)
                    .expect("minus")
                    .0
                    .loss;
                let num = (lp - lm) / (2.0 * eps);
                assert!(
                    (num - want[row][col]).abs() < 2e-3,
                    "row {row} col {col}: num {num} want {}",
                    want[row][col]
                );
            }
        }
    }
}

#[cfg(test)]
mod prompt_zero_tests {
    use super::*;

    #[test]
    fn a_zero_prompt_is_refused_not_underflowed() {
        let cfg = Config {
            kl_beta: 0.0,
            ..Config::default()
        };
        let rollout = Rollout {
            sampled: vec![1],
            logprobs: vec![-0.1],
            reward: 1.0,
            process_advantages: Vec::new(),
        };
        let logits = vec![vec![0.1f32; 8]; 2];
        let err = rollout_loss_and_grad(&logits, 0, &rollout, None, 1.0, &cfg, 1.0).unwrap_err();
        assert!(err.contains("prompt_len must be at least 1"), "err: {err}");
        let bytes = encode(
            &[Group {
                prompt: vec![7],
                rollouts: vec![rollout],
            }],
            1.0,
        );
        let mut bad = bytes.clone();
        bad[13..17].copy_from_slice(&0u32.to_le_bytes());
        let derr = decode(&bad).unwrap_err();
        assert!(derr.contains("prompt_len"), "decode err: {derr}");
    }
}

#[cfg(test)]
mod cache_temperature_tests {
    use super::*;

    #[test]
    fn a_cache_with_an_invalid_temperature_is_refused() {
        let g = Group {
            prompt: vec![1],
            rollouts: vec![Rollout {
                sampled: vec![2],
                logprobs: vec![-0.1],
                reward: 1.0,
                process_advantages: Vec::new(),
            }],
        };
        for bad in [0.0f32, -1.0, f32::NAN, f32::INFINITY] {
            let bytes = encode(std::slice::from_ref(&g), bad);
            let err = decode(&bytes).unwrap_err();
            assert!(err.contains("temperature"), "bad={bad} err={err}");
        }
        let bytes = encode(&[g], 0.7);
        let (_, t) = decode(&bytes).unwrap();
        assert_eq!(t.to_bits(), 0.7f32.to_bits());
    }
}

#[cfg(test)]
mod kl_clamp_tests {
    use super::*;

    #[test]
    fn the_kl_gradient_is_zero_where_the_diff_is_clamped() {
        let cfg = Config {
            kl_beta: 0.001,
            ..Config::default()
        };
        let rollout = Rollout {
            sampled: vec![2],
            logprobs: vec![-(4.0f32).ln()],
            reward: 1.0,
            process_advantages: Vec::new(),
        };
        let logits = vec![vec![0.0f32; 4]; 2];
        let reference = [-30.0f32 - (4.0f32).ln()]; // ref - cur = -30, clamped to -20
        let (stats, d) =
            rollout_loss_and_grad(&logits, 1, &rollout, Some(&reference), 0.0, &cfg, 1.0).unwrap();
        assert!(stats.kl > 18.0, "kl {}", stats.kl);
        for row in &d {
            assert!(
                row.iter().all(|v| v.abs() < 1e-12),
                "clamped row has gradient: {row:?}"
            );
        }
        let inside = [reference[0] + 20.0]; // ref - cur = -10, in range
        let (_, d2) =
            rollout_loss_and_grad(&logits, 1, &rollout, Some(&inside), 0.0, &cfg, 1.0).unwrap();
        assert!(
            d2[0].iter().any(|v| v.abs() > 1e-9),
            "in-range gradient is zero"
        );
    }
}
