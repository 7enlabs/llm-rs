//! Offline DPO (Direct Preference Optimization): cache format and loss gradients.
//!
//! The cache stores a preference pair and the reference model's log-probabilities of
//! the chosen and rejected completions, so training only loads the student model.
//!
//! File layout (little endian), one `cache` file:
//!
//! ```text
//! MAGIC           8 bytes "LLMDPO1\n"
//! per pair:
//!   u32 prompt_len,  then prompt_len x u32 ids
//!   u32 chosen_len,  then chosen_len x u32 ids
//!   u32 rejected_len, then rejected_len x u32 ids
//!   f32 ref_chosen_logp, f32 ref_rejected_logp
//! footer: u64 pair count   (written last; a cut-short write fails the check)
//! ```

pub const MAGIC: &[u8; 8] = b"LLMDPO1\n";

/// One preference pair with the frozen reference log-probabilities.
#[derive(Debug, Clone, PartialEq)]
pub struct Pair {
    pub prompt: Vec<u32>,
    pub chosen: Vec<u32>,
    pub rejected: Vec<u32>,
    pub ref_chosen_logp: f32,
    pub ref_rejected_logp: f32,
}

/// Serialise preference pairs to the binary layout described in the module docs.
pub fn encode(pairs: &[Pair]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(MAGIC);
    for p in pairs {
        for part in [&p.prompt, &p.chosen, &p.rejected] {
            out.extend_from_slice(&(part.len() as u32).to_le_bytes());
            for id in part {
                out.extend_from_slice(&id.to_le_bytes());
            }
        }
        out.extend_from_slice(&p.ref_chosen_logp.to_le_bytes());
        out.extend_from_slice(&p.ref_rejected_logp.to_le_bytes());
    }
    out.extend_from_slice(&(pairs.len() as u64).to_le_bytes());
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

fn vec_at(bytes: &[u8], at: &mut usize) -> Result<Vec<u32>, String> {
    let n = u32_at(bytes, at)? as usize;
    let mut v = Vec::with_capacity(n);
    for _ in 0..n {
        v.push(u32_at(bytes, at)?);
    }
    Ok(v)
}

/// Parse the cache. A footer count that does not match the body is refused.
pub fn decode(bytes: &[u8]) -> Result<Vec<Pair>, String> {
    if bytes.len() < MAGIC.len() + 8 || &bytes[..MAGIC.len()] != MAGIC {
        return Err("not an llm-dpo cache (bad magic)".into());
    }
    let body_end = bytes.len() - 8;
    let mut at = MAGIC.len();
    let mut pairs = Vec::new();
    while at < body_end {
        let prompt = vec_at(bytes, &mut at)?;
        let chosen = vec_at(bytes, &mut at)?;
        let rejected = vec_at(bytes, &mut at)?;
        let ref_chosen_logp = f32_at(bytes, &mut at)?;
        let ref_rejected_logp = f32_at(bytes, &mut at)?;
        if !ref_chosen_logp.is_finite() || !ref_rejected_logp.is_finite() {
            return Err("cache contains a non-finite reference log-probability".into());
        }
        if at > body_end {
            return Err("cache record runs past the footer".into());
        }
        pairs.push(Pair {
            prompt,
            chosen,
            rejected,
            ref_chosen_logp,
            ref_rejected_logp,
        });
    }
    let mut foot = body_end;
    let mut count_bytes = [0u8; 8];
    count_bytes.copy_from_slice(take(bytes, &mut foot, 8)?);
    let count = u64::from_le_bytes(count_bytes);
    if count != pairs.len() as u64 {
        return Err(format!(
            "cache footer says {count} records, body holds {}",
            pairs.len()
        ));
    }
    Ok(pairs)
}

fn log_softmax(row: &[f32], temperature: f32, target: usize) -> Result<f32, String> {
    if temperature <= 0.0 || !temperature.is_finite() {
        return Err(format!("temperature {temperature} must be finite and > 0"));
    }
    if row.is_empty() || target >= row.len() {
        return Err(format!(
            "token id {target} is outside the vocabulary ({})",
            row.len()
        ));
    }
    let max = row
        .iter()
        .map(|x| *x / temperature)
        .fold(f32::NEG_INFINITY, f32::max);
    let z: f64 = row
        .iter()
        .map(|x| ((*x / temperature - max) as f64).exp())
        .sum();
    Ok(row[target] / temperature - max - z.ln() as f32)
}

/// Sum of log-probabilities of `completion` tokens after `prompt_len` prompt tokens.
pub fn sequence_logprob(
    logits: &[Vec<f32>],
    prompt_len: usize,
    completion: &[u32],
    temperature: f32,
) -> Result<f32, String> {
    if completion.is_empty() || prompt_len == 0 {
        return Err("sequence needs a prompt and a non-empty completion".into());
    }
    let mut total = 0.0f32;
    for (i, token) in completion.iter().enumerate() {
        let at = prompt_len + i - 1;
        if at >= logits.len() {
            return Err(format!(
                "completion position {} runs past {} logit rows",
                i,
                logits.len()
            ));
        }
        total += log_softmax(&logits[at], temperature, *token as usize)?;
    }
    Ok(total)
}

/// Gradient of `weight * logprob(completion)` with respect to every logit row.
/// Prompt positions stay zero.
pub fn logprob_grad(
    logits: &[Vec<f32>],
    prompt_len: usize,
    completion: &[u32],
    weight: f32,
    temperature: f32,
) -> Result<Vec<Vec<f32>>, String> {
    if temperature <= 0.0 || !temperature.is_finite() {
        return Err(format!("temperature {temperature} must be finite and > 0"));
    }
    let vocab = logits.first().map(|r| r.len()).unwrap_or(0);
    let mut out = vec![vec![0.0f32; vocab]; logits.len()];
    if completion.is_empty() || prompt_len == 0 {
        return Ok(out);
    }
    for (i, token) in completion.iter().enumerate() {
        let at = prompt_len + i - 1;
        if at >= logits.len() {
            return Err(format!(
                "completion position {} runs past {} logit rows",
                i,
                logits.len()
            ));
        }
        let row = &logits[at];
        let target = *token as usize;
        if target >= row.len() {
            return Err(format!(
                "token id {target} is outside the vocabulary ({})",
                row.len()
            ));
        }
        let max = row
            .iter()
            .map(|x| *x / temperature)
            .fold(f32::NEG_INFINITY, f32::max);
        let z: f64 = row
            .iter()
            .map(|x| ((*x / temperature - max) as f64).exp())
            .sum();
        for (v, slot) in out[at].iter_mut().enumerate() {
            let p = ((row[v] / temperature - max) as f64).exp() / z;
            *slot = (weight / temperature) * ((if v == target { 1.0 } else { 0.0 }) - p as f32);
        }
    }
    Ok(out)
}

/// DPO loss and the weights to multiply the chosen/rejected log-probability gradients.
///
/// `loss = -ln sigmoid(beta * ((logp_pi_c - logp_pi_r) - (logp_ref_c - logp_ref_r)))`.
pub fn dpo_weights(
    policy_chosen: f32,
    policy_rejected: f32,
    ref_chosen: f32,
    ref_rejected: f32,
    beta: f32,
) -> (f32, f32, f32) {
    let z = beta * ((policy_chosen - policy_rejected) - (ref_chosen - ref_rejected));
    let (sig_neg, loss) = if z >= 0.0 {
        let e = (-z).exp();
        let s = e / (1.0 + e);
        (s, (-z).exp().ln_1p())
    } else {
        let s = 1.0 / (1.0 + z.exp());
        (s, (-z) + (-z).exp().ln_1p())
    };
    (loss, -beta * sig_neg, beta * sig_neg)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pair() -> Pair {
        Pair {
            prompt: vec![1, 2],
            chosen: vec![3, 4],
            rejected: vec![5, 6],
            ref_chosen_logp: -0.4,
            ref_rejected_logp: -1.2,
        }
    }

    #[test]
    fn cache_round_trips() {
        let p = pair();
        let bytes = encode(std::slice::from_ref(&p));
        assert_eq!(decode(&bytes).unwrap(), vec![p]);
        assert!(decode(&bytes[..bytes.len() - 1]).is_err());
        assert!(decode(b"not-a-cache").is_err());
    }

    #[test]
    fn sequence_logprob_and_grad_match_finite_difference() {
        let logits = vec![
            vec![0.0f32, 1.0, -1.0],
            vec![0.2f32, -0.3, 0.8],
            vec![-0.5f32, 0.4, 0.1],
        ];
        let lp = sequence_logprob(&logits, 1, &[1, 2], 1.0).unwrap();
        let grad = logprob_grad(&logits, 1, &[1, 2], 1.0, 1.0).unwrap();
        let eps = 1e-3f32;
        let mut plus = logits.clone();
        plus[0][1] += eps;
        let mut minus = logits.clone();
        minus[0][1] -= eps;
        let num = (sequence_logprob(&plus, 1, &[1, 2], 1.0).unwrap()
            - sequence_logprob(&minus, 1, &[1, 2], 1.0).unwrap())
            / (2.0 * eps);
        assert!(
            (num - grad[0][1]).abs() < 2e-3,
            "num={num} grad={}",
            grad[0][1]
        );
        assert_eq!(
            grad[2].iter().map(|x| x.abs()).sum::<f32>(),
            0.0,
            "unused rows have no gradient"
        );
        assert!(lp < 0.0);
    }

    #[test]
    fn dpo_weights_give_zero_gradient_at_the_reference() {
        let (loss, gc, gr) = dpo_weights(-0.4, -1.2, -0.4, -1.2, 0.1);
        assert!((loss - std::f32::consts::LN_2).abs() < 1e-5);
        assert!((gc + gr).abs() < 1e-6);
        let (loss, gc, gr) = dpo_weights(-0.2, -1.2, -0.4, -1.2, 0.1);
        assert!(loss < std::f32::consts::LN_2);
        assert!(gc < 0.0 && gr > 0.0);
    }
}
