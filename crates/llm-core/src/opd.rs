//! Offline on-policy distillation (OPD): the cache format and the top-k KL loss.
//!
//! Issue #324. A full online OPD loop regenerates teacher logits at every student step, which a
//! CPU box cannot afford. The offline form caches one teacher rollout per prompt, with the
//! teacher's top-k log-probabilities at each sampled step, and trains the student on that cache.
//!
//! File layout (little endian), one `cache` file:
//!
//! ```text
//! MAGIC           8 bytes "LLMOPD1\n"
//! per record:
//!   u32 prompt_len, then prompt_len x u32 ids
//!   u32 gen_len,    then gen_len x u32 sampled ids
//!   per sampled step: u16 k, then k x (u32 id, f32 logprob)
//! footer: u64 record count   (written last; a file a killed run left behind fails the check)
//! ```

pub const MAGIC: &[u8; 8] = b"LLMOPD1\n";

/// One prompt's teacher rollout: the prompt, the tokens the teacher drew, and its top-k
/// log-probabilities at every step that predicted them.
#[derive(Debug, Clone, PartialEq)]
pub struct Record {
    pub prompt: Vec<u32>,
    pub sampled: Vec<u32>,
    /// One entry per sampled token, each the step's top-k `(token id, log probability)` pairs.
    pub topk: Vec<Vec<(u32, f32)>>,
}

/// Serialise records to the binary layout described in the module docs.
pub fn encode(records: &[Record]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(MAGIC);
    for r in records {
        out.extend_from_slice(&(r.prompt.len() as u32).to_le_bytes());
        for id in &r.prompt {
            out.extend_from_slice(&id.to_le_bytes());
        }
        out.extend_from_slice(&(r.sampled.len() as u32).to_le_bytes());
        for id in &r.sampled {
            out.extend_from_slice(&id.to_le_bytes());
        }
        for step in &r.topk {
            out.extend_from_slice(&(step.len() as u16).to_le_bytes());
            for (id, lp) in step {
                out.extend_from_slice(&id.to_le_bytes());
                out.extend_from_slice(&lp.to_le_bytes());
            }
        }
    }
    out.extend_from_slice(&(records.len() as u64).to_le_bytes());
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

fn u16_at(bytes: &[u8], at: &mut usize) -> Result<u16, String> {
    let s = take(bytes, at, 2)?;
    Ok(u16::from_le_bytes([s[0], s[1]]))
}

fn f32_at(bytes: &[u8], at: &mut usize) -> Result<f32, String> {
    let s = take(bytes, at, 4)?;
    Ok(f32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

/// Parse the cache. The footer count has to equal the number of records read from the body, so a
/// file whose write was cut short is refused instead of being read as a shorter cache.
pub fn decode(bytes: &[u8]) -> Result<Vec<Record>, String> {
    if bytes.len() < MAGIC.len() + 8 || &bytes[..MAGIC.len()] != MAGIC {
        return Err("not an llm-opd cache (bad magic)".into());
    }
    let body_end = bytes.len() - 8;
    let mut at = MAGIC.len();
    let mut records = Vec::new();
    while at < body_end {
        let plen = u32_at(bytes, &mut at)? as usize;
        let mut prompt = Vec::with_capacity(plen);
        for _ in 0..plen {
            prompt.push(u32_at(bytes, &mut at)?);
        }
        let glen = u32_at(bytes, &mut at)? as usize;
        let mut sampled = Vec::with_capacity(glen);
        for _ in 0..glen {
            sampled.push(u32_at(bytes, &mut at)?);
        }
        let mut topk = Vec::with_capacity(glen);
        for _ in 0..glen {
            let k = u16_at(bytes, &mut at)? as usize;
            let mut step = Vec::with_capacity(k);
            for _ in 0..k {
                let id = u32_at(bytes, &mut at)?;
                let lp = f32_at(bytes, &mut at)?;
                step.push((id, lp));
            }
            topk.push(step);
        }
        if at > body_end {
            return Err("cache record runs past the footer".into());
        }
        records.push(Record {
            prompt,
            sampled,
            topk,
        });
    }
    let mut foot = body_end;
    let mut count_bytes = [0u8; 8];
    count_bytes.copy_from_slice(take(bytes, &mut foot, 8)?);
    let count = u64::from_le_bytes(count_bytes);
    if count != records.len() as u64 {
        return Err(format!(
            "cache footer says {count} records, body holds {}",
            records.len()
        ));
    }
    Ok(records)
}

/// The mean KL and its gradient with respect to the student logits, or why this cache cannot be
/// scored against this student.
pub type KlGrad = Result<(f32, Vec<Vec<f32>>), String>;

/// Mean KL from the teacher's top-k distribution (renormalised over the k) to the student's
/// distribution renormalised over the same k tokens, and the gradient of that mean with respect
/// to the student logits, in the layout `Model::backward` takes.
///
/// Positions that predict the prompt are left at zero, which is the mask the issue asks for: only
/// the sampled tokens carry a gradient. `Err` when a teacher token id falls outside the student's
/// vocabulary, instead of indexing out of bounds.
pub fn kl_loss_and_grad(logits: &[Vec<f32>], rec: &Record) -> KlGrad {
    let vocab = logits.first().map(|r| r.len()).unwrap_or(0);
    let mut dlogits = vec![vec![0f32; vocab]; logits.len()];
    let p_len = rec.prompt.len();
    let n = rec.topk.len();
    if n == 0 || p_len == 0 {
        return Ok((0.0, dlogits));
    }
    let mut total = 0f32;
    for (i, tk) in rec.topk.iter().enumerate() {
        let at = p_len + i - 1;
        if at >= logits.len() || tk.is_empty() {
            continue;
        }
        let row = &logits[at];
        if let Some((id, _)) = tk.iter().find(|(id, _)| *id as usize >= row.len()) {
            return Err(format!(
                "teacher token id {id} is outside the student vocabulary ({})",
                row.len()
            ));
        }
        // Teacher q over the top-k ids, renormalised in log space from its log-probabilities.
        let tmax = tk
            .iter()
            .map(|(_, lp)| *lp)
            .fold(f32::NEG_INFINITY, f32::max);
        let tz: f64 = tk.iter().map(|(_, lp)| ((*lp - tmax) as f64).exp()).sum();
        let q: Vec<f64> = tk
            .iter()
            .map(|(_, lp)| ((*lp - tmax) as f64).exp() / tz)
            .collect();
        let lnq: Vec<f64> = tk
            .iter()
            .map(|(_, lp)| (*lp - tmax) as f64 - tz.ln())
            .collect();
        // Student p over the same ids.
        let smax = tk
            .iter()
            .map(|(id, _)| row[*id as usize])
            .fold(f32::NEG_INFINITY, f32::max);
        let sz: f64 = tk
            .iter()
            .map(|(id, _)| ((row[*id as usize] - smax) as f64).exp())
            .sum();
        let mut kl = 0f64;
        for (j, (id, _)) in tk.iter().enumerate() {
            let pi = ((row[*id as usize] - smax) as f64).exp() / sz;
            let lnp = (row[*id as usize] - smax) as f64 - sz.ln();
            kl += q[j] * (lnq[j] - lnp);
            let g = ((pi - q[j]) / n as f64) as f32;
            dlogits[at][*id as usize] += g;
        }
        total += kl as f32;
    }
    Ok((total / n as f32, dlogits))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record() -> Record {
        Record {
            prompt: vec![5, 6, 7],
            sampled: vec![11, 12],
            topk: vec![
                vec![(11u32, -0.3f32), (40, -0.7), (9, -2.5)],
                vec![(12, -0.1), (8, -1.2), (33, -3.0)],
            ],
        }
    }

    #[test]
    fn the_cache_round_trips_ids_and_logprobs_exactly() {
        let r = record();
        let bytes = encode(std::slice::from_ref(&r));
        let back = decode(&bytes).expect("decode");
        assert_eq!(back.len(), 1);
        assert_eq!(back[0], r);
        // f32 log-probs come back bit-for-bit, not merely close.
        for (a, b) in back[0].topk.iter().flatten().zip(r.topk.iter().flatten()) {
            assert_eq!(a.1.to_bits(), b.1.to_bits());
        }
    }

    #[test]
    fn a_file_cut_short_is_refused_and_not_read_as_a_shorter_cache() {
        let bytes = encode(&[record()]);
        let short = &bytes[..bytes.len() - 3];
        assert!(decode(short).is_err(), "a truncated cache decoded");
    }

    #[test]
    fn the_footer_count_must_match_the_body() {
        let mut bytes = encode(&[record()]);
        let at = bytes.len() - 8;
        bytes[at] = bytes[at].wrapping_add(1);
        let err = decode(&bytes).unwrap_err();
        assert!(err.contains("footer"), "unexpected error: {err}");
    }

    #[test]
    fn a_student_that_equals_the_teacher_has_zero_kl_and_zero_gradient() {
        // Build logits that reproduce the teacher's top-k exactly: the q gives the log-probs, so
        // taking them as logits makes the student's renormalised distribution equal q.
        let rec = record();
        let mut logits = vec![vec![-100f32; 64]; rec.prompt.len() + rec.sampled.len()];
        for (i, tk) in rec.topk.iter().enumerate() {
            let at = rec.prompt.len() + i - 1;
            for (id, lp) in tk {
                logits[at][*id as usize] = *lp;
            }
        }
        let (kl, dlogits) = kl_loss_and_grad(&logits, &rec).expect("kl");
        assert!(kl.abs() < 1e-5, "kl {kl}");
        let max_g = dlogits.iter().flatten().fold(0f32, |m, v| m.max(v.abs()));
        assert!(max_g < 1e-4, "gradient should vanish, max {max_g}");
    }

    #[test]
    fn a_teacher_token_outside_the_student_vocabulary_is_an_error() {
        let rec = Record {
            prompt: vec![5, 6, 7],
            sampled: vec![11],
            topk: vec![vec![(11u32, -0.3f32), (999, -0.7)]],
        };
        let logits = vec![vec![0.1f32; 64]; rec.prompt.len() + rec.sampled.len()];
        let err = kl_loss_and_grad(&logits, &rec).unwrap_err();
        assert!(err.contains("outside the student vocabulary"), "err: {err}");
    }

    #[test]
    fn prompt_positions_carry_no_gradient() {
        let rec = record();
        let logits = vec![vec![0.1f32; 64]; rec.prompt.len() + rec.sampled.len()];
        let (_kl, dlogits) = kl_loss_and_grad(&logits, &rec).expect("kl");
        // Row p-1 predicts the first sampled token, so the prompt rows are 0..p-1 (exclusive).
        let masked = rec.prompt.len().saturating_sub(1);
        for (pos, row) in dlogits.iter().enumerate().take(masked) {
            assert!(
                row.iter().all(|v| *v == 0.0),
                "prompt row {pos} has a gradient"
            );
        }
    }
}
