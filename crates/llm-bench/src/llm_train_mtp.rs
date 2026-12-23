//! Dense training call with or without the MTP auxiliary head (issue #352).

use llm_core::train::mtp::{run_mtp, MtpHead};
use llm_core::train::{run, Layer, Model, Optim, RunReport, TrainConfig};

/// `--mtp 0` is the plain run; otherwise a local aux head is trained and dropped before save.
pub fn train_dense(
    model: &mut Model<Layer>,
    batches: &[(Vec<usize>, Vec<usize>, Vec<bool>)],
    cfg: &TrainConfig,
    parsed: &super::Args,
) -> RunReport {
    if parsed.mtp > 0 && cfg.optim == Optim::Muon {
        super::die("--optim muon cannot be combined with --mtp; MTP runner uses AdamW");
    }
    if parsed.mtp == 0 {
        return run(model, batches, cfg);
    }
    let mut head = MtpHead::new(model.vocab, model.d, parsed.mtp_weight, cfg.lr);
    let (report, aux) = run_mtp(model, batches, cfg, &mut head, parsed.mtp);
    if let (Some(first), Some(last)) = (aux.first(), aux.last()) {
        println!(
            "mtp: aux loss {first:.4} -> {last:.4} (offset {}, weight {})",
            parsed.mtp, parsed.mtp_weight
        );
    }
    report
}

/// Index of the largest value (token id).
pub fn argmax(v: &[f32]) -> u32 {
    let mut best = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, x) in v.iter().enumerate() {
        if *x > best_v {
            best_v = *x;
            best = i;
        }
    }
    best as u32
}
