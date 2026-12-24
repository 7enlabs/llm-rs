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

/// `--optim` for the parser: `adamw` or `muon`, and anything else is a refusal rather than a default.
pub fn set_optim(a: &mut super::Args, value: &str) {
    a.cfg.optim =
        Optim::parse(value).unwrap_or_else(|| super::die("--optim must be adamw or muon"));
}

/// Refuse the Muon combinations that would otherwise print an AdamW loss under a Muon label.
pub fn refuse_muon(a: &super::Args) {
    if a.cfg.optim != Optim::Muon {
        return;
    }
    if a.mla {
        super::die("--optim muon is not supported with --mla yet");
    }
    if a.cfg.moments_4bit {
        super::die("--optim muon cannot use --moments4 yet; matrix momentum uses f32");
    }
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
