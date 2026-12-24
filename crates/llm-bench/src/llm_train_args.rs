//! Argument parsing for `llm-train`, kept out of the binary so `parse_args` stays under the
//! function-length limit and the binary under the file-length limit.

use llm_core::train::TrainConfig;

use super::{die, number};

pub(crate) struct Args {
    pub(crate) layers: Option<usize>,
    pub(crate) cfg: TrainConfig,
    pub(crate) tokens: Option<Vec<usize>>,
    pub(crate) eval: bool,
    /// When set, attach MLP adapters of this rank and train only them.
    pub(crate) lora: Option<usize>,
    /// Where to write. With `--lora` it holds the adapter; without, the trained weights (step 4 of #99).
    pub(crate) save: Option<String>,
    /// An adapter to attach before training instead of building fresh ones.
    pub(crate) load: Option<String>,
    /// Read the checkpoint as a Mixture-of-Latent-Attention file, which the plain loader cannot represent.
    pub(crate) mla: bool,
    /// Write the file even though `--layers` kept only part of the stack. Without this the save is refused, because
    /// the result loads as a different model (#286).
    pub(crate) save_partial: bool,
    /// Write the saved tensors as Q4_K instead of f32, so the file is about a quarter the size.
    pub(crate) quant_q4k: bool,
    pub(crate) merge: Option<String>,
    /// Train on the ids of this shard instead of the default sequence. The corpus decides what the adapter
    /// learns; a fixed eight-token sequence decides almost nothing.
    pub(crate) shard: Option<String>,
    /// How many ids of the shard to use, from the start.
    pub(crate) limit: usize,
    /// A shard the run never trains on. Perplexity on it is the only number here that says whether the
    /// adapter generalises instead of memorising the training text.
    pub(crate) eval_shard: Option<String>,
    /// How many ids of the eval shard to use.
    pub(crate) eval_limit: usize,
    /// Seed for the adapter's initial weights. Two runs with the same seed get the same start, which is
    /// what makes a repeat a repeat instead of a second sample from the same start.
    pub(crate) seed: u64,
    /// A report instead of a run (issue #325): only `off-support` is accepted.
    pub(crate) report: Option<String>,
    /// MTP aux head: token offset (0 off) and loss weight (issue #352).
    pub(crate) mtp: usize,
    pub(crate) mtp_weight: f32,
}

/// Refuse a `--save` name that does not match what the run writes.
///
/// The two are not interchangeable: one is an f32 gguf, the other an adapter blob. Checking at parse
/// time catches the mistake before a run spends minutes training into a file nobody can load.
fn check_save_name(save: &str, lora: bool) {
    if save.ends_with(".gguf") && lora {
        die("--lora writes an adapter, not a gguf; give --save a name without .gguf");
    }
    if !save.ends_with(".gguf") && !lora {
        die("--save without --lora writes a gguf model; name it *.gguf");
    }
}

/// Flag parsing, kept out of `main` so the run itself stays readable.
/// The defaults `llm-train` uses when a flag is absent.
fn default_args() -> Args {
    Args {
        layers: Some(2),
        cfg: TrainConfig {
            epochs: 4,
            // 3e-3 was the old default and it diverged on the dense full-parameter
            // path: the 28-layer sweep in issue #283 lost 17.3162, while 3e-4 lost
            // 7.3587 and 1e-5 lost 6.2899. 3e-4 is the largest step measured that
            // did not blow up, so it is the default. Pass --lr for anything else.
            lr: 3e-4,
            ..TrainConfig::default()
        },
        tokens: None,
        eval: false,
        lora: None,
        save: None,
        load: None,
        mla: false,
        save_partial: false,
        quant_q4k: false,
        merge: None,
        shard: None,
        limit: 400,
        eval_shard: None,
        eval_limit: 200,
        seed: 7,
        report: None,
        mtp: 0,
        mtp_weight: 0.1,
    }
}

pub(crate) fn parse_args(argv: &[String]) -> Args {
    let mut a = default_args();

    let mut i = 2;
    while i < argv.len() {
        match argv[i].as_str() {
            "--layers" => {
                i += 1;
                a.layers = argv.get(i).and_then(|v| v.parse().ok());
            }
            "--epochs" => a.cfg.epochs = number(argv, &mut i).unwrap_or(a.cfg.epochs),
            "--lr" => a.cfg.lr = number(argv, &mut i).unwrap_or(a.cfg.lr),
            // `TrainConfig` has carried a warmup and a decay floor since `train::optim::lr_at` landed, but the CLI
            // could never set either, so every run was a flat rate with no ramp. These two flags are the whole gap.
            "--optim" => {
                let value = argv
                    .get(i + 1)
                    .unwrap_or_else(|| die("--optim needs adamw or muon"));
                i += 1;
                super::mtp_cli::set_optim(&mut a, value);
            }
            "--warmup" => a.cfg.warmup = number(argv, &mut i).unwrap_or(a.cfg.warmup),
            "--lr-floor" => a.cfg.lr_floor = number(argv, &mut i).unwrap_or(a.cfg.lr_floor),
            // The 28-layer run in #283 peaked at 20 GB for 751 M parameters, and two thirds of that was the two
            // f32 moment arrays. Packing them fits the same run in a much smaller box, at the cost of a
            // requantise per step, so it is a flag and not a change to the default.
            "--mtp" => a.mtp = number(argv, &mut i).unwrap_or_else(|| die("--mtp needs an offset")),
            "--mtp-weight" => a.mtp_weight = number(argv, &mut i).unwrap_or(a.mtp_weight),
            "--moments4" => a.cfg.moments_4bit = true,
            "--moments-f32" => a.cfg.moments_4bit = false,
            "--tokens" => {
                i += 1;
                a.tokens = argv.get(i).map(|v| {
                    v.split(',')
                        .filter_map(|t| t.trim().parse::<usize>().ok())
                        .collect()
                });
            }
            "--shard" => {
                i += 1;
                a.shard = argv.get(i).cloned();
                if a.shard.is_none() {
                    die("--shard needs a path, e.g. --shard corpus.bin");
                }
            }
            "--eval-shard" => {
                i += 1;
                a.eval_shard = argv.get(i).cloned();
                if a.eval_shard.is_none() {
                    die("--eval-shard needs a path");
                }
            }
            "--eval-limit" => {
                a.eval_limit =
                    number(argv, &mut i).unwrap_or_else(|| die("--eval-limit needs a number"));
            }
            "--limit" => {
                a.limit = number(argv, &mut i).unwrap_or_else(|| die("--limit needs a number"))
            }
            "--seed" => {
                a.seed = number(argv, &mut i).unwrap_or_else(|| die("--seed needs a number"))
            }
            "--lora" => {
                i += 1;
                a.lora = argv.get(i).and_then(|v| v.parse().ok());
                if a.lora.is_none() {
                    die("--lora needs a rank, e.g. --lora 4");
                }
            }
            "--load" => {
                i += 1;
                a.load = argv.get(i).cloned();
                if a.load.is_none() {
                    die("--load needs a path, e.g. --load adapter.bin");
                }
            }
            "--save" => {
                i += 1;
                a.save = argv.get(i).cloned();
                let Some(save) = a.save.as_deref() else {
                    die("--save needs a path, e.g. --save adapter.bin or --save model.gguf");
                };
                check_save_name(save, a.lora.is_some());
            }
            "--eval" => a.eval = true,
            "--save-partial" => a.save_partial = true,
            "--mla" => a.mla = true,
            "--merge" => {
                i += 1;
                a.merge = argv.get(i).cloned();
                if a.merge.is_none() {
                    die("--merge needs an adapter file, e.g. --merge adapter.bin");
                }
            }
            "--quant" => {
                i += 1;
                match argv.get(i).map(|s| s.as_str()) {
                    Some("q4k") => a.quant_q4k = true,
                    Some(other) => die(&format!("unknown --quant {other}; the only value is q4k")),
                    None => die("--quant needs a value, e.g. --quant q4k"),
                }
            }
            "--report" => {
                i += 1;
                a.report = Some(super::offsupport::report_flag(
                    argv.get(i).map(|s| s.as_str()),
                ));
            }
            other => die(&format!("unknown argument {other}")),
        }
        i += 1;
    }
    a
}
