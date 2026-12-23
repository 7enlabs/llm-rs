//! Train the dense training stack on a real checkpoint, and report numbers a gate can use.
//!
//! usage: llm-train <model.gguf> [--layers n] [--epochs n] [--lr f] [--warmup n] [--lr-floor f] [--moments4] [--tokens "1,2,3"] [--eval]
//!
//! What this does: loads the first `--layers` layers of a gguf into `train::Model`, runs `train::run` on one short
//! sequence, and prints the loss series, the gradient norms, and how many parameters moved. With `--eval` it also
//! runs the `quality::CASES` prompt set before and after, which is the second half of issue #99's step-3 gate.
//!
//! ## What it is not
//!
//! It trains every parameter. There is no LoRA freeze here, so this is not fine-tuning in the sense issue #99 means;
//! it is a loop that proves the training path works on a real file. The output says so rather than leaving a reader
//! to assume.

use llm_core::config;
use llm_core::model::Kv;
use llm_core::quality::{score, CASES};
use llm_core::tokenizer::Tokenizer;
use llm_core::train::{
    attach_mlp, load_for_training, load_mla_for_training, run, LoraConfig, Optim, Target,
    TrainConfig,
};

#[path = "../usage.rs"]
mod usage;

#[path = "../llm_train_mtp.rs"]
mod mtp_cli;
#[path = "../offsupport.rs"]
mod offsupport;

fn die(msg: &str) -> ! {
    eprintln!("llm-train: {msg}");
    std::process::exit(2);
}

fn number_string(argv: &[String], i: &mut usize) -> Option<String> {
    *i += 1;
    argv.get(*i).cloned()
}

/// The value after a numeric flag, or `None` when the argument is missing or unparsable. Every flag has the same
/// shape (step the index, parse), and spelling that out per flag pushed `parse_args` past the scanner's length
/// limit. What a missing value means stays at the call site: `--epochs` keeps its default so a typo cannot turn
/// the loop into zero steps, while `--limit` and `--seed` stop the run because a silent default there would train
/// on a range nobody asked for.
fn number<T: std::str::FromStr>(argv: &[String], i: &mut usize) -> Option<T> {
    *i += 1;
    argv.get(*i).and_then(|v| v.parse().ok())
}

/// Bytes a step needs before it allocates anything: f32 weights, gradients and the two Adam moments, which is
/// 16 B per parameter, or 9 when the moments are packed at four bits, plus the logits buffer and one
/// activation slab per layer.
///
/// A floor, not a ceiling. It leaves out the flattened copy that `--epochs > 0` takes to count how many
/// parameters moved, and the temporaries inside a step, so a run that fits the floor can still grow past it.
fn mem_floor(
    params: usize,
    layers: usize,
    d: usize,
    vocab: usize,
    seq: usize,
    packed: bool,
) -> u64 {
    let per_param = if packed { 9 } else { 16 };
    let params = per_param * params as u64;
    let logits = 4 * vocab as u64 * seq as u64;
    let activations = 4 * layers as u64 * d as u64 * seq as u64 * 6;
    params + logits + activations
}

/// `MemAvailable` in bytes, from `/proc/meminfo`; `LLM_RS_MEM_AVAILABLE` pins it first, because the refusal test
/// needs a machine smaller than the one running it.
fn mem_available() -> Option<u64> {
    if let Some(v) = config::get().mem_available {
        return Some(v);
    }
    if !cfg!(target_os = "linux") {
        return None;
    }
    let info = std::fs::read_to_string("/proc/meminfo").ok()?;
    let line = info.lines().find(|l| l.starts_with("MemAvailable:"))?;
    Some(line.split_whitespace().nth(1)?.parse::<u64>().ok()? * 1024)
}

fn gb(bytes: u64) -> String {
    format!("{:.1} GB", bytes as f64 / 1e9)
}

/// Refuse a run the machine cannot hold, before it takes a step.
///
/// The failure this replaces is the one in #287: eight blocks on an 8 GiB box were killed by the OOM killer at
/// 158 s with nothing on either stream, so the only evidence was `signal 9`. Ten percent of headroom because
/// `mem_floor` is a floor.
fn check_mem(params: usize, layers: usize, d: usize, vocab: usize, seq: usize, packed: bool) {
    let need = mem_floor(params, layers, d, vocab, seq, packed);
    match mem_available() {
        Some(avail) => {
            eprintln!(
                "mem: need at least {} ({} B/param, logits, activations); {} available",
                gb(need),
                if packed { 9 } else { 16 },
                gb(avail)
            );
            if need + need / 10 > avail {
                die(&format!(
                    "this run needs at least {} and the machine has {} available. Lower --layers, train on a \
                     shorter shard, or use a bigger machine.",
                    gb(need),
                    gb(avail)
                ));
            }
        }
        // Not knowing is not a reason to refuse: every non-Linux build lands here, and so does a /proc that
        // cannot be read. The floor is still printed, so a run that dies has a number next to it.
        None => eprintln!(
            "mem: need at least {}; available memory unknown here",
            gb(need)
        ),
    }
}

fn main() {
    if usage::asked() {
        usage::print(
            "llm-train",
            "llm-train <model.gguf> [--mla] [--layers n] [--epochs n] [--lr f] [--warmup n] [--lr-floor f] [--moments4] [--optim adamw|muon] [--tokens <n>] [--lora r] [--load f] [--merge f] [--quant q4k] [--save f] [--save-partial] [--eval] [--report off-support]",
            "trains the dense training stack on a checkpoint and reports the loss it moved",
        );
        return;
    }
    let argv: Vec<String> = std::env::args().collect();
    if argv.len() < 2 {
        die("usage: llm-train <model.gguf> [--mla] [--layers n] [--epochs n] [--lr f] [--warmup n] [--lr-floor f] [--moments4] [--optim adamw|muon] [--tokens <n>] [--lora r] [--load f] [--merge f] [--quant q4k] [--save f] [--save-partial] [--eval] [--report off-support]");
    }
    let path = &argv[1];

    let parsed = parse_args(&argv);
    if parsed.mla && parsed.cfg.optim == Optim::Muon {
        die("--optim muon is not supported with --mla yet");
    }
    if parsed.cfg.optim == Optim::Muon && parsed.cfg.moments_4bit {
        die("--optim muon cannot use --moments4 yet; matrix momentum uses f32");
    }
    if parsed.report.is_some() {
        if parsed.mla {
            die("--report reads the dense training stack; --mla is not supported");
        }
        if let Err(e) = offsupport::run(path, parsed.layers) {
            die(&e);
        }
        return;
    }
    if parsed.mla {
        // A latent-attention checkpoint has a compressed KV and a split rope, which `Model<Layer>` cannot hold, so
        // it takes a different loader and a different layer type. Refusing here with the reason beats reading it
        // as multi-head and training on nonsense.
        return run_mla(MlaRun {
            path,
            layers: parsed.layers,
            cfg: &parsed.cfg,
            tokens: &parsed.tokens,
            eval: parsed.eval,
            save: parsed.save.as_deref(),
            quant_q4k: parsed.quant_q4k,
            partial: parsed.save_partial,
        });
    }

    run_dense(&parsed, path);
}

/// The first `limit` ids of a shard, as the training sequence.
///
/// Reading it here rather than inside `run_dense` keeps that function under the length the linter allows,
/// and keeps the refusal messages about a shard in one place.
fn read_shard(path: &str, limit: usize) -> Vec<usize> {
    let mut sh = llm_core::shard::Shard::open(std::path::Path::new(path))
        .unwrap_or_else(|e| die(&format!("open {path}: {e}")));
    let n = sh.len().min(limit as u64) as usize;
    if n < 2 {
        die(&format!("{path}: {n} ids is too few to train on"));
    }
    let mut ids = vec![0u32; n];
    let got = sh
        .read(0, &mut ids)
        .unwrap_or_else(|e| die(&format!("read {path}: {e}")));
    println!("shard: {path}, {got} ids of {}", sh.len());
    ids[..got].iter().map(|v| *v as usize).collect()
}

/// Perplexity of the model on a token sequence, cut into windows of `window` tokens.
///
/// Exp of the mean per-window loss, so it is comparable across runs that use the same window length and
/// means nothing against a different one. `None` when the sequence is too short to hold a single window.
fn eval_ppl(
    model: &llm_core::train::Model<llm_core::train::Layer>,
    ids: &[usize],
    window: usize,
) -> Option<f64> {
    if ids.len() <= window {
        return None;
    }
    let mut total = 0.0f64;
    let mut n = 0usize;
    let mut at = 0usize;
    while at + window < ids.len() {
        let input = &ids[at..at + window];
        let target = &ids[at + 1..at + window + 1];
        let mask = vec![true; window];
        let cache = model.forward(input);
        let (loss, _) = llm_core::train::masked_loss(&cache.logits, target, &mask);
        total += loss as f64;
        n += 1;
        at += window;
    }
    (n > 0).then(|| (total / n as f64).exp())
}

/// The held-out ids, read once so `run_dense` stays short enough for the linter.
fn read_eval(parsed: &Args) -> Option<Vec<usize>> {
    parsed
        .eval_shard
        .as_deref()
        .map(|path| read_shard(path, parsed.eval_limit))
}

/// The dense path: load, train, optionally LoRA, optionally save, optionally evaluate.
///
/// Split out of `main` so the dispatcher stays readable: `main` chooses dense or latent attention and nothing more.
fn run_dense(parsed: &Args, path: &str) {
    let layers = parsed.layers;
    let cfg = &parsed.cfg;
    let tokens = &parsed.tokens;
    let eval = parsed.eval;
    let lora = parsed.lora;
    let save = parsed.save.as_deref();
    let load = parsed.load.as_deref();
    let seed = parsed.seed;
    let shard = parsed.shard.as_deref();
    let limit = parsed.limit;
    let mut model = match load_for_training(path, layers) {
        Ok(m) => m,
        Err(e) => die(&format!("load {path}: {e}")),
    };

    let eval_ids = read_eval(parsed);
    let seq: Vec<usize> = match (shard, tokens) {
        (Some(path), _) => read_shard(path, limit),
        (None, Some(t)) if t.len() >= 2 => t.clone(),
        _ => (1..=8).collect(),
    };
    let input = seq[..seq.len() - 1].to_vec();
    let target = seq[1..].to_vec();
    let mask = vec![true; input.len()];

    println!(
        "model: d={} vocab={} layers={} params={}",
        model.d,
        model.vocab,
        model.layers.len(),
        model.n_params()
    );
    println!(
        "run: epochs={} lr={} warmup={} floor={} seq={} tokens moments={}",
        cfg.epochs,
        cfg.lr,
        cfg.warmup,
        cfg.lr_floor,
        input.len(),
        if cfg.moments_4bit { "4bit" } else { "f32" }
    );
    check_mem(
        model.n_params(),
        model.layers.len(),
        model.d,
        model.vocab,
        input.len(),
        cfg.moments_4bit,
    );

    let base_fingerprint = model.fingerprint();
    let base_params = model.n_params();

    if let Some(rank) = lora {
        if cfg.optim == Optim::Muon {
            die("--optim muon cannot be combined with --lora; adapter path uses AdamW");
        }
        // `run_lora` returns before the eval block, so accepting `--eval` here would skip it in silence. A flag
        // the user passed and nothing acted on is worse than a refusal.
        if eval {
            die("--eval is not supported with --lora: the eval path reads a gguf model, and this run writes an \
                 adapter. Drop --eval, or run llm-eval on the base file.");
        }
        run_lora(
            &mut model,
            LoraRun {
                rank,
                cfg,
                input: &input,
                target: &target,
                mask: &mask,
                save,
                load,
                seed,
                eval: eval_ids.as_deref(),
            },
            (base_fingerprint, base_params),
        );
        return;
    }

    // Refused before the steps, not after them: the file this run would write holds part of the stack, and two
    // minutes of training does not change that (#286).
    if let Some(out) = save {
        check_truncation(out, path, model.layers.len(), parsed.save_partial);
    }

    // Only when there are steps to take: the copy is one more full model (3 GB at 751 M parameters), and a run
    // that trains nothing (--epochs 0, the path used to convert a file) has nothing to compare against.
    let before_params = (cfg.epochs > 0).then(|| model.flatten());
    // The held-out shard is the one number that separates learning from memorising: a loss that falls on the
    // training sequence alone can be that sequence being absorbed. Measured on both sides of one run, because
    // two separate runs are two different models and their numbers are not a before and an after.
    let eval_window = 64usize;
    let eval_before = eval_ids
        .as_deref()
        .and_then(|ids| eval_ppl(&model, ids, eval_window));
    let report = mtp_cli::train_dense(&mut model, &[(input, target, mask)], cfg, parsed);
    let moved = match &before_params {
        Some(before) => {
            let after = model.flatten();
            before
                .iter()
                .zip(&after)
                .filter(|(a, b)| (*a - *b).abs() > 1e-9)
                .count()
        }
        None => 0,
    };

    print_report(&report, moved, base_params);

    if let Some(before) = eval_before {
        let after = eval_ids
            .as_deref()
            .and_then(|ids| eval_ppl(&model, ids, eval_window));
        match after {
            Some(after) => println!(
                "eval: ppl {before:.4} -> {after:.4} ({:+.4}, window {eval_window})",
                after - before
            ),
            None => println!("eval: ppl {before:.4} before, too short for a window after"),
        }
    }

    finish_run(&mut model, parsed, path);
}

/// Everything after the steps: fold an adapter, write the file, re-eval what was written, and say what the run
/// was. Split from `run_dense` because it is a second job with its own failure modes (an adapter that does not
/// fit, a merged model nobody asked to save), and because one function that both trains and writes is the kind
/// the scanner flags.
fn finish_run(
    model: &mut llm_core::train::Model<llm_core::train::Layer>,
    parsed: &Args,
    path: &str,
) {
    let save = parsed.save.as_deref();
    if let Some(adapter) = parsed.merge.as_deref() {
        apply_merge(model, adapter, save);
    }
    if let Some(out) = &save {
        save_model(model, path, out, parsed.quant_q4k);
    }

    if parsed.eval {
        // Eval the file that was just written when there is one, since that is the model this run produced. Falling
        // back to the source is what made the two numbers describe different models before `--save` existed.
        eval_file(save.unwrap_or(path));
    }

    // Only when this run actually updated the whole model. A `--merge` run with no steps folded an adapter into a
    // frozen base, and telling the reader every parameter was trained there is simply false.
    if parsed.cfg.epochs > 0 {
        println!("note: every parameter was trained; this is not LoRA, so it is not fine-tuning in the #99 sense");
    }
}

/// Fold a LoRA adapter into the dense model, refusing a run that would leave the result unwritten.
///
/// Kept beside `run_dense` rather than inline so that function stays under the length the linter allows; the two
/// refusals here are about the adapter, not about the training loop.
fn apply_merge(
    model: &mut llm_core::train::Model<llm_core::train::Layer>,
    adapter: &str,
    save: Option<&str>,
) {
    let lora = match llm_core::lora::Lora::load(adapter) {
        Ok(l) => l,
        Err(e) => die(&format!("load adapter {adapter}: {e}")),
    };
    let (folded, unmatched) = llm_core::train::merge_lora(model, &lora);
    println!("merged: {folded} updates from {adapter}");
    if !unmatched.is_empty() {
        // Named, not counted: an adapter that does not fit this checkpoint is the common failure, and which
        // tensors did not match says why (wrong layer count, wrong model, wrong projection set).
        die(&format!(
            "{} adapter updates matched no weight: {}",
            unmatched.len(),
            unmatched.join(", ")
        ));
    }
    if save.is_none() {
        die("--merge changes the weights but nothing wrote them; add --save");
    }
}

/// The run's numbers, printed together so `main` stays inside the scanner's function-length limit.
fn print_report(report: &llm_core::train::RunReport, moved: usize, base_params: usize) {
    println!("steps: {}", report.steps);
    if let (Some(first), Some(last)) = (report.loss.first(), report.loss.last()) {
        println!("loss: first {first:.4} last {last:.4}");
    }
    if let Some((head, tail)) = report.ends(2) {
        println!("loss: first2 {head:.4} last2 {tail:.4}");
    }
    let max_norm = report.grad_norm.iter().cloned().fold(0f32, f32::max);
    println!("grad norm: max {max_norm:.4} (before clipping)");
    println!("lr: {}", lr_trace(&report.lr));
    println!("params moved: {moved}/{base_params}");
}

/// The rate behind every step, as a first/last/peak summary plus a sample of the schedule.
///
/// A run of 9072 steps cannot print 9072 numbers and stay readable, so a long trace is sampled at nine points and a
/// short one is printed whole. What the reader needs from it is the shape: does the rate ramp, hold, or collapse.
fn lr_trace(lr: &[f32]) -> String {
    let (Some(first), Some(last)) = (lr.first(), lr.last()) else {
        return "no steps".to_string();
    };
    let peak = lr.iter().cloned().fold(f32::MIN, f32::max);
    let mut out = format!("first {first:.3e} last {last:.3e} peak {peak:.3e}");
    let picks: Vec<usize> = if lr.len() <= 32 {
        (0..lr.len()).collect()
    } else {
        (0..9).map(|k| k * (lr.len() - 1) / 8).collect()
    };
    out.push_str(" |");
    for i in picks {
        out.push_str(&format!(" {i}:{:.3e}", lr[i]));
    }
    out
}

/// Everything `run_lora` needs that came from the command line, grouped so the signature stays under the
/// argument limit and the call site reads as one thing. It borrows rather than owns: cloning a `TrainConfig`
/// only for a function call would need a `Clone` impl that nothing else asks for.
struct LoraRun<'a> {
    rank: usize,
    cfg: &'a TrainConfig,
    input: &'a [usize],
    target: &'a [usize],
    mask: &'a [bool],
    save: Option<&'a str>,
    load: Option<&'a str>,
    seed: u64,
    /// ids the run never trains on, for the perplexity before and after.
    eval: Option<&'a [usize]>,
}

/// The `--lora` path: attach MLP adapters, train only them, and refuse to report success if a base weight moved.
///
/// Split out of `main` because one optimiser per (expert, slot), the stepping loop, and the base-did-not-move
/// check are a page of code with nothing to do with argument parsing.
/// Refuse to write a file that holds fewer blocks than the checkpoint the run started from.
///
/// #286: `--layers 2 --save` wrote a 1.4 GB file that loaded, produced replacement characters and scored 0/12.
/// The warning about the truncation was printed once, before the run, and never at the moment the file appeared.
/// A file that is not the model in the file either says so as it is written, or is not written.
fn check_truncation(out: &str, src: &str, trained: usize, partial: bool) {
    let total = match llm_core::train::file_block_count(src) {
        Ok(n) => n,
        Err(e) => die(&format!("read the block count of {src}: {e}")),
    };
    if trained >= total {
        return;
    }
    if partial {
        eprintln!(
            "save: {out} holds {trained} of the {total} blocks in {src}, because --save-partial was given"
        );
        return;
    }
    die(&format!(
        "--save would write {trained} of the {total} blocks in {src}, which loads as a different model. \
         Train the whole stack with --layers {total}, or add --save-partial to write the truncated file anyway."
    ));
}

/// Write the trained dense model, reporting the size and the format it actually used.
fn save_model(
    model: &llm_core::train::Model<llm_core::train::Layer>,
    src: &str,
    out: &str,
    q4k: bool,
) {
    let mode = if q4k {
        llm_core::train::Quant::Q4K
    } else {
        llm_core::train::Quant::F32
    };
    match llm_core::train::save_for_training_with(model, src, out, mode) {
        Ok(n) => println!(
            "wrote: {out} ({n} bytes, {}, {} layers)",
            if q4k { "q4k" } else { "f32" },
            model.layers.len()
        ),
        Err(e) => die(&format!("save {out}: {e}")),
    }
}
/// Everything the latent-attention path takes from the command line, grouped so the signature stays under the
/// argument limit the linter enforces (the #290 run crossed it at eight).
struct MlaRun<'a> {
    path: &'a str,
    layers: Option<usize>,
    cfg: &'a TrainConfig,
    tokens: &'a Option<Vec<usize>>,
    eval: bool,
    save: Option<&'a str>,
    quant_q4k: bool,
    partial: bool,
}

/// Train a latent-attention checkpoint. Same report as the dense path, different layer type.
///
/// The tokenizer is needed for `--eval`, and an MLA file carries one; a file without it fails the same way the
/// dense path does rather than guessing a tokenisation.
fn run_mla(args: MlaRun<'_>) {
    let MlaRun {
        path,
        layers,
        cfg,
        tokens,
        eval,
        save,
        quant_q4k,
        partial,
    } = args;
    let mut model = match load_mla_for_training(path, layers) {
        Ok(m) => m,
        Err(e) => die(&format!("load mla {path}: {e}")),
    };
    println!(
        "model: mla d={} vocab={} layers={} params={}",
        model.d,
        model.vocab,
        model.layers.len(),
        model.n_params()
    );

    let seq: Vec<usize> = match tokens {
        Some(t) if t.len() >= 2 => t.clone(),
        _ => (1..=8).collect(),
    };
    let input = seq[..seq.len() - 1].to_vec();
    let target = seq[1..].to_vec();
    let mask = vec![true; input.len()];
    check_mem(
        model.n_params(),
        model.layers.len(),
        model.d,
        model.vocab,
        input.len(),
        cfg.moments_4bit,
    );

    if let Some(out) = save {
        check_truncation(out, path, model.layers.len(), partial);
    }

    let before = model.flatten();
    let report = run(&mut model, &[(input, target, mask)], cfg);
    let moved = before
        .iter()
        .zip(&model.flatten())
        .filter(|(a, b)| (*a - *b).abs() > 1e-9)
        .count();

    println!("steps: {}", report.steps);
    if let (Some(first), Some(last)) = (report.loss.first(), report.loss.last()) {
        println!("loss: first {first:.4} last {last:.4}");
    }
    println!("params moved: {moved}/{}", before.len());

    if let Some(out) = save {
        // Quantising a 3-D expert tensor produces a file the engine cannot open, so the flag is refused here rather
        // than accepted and silently ignored, or accepted and producing an unreadable file.
        if quant_q4k {
            die(
                "--quant q4k is not supported with --mla: the loader reads quantised rows 2-D only",
            );
        }
        let mode = if quant_q4k {
            llm_core::train::Quant::Q4K
        } else {
            llm_core::train::Quant::F32
        };
        let (toks, extra) = source_tokenizer(path);
        match llm_core::train::save_mla_with_tokens(&model, out, mode, toks.as_deref(), &extra) {
            Ok(n) => println!(
                "wrote: {out} ({n} bytes, {}, {} mla layers)",
                if quant_q4k { "q4k" } else { "f32" },
                model.layers.len()
            ),
            Err(e) => die(&format!("save {out}: {e}")),
        }
    }

    if eval {
        // The inference engine carries its own latent-attention block: `Model` holds `ds2: Option<Ds2>` and the
        // forward dispatches on it, so evaluating a deepseek2 file has always worked. What did not exist was a
        // training path that could produce one. Both halves read the same file.
        //
        // A file just written is the one to evaluate when `--save` is given: the input is what the run started
        // from, and comparing the two is the point.
        eval_file(save.unwrap_or(path));
    }
}

/// The tokenizer a file declares, so a saved copy keeps the vocabulary and the merge table it was trained with.
///
/// Only the names are not enough: a file with `tokenizer.ggml.tokens` and no `token_type` or `merges` loads and
/// evaluates, but it stops at a different place, and comparing the two runs then says nothing about the writer.
fn source_tokenizer(
    path: &str,
) -> (
    Option<Vec<String>>,
    Vec<(&'static str, llm_core::gguf::Value)>,
) {
    let Some(g) = llm_core::Gguf::open(path).ok() else {
        return (None, Vec::new());
    };
    let toks = match g.kv.get("tokenizer.ggml.tokens") {
        Some(llm_core::gguf::Value::Arr(a)) => Some(
            a.iter()
                .filter_map(|v| match v {
                    llm_core::gguf::Value::Str(s) => Some(s.clone()),
                    _ => None,
                })
                .collect::<Vec<_>>(),
        ),
        _ => None,
    };
    // Every key the writer does not set itself, copied verbatim: `context_length`, the token types, the merges,
    // and anything else a checkpoint carries. Listing two keys by hand left the file without `context_length`,
    // and the run then generated a different length from the source, which is the whole thing being compared.
    let mut extra: Vec<(&'static str, llm_core::gguf::Value)> = Vec::new();
    for (k, v) in &g.kv {
        if k.starts_with("tokenizer.ggml.") || k.ends_with(".context_length") {
            extra.push((Box::leak(k.clone().into_boxed_str()), v.clone()));
        }
    }
    // A declared zero is a fact about the checkpoint that the tensor set can contradict: this fixture ships a
    // shared-expert tensor while saying it has none, and the engine reads the count. Pass it through so the saved
    // file keeps the source's answer.
    let share_key = "declared.expert_shared_count";
    extra.push((
        share_key,
        match g.kv.get("deepseek2.expert_shared_count") {
            Some(v) => v.clone(),
            None => llm_core::gguf::Value::U(0),
        },
    ));
    (toks, extra)
}

/// Run the quality cases against a file, through the same loader and tokenizer the dense `--eval` uses.
fn eval_file(path: &str) {
    let m = llm_core::model::Model::load(path, false)
        .unwrap_or_else(|e| die(&format!("--eval needs a loadable model: {e}")));
    let tk = Tokenizer::from_gguf(
        &llm_core::Gguf::open(path).unwrap_or_else(|e| die(&format!("open {path}: {e}"))),
    )
    .unwrap_or_else(|| die("no tokenizer.ggml.tokens in this file"));
    println!("eval target: {path}");
    run_eval(&m, &tk);
    if let Err(e) = offsupport::report(&m, &tk, path, None) {
        println!("off-support: unavailable: {e}");
    }
}

fn run_lora(
    model: &mut llm_core::train::Model<llm_core::train::Layer>,
    args: LoraRun<'_>,
    (base_fingerprint, base_params): (u64, usize),
) {
    let LoraRun {
        rank,
        cfg,
        input,
        target,
        mask,
        save,
        load,
        seed,
        eval,
    } = args;
    let lora = rank;
    let _ = lora;
    let lcfg = LoraConfig {
        rank,
        lr: cfg.lr,
        clip: 1.0,
        target: Target::Mlp,
        seed: seed as u32,
        ..LoraConfig::default()
    };
    let n = match load {
        None => attach_mlp(&mut model.layers, rank, u64::from(lcfg.seed)),
        Some(path) => {
            let l = llm_core::lora::Lora::load(path)
                .unwrap_or_else(|e| die(&format!("load adapter {path}: {e}")));
            println!("lora loaded: {path} ({} updates)", l.updates.len());
            let (n, unmatched) = llm_core::train::attach_mlp_from_lora(&mut model.layers, &l);
            if !unmatched.is_empty() {
                // Report rather than fail: a file trained on a different layer count will not match everything,
                // and the count is what tells the caller how much of it landed.
                println!("lora unmatched: {}", unmatched.len());
                for u in unmatched.iter().take(3) {
                    println!("  {u}");
                }
            }
            n
        }
    };
    if n == 0 {
        die("--lora attached nothing: no expert in the loaded layers took an adapter");
    }
    // One optimiser pair per (expert, slot): the three slots have different shapes, so a single pair sized
    // from slot 0 would hand a 2048-wide gradient to a 1024-wide parameter.
    let mut adam: Vec<Vec<Vec<(llm_core::train::AdamW, llm_core::train::AdamW)>>> = model
        .layers
        .iter()
        .map(|l| {
            l.experts
                .iter()
                .map(|ex| {
                    ex.lora
                        .as_ref()
                        .expect("just attached")
                        .iter()
                        .map(|ad| {
                            (
                                llm_core::train::AdamW::new(ad.a.len(), lcfg.lr),
                                llm_core::train::AdamW::new(ad.b.len(), lcfg.lr),
                            )
                        })
                        .collect()
                })
                .collect()
        })
        .collect();
    println!("lora: rank={rank} adapters={n} target=mlp");

    if let Some(ids) = eval {
        match eval_ppl(model, ids, 32) {
            Some(p) => println!("eval before training: perplexity {p:.3}"),
            None => println!("eval: too short for a window"),
        }
    }
    let mut norms = Vec::new();
    let mut steps = 0usize;
    for _ in 0..cfg.epochs {
        let cache = model.forward(input);
        let (loss, dlogits) = llm_core::train::masked_loss(&cache.logits, target, mask);
        println!("lora loss before the step: {loss:.4}");
        let grads = model.backward(&cache, &dlogits);
        for (li, g) in grads.d_layers.iter().enumerate() {
            let l = &mut model.layers[li];
            let slot_grads = &g.d_lora;
            let mut norm_sq = 0f32;
            for slot in slot_grads.iter().flatten() {
                for gr in slot.iter() {
                    norm_sq += gr.d_a.iter().chain(&gr.d_b).map(|v| v * v).sum::<f32>();
                }
            }
            let norm = norm_sq.sqrt();
            norms.push(norm);
            let k = if lcfg.clip > 0.0 && norm > lcfg.clip {
                lcfg.clip / norm
            } else {
                1.0
            };
            for (e, slot) in slot_grads.iter().enumerate() {
                let Some(slot) = slot else { continue };
                let Some(ads) = l.experts[e].lora.as_mut() else {
                    continue;
                };
                for (i, ad) in ads.iter_mut().enumerate() {
                    let (sa, sb) = &mut adam[li][e][i];
                    sa.lr = lcfg.lr;
                    sb.lr = lcfg.lr;
                    let d_a: Vec<f32> = slot[i].d_a.iter().map(|v| v * k).collect();
                    let d_b: Vec<f32> = slot[i].d_b.iter().map(|v| v * k).collect();
                    if d_a.len() == ad.a.len() {
                        sa.step(&mut ad.a, &d_a);
                    }
                    if d_b.len() == ad.b.len() {
                        sb.step(&mut ad.b, &d_b);
                    }
                }
            }
            steps += 1;
        }
    }
    // A fingerprint instead of a copy: `flatten` here would be another 3 GB on a 751 M parameter model, and
    // this check runs on every --lora invocation.
    let moved = if model.fingerprint() == base_fingerprint {
        0
    } else {
        base_params
    };
    println!("lora layer-steps: {steps}, epoch-losses: {}", cfg.epochs);
    if let (Some(a), Some(b)) = (norms.first(), norms.last()) {
        println!("lora grad norm: first {a:.4} last {b:.4} (before clipping)");
    }
    println!("base params moved: {moved}/{base_params}");
    if moved != 0 {
        die("the base moved during a --lora run, which is the one thing this path must not do");
    }
    match save {
        None => println!("note: only the MLP adapters moved. Nothing was written to disk."),
        Some(path) => {
            // Every adapter in every layer becomes one `Update`, named by layer and slot so a load can put it
            // back where it came from.
            let mut updates = Vec::new();
            for (li, l) in model.layers.iter().enumerate() {
                for (ei, ex) in l.experts.iter().enumerate() {
                    let Some(ads) = ex.lora.as_ref() else {
                        continue;
                    };
                    for (slot, tag) in ["gate", "up", "down"].iter().enumerate() {
                        let mut u = ads[slot].clone();
                        u.name = format!("blk.{li}.exp{ei}.{tag}");
                        updates.push(u);
                    }
                }
            }
            if let Some(ids) = eval {
                if let Some(p) = eval_ppl(model, ids, 32) {
                    println!("eval after training: perplexity {p:.3}");
                }
            }
            let lora = llm_core::lora::Lora { updates };
            match lora.save(path) {
                Ok(n) => println!(
                    "lora saved: {path} ({n} bytes, {} updates)",
                    lora.updates.len()
                ),
                Err(e) => die(&format!("save adapter: {e}")),
            }
        }
    }
}

/// The `llm-eval` path, run from here so a training run can report both halves of issue #99's step-3 gate.
///
/// It reads the file from disk, so the number describes the base model. Nothing here writes trained weights back;
/// that is step 4, and the caller is told so rather than left to assume the two numbers describe one model.
fn run_eval(m: &llm_core::model::Model, tk: &Tokenizer) {
    let n_predict = 24;
    let batch = llm_core::config::get().prefill_batch;
    let mut answers: Vec<(String, String)> = Vec::new();
    for c in CASES {
        let ids = tk.encode_prompt(&llm_core::quality::framed(c));
        if ids.is_empty() {
            continue;
        }
        let mut kv = Kv::half(
            m.cfg.n_layer,
            ids.len() + n_predict + 8,
            m.cfg.n_head_kv * m.cfg.head_dim,
            m.cfg.n_head_kv * m.cfg.head_dim,
        );
        let mut logits = match m.prefill(&ids, &mut kv, None, batch) {
            Ok(v) => v,
            Err(e) => die(&format!("{}: {e}", c.name)),
        };
        let mut out = Vec::new();
        for step in 0..n_predict {
            let next = mtp_cli::argmax(&logits);
            if next == tk.eos {
                break;
            }
            out.push(next);
            let pos = ids.len() + step;
            if pos >= kv.ctx() {
                break;
            }
            logits = m.forward_pooled(next, pos, &mut kv, None);
        }
        answers.push((c.name.to_string(), tk.decode(&out)));
    }
    let (passed, failed) = score(answers.iter().map(|(n, a)| (n.as_str(), a.as_str())));
    println!(
        "eval: {passed}/{} cases on the unmodified checkpoint",
        CASES.len()
    );
    if !failed.is_empty() {
        println!("eval failed: {}", failed.join(" | "));
    }
    println!("note: f32, not quantised. The line above is the trained weights, and comparing it against the same");
    println!("      run without --save is the before/after step 4 asks for. Requantising back to Q4_K is the");
    println!("      remaining half, and it is what would make the two files the same size.");
}

struct Args {
    layers: Option<usize>,
    cfg: TrainConfig,
    tokens: Option<Vec<usize>>,
    eval: bool,
    /// When set, attach MLP adapters of this rank and train only them.
    lora: Option<usize>,
    /// Where to write. With `--lora` it holds the adapter; without, the trained weights (step 4 of #99).
    save: Option<String>,
    /// An adapter to attach before training instead of building fresh ones.
    load: Option<String>,
    /// Read the checkpoint as a Mixture-of-Latent-Attention file, which the plain loader cannot represent.
    mla: bool,
    /// Write the file even though `--layers` kept only part of the stack. Without this the save is refused, because
    /// the result loads as a different model (#286).
    save_partial: bool,
    /// Write the saved tensors as Q4_K instead of f32, so the file is about a quarter the size.
    quant_q4k: bool,
    merge: Option<String>,
    /// Train on the ids of this shard instead of the default sequence. The corpus decides what the adapter
    /// learns; a fixed eight-token sequence decides almost nothing.
    shard: Option<String>,
    /// How many ids of the shard to use, from the start.
    limit: usize,
    /// A shard the run never trains on. Perplexity on it is the only number here that says whether the
    /// adapter generalises instead of memorising the training text.
    eval_shard: Option<String>,
    /// How many ids of the eval shard to use.
    eval_limit: usize,
    /// Seed for the adapter's initial weights. Two runs with the same seed get the same start, which is
    /// what makes a repeat a repeat instead of a second sample from the same start.
    seed: u64,
    /// A report instead of a run (issue #325): only `off-support` is accepted.
    report: Option<String>,
    /// MTP aux head: token offset (0 off) and loss weight (issue #352).
    mtp: usize,
    mtp_weight: f32,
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
fn parse_args(argv: &[String]) -> Args {
    let mut a = Args {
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
    };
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
                let value = number_string(argv, &mut i)
                    .unwrap_or_else(|| die("--optim needs adamw or muon"));
                a.cfg.optim =
                    Optim::parse(&value).unwrap_or_else(|| die("--optim must be adamw or muon"));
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
                a.report = Some(offsupport::report_flag(argv.get(i).map(|s| s.as_str())));
            }
            other => die(&format!("unknown argument {other}")),
        }
        i += 1;
    }
    a
}
