//! Report the perplexity of a checkpoint on a text sample.
//!
//! `llm-eval` answers twelve prompts and scores them pass or fail, which says whether a model works and nothing
//! about how much a quantisation cost. Step 4 of #99 asks for that cost: perplexity on the same text before and
//! after, so the two numbers differ only by what the requantisation did.
//!
//! Perplexity is `exp(mean negative log likelihood per token)`, so a model that assigns each token probability
//! `p` has perplexity `1/p`. Lower is better; the ratio between two files is the comparison, not the absolute
//! number, because the number depends on the sample.

use llm_core::tokenizer::Tokenizer;
use llm_core::train::{load_for_training, masked_loss, Layer, Model};

#[path = "../usage.rs"]
mod usage;

fn die(msg: &str) -> ! {
    eprintln!("llm-ppl: {msg}");
    std::process::exit(1);
}

fn main() {
    if usage::version("llm-ppl") {
        return;
    }
    if usage::asked() {
        usage::print(
            "llm-ppl",
            "llm-ppl <model.gguf> [--layers n] [--text file] [--tokens n]",
            "reports the perplexity of a checkpoint on a text sample, so two files can be compared",
        );
        return;
    }
    let argv: Vec<String> = std::env::args().collect();
    if argv.len() < 2 {
        usage::missing("llm-ppl <model.gguf> [--layers n] [--text file] [--tokens n]");
    }
    let path = &argv[1];

    let mut layers: Option<usize> = None;
    let mut text_path: Option<String> = None;
    let mut max_tokens = 256usize;
    let mut i = 2;
    while i < argv.len() {
        match argv[i].as_str() {
            "--layers" => {
                i += 1;
                layers = argv.get(i).and_then(|v| v.parse().ok());
                if layers.is_none() {
                    die("--layers needs a number");
                }
            }
            "--text" => {
                i += 1;
                text_path = argv.get(i).cloned();
                if text_path.is_none() {
                    die("--text needs a file");
                }
            }
            "--tokens" => {
                i += 1;
                match argv.get(i).and_then(|v| v.parse().ok()) {
                    Some(n) if n > 1 => max_tokens = n,
                    _ => die("--tokens needs a number above 1"),
                }
            }
            other => die(&format!("unknown argument {other}")),
        }
        i += 1;
    }

    let model: Model<Layer> = match load_for_training(path, layers) {
        Ok(m) => m,
        Err(e) => die(&format!("load {path}: {e}")),
    };

    let g = match llm_core::Gguf::open(path) {
        Ok(g) => g,
        Err(e) => die(&format!("open {path}: {e}")),
    };
    let tk = match Tokenizer::from_gguf(&g) {
        Some(t) => t,
        None => die("no tokenizer.ggml.tokens in this file"),
    };

    // A built-in sample when no file is given, so the command works on its own and two runs are comparable
    // without the caller having to keep a text file around.
    let sample: String = match text_path.as_deref() {
        Some(p) => std::fs::read_to_string(p).unwrap_or_else(|e| die(&format!("read {p}: {e}"))),
        None => "The quick brown fox jumps over the lazy dog. A language model assigns a probability to each \
                 next token, and perplexity is the exponential of the mean negative log likelihood. Lower is \
                 better. Quantisation changes the weights, so the perplexity of a quantised file is higher than \
                 the file it came from, and the ratio is the cost."
            .to_string(),
    };

    let ids: Vec<usize> = tk
        .encode_prompt(&sample)
        .into_iter()
        .map(|t| t as usize)
        .collect();
    if ids.len() < 2 {
        die("the sample tokenises to fewer than two tokens");
    }
    let take = ids.len().min(max_tokens);
    let ids = &ids[..take];
    let (input, target) = input_and_targets(ids);

    println!(
        "model: d={} vocab={} layers={} params={}",
        model.d,
        model.vocab,
        model.layers.len(),
        model.n_params()
    );
    println!("sample: {take} tokens");

    let cache = model.forward(&input);
    let mean = match mean_nll(&cache.logits, &target) {
        Some(m) => m,
        None => die("the loss is not finite, so the perplexity would not be either"),
    };
    println!("mean nll: {mean:.6}");
    println!("perplexity: {:.4}", mean.exp());
}

/// Mean negative log likelihood of `target` under `logits`, or `None` when it is not finite.
///
/// The logit at position `i` predicts the token at `i + 1`, so the input is the sample without its last token and
/// the target is the sample without its first. Both slices are cut here, in one place, because the whole point of
/// the shift is easy to lose at a call site.
fn input_and_targets(ids: &[usize]) -> (Vec<usize>, Vec<usize>) {
    assert!(
        ids.len() >= 2,
        "a sample of one token has no next token to predict"
    );
    (ids[..ids.len() - 1].to_vec(), ids[1..].to_vec())
}

/// `masked_loss` scores `logits[i]` against `targets[i]`, which is the training convention: the target is already
/// shifted, so the caller passes `ids[1..]`. Passing `ids` unchanged makes every position predict itself, the loss
/// comes out above `ln(vocab)` and the perplexity reads as millions. That is what this function exists to keep in
/// one place, with a test that pins the shift.
fn mean_nll(logits: &[Vec<f32>], target: &[usize]) -> Option<f32> {
    let n = logits.len().min(target.len());
    if n == 0 {
        return None;
    }
    let mask = vec![true; n];
    let (mean, _) = masked_loss(&logits[..n], &target[..n], &mask);
    mean.is_finite().then_some(mean)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A logit row that favours `winner` and spreads the rest evenly.
    fn row(vocab: usize, winner: usize, lead: f32) -> Vec<f32> {
        let mut r = vec![0f32; vocab];
        r[winner] = lead;
        r
    }

    /// The target must be the token *after* the logit's position.
    ///
    /// This is the whole point of the shift. With four tokens and logits that favour the next one, the aligned
    /// answer is a loss near zero; feeding the unshifted targets scores each position against itself and lands
    /// above `ln(vocab)`, which is what made the first measurement read 1.3e7 instead of 30.
    #[test]
    fn the_target_is_the_next_token_not_the_same_one() {
        let vocab = 32usize;
        let ids = [3usize, 7, 11, 19];
        // logits[i] favours ids[i + 1], so the shifted target scores perfectly.
        let logits: Vec<Vec<f32>> = (0..3).map(|i| row(vocab, ids[i + 1], 20.0)).collect();
        let shifted = mean_nll(&logits, &ids[1..]).expect("finite");
        let unshifted = mean_nll(&logits, &ids[..3]).expect("finite");
        assert!(
            shifted < 0.01,
            "aligned loss must be near zero, got {shifted}"
        );
        assert!(
            unshifted > (vocab as f32).ln() * 0.8,
            "the unshifted target must look worse than a uniform guess, got {unshifted}"
        );
        assert!(
            shifted < unshifted,
            "the shift has to be the better reading"
        );
    }

    /// A perfect prediction gives perplexity 1, a uniform one gives the vocabulary size.
    /// The two slices the loss runs on: every logit is scored against the token after it, never against itself.
    #[test]
    fn the_targets_start_one_token_after_the_inputs() {
        let ids = [5usize, 6, 7, 8];
        let (input, target) = input_and_targets(&ids);
        assert_eq!(input, vec![5, 6, 7]);
        assert_eq!(target, vec![6, 7, 8]);
        assert_eq!(input.len(), target.len());
        assert_ne!(
            target[0], input[0],
            "the first target must not be the first input"
        );
    }

    #[test]
    fn perplexity_bounds_hold() {
        let vocab = 64usize;
        let ids = [1usize, 2];
        let logits = vec![row(vocab, 2, 40.0)];
        let perfect = mean_nll(&logits, &ids[1..]).expect("finite").exp();
        assert!((perfect - 1.0).abs() < 0.01, "got {perfect}");
        let flat = vec![vec![0f32; vocab]];
        let uniform = mean_nll(&flat, &ids[1..]).expect("finite").exp();
        assert!((uniform - vocab as f32).abs() < 0.5, "got {uniform}");
    }

    #[test]
    fn an_empty_sample_is_refused_rather_than_divided_by_zero() {
        assert!(mean_nll(&[], &[]).is_none());
    }
}
