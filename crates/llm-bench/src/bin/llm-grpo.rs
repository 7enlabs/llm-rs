//! Offline GRPO / RLVR: cache a group of sampled answers per prompt with a substring verifier,
//! then train the policy on the cached groups (Megatron-LM's RL loop, offline slice).
//!
//! usage:
//!   llm-grpo cache --model M.gguf --prompts p.tsv --out cache.bin [--group 4] [--max-new 64]
//!                  [--temperature 1.0] [--seed 7] [--reward verifier|random]
//!   llm-grpo train --student S.gguf --cache cache.bin --save out.gguf [--lr 1e-3] [--steps 10]
//!                  [--clip-low 0.01] [--clip-high 0.01] [--kl-beta 0.001] [--temperature T]
//!                  [--adv grpo|mean] [--filter-same-reward] [--value-head] [--v-weight 0.5] [--moments4] [--quant q4k]
//!   train defaults --temperature to the sampling temperature stored in the cache; a different
//!   value is refused.
//!
//! `p.tsv` has one `prompt<TAB>answer` per line. Reward is 1 when the decoded sampled text
//! contains the answer verbatim, else 0. The cache stores the sampled ids, the rollout policy's
//! log-probabilities at the sampling temperature, and the reward (`llm_core::grpo` format).
//!
//! `train` computes group-relative advantages, the asymmetric clipped surrogate, and k3 KL to
//! the initial model snapshot. It is one optimizer step per group, cycling over the cache.

use std::collections::HashSet;
use std::time::Instant;

use llm_core::grpo::{self, Advantage, Config, Group, Rollout};
use llm_core::model::{Kv, Model};
use llm_core::tokenizer::Tokenizer;
use llm_core::train::{load_for_training, save_for_training_with, AdamW, Quant};
use llm_core::Gguf;

#[path = "../usage.rs"]
mod usage;

const USAGE: &str = "llm-grpo cache --model M.gguf --prompts p.tsv --out cache.bin [--group 4] [--max-new 64] [--temperature 1.0] [--seed 7] [--reward verifier|random]\n       llm-grpo train --student S.gguf --cache cache.bin --save out.gguf [--lr 1e-3] [--steps 10] [--kl-beta 0.001] [--adv grpo|mean] [--filter-same-reward] [--value-head] [--v-weight 0.5] [--moments4] [--quant q4k]";

fn die(msg: &str) -> ! {
    eprintln!("llm-grpo: {msg}");
    std::process::exit(2);
}

fn value(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .cloned()
}

fn need(args: &[String], name: &str) -> String {
    value(args, name).unwrap_or_else(|| die(&format!("{name} is required\n{USAGE}")))
}

fn number<T: std::str::FromStr>(args: &[String], name: &str, default: T) -> T {
    match value(args, name) {
        None => default,
        Some(v) => v
            .parse()
            .unwrap_or_else(|_| die(&format!("{name}: {v:?} is not a number"))),
    }
}

/// Squared error of a scalar value head `v = w . h` against the sequence reward, with gradients
/// for the hidden row and the head weights, scaled by `weight`.
fn value_loss_and_grad(
    h: &[f32],
    w: &[f32],
    reward: f32,
    weight: f32,
) -> (f32, Vec<f32>, Vec<f32>) {
    debug_assert_eq!(h.len(), w.len());
    let mut v = 0f32;
    for i in 0..h.len() {
        v += w[i] * h[i];
    }
    let err = v - reward;
    let loss = weight * err * err;
    let k = 2.0 * weight * err;
    let dh: Vec<f32> = w.iter().map(|x| k * x).collect();
    let dw: Vec<f32> = h.iter().map(|x| k * x).collect();
    (loss, dh, dw)
}

fn main() {
    if usage::version("llm-grpo") {
        return;
    }
    if usage::asked() {
        usage::print(
            "llm-grpo",
            "llm-grpo cache --model M.gguf --prompts p.tsv --out cache.bin | llm-grpo train --student S.gguf --cache cache.bin --save out.gguf",
            "offline GRPO: cache sampled answers with a substring verifier, then clipped policy steps with k3 KL",
        );
        return;
    }
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(|s| s.as_str()) {
        Some("cache") => run_cache(&args[2..]),
        Some("train") => run_train(&args[2..]),
        other => die(&format!("unknown subcommand {other:?}\n{USAGE}")),
    }
}

fn draw(v: &[f32], temp: f32, state: u64) -> u32 {
    let max = v.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let sum: f64 = v.iter().map(|x| (((x - max) / temp) as f64).exp()).sum();
    let target = (state as f64 / u64::MAX as f64) * sum;
    let mut acc = 0f64;
    for (i, x) in v.iter().enumerate() {
        acc += (((x - max) / temp) as f64).exp();
        if acc >= target {
            return i as u32;
        }
    }
    (v.len() - 1) as u32
}

#[allow(clippy::too_many_arguments)]
fn cache_group(
    m: &Model,
    tk: &Tokenizer,
    ids: &[u32],
    answer: &str,
    group: usize,
    max_new: usize,
    temperature: f32,
    seed: u64,
    reward_kind: RewardKind,
) -> Group {
    let batch = llm_core::config::get().prefill_batch;
    let ctx = ids.len() + max_new + 8;
    if ctx > m.cfg.ctx {
        die(&format!(
            "prompt is {} tokens plus max-new {max_new}: needs {ctx} positions, the model holds {}",
            ids.len(),
            m.cfg.ctx
        ));
    }
    let mut rollouts = Vec::with_capacity(group);
    for r in 0..group {
        let mut kv = Kv::half(
            m.cfg.n_layer,
            ctx,
            m.cfg.n_head_kv * m.cfg.head_dim,
            m.cfg.n_head_kv * m.cfg.head_dim,
        );
        let mut logits = m
            .prefill(ids, &mut kv, None, batch)
            .unwrap_or_else(|e| die(&format!("prefill: {e}")));
        let mut state = seed.wrapping_add((r as u64).wrapping_mul(0x9e3779b97f4a7c15)) | 1;
        let mut sampled = Vec::with_capacity(max_new);
        let mut logprobs = Vec::with_capacity(max_new);
        for step in 0..max_new {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let next = draw(&logits, temperature, state);
            let lp = grpo::token_logprob(&logits, next, temperature)
                .unwrap_or_else(|e| die(&format!("logprob: {e}")));
            sampled.push(next);
            logprobs.push(lp);
            if step + 1 == max_new {
                break;
            }
            let pos = ids.len() + step;
            if pos >= ctx {
                break;
            }
            logits = m.forward_pooled(next, pos, &mut kv, None);
        }
        let text = tk.decode(&sampled);
        let reward = match reward_kind {
            RewardKind::Verifier => {
                if text.contains(answer) {
                    1.0
                } else {
                    0.0
                }
            }
            // A control arm. If a model improves as much with this reward as with the
            // verifier, the measured gain came from the optimizer or the base model, not
            // from the training signal.
            RewardKind::Random => {
                let mut h = seed ^ (r as u64).wrapping_mul(0x9e3779b97f4a7c15);
                h ^= h >> 33;
                h = h.wrapping_mul(0xff51afd7ed558ccd);
                h ^= h >> 33;
                (h & 1) as f32
            }
        };
        rollouts.push(Rollout {
            sampled,
            logprobs,
            reward,
            process_advantages: Vec::new(),
        });
    }
    Group {
        prompt: ids.to_vec(),
        rollouts,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RewardKind {
    Verifier,
    Random,
}

impl RewardKind {
    fn parse(s: &str) -> Result<Self, String> {
        match s {
            "verifier" => Ok(Self::Verifier),
            "random" => Ok(Self::Random),
            other => Err(format!("unknown reward {other:?}; use verifier or random")),
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Verifier => "verifier",
            Self::Random => "random",
        }
    }
}

fn run_cache(args: &[String]) {
    let model_path = need(args, "--model");
    let prompts_path = need(args, "--prompts");
    let out = need(args, "--out");
    let group: usize = number(args, "--group", 4);
    let max_new: usize = number(args, "--max-new", 64);
    let temperature: f32 = number(args, "--temperature", 1.0);
    let seed: u64 = number(args, "--seed", 7);
    let reward_kind = match value(args, "--reward") {
        None => RewardKind::Verifier,
        Some(v) => RewardKind::parse(&v).unwrap_or_else(|e| die(&e)),
    };
    if group < 2 {
        die("--group must be at least 2 (GRPO compares rollouts inside a group)");
    }
    if max_new == 0 {
        die("--max-new must be at least 1");
    }
    if !(temperature.is_finite() && temperature > 0.0) {
        die("--temperature must be finite and > 0");
    }
    let text = std::fs::read_to_string(&prompts_path)
        .unwrap_or_else(|e| die(&format!("read {prompts_path}: {e}")));
    let mut rows: Vec<(&str, &str)> = Vec::new();
    for (i, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let Some((prompt, answer)) = line.split_once('\t') else {
            die(&format!(
                "{prompts_path}:{}: expected prompt<TAB>answer",
                i + 1
            ));
        };
        let answer = answer.trim();
        if prompt.trim().is_empty() || answer.is_empty() {
            die(&format!(
                "{prompts_path}:{}: prompt and answer must both be non-empty",
                i + 1
            ));
        }
        rows.push((prompt, answer));
    }
    if rows.is_empty() {
        die(&format!("{prompts_path}: no prompt<TAB>answer rows"));
    }
    let m =
        Model::load(&model_path, false).unwrap_or_else(|e| die(&format!("load {model_path}: {e}")));
    let tk = Tokenizer::from_gguf(
        &Gguf::open(&model_path).unwrap_or_else(|e| die(&format!("open {model_path}: {e}"))),
    )
    .unwrap_or_else(|| die("no tokenizer.ggml.tokens in this file"));
    let t0 = Instant::now();
    let mut groups = Vec::with_capacity(rows.len());
    let mut seen: HashSet<Vec<u32>> = HashSet::new();
    for (prompt, answer) in rows {
        let ids = tk.encode_prompt(prompt);
        if !seen.insert(ids.clone()) {
            die("duplicate prompt token sequence; use one row per prompt");
        }
        groups.push(cache_group(
            &m,
            &tk,
            &ids,
            answer,
            group,
            max_new,
            temperature,
            seed,
            reward_kind,
        ));
    }
    let bytes = grpo::encode(&groups, temperature);
    std::fs::write(&out, &bytes).unwrap_or_else(|e| die(&format!("write {out}: {e}")));
    let tokens: usize = groups
        .iter()
        .flat_map(|g| g.rollouts.iter())
        .map(|r| r.sampled.len())
        .sum();
    let correct: usize = groups
        .iter()
        .flat_map(|g| g.rollouts.iter())
        .filter(|r| r.reward > 0.0)
        .count();
    let rollouts: usize = groups.iter().map(|g| g.rollouts.len()).sum();
    println!(
        "cache[{}]: {} prompts, {} rollouts, {} tokens, {}/{} correct, {} bytes, {:.2} s -> {out}",
        reward_kind.name(),
        groups.len(),
        rollouts,
        tokens,
        correct,
        rollouts,
        bytes.len(),
        t0.elapsed().as_secs_f64()
    );
}

fn reference_logprobs(
    model: &llm_core::train::Model<llm_core::train::Layer>,
    group: &Group,
    cfg: &Config,
) -> Vec<Option<Vec<f32>>> {
    group
        .rollouts
        .iter()
        .map(|r| {
            if r.sampled.is_empty() {
                return Some(Vec::new());
            }
            let mut seq: Vec<usize> = group.prompt.iter().map(|&v| v as usize).collect();
            seq.extend(r.sampled.iter().map(|&v| v as usize));
            let cache = model.forward(&seq);
            Some(
                grpo::logprobs_from_logits(
                    &cache.logits,
                    group.prompt.len(),
                    &r.sampled,
                    cfg.temperature,
                )
                .unwrap_or_else(|e| die(&format!("reference logprobs: {e}"))),
            )
        })
        .collect()
}

fn baseline_values(
    model: &mut llm_core::train::Model<llm_core::train::Layer>,
    group: &Group,
    w_v: &[f32],
) -> Vec<f32> {
    let mut values = Vec::with_capacity(group.rollouts.len());
    for rollout in &group.rollouts {
        let mut seq: Vec<usize> = group.prompt.iter().map(|&v| v as usize).collect();
        seq.extend(rollout.sampled.iter().map(|&v| v as usize));
        let cache = model.forward(&seq);
        let hlast = &cache.hf[seq.len() - 1];
        values.push(hlast.iter().zip(w_v).map(|(a, b)| a * b).sum::<f32>());
    }
    values
}

fn load_groups(cache_path: &str) -> (Vec<Group>, f32) {
    let bytes =
        std::fs::read(cache_path).unwrap_or_else(|e| die(&format!("read {cache_path}: {e}")));
    let (groups, temperature) =
        grpo::decode(&bytes).unwrap_or_else(|e| die(&format!("{cache_path}: {e}")));
    if groups.is_empty() {
        die(&format!("{cache_path}: no groups"));
    }
    if groups.iter().any(|g| g.rollouts.is_empty()) {
        die(&format!("{cache_path}: a group has no rollouts"));
    }
    (groups, temperature)
}

fn value_hidden_grad(
    hlast: &[f32],
    dim: usize,
    seq_len: usize,
    w_v: &[f32],
    reward: f32,
    weight: f32,
    dw_v: &mut [f32],
) -> (Vec<Vec<f32>>, f32) {
    let (vloss, dh, dw) = value_loss_and_grad(hlast, w_v, reward, weight);
    let mut dhf = vec![vec![0f32; dim]; seq_len];
    dhf[seq_len - 1] = dh;
    for (a, b) in dw_v.iter_mut().zip(dw) {
        *a += b;
    }
    (dhf, vloss)
}

fn trainable_groups(groups: &[Group], filter_same_reward: bool) -> Vec<usize> {
    if !filter_same_reward {
        return (0..groups.len()).collect();
    }
    let same_reward: Vec<usize> = groups
        .iter()
        .enumerate()
        .filter(|(_, g)| {
            let first = g.rollouts[0].reward;
            g.rollouts.iter().all(|r| r.reward == first)
        })
        .map(|(i, _)| i)
        .collect();
    if same_reward.len() == groups.len() {
        die(&format!(
            "all {} groups have identical rewards; nothing to train",
            groups.len()
        ));
    }
    if !same_reward.is_empty() {
        println!(
            "filter: skipped {} of {} groups with identical rewards",
            same_reward.len(),
            groups.len()
        );
    }
    (0..groups.len())
        .filter(|i| !same_reward.contains(i))
        .collect()
}

struct TrainOpts {
    lr: f32,
    steps: usize,
    cfg: Config,
    adv: Advantage,
    adv_given: bool,
    value_head: bool,
    v_weight: f32,
    filter_same_reward: bool,
    moments4: bool,
    quant: Quant,
}

fn parse_train_opts(args: &[String], cache_temperature: f32) -> TrainOpts {
    let clip_low: f32 = number(args, "--clip-low", 0.01);
    let clip_high: f32 = number(args, "--clip-high", 0.01);
    let kl_beta: f32 = number(args, "--kl-beta", 0.001);
    let temperature = match value(args, "--temperature") {
        Some(_) => {
            let t = number(args, "--temperature", 1.0);
            if (t - cache_temperature).abs() > 1e-6 * cache_temperature.max(1.0) {
                die(&format!(
                    "--temperature {t} does not match the cache sampling temperature {cache_temperature}"
                ))
            }
            t
        }
        None => cache_temperature,
    };
    let adv_given = value(args, "--adv").is_some();
    let adv = match value(args, "--adv") {
        None => Advantage::GroupNorm,
        Some(v) => Advantage::parse(&v).unwrap_or_else(|e| die(&e)),
    };
    let filter_same_reward = args.iter().any(|a| a == "--filter-same-reward");
    let cfg = Config {
        clip_low,
        clip_high,
        kl_beta,
        temperature,
    };
    cfg.check().unwrap_or_else(|e| die(&e));
    TrainOpts {
        lr: number(args, "--lr", 1e-3),
        steps: number(args, "--steps", 10),
        cfg,
        adv,
        adv_given,
        value_head: args.iter().any(|a| a == "--value-head"),
        v_weight: number(args, "--v-weight", 0.5),
        filter_same_reward,
        moments4: args.iter().any(|a| a == "--moments4"),
        quant: match value(args, "--quant").as_deref() {
            None | Some("f32") => Quant::F32,
            Some("q4k") => Quant::Q4K,
            Some(other) => die(&format!("--quant {other}: the only values are q4k and f32")),
        },
    }
}

fn refs_for(
    model: &llm_core::train::Model<llm_core::train::Layer>,
    groups: &[Group],
    cfg: &Config,
) -> Vec<Vec<Option<Vec<f32>>>> {
    if cfg.kl_beta > 0.0 {
        groups
            .iter()
            .map(|g| reference_logprobs(model, g, cfg))
            .collect()
    } else {
        Vec::new()
    }
}

fn step_advantages(
    model: &mut llm_core::train::Model<llm_core::train::Layer>,
    group: &Group,
    w_v: &[f32],
    value_head: bool,
    adv_given: bool,
    adv_kind: Advantage,
) -> Vec<f32> {
    let rewards: Vec<f32> = group.rollouts.iter().map(|r| r.reward).collect();
    if value_head && !adv_given {
        let values = baseline_values(model, group, w_v);
        rewards.iter().zip(&values).map(|(r, v)| r - v).collect()
    } else {
        grpo::advantages(&rewards, adv_kind)
    }
}

fn run_train(args: &[String]) {
    let student = need(args, "--student");
    let cache_path = need(args, "--cache");
    let save = need(args, "--save");
    let (groups, cache_temperature) = load_groups(&cache_path);
    let TrainOpts {
        lr,
        steps,
        cfg,
        adv,
        adv_given,
        value_head,
        v_weight,
        filter_same_reward,
        moments4,
        quant,
    } = parse_train_opts(args, cache_temperature);
    let trainable = trainable_groups(&groups, filter_same_reward);
    let mut model =
        load_for_training(&student, None).unwrap_or_else(|e| die(&format!("load {student}: {e}")));
    let mut w_v = vec![0f32; model.d];
    let mut opt_v = AdamW::new(model.d, lr);
    let refs = refs_for(&model, &groups, &cfg);
    let mut opt = if moments4 {
        AdamW::new_4bit(model.n_params(), lr)
    } else {
        AdamW::new(model.n_params(), lr)
    };
    let t0 = Instant::now();
    let mut last_loss = 0f32;
    for step in 0..steps {
        let gi = trainable[step % trainable.len()];
        let group = &groups[gi];
        let adv = step_advantages(&mut model, group, &w_v, value_head, adv_given, adv);
        let mut v_loss_step = 0f32;
        let mut dw_v = vec![0f32; model.d];
        // Each rollout averages over its own response tokens, then rollouts average equally in the
        // group: weight = 1 / (non-empty rollouts * tokens_in_this_rollout). A token-shared weight
        // would give a length-3 rollout three times the group mass of a length-1 rollout.
        let nonempty = grpo::nonempty_rollouts(group);
        let total_tokens: usize = group.rollouts.iter().map(|r| r.sampled.len()).sum();
        if nonempty == 0 {
            die(&format!("step {step}: group {gi} has zero response tokens"));
        }
        let mut total_grad = vec![0f32; model.n_params()];
        let mut loss = 0f32;
        let mut kl = 0f32;
        let mut ratio = 0f32;
        for (ri, rollout) in group.rollouts.iter().enumerate() {
            let weight = grpo::sample_weight(rollout, nonempty);
            let mut seq: Vec<usize> = group.prompt.iter().map(|&v| v as usize).collect();
            seq.extend(rollout.sampled.iter().map(|&v| v as usize));
            let cache = model.forward(&seq);
            let reference = if cfg.kl_beta > 0.0 {
                refs[gi][ri].as_deref()
            } else {
                None
            };
            let (stats, dlogits) = grpo::rollout_loss_and_grad(
                &cache.logits,
                group.prompt.len(),
                rollout,
                reference,
                adv[ri],
                &cfg,
                weight,
            )
            .unwrap_or_else(|e| die(&format!("step {step} rollout {ri}: {e}")));
            loss += stats.loss;
            kl += stats.kl;
            ratio += stats.ratio;
            let (dhf, vloss) = if value_head {
                let hlast = &cache.hf[seq.len() - 1];
                value_hidden_grad(
                    hlast,
                    model.d,
                    seq.len(),
                    &w_v,
                    rollout.reward,
                    v_weight,
                    &mut dw_v,
                )
            } else {
                (vec![vec![0f32; model.d]; seq.len()], 0f32)
            };
            v_loss_step += vloss;
            let grads = model.backward_with_hidden(&cache, &dlogits, &dhf);
            grads.add_into(&mut total_grad);
            drop(grads);
            drop(cache);
            drop(dlogits);
        }
        let norm = total_grad.iter().map(|g| g * g).sum::<f32>().sqrt();
        if norm > 1.0 {
            let k = 1.0 / norm;
            for g in total_grad.iter_mut() {
                *g *= k;
            }
        }
        let mut params = model.flatten();
        opt.step(&mut params, &total_grad);
        model.unflatten(&params);
        if value_head {
            opt_v.lr = lr;
            opt_v.step(&mut w_v, &dw_v);
        }
        last_loss = loss;
        let vtxt = if value_head {
            format!(" v_loss {v_loss_step:.6}")
        } else {
            String::new()
        };
        println!(
            "step {step} group {gi}: loss {loss:.6} kl {kl:.6} ratio {ratio:.4} grad_norm {norm:.4}{vtxt} tokens {total_tokens} rollouts {nonempty}"
        );
    }
    println!(
        "grpo: {} steps, last loss {last_loss:.6}, adv {}, {:.2} s",
        steps,
        adv.name(),
        t0.elapsed().as_secs_f64()
    );
    match save_for_training_with(&model, &student, &save, quant) {
        Ok(n) => println!("saved: {save} ({n} bytes)"),
        Err(e) => die(&format!("save {save}: {e}")),
    }
}

#[cfg(test)]
mod reward_kind_tests {
    use super::RewardKind;

    #[test]
    fn parses_both_arms_and_rejects_the_rest() {
        assert_eq!(RewardKind::parse("verifier"), Ok(RewardKind::Verifier));
        assert_eq!(RewardKind::parse("random"), Ok(RewardKind::Random));
        assert!(RewardKind::parse("shrinking").is_err());
    }

    #[test]
    fn the_random_arm_is_reproducible_from_the_seed() {
        // Two caches built with the same seed must be the same control arm, otherwise the
        // comparison against the verifier arm measures sampler noise instead.
        let draw = |seed: u64, r: usize| {
            let mut h = seed ^ (r as u64).wrapping_mul(0x9e3779b97f4a7c15);
            h ^= h >> 33;
            h = h.wrapping_mul(0xff51afd7ed558ccd);
            h ^= h >> 33;
            (h & 1) as f32
        };
        assert_eq!(draw(7, 0), draw(7, 0));
        assert_ne!(draw(7, 0), draw(8, 0));
        let half = (0..64).filter(|r| draw(7, *r) == 1.0).count();
        assert!((20..=44).contains(&half), "32 of 64 expected, got {half}");
    }
}

#[cfg(test)]
mod value_head_tests {
    use super::value_loss_and_grad;

    #[test]
    fn value_head_gradients_match_finite_differences() {
        let h = [0.1f32, -0.4, 0.7];
        let w = [0.2f32, 0.5, -0.3];
        let (reward, weight) = (1.0f32, 0.5f32);
        let (l, dh, dw) = value_loss_and_grad(&h, &w, reward, weight);
        let only = |h: &[f32], w: &[f32]| value_loss_and_grad(h, w, reward, weight).0;
        let eps = 1e-3f32;
        for i in 0..3 {
            let mut hp = h;
            hp[i] += eps;
            let mut hm = h;
            hm[i] -= eps;
            let num = (only(&hp, &w) - only(&hm, &w)) / (2.0 * eps);
            assert!(
                (dh[i] - num).abs() < 2e-3 * num.abs().max(1.0),
                "dh[{i}] {} vs {num}",
                dh[i]
            );
            let mut wp = w;
            wp[i] += eps;
            let mut wm = w;
            wm[i] -= eps;
            let num = (only(&h, &wp) - only(&h, &wm)) / (2.0 * eps);
            assert!(
                (dw[i] - num).abs() < 2e-3 * num.abs().max(1.0),
                "dw[{i}] {} vs {num}",
                dw[i]
            );
        }
        assert!(l >= 0.0 && l.is_finite());
    }
}
