//! End to end generation: prompt in, text out, tokens per second printed.
//!
//! usage: llm-gen <model.gguf> "<prompt>" [n_predict] [temperature]

use std::time::Instant;

use llm_core::model::{Kv, Model};
use llm_core::pool::Pool;
use llm_core::tokenizer::Tokenizer;
use llm_core::Gguf;

#[path = "../usage.rs"]
mod usage;

fn main() {
    if usage::version("llm-gen") {
        return;
    }
    if usage::asked() {
        usage::print(
            "llm-gen",
            "llm-gen <model.gguf> <prompt> [n_predict] [temperature]",
            "temperature 0 is greedy; env switches are in the README",
        );
        return;
    }
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: llm-gen <model.gguf> \"<prompt>\" [n_predict] [temperature]");
        std::process::exit(2);
    }
    let path = &args[1];
    let prompt = &args[2];
    // One line saying what the engine actually chose: which instruction set the dispatch took and
    // how many workers. Without it a tok/s number cannot be compared between machines.
    for d in llm_core::pool::devices() {
        eprintln!("[device {} simd={} workers={}]", d.name, d.simd, d.workers);
    }
    // A tok/s number on a GPU is only comparable together with the card's memory, and the
    // only honest source for it is the driver. Printed before the model loads, so it is the
    // idle figure, and again at the end, so both ends of the run are on the record.
    #[cfg(all(feature = "cuda", unix))]
    if let Some(info) = llm_core::cuda::device_info() {
        eprintln!("[cuda device 0: {info}]");
    }
    #[cfg(all(feature = "cuda", unix))]
    if let Some((free, total)) = llm_core::cuda::vram_bytes() {
        eprintln!(
            "[vram idle {:.2} / {:.2} GiB free]",
            free as f64 / 1073741824.0,
            total as f64 / 1073741824.0
        );
    }
    // A typo in a number used to fall back to the default without a word, so `llm-gen m "p" 9б`
    // measured 32 tokens and reported it as a reading. This tool exists to produce numbers;
    // a number nobody asked for is worse than an error.
    fn number<T: std::str::FromStr>(args: &[String], at: usize, fallback: T, what: &str) -> T {
        match args.get(at) {
            None => fallback,
            Some(s) => match s.parse() {
                Ok(v) => v,
                Err(_) => {
                    eprintln!("llm-gen: {what} must be a number, got {s:?}");
                    std::process::exit(2);
                }
            },
        }
    }
    let n_predict: usize = number(&args, 3, 32, "n_predict");
    let temp: f32 = number(&args, 4, 0.0, "temperature");
    // A fifth argument pins the generated tokens: `llm-gen model prompt 8 0 245,3787,344`. Two engines
    // that pick a different token at step 4 cannot be compared after it, because the contexts differ;
    // forcing the reference engine's own tokens keeps every step on the same path.
    let forced: Vec<u32> = match args.get(5) {
        // An empty string is how a caller skips this positional argument when it only wants a later flag.
        None => Vec::new(),
        Some(s) if s.trim().is_empty() => Vec::new(),
        Some(s) => s
            .split(',')
            .map(|t| match t.trim().parse::<u32>() {
                Ok(v) => v,
                Err(_) => {
                    eprintln!("llm-gen: forced token {t:?} is not a number");
                    std::process::exit(2);
                }
            })
            .collect(),
    };
    if !(0.0..=4.0).contains(&temp) {
        eprintln!("llm-gen: temperature must be between 0 and 4, got {temp}");
        std::process::exit(2);
    }

    let g = match Gguf::open(path) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("open failed: {e}");
            std::process::exit(1);
        }
    };
    let tok = match Tokenizer::from_gguf(&g) {
        Some(t) => t,
        None => {
            eprintln!("no tokenizer in this GGUF");
            std::process::exit(1);
        }
    };
    drop(g);

    let t0 = Instant::now();
    let model = match Model::load(path, llm_core::config::get().force_raw) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("load failed: {e}");
            std::process::exit(1);
        }
    };
    let load_s = t0.elapsed().as_secs_f64();
    let cfg = model.cfg.clone();
    let ctx = cfg.ctx.min(llm_core::config::max_ctx());
    eprintln!(
        "loaded in {load_s:.1} s: {} layers, {} heads ({} kv), dim {}, vocab {}",
        cfg.n_layer, cfg.n_head, cfg.n_head_kv, cfg.n_embd, cfg.vocab
    );
    eprintln!("tokenizer: {} merges, eos {}", tok.n_merges(), tok.eos);
    // A weight reaches the device only when the first matvec touches it, and that first sight
    // costs a full dequantise plus an upload. Measured on a T4, prefill is flat in prompt length
    // because of it: 2.17 s for one token, 2.38 s for nineteen. Paying it here keeps it out of
    // the prefill number and makes the cost visible instead of buried in the first token.
    #[cfg(all(feature = "cuda", unix))]
    {
        let t = Instant::now();
        let (visited, uploaded, bytes) = llm_core::cuda::warm_weights(&model);
        if visited > 0 {
            eprintln!(
                "[cuda weights at load: {uploaded} of {visited} matrices uploaded, {:.0} MiB, {:.2} s]",
                bytes as f64 / 1048576.0,
                t.elapsed().as_secs_f64()
            );
        }
    }

    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    // Unset means "leave the machine usable"; LLM_RS_THREADS=0 means single thread.
    let threads = llm_core::pool::workers_for(cores, llm_core::config::get().threads);
    let pool = if threads > 1 {
        llm_core::pool::lower_priority();
        Some(Pool::new(threads))
    } else {
        None
    };
    if let Some(p) = &pool {
        eprintln!(
            "threads: {} + caller ({} logical cores, {} left for the system)",
            p.size(),
            cores,
            cores - p.size() - 1
        );
    } else {
        eprintln!("threads: 1 of {cores} logical cores");
    }
    // `--routing <file>`: one line per expert picked, `layer,index`, in the order the model touched them.
    let routing_path = args
        .iter()
        .position(|a| a == "--routing")
        .and_then(|i| args.get(i + 1))
        .cloned();
    let mut routing_log: Vec<llm_core::expert_cache::ExpertId> = Vec::new();
    // `--speculate <k>`: draft k tokens from a layer slice of this model and verify them in one pass. The flag
    // takes a value, so it is parsed by name instead of position.
    let spec_k: usize = match args.iter().position(|a| a == "--speculate") {
        Some(i) => match args.get(i + 1).and_then(|v| v.parse().ok()) {
            Some(k) => k,
            None => {
                eprintln!("llm-gen: --speculate needs a number of draft tokens");
                std::process::exit(2);
            }
        },
        None => 0,
    };
    // `--spec-adaptive`: read `--speculate <k>` as a ceiling and let the run find the window that pays, instead
    // of drafting k tokens on every round whether or not the target keeps them. The search and its three
    // noise rules live in `llm_core::spec_policy`.
    let spec_adaptive = args.iter().any(|a| a == "--spec-adaptive");
    if spec_adaptive && spec_k == 0 {
        eprintln!("llm-gen: --spec-adaptive needs --speculate <ceiling>");
        std::process::exit(2);
    }
    // `--spec-batched`: verify the whole draft in one target pass instead of one pass per drafted token. The
    // rows come from `Model::prefill_rows`, which keeps the logit row at every position the stack just scored.
    let spec_batched = args.iter().any(|a| a == "--spec-batched");
    if spec_batched && spec_k == 0 {
        eprintln!("llm-gen: --spec-batched needs --speculate <k>");
        std::process::exit(2);
    }

    // `--draft-source ngram` drafts from an n-gram index of the prompt instead of a layer slice, which costs no
    // model at all. The published comparison has it beating a trained draft head on code editing, and the
    // acceptance measured on this engine's own source is 25-59% depending on order.
    let draft_ngram: bool = args
        .iter()
        .position(|a| a == "--draft-source")
        .and_then(|i| args.get(i + 1))
        .map(|v| v == "ngram")
        .unwrap_or(false);
    let draft_order: usize = args
        .iter()
        .position(|a| a == "--draft-order")
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse().ok())
        .unwrap_or(5);
    // `--spec-floor <0..1>`: acceptance below which speculation is turned off. 0 keeps it on forever.
    let spec_floor: f64 = match args.iter().position(|a| a == "--spec-floor") {
        Some(i) => args.get(i + 1).and_then(|v| v.parse().ok()).unwrap_or(0.4),
        None => 0.4,
    };
    let spec_depth: usize = match args.iter().position(|a| a == "--draft-layers") {
        Some(i) => args.get(i + 1).and_then(|v| v.parse().ok()).unwrap_or(0),
        None => (cfg.n_layer / 2).max(1),
    };
    // Only the target cache follows `LLM_RS_KV`: the draft cache is short lived and its scores
    // never reach a token.
    let mut kv = Kv::build(
        &llm_core::config::get(),
        cfg.n_layer,
        ctx,
        cfg.n_head_kv * cfg.head_dim,
        cfg.n_head_kv * cfg.head_dim,
        cfg.head_dim,
    );
    if llm_core::config::get().mem {
        // Budget the engine itself accounts for, so a gate can judge peak RSS against it.
        let model_mb = std::fs::metadata(path)
            .map(|m| m.len() as f64 / 1e6)
            .unwrap_or(0.0);
        // Budget at full context: `bytes_used` reads the length, which is still zero here.
        let kv_mb = kv.bytes_at(cfg.n_layer, ctx) as f64 / 1e6;
        eprintln!(
            "mem model={model_mb:.1} MB kv={kv_mb:.1} MB ctx={ctx} layout={}",
            if kv.is_packed() { "k8v4" } else { "f16" }
        );
    }
    let ids = tok.encode_prompt(prompt);
    eprintln!(
        "prompt: {} chars -> {} tokens: {:?}",
        prompt.chars().count(),
        ids.len(),
        ids
    );

    // A session file turns the second turn into a sentence instead of a whole prompt: the tokens
    // already past the model come back with the cache they own.
    let state_path = llm_core::config::state_path();
    let mut start = 0usize;
    if let Some(p) = state_path.as_ref() {
        match llm_core::state::load(p, ctx, cfg.n_head_kv * cfg.head_dim) {
            Ok(saved) => {
                // Longest shared prefix, not equality: the saved tokens usually carry text the
                // model generated, which the next prompt does not repeat. Trimming the cache to
                // the shared part keeps the positions that still describe this prompt.
                let common = saved
                    .tokens
                    .iter()
                    .zip(ids.iter())
                    .take_while(|(a, b)| a == b)
                    .count();
                if common > 0 {
                    start = common;
                    kv = llm_core::model::Kv::Half(saved.kv);
                    kv.set_len(common);
                    eprintln!(
                        "state: reusing {start} of {} saved tokens from {}",
                        saved.tokens.len(),
                        p.display()
                    );
                } else {
                    eprintln!("state: {} shares no prefix, ignoring", p.display());
                }
            }
            Err(e) => eprintln!("state: {} not loaded: {e}", p.display()),
        }
    }
    // One position has to go through the model to produce logits, so a fully reused prompt still
    // prefills its last token rather than nothing.
    if start >= ids.len() {
        start = ids.len().saturating_sub(1);
    }

    let batch = llm_core::config::get().prefill_batch;
    // `LLM_RS_I8=1` sends the prompt through the batched integer pass instead. The repack is a load
    // cost, 657-660 ms on this box, so it is built before the clock starts: charging it to the
    // prompt pass reported 0.85 s for a pass that takes 0.17 s, and the production gate read that
    // as first-token latency. The pass itself is unchanged; only what the timer covers is.
    let t_i8 = Instant::now();
    let i8w = if llm_core::config::get().i8_prefill {
        Some(llm_core::model::I8Weights::build(&model))
    } else {
        None
    };
    if i8w.is_some() {
        eprintln!(
            "int8 repack: {:.0} ms",
            t_i8.elapsed().as_secs_f64() * 1000.0
        );
    }
    let t1 = Instant::now();
    let ran = model.prefill_best(i8w.as_ref(), &ids[start..], &mut kv, pool.as_ref(), batch);
    let mut logits = match ran {
        Ok(v) => v,
        Err(e) => {
            // A prompt the engine cannot take is a user error, not a crash: say what is wrong
            // and exit with a code a script can read.
            eprintln!("llm-gen: {e}");
            std::process::exit(2);
        }
    };
    let prefill_s = t1.elapsed().as_secs_f64();

    // `LLM_RS_DUMP_LOGITS=path` appends the f32 logits of every decoding step, so two builds
    // can be compared token by token instead of by eyeballing the text.
    let dump = llm_core::config::get().dump_logits;
    // A dump that cannot be written used to disappear without a word: the flag was set, the
    // file was missing, and every comparison built on it measured an empty file. Refuse instead.
    let mut dump_file = match dump {
        Some(p) => match std::fs::File::create(p) {
            Ok(f) => Some(f),
            Err(e) => {
                eprintln!("llm-gen: cannot write logits to {p}: {e}");
                std::process::exit(2);
            }
        },
        None => None,
    };
    let dump_step = |v: &[f32], f: &mut Option<std::fs::File>| {
        use std::io::Write;
        if let Some(fh) = f {
            let mut bytes = Vec::with_capacity(v.len() * 4);
            for x in v {
                bytes.extend_from_slice(&x.to_le_bytes());
            }
            let _ = fh.write_all(&bytes);
        }
    };

    let mut out_ids = Vec::new();
    let mut rng = 0x9e3779b97f4a7c15u64;
    let t2 = Instant::now();
    if spec_k > 0 && forced.is_empty() && routing_path.is_none() {
        // Speculative path: the draft is the first `spec_depth` layers of this model, verification is one
        // `prefill` pass over the draft, and the accepted tokens are committed to `out_ids` in order.
        use llm_core::speculative::{NgramDraft, SliceDraft, SpeculationGate};
        // An n-gram draft needs no model at all: its index is the prompt, plus whatever the run has produced.
        // The index is built once here and rebuilt never, so a proposal that walks past what was committed at
        // build time simply stops; `verify` rejects anything wrong and the round continues.
        let ngram_index = if draft_ngram {
            // One order, not two: measured on this engine's source, a 3+6 pair scored 48.3/37.4/55.9% where a
            // single order 5 scored 53.4/48.0/58.6%. The flag is the order; `--draft-order 5` is the default.
            let d = NgramDraft::with_orders(&ids, draft_order, draft_order);
            let (s_keys, l_keys) = d.entries();
            eprintln!("draft: n-gram, order {draft_order}, {s_keys} + {l_keys} keys");
            Some(d)
        } else {
            None
        };
        let draft = match SliceDraft::new(&model, spec_depth) {
            Some(d) => d,
            None => {
                // A model whose forward is not the Llama block has no layers to slice: its attention and mixture
                // live in a block of their own. Say so instead of running a draft that proposes nothing useful.
                eprintln!(
                    "llm-gen: --speculate needs a model whose layers are sliceable; this one has {}",
                    model.layers.len()
                );
                std::process::exit(2);
            }
        };
        let mut draft_kv = Kv::half(
            cfg.n_layer,
            ctx,
            cfg.n_head_kv * cfg.head_dim,
            cfg.n_head_kv * cfg.head_dim,
        );
        let mut committed: Vec<u32> = ids.clone();
        let (mut accepted, mut drafted, mut rounds) = (0usize, 0usize, 0usize);
        // The gate watches acceptance and gives up when the draft stops paying. Measured on this box, a draft
        // the same size as the target ran 812 tok/s against 2112 for greedy, so a run that keeps drafting past
        // a collapsed acceptance is spending what it hoped to save. `--spec-floor 0` never turns it off.
        let mut gate = SpeculationGate::new(spec_floor, 3);
        // Adaptive window: `spec_k` is the ceiling and the run starts there, probing downward. On this engine a
        // round costs one target pass per drafted token plus one draft pass, so a small window is not cheap to
        // try: measured at 4 cores, k=1 rounds ran the same 96 tokens in 9.7 s against 3.8 s at k=4, because
        // every round still pays two target passes to advance one token. Probing up from 1 would spend the run
        // paying that to learn what the ceiling already gives.
        let mut policy: Option<llm_core::spec_policy::DraftPolicy> = if spec_adaptive {
            Some(llm_core::spec_policy::DraftPolicy::new(spec_k).with_initial(spec_k))
        } else {
            None
        };
        let mut fell_back = false;
        // `kv` holds every prompt position; the draft scores the last one itself

        while committed.len() < ids.len() + n_predict {
            let round_start = Instant::now();
            let want_k = policy.as_ref().map_or(spec_k, |p| p.k());
            // the first proposal comes from the row we already have; later ones from a forward pass
            let draft_tokens: Vec<u32> = if let Some(ix) = ngram_index.as_ref() {
                // no model, no cache, no priming: one lookup per proposed token
                let want = (ids.len() + n_predict - committed.len()).min(want_k);
                ix.propose(&committed, want)
            } else {
                let want = (ids.len() + n_predict - committed.len()).min(want_k);
                draft_kv.truncate(committed.len() - 1);
                let mut look = committed.clone();
                let mut out = Vec::with_capacity(want);
                // prime the draft cache with every committed token except the last
                for (i, t) in committed[..committed.len() - 1].iter().enumerate() {
                    model.forward_layers(*t, i, spec_depth, &mut draft_kv);
                }
                // The first proposal has to come from the draft's own pass. Taking the prefill's row instead
                // mixes two different models: that row is the full stack's, and with `spec_depth < n_layer`
                // the draft is a shorter function. Measured as `1/18` accepted at full depth before this.
                let first = {
                    let lg = model.forward_layers(
                        *committed.last().expect("non-empty"),
                        committed.len() - 1,
                        spec_depth,
                        &mut draft_kv,
                    );
                    llm_core::speculative::argmax(&lg)
                };
                out.push(first);
                look.push(first);
                while out.len() < want {
                    let lg = model.forward_layers(
                        *look.last().expect("non-empty"),
                        look.len() - 1,
                        spec_depth,
                        &mut draft_kv,
                    );
                    let t = llm_core::speculative::argmax(&lg);
                    out.push(t);
                    look.push(t);
                }
                let _ = draft.depth();
                out
            };
            if draft_tokens.is_empty() {
                // Nothing to verify: the index has no continuation for this context. Drafting cannot help, so
                // this round is one greedy token — the same thing the gate does, for the same reason, without
                // spending three rounds discovering that the index does not cover this text.
                let last = *committed.last().expect("non-empty");
                let row = model.forward_pooled(last, committed.len() - 1, &mut kv, pool.as_ref());
                let t = llm_core::speculative::argmax(&row);
                committed.push(t);
                out_ids.push(t);
                gate.record(0, 0);
                rounds += 1;
                if let Some(p) = policy.as_mut() {
                    // drafted == 0: the policy ignores this round rather than reading it as a zero
                    p.observe(0, 0, round_start.elapsed().as_secs_f64() * 1000.0);
                    p.choose();
                }
                if t == tok.eos {
                    break;
                }
                continue;
            }
            drafted += draft_tokens.len();
            // Two ways to score the draft. By default `forward` runs once per position on the shared cache,
            // which is what `prefill` does without batching. `--spec-batched` scores the prefix token and every
            // draft token in one pass instead, and costs the same head matvecs but one layer stack.
            let prefix_last = *committed.last().expect("non-empty");
            kv.truncate(committed.len() - 1);
            let rows = if spec_batched {
                // One pass over the prefix token plus every draft token. `prefill_rows` keeps a row at each
                // scored position, which is what `verify` compares the draft against, so the stack runs once
                // for k+1 tokens instead of k+1 times.
                let mut batch = Vec::with_capacity(draft_tokens.len() + 1);
                batch.push(prefix_last);
                batch.extend_from_slice(&draft_tokens);
                let n_batch = batch.len();
                match model.prefill_rows(&batch, &mut kv, pool.as_ref(), n_batch) {
                    Ok(rows) => rows,
                    Err(e) => {
                        eprintln!("llm-gen: batched verify failed: {e}");
                        std::process::exit(2);
                    }
                }
            } else {
                let mut rows = Vec::with_capacity(draft_tokens.len() + 1);
                rows.push(model.forward_pooled(
                    prefix_last,
                    committed.len() - 1,
                    &mut kv,
                    pool.as_ref(),
                ));
                for (i, t) in draft_tokens.iter().enumerate() {
                    rows.push(model.forward_pooled(
                        *t,
                        committed.len() + i,
                        &mut kv,
                        pool.as_ref(),
                    ));
                }
                rows
            };
            let a = match llm_core::speculative::verify(&draft_tokens, &rows) {
                Ok(a) => a,
                Err(e) => {
                    eprintln!("llm-gen: verify failed: {e}");
                    std::process::exit(2);
                }
            };
            for t in a.tokens {
                if committed.len() < ids.len() + n_predict {
                    committed.push(t);
                    out_ids.push(t);
                }
            }
            kv.truncate(committed.len());
            accepted += a.from_draft;
            rounds += 1;
            if let Some(p) = policy.as_mut() {
                p.observe(
                    draft_tokens.len(),
                    a.from_draft,
                    round_start.elapsed().as_secs_f64() * 1000.0,
                );
                p.choose();
            }
            if !gate.record(draft_tokens.len(), a.from_draft) {
                fell_back = true;
                break;
            }
            let _ = start;
            if committed.last().copied() == Some(tok.eos) {
                break;
            }
        }
        if fell_back {
            // the gate closed before the budget was spent, so finish the run the plain way on the same cache
            while out_ids.len() < n_predict && committed.len() < ids.len() + n_predict {
                let last = *committed.last().expect("non-empty");
                let row = model.forward_pooled(last, committed.len() - 1, &mut kv, pool.as_ref());
                let t = llm_core::speculative::argmax(&row);
                committed.push(t);
                out_ids.push(t);
                if t == tok.eos {
                    break;
                }
            }
        }
        eprintln!(
            "speculative: {rounds} rounds, {accepted}/{drafted} draft tokens accepted = {:.2}, depth {spec_depth}{}",
            accepted as f64 / drafted.max(1) as f64,
            if fell_back { ", gate turned speculation off" } else { "" }
        );
        if let Some(p) = &policy {
            let seen: Vec<String> = p
                .measured()
                .iter()
                .map(|(k, g)| format!("k={k}:{g:.3}"))
                .collect();
            eprintln!(
                "draft window: settled on {} of max {} after {} judged rounds, accepted tok/ms {}",
                p.incumbent(),
                spec_k,
                p.rounds(),
                seen.join(" ")
            );
        }
    } else {
        for step in 0..n_predict {
            dump_step(&logits, &mut dump_file);
            let next = if let Some(t) = forced.get(step) {
                *t
            } else if temp <= 0.0 {
                argmax(&logits)
            } else {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                sample(&logits, temp, rng)
            };
            if next == tok.eos {
                break;
            }
            out_ids.push(next);
            let pos = ids.len() + step;
            if pos >= ctx {
                break;
            }
            // `--routing <file>` writes every routing decision of the run, which is what
            // `expert_cache::simulate` needs: a hit rate for a cache that was never asked to hold anything is
            // not a measurement.
            // The step's logits have to be *kept*: without this assignment the loop decodes every position
            // from the prompt's last row and emits the same token forever. Measured: greedy produced
            // `20,20,20,20` on a four-layer model whose real continuation was `20,42,183,145`, and the
            // speculative path — which does keep its rows — was blamed for the mismatch.
            logits = if routing_path.is_some() {
                let (l, mut log) = model.forward_routing(next, pos, &mut kv, pool.as_ref());
                routing_log.append(&mut log);
                l
            } else {
                model.forward_pooled(next, pos, &mut kv, pool.as_ref())
            };
        }
    }
    let gen_s = t2.elapsed().as_secs_f64();

    if let Some(path) = &routing_path {
        use std::io::Write;
        match std::fs::File::create(path) {
            Ok(mut f) => {
                for e in &routing_log {
                    let _ = writeln!(f, "{},{}", e.layer, e.index);
                }
                let sizes = [8usize, 16, 32, 64];
                let report = llm_core::expert_cache::simulate(&routing_log, &sizes);
                eprintln!(
                    "routing: {} decisions, {} distinct experts -> {path}",
                    report.calls, report.distinct
                );
                for (size, hits, calls) in &report.by_size {
                    eprintln!(
                        "  cache {size:3}: {hits}/{calls} hits = {:.1}%",
                        *hits as f64 / (*calls).max(1) as f64 * 100.0
                    );
                }
            }
            Err(e) => eprintln!("routing: cannot write {path}: {e}"),
        }
    }
    let text = tok.decode(&out_ids);
    eprintln!(
        "\n--- output ({:.2} s, {:.1} tok/s) ---",
        gen_s,
        out_ids.len() as f64 / gen_s.max(1e-9)
    );
    if llm_core::config::get().phase {
        println!("{}", llm_core::model::phase::dump());
    }
    println!("{text}");
    // A tok/s figure is a GPU figure only if the device actually executed the matvecs.
    // Printing the counters makes a silent fallback impossible to mistake for a slow GPU.
    #[cfg(all(feature = "cuda", unix))]
    {
        let (ran, missed) = llm_core::cuda::device_runs();
        if ran + missed > 0 {
            eprintln!("[cuda gemv on device {ran}, fell back {missed}]");
        }
    }
    eprintln!(
        "\nprefill {:.2} s for {} tokens ({:.1} tok/s), decode {} tokens",
        prefill_s,
        ids.len() - start,
        (ids.len() - start) as f64 / prefill_s.max(1e-9),
        out_ids.len()
    );
    #[cfg(all(feature = "cuda", unix))]
    if let Some((free, total)) = llm_core::cuda::vram_bytes() {
        eprintln!(
            "[vram after decode {:.2} / {:.2} GiB free]",
            free as f64 / 1073741824.0,
            total as f64 / 1073741824.0
        );
    }
    if let (Some(p), Some(half)) = (state_path.as_ref(), kv.as_half()) {
        let mut all = ids.clone();
        all.extend(out_ids.iter().copied());
        all.truncate(kv.len());
        match llm_core::state::save(p, &all, half) {
            Ok(bytes) => eprintln!(
                "state: wrote {} tokens, {bytes} bytes to {}",
                all.len(),
                p.display()
            ),
            Err(e) => eprintln!("state: {} not written: {e}", p.display()),
        }
    }
}

fn argmax(v: &[f32]) -> u32 {
    let mut best = 0usize;
    let mut bv = f32::NEG_INFINITY;
    for (i, x) in v.iter().enumerate() {
        if *x > bv {
            bv = *x;
            best = i;
        }
    }
    best as u32
}

fn sample(v: &[f32], temp: f32, rnd: u64) -> u32 {
    let mut m = f32::NEG_INFINITY;
    for x in v {
        if *x > m {
            m = *x;
        }
    }
    let mut sum = 0f64;
    let probs: Vec<f64> = v
        .iter()
        .map(|x| {
            let p = (((*x - m) / temp) as f64).exp();
            sum += p;
            p
        })
        .collect();
    let target = (rnd as f64 / u64::MAX as f64) * sum;
    let mut acc = 0f64;
    for (i, p) in probs.iter().enumerate() {
        acc += p;
        if acc >= target {
            return i as u32;
        }
    }
    (probs.len() - 1) as u32
}
