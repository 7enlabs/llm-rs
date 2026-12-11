//! Tests for the acceptance rules and the two rounds. A separate file because `speculative.rs` is at the size
//! limit and this is where the growth happens; the module is declared in `speculative` so `use super::*` still
//! sees the private helpers.

use super::*;

/// A row whose argmax is `want`, with the rest below it.
fn row(want: u32, vocab: usize) -> Vec<f32> {
    let mut r = vec![0.0f32; vocab];
    r[want as usize] = 10.0;
    r
}

/// A two-layer model small enough to run in a test. Hand built, because `Model::load` wants a gguf and the
/// point here is the draft's arithmetic, not the reader.
fn tiny_model() -> crate::model::Model {
    use crate::model::{Config, Layer, Mat, Model};
    fn mat(rows: usize, cols: usize, seed: u32) -> Mat {
        let mut st = seed;
        let mut data = Vec::with_capacity(rows * cols);
        for _ in 0..rows * cols {
            st = st.wrapping_mul(1103515245).wrapping_add(12345);
            data.push(((st >> 16) as f32 / 32768.0 - 1.0) * 0.1);
        }
        Mat::F32 { data, rows, cols }
    }
    let (n_embd, n_head, head_dim, n_ffn, n_layer, vocab) =
        (8usize, 2usize, 4usize, 8usize, 2usize, 16usize);
    let mut layers = Vec::new();
    for li in 0..n_layer {
        let s = (li as u32 + 1) * 100;
        layers.push(Layer {
            attn_norm: vec![1.0; n_embd],
            wq: mat(n_head * head_dim, n_embd, s),
            q_norm: None,
            wk: mat(head_dim, n_embd, s + 1),
            k_norm: None,
            wv: mat(head_dim, n_embd, s + 2),
            qbias: None,
            kbias: None,
            vbias: None,
            wo: mat(n_embd, n_head * head_dim, s + 3),
            ffn_norm: vec![1.0; n_embd],
            gate: mat(n_ffn, n_embd, s + 4),
            up: mat(n_ffn, n_embd, s + 5),
            down: mat(n_embd, n_ffn, s + 6),
        });
    }
    Model {
        cfg: Config {
            n_layer,
            n_head,
            n_head_kv: 1,
            head_dim,
            v_dim: head_dim,
            n_embd,
            n_ffn,
            eps: 1e-6,
            rope_base: 10_000.0,
            rope_interleaved: false,
            vocab,
            ctx: 32,
            sliding_window: 0,
            windowed: Vec::new(),
        },
        tok_embd: mat(vocab, n_embd, 7),
        output: None,
        layers,
        out_norm: vec![1.0; n_embd],
        phi2: None,
        gemma: None,
        ds2: None,
    }
}

/// The invariant: with a draft that is always right, the decoder produces exactly the drafted tokens, in
/// plain greedy order, and invents nothing.
#[test]
fn a_perfect_draft_is_kept_whole() {
    let draft = vec![7u32, 11, 13];
    let target = vec![row(7, 32), row(11, 32), row(13, 32)];
    let a = verify(&draft, &target).expect("verify");
    assert_eq!(
        a.tokens,
        vec![7, 11, 13],
        "every drafted token kept and nothing invented"
    );
    assert_eq!(a.from_draft, 3);
    assert!(a.full);
    assert_eq!(a.acceptance_rate(3), 1.0);
}

/// The bonus token comes from the row **after** the last accepted draft token. Taking the argmax of the
/// last draft row instead repeats the last draft token, which is the one mistake here that still produces
/// a sequence of valid tokens. This test exists because the first version of `verify` did exactly that and
/// the real-model run caught it as `[.., 26470, 26470]`.
#[test]
fn the_bonus_token_is_the_row_after_the_draft() {
    let draft = vec![7u32, 11];
    let target = vec![row(7, 32), row(11, 32), row(20, 32)];
    let a = verify(&draft, &target).expect("verify");
    assert_eq!(
        a.tokens,
        vec![7, 11, 20],
        "the third row decides the bonus, not the second"
    );
    assert_eq!(a.from_draft, 2);

    // with no third row there is no bonus and the pass ends cleanly
    let b = verify(&draft, &target[..2]).expect("verify");
    assert_eq!(b.tokens, vec![7, 11]);
    assert!(b.full);
}

/// A wrong draft token must be replaced by the target's choice, not kept. This is the bug that produces
/// text the model never generated while every test on shapes passes.
#[test]
fn a_rejected_token_is_replaced_by_the_targets_choice() {
    let draft = vec![7u32, 11, 13];
    let target = vec![row(7, 32), row(20, 32), row(13, 32)];
    let a = verify(&draft, &target).expect("verify");
    assert_eq!(
        a.tokens,
        vec![7, 20],
        "7 kept, 11 replaced by 20, 13 dropped"
    );
    assert_eq!(a.from_draft, 1);
    assert!(!a.full);
    assert_eq!(a.acceptance_rate(3), 1.0 / 3.0);
}

/// Rejection at the first token still yields one token: the target's. A decoder that returns nothing here
/// stalls the loop.
#[test]
fn a_draft_rejected_at_the_first_token_still_yields_one() {
    let draft = vec![7u32, 11];
    let target = vec![row(9, 32), row(11, 32)];
    let a = verify(&draft, &target).expect("verify");
    assert_eq!(a.tokens, vec![9]);
    assert_eq!(a.from_draft, 0);
    assert_eq!(a.acceptance_rate(2), 0.0);
}

/// Ties go to the lowest index, the same rule plain greedy decoding uses.
#[test]
fn ties_go_to_the_lowest_index() {
    let mut r = vec![0.0f32; 8];
    r[3] = 5.0;
    r[5] = 5.0;
    assert_eq!(argmax(&r), 3);
    let draft = vec![5u32];
    let a = verify(&draft, &[vec![0.0, 0.0, 0.0, 5.0, 0.0, 5.0, 0.0, 0.0]]).expect("verify");
    assert_eq!(
        a.tokens,
        vec![3],
        "the tie is resolved the way greedy resolves it"
    );
}

/// A row count other than k or k+1 is an error about the pass, not a rejection. Silently accepting the
/// shorter of the two would verify a draft against the wrong positions.
#[test]
fn a_length_disagreement_is_refused() {
    let e = verify(&[1, 2, 3], &[row(1, 8), row(2, 8)]).expect_err("3 drafts, 2 rows");
    assert!(e.why.contains("3 draft tokens"), "{}", e.why);
    assert!(
        verify(&[], &[]).is_err(),
        "an empty draft has nothing to verify"
    );
    assert!(verify(&[1], &[]).is_err());
    assert!(
        verify(&[1, 2], &[row(1, 8), row(2, 8), row(3, 8), row(4, 8)]).is_err(),
        "k+2 rows"
    );
}

/// The acceptance rate a benchmark reports is draft tokens kept over draft tokens proposed, and it has to
/// agree with the tokens actually appended.
#[test]
fn the_acceptance_rate_matches_the_tokens_appended() {
    for (kept, drafted) in [(0usize, 1usize), (0, 4), (2, 4), (4, 4)] {
        let draft: Vec<u32> = (0..drafted as u32).collect();
        let mut target: Vec<Vec<f32>> = draft.iter().map(|t| row(*t, 16)).collect();
        if kept < drafted {
            target[kept] = row(15, 16); // the first disagreement
        }
        let a = verify(&draft, &target).expect("verify");
        assert_eq!(a.from_draft, kept, "{kept}/{drafted}");
        let want_len = if kept < drafted { kept + 1 } else { kept };
        assert_eq!(a.tokens.len(), want_len, "{kept}/{drafted}");
        assert!((a.acceptance_rate(drafted) - kept as f64 / drafted as f64).abs() < 1e-12);
    }
}

/// A single position, single token draft is the degenerate case and has to behave like one plain step.
#[test]
fn a_one_token_draft_is_one_step() {
    let a = verify(&[4], &[row(4, 8)]).expect("verify");
    assert_eq!(a.tokens, vec![4], "accepted, and no bonus row was given");
    let b = verify(&[4], &[row(4, 8), row(7, 8)]).expect("verify");
    assert_eq!(b.tokens, vec![4, 7]);
    let c = verify(&[4], &[row(6, 8)]).expect("verify");
    assert_eq!(c.tokens, vec![6]);
}

/// The invariant through a real cache: greedy speculative decoding must produce the greedy sequence, and the
/// cache must end holding exactly it. This is the check the earlier probe could not make, because that probe
/// rebuilt its key and value vectors by hand and so could not have a cache bug.
///
/// The fake model here is deterministic and depends on both the token and the position, so a draft scored at
/// the wrong position produces a different answer and the test fails. A model that ignored `pos` would pass
/// even with the position arithmetic broken.
#[test]
fn a_round_through_the_cache_matches_plain_greedy() {
    use crate::model::KvCache;
    // vocab 16; next(token, pos) is a pure function so both paths can be compared exactly.
    let logits = |token: u32, pos: usize| -> Vec<f32> {
        let mut v = vec![0f32; 16];
        let t = (token as usize * 7 + pos * 3) % 16;
        v[t] = 10.0;
        v[(t + 1) % 16] = 9.0;
        v
    };
    let n_layer = 2;
    let kv_dim = 4;

    // plain greedy, one token at a time
    let mut plain_cache = KvCache::new(n_layer, 32, kv_dim);
    let mut plain = vec![3u32];
    for _ in 0..12 {
        let t = *plain.last().expect("non-empty");
        let pos = plain.len() - 1;
        let lg = logits(t, pos);
        plain.push(argmax(&lg));
        plain_cache.len = plain.len();
    }

    // speculative, three draft tokens a round, draft and target the same function.
    //
    // The closures advance `len` the way `Model::forward` does (`len = pos + 1`). Without that the caches stay
    // at their initial length and `round` correctly refuses to run, which is what the first version of this
    // test tripped on.
    let mut cache = KvCache::new(n_layer, 32, kv_dim);
    let mut draft_cache = KvCache::new(n_layer, 32, kv_dim);
    let mut spec = vec![3u32];
    cache.len = 1;
    draft_cache.len = 1;
    let mut rounds = 0;
    while spec.len() < 13 {
        let (tokens, _accepted, _passes) = round(
            &mut spec,
            |t, p, c: &mut KvCache| {
                c.len = p + 1;
                logits(t, p)
            },
            |t, p, c: &mut KvCache| {
                c.len = p + 1;
                logits(t, p)
            },
            3,
            &mut cache,
            &mut draft_cache,
        )
        .expect("round");
        assert!(
            !tokens.is_empty(),
            "a round must produce at least one token"
        );
        rounds += 1;
        assert!(rounds < 20, "the loop is not making progress");
    }
    assert_eq!(
        &spec[..12],
        &plain[..12],
        "speculative must not change the output"
    );
    assert_eq!(
        cache.len,
        spec.len(),
        "the cache must hold exactly the committed tokens"
    );
    // The draft cache is cut to `base - 1` and then the draft pass writes `k` slots, so it ends at
    // `base - 1 + k`. It is scratch space: the next round truncates it again, so its exact length is not
    // something a caller should depend on, only that it never exceeds what was written.
    assert!(
        draft_cache.len <= spec.len() + 3,
        "draft cache {} vs {}",
        draft_cache.len,
        spec.len()
    );
}

/// A window that hides positions must not be reached by the draft: the two caches are separate and each
/// starts from the prefix length it is given. Getting this wrong shows up as a cache longer than the
/// sequence, which is what the length checks in `round` exist to catch.
#[test]
fn a_round_refuses_a_cache_that_does_not_match_the_prefix() {
    use crate::model::KvCache;
    let mut committed = vec![1u32, 2, 3];
    let mut cache = KvCache::new(1, 16, 2);
    cache.len = 2; // one behind the prefix
    let mut draft_cache = KvCache::new(1, 16, 2);
    let e = round(
        &mut committed,
        |_, _, _| vec![0f32; 4],
        |_, _, _| vec![0f32; 4],
        2,
        &mut cache,
        &mut draft_cache,
    )
    .expect_err("misaligned cache");
    assert!(e.why.contains("holds 2 positions"), "{}", e.why);
}

#[test]
fn a_batched_round_matches_the_sequential_one() {
    use crate::model::KvCache;
    let next = |token: u32, pos: usize| -> Vec<f32> {
        let mut v = vec![0f32; 16];
        let t = (token as usize * 7 + pos * 3) % 16;
        v[t] = 10.0;
        v[(t + 1) % 16] = 9.0;
        v
    };
    // Draft k tokens from a prefix by extending it greedily, the same rule `round` uses.
    let draft_of = |committed: &[u32], k: usize| -> Vec<u32> {
        let mut look = committed.to_vec();
        let mut out = Vec::with_capacity(k);
        for _ in 0..k {
            let pos = look.len() - 1;
            let t = argmax(&next(*look.last().expect("non-empty"), pos));
            out.push(t);
            look.push(t);
        }
        out
    };

    let mut seq_cache = KvCache::new(1, 32, 2);
    let mut seq_draft_cache = KvCache::new(1, 32, 2);
    let mut seq = vec![3u32, 8];
    seq_cache.len = 2;
    seq_draft_cache.len = 2;

    let mut bat_cache = KvCache::new(1, 32, 2);
    let mut bat = vec![3u32, 8];
    bat_cache.len = 2;

    let (mut seq_passes, mut bat_passes) = (0usize, 0usize);
    for _ in 0..6 {
        assert_eq!(seq, bat, "the prefixes must agree before each round");
        let d = draft_of(&seq, 3);

        let (_, _, p) = round(
            &mut seq,
            |t, pos, c: &mut KvCache| {
                c.len = pos + 1;
                next(t, pos)
            },
            |t, pos, c: &mut KvCache| {
                c.len = pos + 1;
                next(t, pos)
            },
            3,
            &mut seq_cache,
            &mut seq_draft_cache,
        )
        .expect("seq round");
        seq_passes += p;

        let (_, _, p2) = round_batched(
            &mut bat,
            &d,
            |tokens: &[u32], c: &mut KvCache| {
                let start = c.len;
                let rows = tokens
                    .iter()
                    .enumerate()
                    .map(|(i, t)| next(*t, start + i))
                    .collect();
                c.len = start + tokens.len();
                rows
            },
            &mut bat_cache,
        )
        .expect("batched round");
        bat_passes += p2;
    }

    assert_eq!(seq, bat, "the fast path must not change the output");
    assert_eq!(
        bat_cache.len,
        bat.len(),
        "the cache holds exactly the committed tokens"
    );
    assert_eq!(seq_cache.len, seq.len());
    assert!(
        bat_passes * 2 < seq_passes,
        "batched {bat_passes} passes vs sequential {seq_passes}; a batch has to be cheaper"
    );
}

/// A batched pass that returns the wrong number of rows must be refused: `verify` would otherwise pair a
/// draft token with the row of a different position and accept a token the target never chose.
#[test]
fn a_batched_round_refuses_a_short_row_list() {
    use crate::model::KvCache;
    let mut committed = vec![1u32, 2];
    let mut cache = KvCache::new(1, 16, 2);
    cache.len = 2;
    let e = round_batched(
        &mut committed,
        &[5, 6, 7],
        |_, c: &mut KvCache| {
            c.len += 2;
            vec![vec![0f32; 8], vec![0f32; 8]]
        },
        &mut cache,
    )
    .expect_err("3 tokens, 2 rows");
    assert!(e.why.contains("rows came back"), "{}", e.why);
}

/// A draft at full depth is the target, so its proposal must be the greedy token and the target must accept
/// every one. Measured on the real `tiny2` checkpoint: `18/18` accepted, and the same 24 tokens as greedy.
///
/// The failed versions of `propose` are the reason this test is stated as "must equal greedy" rather than as
/// "must be accepted": each of them produced a draft that `verify` happily accepted at its first token and
/// then diverged, and only the comparison against greedy showed it.
#[test]
fn a_full_depth_draft_proposes_the_greedy_token() {
    let prefix = vec![1u32, 5, 9];
    // a fake model whose next token depends on position as well as token, so a shifted history changes it
    let m = tiny_model();
    let c = m.cfg.clone();
    if c.n_layer == 0 {
        return;
    }

    // greedy: fill all but the last prefix token, then score the last one
    let mut kv = crate::model::KvCache::new(c.n_layer, 32, c.n_head_kv * c.head_dim);
    for (i, t) in prefix[..prefix.len() - 1].iter().enumerate() {
        m.forward(*t, i, &mut kv);
    }
    let lg = m.forward(
        *prefix.last().expect("non-empty"),
        prefix.len() - 1,
        &mut kv,
    );
    let greedy = argmax(&lg);

    let draft = SliceDraft::new(&m, c.n_layer).expect("a llama model has layers to slice");
    let mut dkv = crate::model::KvCache::new(c.n_layer, 32, c.n_head_kv * c.head_dim);
    for (i, t) in prefix[..prefix.len() - 1].iter().enumerate() {
        m.forward(*t, i, &mut dkv);
    }
    let d = draft.propose(&prefix, 3, &mut dkv).expect("propose");
    assert_eq!(
        d[0], greedy,
        "the first proposal must be the target's own greedy token"
    );

    // fill the rest of the greedy sequence and compare all three
    let mut seq = prefix.clone();
    seq.push(greedy);
    let mut kv2 = crate::model::KvCache::new(c.n_layer, 32, c.n_head_kv * c.head_dim);
    for (i, t) in seq[..seq.len() - 1].iter().enumerate() {
        m.forward(*t, i, &mut kv2);
    }
    for pos in seq.len() - 1..seq.len() + 1 {
        let lg = m.forward(*seq.last().expect("non-empty"), pos, &mut kv2);
        seq.push(argmax(&lg));
    }
    assert_eq!(
        &d[..],
        &seq[prefix.len()..prefix.len() + 3],
        "the draft must be the greedy continuation"
    );
}

/// The cache contract is "every prefix token except the last". A cache that is one short or one long must be
/// refused, because the previous versions of `propose` silently scored a shifted history instead.
#[test]
fn a_draft_refuses_a_cache_that_is_not_the_prefix_minus_one() {
    let m = tiny_model();
    let prefix = vec![1u32, 5, 9];
    let draft = SliceDraft::new(&m, m.cfg.n_layer).expect("a llama model has layers to slice");

    let mut short = crate::model::KvCache::new(m.cfg.n_layer, 16, m.cfg.n_head_kv * m.cfg.head_dim);
    short.len = 1;
    let e = draft
        .propose(&prefix, 2, &mut short)
        .expect_err("one short");
    assert!(
        e.why.contains("expects every prefix token except the last"),
        "{}",
        e.why
    );

    let mut long = crate::model::KvCache::new(m.cfg.n_layer, 16, m.cfg.n_head_kv * m.cfg.head_dim);
    long.len = 3;
    assert!(draft.propose(&prefix, 2, &mut long).is_err(), "one long");
}

/// The distributional invariant, which is the only thing that makes sampling correct.
///
/// A draft that is deliberately **wrong** draws from `p`, the target from `q`. Accepting with
/// `min(1, q/p)` and filling rejections from `normalise(max(0, q - p))` must give first-token frequencies
/// equal to `q`, whatever `p` is.
///
/// Enumerated over a grid of uniforms rather than sampled: every cell `(u_accept, u_residual)` is visited
/// once, weighted by the draft's probability of proposing that token, which converges to the exact answer
/// with no random error and no seed. Measured:
///
/// ```text
/// target q          [0.30, 0.25, 0.15, 0.15, 0.10, 0.05]
/// draft  p          [0.05, 0.05, 0.40, 0.05, 0.40, 0.05]
/// enumerated        [0.3003, 0.2494, 0.1500, 0.1504, 0.1000, 0.0500]
/// drawing from q    [0.2150, 0.1875, 0.2325, 0.1325, 0.1550, 0.0775]   <- the bug
/// ```
///
/// A decoder that accepted on argmax equality, or that drew replacements from `q` instead of the residual,
/// fails this. Both look correct on a single run.
#[test]
fn sampling_matches_the_target_distribution() {
    let q = [0.30f32, 0.25, 0.15, 0.15, 0.10, 0.05];
    let p = [0.05f32, 0.05, 0.40, 0.05, 0.40, 0.05];
    let to_logits = |d: &[f32]| d.iter().map(|x| x.ln()).collect::<Vec<f32>>();
    let (ql, pl) = (to_logits(&q), to_logits(&p));

    let cells = 400usize;
    let mut got = [0f64; 6];
    for (d, &pd) in p.iter().enumerate() {
        for a in 0..cells {
            for b in 0..cells {
                let ua = (a as f64 + 0.5) / cells as f64;
                let ub = (b as f64 + 0.5) / cells as f64;
                let out = verify_sampled(
                    &[d as u32],
                    std::slice::from_ref(&pl),
                    std::slice::from_ref(&ql),
                    &[ua, ub],
                )
                .expect("verify");
                got[out.tokens[0] as usize] += pd as f64 / (cells * cells) as f64;
            }
        }
    }
    for i in 0..6 {
        assert!(
            (got[i] - q[i] as f64).abs() < 2e-3,
            "bucket {i}: enumerated {:.4}, target {:.4}, draft {:.4}",
            got[i],
            q[i],
            p[i]
        );
    }
    // and the same enumeration with `q` in place of the residual, which is what this rejects
    let mut bug = [0f64; 6];
    for (d, &pd) in p.iter().enumerate() {
        let acc = (q[d] as f64 / pd as f64).min(1.0);
        for i in 0..6 {
            bug[i] += pd as f64 * ((if i == d { acc } else { 0.0 }) + (1.0 - acc) * q[i] as f64);
        }
    }
    assert!(
        bug.iter()
            .zip(&q)
            .any(|(b, t)| (b - *t as f64).abs() > 0.02),
        "the wrong rule must be distinguishable, or this test proves nothing"
    );
}

/// A sample drawn where the draft is right must still be sampled, not taken: the acceptance step has to use
/// the caller's uniform, or the decoder becomes deterministic wherever the draft agrees.
#[test]
fn an_accepted_token_still_consumes_a_uniform() {
    let q = [0.5f32, 0.5];
    let p = [0.5f32, 0.5];
    let l = |d: &[f32]| d.iter().map(|x| x.ln()).collect::<Vec<f32>>();
    // with p == q the ratio is 1.0, so u = 0.999 must still accept
    let a = verify_sampled(&[1], &[l(&p)], &[l(&q)], &[0.999, 0.5]).expect("verify");
    assert_eq!(a.tokens, vec![1]);
    assert_eq!(a.from_draft, 1);
}

/// The residual is where the probability mass the draft over-claimed has to go, and it must be a
/// distribution. A zero-mass residual means the draft and target agree everywhere, so a rejection there is
/// impossible and must be reported rather than silently filled.
#[test]
fn the_residual_is_a_distribution() {
    let p = [0.9f64, 0.1];
    let q = [0.1f64, 0.9];
    let r = residual(&p, &q).expect("residual");
    assert!(
        (r.iter().sum::<f64>() - 1.0).abs() < 1e-12,
        "must sum to one"
    );
    assert_eq!(
        r,
        vec![0.0, 1.0],
        "only the bucket the target over-claims carries mass"
    );

    let same = residual(&p, &p).expect_err("no mass");
    assert!(same.why.contains("no mass"), "{}", same.why);
}

/// Mismatched vocabularies and short uniform lists are errors, not silent truncation: either one would pair
/// a token with the wrong probabilities.
#[test]
fn sampling_refuses_inconsistent_input() {
    let l = |d: &[f32]| d.iter().map(|x| x.ln()).collect::<Vec<f32>>();
    let q = l(&[0.5, 0.5]);
    let p = l(&[0.5, 0.5]);
    assert!(
        verify_sampled(
            &[0],
            std::slice::from_ref(&p),
            std::slice::from_ref(&q),
            &[]
        )
        .is_err(),
        "no uniform"
    );
    assert!(
        verify_sampled(
            &[0],
            std::slice::from_ref(&p),
            std::slice::from_ref(&q),
            &[0.5]
        )
        .is_err(),
        "one uniform, two needed"
    );
    assert!(
        verify_sampled(
            &[0, 1],
            std::slice::from_ref(&p),
            &[q.clone(), q.clone()],
            &[0.1, 0.2, 0.3, 0.4]
        )
        .is_err(),
        "2 drafts, 1 row of draft logits"
    );
    assert!(verify_sampled(&[], &[], &[], &[]).is_err(), "empty");
    // a token index outside the target's vocabulary cannot be compared
    let narrow = l(&[0.5, 0.3, 0.2]);
    assert!(verify_sampled(&[5], std::slice::from_ref(&p), &[narrow], &[0.5, 0.5]).is_err());
}

/// A sampled batched round must keep the target's distribution, and must still be one pass.
///
/// The draft proposes token 1, and the target's distribution is `dist`. With `p = one-hot(1)` the acceptance
/// ratio is `q[1] / 1 = 0.3`, so 30% of the uniforms accept and the other 70% draw from the residual, which is
/// `dist` with bucket 1 removed and renormalised. The outcome frequencies must be `dist` either way: that is the
/// whole claim of the rule, and a greedy accept would give bucket 1 every time.
#[test]
fn a_sampled_batched_round_keeps_the_distribution() {
    use crate::model::KvCache;
    let dist = [0.4f32, 0.3, 0.2, 0.1];
    let target_row: Vec<f32> = dist.iter().map(|d| d.ln()).collect();
    // the draft is a point mass on token 1: logit 0 everywhere except a large one at index 1
    let mut draft_row = vec![-20f32; 4];
    draft_row[1] = 20.0;

    let cells = 200usize;
    let mut got = [0f64; 4];
    let mut total_passes = 0usize;
    let mut total_rounds = 0usize;
    for a in 0..cells {
        for b in 0..cells {
            let mut committed = vec![3u32];
            let mut cache = KvCache::new(1, 32, 2);
            cache.len = 1;
            // exactly the two uniforms the round needs: accept, then the residual draw
            let pair = [
                (a as f64 + 0.5) / cells as f64,
                (b as f64 + 0.5) / cells as f64,
            ];
            let mut next = 0usize;
            let mut gen = || {
                let v = pair[next.min(1)];
                next += 1;
                v
            };
            let row2 = target_row.clone();
            let (tokens, _, passes) = round_batched_sampled(
                &mut committed,
                &[1u32],
                std::slice::from_ref(&draft_row),
                move |tokens: &[u32], c: &mut KvCache| {
                    let start = c.len;
                    c.len = start + tokens.len();
                    vec![row2.clone(); tokens.len()]
                },
                &mut cache,
                &mut gen,
            )
            .expect("round");
            total_passes += passes;
            total_rounds += 1;
            got[tokens[0] as usize] += 1.0 / (cells * cells) as f64;
        }
    }
    for (i, want) in dist.iter().enumerate() {
        assert!(
            (got[i] - *want as f64).abs() < 0.02,
            "bucket {i}: {:.4} vs {:.4}",
            got[i],
            want
        );
    }
    assert_eq!(
        total_passes, total_rounds,
        "one target pass per round, not one per draft token"
    );
}

/// A draft token outside the target's vocabulary is refused before anything is sampled.
#[test]
fn a_sampled_batched_round_refuses_a_bad_input() {
    use crate::model::KvCache;
    let row = vec![0f32; 4];
    let mut committed = vec![1u32];
    let mut cache = KvCache::new(1, 16, 2);
    cache.len = 1;
    let e = round_batched_sampled(
        &mut committed,
        &[9u32],
        std::slice::from_ref(&row),
        |_t: &[u32], c: &mut KvCache| {
            c.len += 1;
            vec![row.clone(); 2]
        },
        &mut cache,
        &mut || 0.5,
    )
    .expect_err("token 9 outside a 4 token vocabulary");
    assert!(e.why.contains("outside the vocabulary"), "{}", e.why);
}

/// The logits-returning variant must propose the same tokens as the token-only one, from the same passes.
///
/// Two methods that ran the model separately could disagree by a rounding, and then a sampled round would verify
/// tokens against probabilities that never produced them.
#[test]
fn the_logits_variant_proposes_the_same_tokens() {
    use crate::model::KvCache;
    let m = tiny_model();
    let c = m.cfg.clone();
    let prefix = vec![1u32, 5, 9];
    let draft = SliceDraft::new(&m, c.n_layer).expect("a llama model has layers to slice");

    let mut a = KvCache::new(c.n_layer, 32, c.n_head_kv * c.head_dim);
    for (i, t) in prefix[..prefix.len() - 1].iter().enumerate() {
        m.forward(*t, i, &mut a);
    }
    let tokens_a = draft.propose(&prefix, 3, &mut a).expect("propose");

    let mut b = KvCache::new(c.n_layer, 32, c.n_head_kv * c.head_dim);
    for (i, t) in prefix[..prefix.len() - 1].iter().enumerate() {
        m.forward(*t, i, &mut b);
    }
    let (tokens_b, logits) = draft
        .propose_with_logits(&prefix, 3, &mut b)
        .expect("propose_with_logits");

    assert_eq!(
        tokens_a, tokens_b,
        "the two paths must propose the same tokens"
    );
    assert_eq!(logits.len(), 3, "one row per drafted token");
    for (i, lg) in logits.iter().enumerate() {
        assert_eq!(lg.len(), c.vocab, "row {i} is a full vocabulary");
        assert_eq!(
            argmax(lg),
            tokens_b[i],
            "row {i} must argue for the token that was proposed"
        );
    }
}

/// The same contract check as `propose`: the cache holds every prefix token except the last.
#[test]
fn the_logits_variant_refuses_a_mismatched_cache() {
    use crate::model::KvCache;
    let m = tiny_model();
    let draft = SliceDraft::new(&m, m.cfg.n_layer).expect("a llama model has layers to slice");
    let prefix = vec![1u32, 5, 9];
    let mut short = KvCache::new(m.cfg.n_layer, 16, m.cfg.n_head_kv * m.cfg.head_dim);
    short.len = 1;
    assert!(draft.propose_with_logits(&prefix, 2, &mut short).is_err());
}

/// A model with no Llama layers cannot be sliced, and must say so instead of proposing from nothing.
///
/// Measured first the other way: a deepseek2 checkpoint (its attention and mixture live in `ds2`, so `layers` is
/// empty) produced a draft and `verify` accepted 0 of 21 tokens. The failure was invisible because a zero-layer
/// slice still went through the head and returned a distribution.
#[test]
fn a_model_without_layers_refuses_to_be_a_slice_draft() {
    use crate::model::{Config, Mat, Model};
    let empty = Model {
        cfg: Config {
            n_layer: 0,
            n_head: 1,
            n_head_kv: 1,
            head_dim: 4,
            v_dim: 4,
            n_embd: 4,
            n_ffn: 4,
            eps: 1e-6,
            rope_base: 10_000.0,
            rope_interleaved: false,
            vocab: 8,
            ctx: 16,
            sliding_window: 0,
            windowed: Vec::new(),
        },
        tok_embd: Mat::F32 {
            data: vec![0.0; 32],
            rows: 8,
            cols: 4,
        },
        output: None,
        layers: Vec::new(),
        out_norm: vec![1.0; 4],
        phi2: None,
        gemma: None,
        ds2: None,
    };
    assert!(
        SliceDraft::new(&empty, 1).is_none(),
        "no layers means no slice"
    );
    assert!(SliceDraft::new(&empty, 0).is_none());
}

/// The prepared distribution must draw exactly what the linear scan draws.
///
/// Compared over a grid of uniforms on three distributions: uniform, skewed, and one with a zero in the middle.
/// A binary search that returned the index **at** the boundary instead of the one after it would shift every
/// draw by one slot and still look like a working sampler.
#[test]
fn a_categorical_draws_what_the_linear_one_does() {
    let cases: [&[f64]; 4] = [
        &[0.25, 0.25, 0.25, 0.25],
        &[0.7, 0.2, 0.05, 0.05],
        &[0.0, 0.5, 0.0, 0.5],
        &[1.0],
    ];
    for dist in cases {
        let cat = Categorical::new(dist).expect("categorical");
        assert_eq!(cat.len(), dist.len());
        for k in 0..2000 {
            let u = (k as f64 + 0.5) / 2000.0;
            let a = draw(dist, u).expect("linear");
            let b = cat.draw(u);
            assert_eq!(a, b, "dist {dist:?} at u {u}");
        }
    }
}

/// A distribution that is not a distribution is refused before it is used.
#[test]
fn a_categorical_refuses_a_bad_distribution() {
    assert!(Categorical::new(&[]).is_err(), "empty");
    assert!(Categorical::new(&[0.0, 0.0]).is_err(), "no mass");
    assert!(Categorical::new(&[-0.1, 1.1]).is_err(), "negative");
    assert!(Categorical::new(&[f64::NAN, 1.0]).is_err(), "NaN");
    // and it is a real distribution after normalising
    let c = Categorical::new(&[0.5, 0.5]).expect("categorical");
    assert_eq!(c.len(), 2);
    assert!(!c.is_empty());
}

/// The prepared table only pays for itself after many draws from one distribution.
///
/// This test exists to stop someone "optimising" `verify_sampled` by building a `Categorical` per rejection.
/// It does not time anything (timings do not belong in a unit test); it pins the property that makes the
/// decision: `new` is O(vocab) and `draw` is O(log vocab), so the break-even is many draws, and the residual in
/// `verify_sampled` is drawn once. If that ever changes, this comment is the thing to revisit.
#[test]
fn a_categorical_is_for_many_draws_from_one_distribution() {
    let dist = vec![1.0 / 64.0; 64];
    let cat = Categorical::new(&dist).expect("categorical");
    // the same table answers every draw, and answers them all correctly
    let mut seen = [0usize; 64];
    for k in 0..64 {
        let u = (k as f64 + 0.5) / 64.0;
        seen[cat.draw(u) as usize] += 1;
    }
    assert!(
        seen.iter().all(|c| *c == 1),
        "each slot gets exactly one uniform in its own band"
    );
    assert_eq!(seen.iter().sum::<usize>(), 64);
}

/// An n-gram draft proposes the continuation the text actually had, and stops at the first thing it has not seen.
#[test]
fn an_ngram_draft_repeats_the_text_it_was_built_from() {
    // "the cat sat on the mat" twice, so the second pass through "the" has a continuation in the index
    let text: Vec<u32> = vec![1, 2, 3, 4, 1, 5, 1, 2, 3, 4, 1, 5];
    let d = NgramDraft::with_orders(&text, 2, 4);
    assert!(d.entries().0 > 0);

    // after the first occurrence of [1,2], the text said 3 then 4
    let out = d.propose(&[9, 9, 1, 2], 3);
    assert_eq!(
        out,
        vec![3, 4, 1],
        "proposals extend the context they were made from"
    );

    // an unseen context drafts nothing rather than guessing
    assert!(d.propose(&[7, 7], 3).is_empty());

    // a prefix shorter than the order has no key to look up
    assert!(d.propose(&[1], 3).is_empty());
}

/// The draft proposes at most `k`, and never more than the text supports.
#[test]
fn an_ngram_draft_respects_k() {
    let text: Vec<u32> = vec![1, 2, 3, 4];
    let d = NgramDraft::with_orders(&text, 1, 2);
    // order 1 over four tokens gives three keys (1->2, 2->3, 3->4). Order 1 means a proposal extends its own
    // context, so from [1] it walks the whole chain; `k` is what stops it.
    assert_eq!(d.entries().0, 3);
    assert_eq!(d.propose(&[1], 10), vec![2, 3, 4]);
    assert_eq!(d.propose(&[1], 2), vec![2, 3], "k caps the walk");
    // from [4] nothing follows, because 4 is the last token
    assert!(d.propose(&[4], 3).is_empty());
    assert!(d.propose(&[1], 0).is_empty());
}

/// A hash collision must not make the draft propose a token the target will accept as if it were predicted:
/// `verify` decides that, not the draft. This pins the draft's side of it: a wrong proposal is still a
/// proposal, and it is the target's job to reject it.
#[test]
fn an_ngram_draft_proposes_without_the_target_in_the_loop() {
    let text: Vec<u32> = vec![10, 20, 30, 40, 50];
    let d = NgramDraft::with_orders(&text, 2, 4);
    let out = d.propose(&[10, 20], 2);
    assert_eq!(out[0], 30);
    // 30 was seen, but 40 followed 20,30; the table has that, so the second step continues
    assert_eq!(out, vec![30, 40]);
}

/// The gate stays on while acceptance holds and turns off once it does not.
#[test]
fn the_gate_turns_off_when_acceptance_is_low() {
    // floor 0.5 over 3 rounds: 6 of 9 accepted is 0.67, stays on
    let mut g = SpeculationGate::new(0.5, 3);
    for _ in 0..3 {
        assert!(g.record(3, 2), "acceptance is holding");
    }
    assert!(g.is_on());
    assert!((g.rate() - 2.0 / 3.0).abs() < 1e-9);

    // and a gate that sees one accepted in nine turns off at the window
    let mut h = SpeculationGate::new(0.5, 3);
    h.record(3, 0);
    h.record(3, 0);
    assert!(h.is_on(), "two rounds is not the window yet");
    assert!(
        !h.record(3, 1),
        "the third round closes the window below the floor"
    );
    assert!(!h.is_on());
    assert_eq!(h.rounds(), 3);
}

/// Once off it stays off, and later good rounds do not resurrect it.
#[test]
fn a_gate_that_turned_off_stays_off() {
    let mut g = SpeculationGate::new(0.9, 1);
    assert!(!g.record(4, 1), "one accepted of four is under the floor");
    assert!(
        !g.record(4, 4),
        "a perfect round afterwards must not turn it back on"
    );
    assert!(!g.is_on());
    // a record taken after the gate is off returns early, so the round is not counted: the gate has stopped
    // gathering evidence, which is the point of turning off rather than adapting
    assert_eq!(g.rounds(), 1);
}

/// A floor of zero never turns off, which is the way to say "always speculate".
#[test]
fn a_zero_floor_never_turns_off() {
    let mut g = SpeculationGate::new(0.0, 1);
    for _ in 0..10 {
        assert!(g.record(5, 0), "nothing was accepted and the floor is zero");
    }
    assert!(g.is_on());
}

/// With a retry, a gate that closed can come back; without one it cannot.
///
/// A permanent off is right when the draft is structurally wrong. It is wrong when the workload had a bad
/// stretch: a prompt that refills the cache, prose between two code blocks. Strata's policy keeps a stale cost
/// from vetoing a configuration forever for the same reason.
#[test]
fn a_gate_can_be_told_to_try_again() {
    let mut g = SpeculationGate::new(0.5, 2).with_retry_after(3);
    g.record(4, 0); // 0%
    assert!(!g.record(4, 0), "the window closes below the floor");
    assert!(!g.is_on());

    // staying off is counted, and the retry comes exactly at the third round after closing
    assert!(!g.record(0, 0), "1 of 3 off");
    assert!(!g.record(0, 0), "2 of 3 off");
    assert!(g.record(0, 0), "3 of 3 off: try again");

    // and the retry starts a clean window, so one good stretch is judged on its own
    assert_eq!(g.rounds(), 0);
    assert!(g.record(4, 4));
    assert!(g.is_on());
    assert!(
        (g.rate() - 1.0).abs() < 1e-9,
        "the old bad rounds are not carried"
    );
}

/// Without a retry, the gate stays off and does not count what it is given.
#[test]
fn the_default_gate_stays_off() {
    let mut g = SpeculationGate::new(0.9, 1);
    assert!(!g.record(4, 0));
    for _ in 0..100 {
        assert!(!g.record(4, 4), "no retry means off for good");
    }
    assert_eq!(g.rounds(), 1);
}

#[test]
fn consensus_refuses_a_key_whose_occurrences_disagree() {
    // "a b" is followed by 1 in one place and by 2 in another: that is a value, not a shape.
    let toks = [10, 20, 1, 10, 20, 2, 99];
    let d = ConsensusDraft::new(&toks, 2, 2);
    assert!(d.propose(&[10, 20], 3).is_empty());
}

#[test]
fn consensus_proposes_when_the_occurrences_agree() {
    let toks = [10, 20, 7, 30, 10, 20, 7, 30];
    let d = ConsensusDraft::new(&toks, 2, 3);
    assert_eq!(d.propose(&[10, 20], 2), vec![7, 30]);
}

#[test]
fn numeric_extrapolates_a_counter() {
    let d = NumericDraft::new(100); // digit 0 is token 100
    let prefix = [100, 101, 102]; // 0 1 2
    assert_eq!(d.propose(&prefix, 3), vec![103, 104, 105]);
    let repeated = [105, 105, 105];
    assert_eq!(d.propose(&repeated, 2), vec![105, 105]);
}

#[test]
fn numeric_ignores_a_run_that_is_too_short_or_not_digits() {
    let d = NumericDraft::new(100);
    assert!(d.propose(&[103], 2).is_empty());
    assert!(d.propose(&[500, 501], 2).is_empty());
}

#[test]
fn copy_draft_reproduces_a_quoted_block() {
    // A prompt that already contains the block twice (an edited file, a diff): asking for what
    // follows the tail must return the same tokens again, not a guess.
    let block = [7u32, 8, 9, 10, 11, 12];
    let mut toks = Vec::new();
    toks.extend_from_slice(&block);
    toks.extend_from_slice(&[1, 2, 3]);
    toks.extend_from_slice(&block);
    toks.extend_from_slice(&[42, 43, 44]);
    let d = CopyDraft::new(&toks, 4);
    let prefix = [1u32, 2, 3, 7, 8, 9, 10];
    // the tail 7,8,9,10 is a suffix of the first block, whose continuation ends at index 6
    // The state that ends the second copy is the most recent one, so the proposal follows the block
    // the text is currently quoting: 11, 12, and then whatever came after it there.
    let out = d.propose(&prefix, 3);
    assert_eq!(out, vec![11, 12, 42]);
}

#[test]
fn copy_draft_is_silent_without_a_long_match() {
    let d = CopyDraft::new(&[1, 2, 3, 4, 5, 6, 7, 8], 4);
    assert!(d.propose(&[99, 98], 3).is_empty());
}
