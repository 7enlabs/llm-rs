use super::super::support::vals;
use super::*;

fn build() -> Layer {
    let (d, n_head, d_hid, n_expert) = (4usize, 2usize, 3usize, 3usize);
    Layer {
        d,
        d_hid,
        eps: 1e-6,
        attn: AttnBlock {
            d,
            n_head,
            n_head_kv: n_head,
            wq: vals(d * d, 400, -0.5, 0.5),
            wk: vals(d * d, 401, -0.5, 0.5),
            wv: vals(d * d, 402, -0.5, 0.5),
            wo: vals(d * d, 403, -0.5, 0.5),
            rope_base: 10_000.0,
            rope_interleaved: true,
            q_norm: None,
            k_norm: None,
            lora: None,
        },
        norm1: vals(d, 404, 1.0, 1.6),
        norm2: vals(d, 405, 1.0, 1.6),
        router: (0..n_expert)
            .map(|e| vals(d, 410 + e as u64, -0.5, 0.5))
            .collect(),
        experts: (0..n_expert)
            .map(|e| Expert {
                gate: vals(d_hid * d, 420 + e as u64, -0.5, 0.5),
                up: vals(d_hid * d, 430 + e as u64, -0.5, 0.5),
                down: vals(d * d_hid, 440 + e as u64, -0.5, 0.5),
                lora: None,
            })
            .collect(),
        top_k: 2,
        expert_scale: 1.0,
        shexp: None,
        resid_scale: 1.0,
    }
}

/// Splitting the expert rows across threads must not change a single bit.
///
/// The parallel path only decides which slice of `act` and `out` each thread owns, so the
/// thing that can go wrong is the offset: a `start` one row off, or a tail chunk dropped.
/// Comparing a chunked pass against an unchunked one through the same helper catches exactly
/// that, and nothing else. A copy of the serial loop living in this test would drift from
/// the real one and would not exercise the slicing at all.
#[test]
fn chunked_expert_rows_match_one_pass() {
    let (d, d_hid) = (256usize, 8192usize);
    let ex = Expert {
        gate: vals(d_hid * d, 900, -0.5, 0.5),
        up: vals(d_hid * d, 901, -0.5, 0.5),
        down: vals(d * d_hid, 902, -0.5, 0.5),
        lora: None,
    };
    let x = vals(d, 903, -1.0, 1.0);
    let dgate = vals(d_hid, 904, -0.01, 0.01);
    let dup = vals(d_hid, 905, -0.01, 0.01);
    let ddown = vals(d, 906, -0.01, 0.01);

    let mut whole = vec![0f32; d_hid];
    gate_up_rows_borrowed(&x, &ex.gate, &ex.up, &dgate, &dup, d, 0, &mut whole);

    for threads in [1usize, 2, 3, 7, 16, 64] {
        let chunk = d_hid.div_ceil(threads).max(1);
        let mut parts = vec![0f32; d_hid];
        for (k, slice) in parts.chunks_mut(chunk).enumerate() {
            gate_up_rows_borrowed(&x, &ex.gate, &ex.up, &dgate, &dup, d, k * chunk, slice);
        }
        for h in 0..d_hid {
            assert_eq!(
                parts[h].to_bits(),
                whole[h].to_bits(),
                "threads={threads} hidden unit {h} differs"
            );
        }

        let mut out_whole = vec![0f32; d];
        down_rows_borrowed(&ex.down, &whole, &ddown, d_hid, 0, &mut out_whole);
        let ochunk = d.div_ceil(threads).max(1);
        let mut out_parts = vec![0f32; d];
        for (k, slice) in out_parts.chunks_mut(ochunk).enumerate() {
            down_rows_borrowed(&ex.down, &whole, &ddown, d_hid, k * ochunk, slice);
        }
        for o in 0..d {
            assert_eq!(
                out_parts[o].to_bits(),
                out_whole[o].to_bits(),
                "threads={threads} output {o} differs"
            );
        }
    }
}

#[test]
fn threaded_expert_forward_matches_serial_with_odd_tail_chunks() {
    let (d, d_hid) = (67usize, 4099usize);
    let ex = Expert {
        gate: vals(d_hid * d, 910, -0.5, 0.5),
        up: vals(d_hid * d, 911, -0.5, 0.5),
        down: vals(d * d_hid, 912, -0.5, 0.5),
        lora: None,
    };
    let x = vals(d, 913, -1.0, 1.0);
    let serial = expert_forward_with_threads(&x, &ex, d, d_hid, 1);
    let parallel = expert_forward_with_threads(&x, &ex, d, d_hid, 4);
    assert_eq!(parallel.len(), serial.len());
    for (o, (actual, expected)) in parallel.iter().zip(&serial).enumerate() {
        assert_eq!(actual.to_bits(), expected.to_bits(), "output row {o}");
    }
}

#[test]
fn threaded_expert_forward_with_lora_matches_serial() {
    let (d, d_hid) = (67usize, 4099usize);
    let mk = |seed: u64, din: usize, dout: usize| crate::lora::Update {
        name: "exp".into(),
        rank: 2,
        d_in: din,
        d_out: dout,
        scale: 1.0,
        a: vals(2 * din, seed, -0.3, 0.3),
        b: vals(dout * 2, seed + 40, -0.3, 0.3),
    };
    let ex = Expert {
        gate: vals(d_hid * d, 920, -0.5, 0.5),
        up: vals(d_hid * d, 921, -0.5, 0.5),
        down: vals(d * d_hid, 922, -0.5, 0.5),
        lora: Some(Box::new([
            mk(930, d, d_hid),
            mk(931, d, d_hid),
            mk(932, d_hid, d),
        ])),
    };
    let x = vals(d, 933, -1.0, 1.0);
    let serial = expert_forward_with_threads(&x, &ex, d, d_hid, 1);
    let parallel = expert_forward_with_threads(&x, &ex, d, d_hid, 4);
    for (o, (actual, expected)) in parallel.iter().zip(&serial).enumerate() {
        assert_eq!(actual.to_bits(), expected.to_bits(), "output row {o}");
    }
}

#[test]
fn layer_forward_expert_output_matches_one_worker() {
    let (d, n_head, d_hid, n_expert) = (1024usize, 8usize, 1536usize, 2usize);
    let layer = Layer {
        d,
        d_hid,
        eps: 1e-6,
        attn: AttnBlock {
            d,
            n_head,
            n_head_kv: n_head,
            wq: vals(d * d, 940, -0.05, 0.05),
            wk: vals(d * d, 941, -0.05, 0.05),
            wv: vals(d * d, 942, -0.05, 0.05),
            wo: vals(d * d, 943, -0.05, 0.05),
            rope_base: 10_000.0,
            rope_interleaved: true,
            q_norm: None,
            k_norm: None,
            lora: None,
        },
        norm1: vals(d, 944, 1.0, 1.6),
        norm2: vals(d, 945, 1.0, 1.6),
        router: (0..n_expert)
            .map(|e| vals(d, 946 + e as u64, -0.5, 0.5))
            .collect(),
        experts: (0..n_expert)
            .map(|e| Expert {
                gate: vals(d_hid * d, 950 + e as u64, -0.5, 0.5),
                up: vals(d_hid * d, 960 + e as u64, -0.5, 0.5),
                down: vals(d * d_hid, 970 + e as u64, -0.5, 0.5),
                lora: None,
            })
            .collect(),
        top_k: 1,
        expert_scale: 1.0,
        shexp: None,
        resid_scale: 1.0,
    };
    assert!(
        expert_threads(d, d_hid) > 1,
        "fixture must take the threaded path"
    );
    let xs = vec![vals(d, 980, -0.5, 0.5), vals(d, 981, -0.5, 0.5)];
    let cache = layer.forward(&xs);
    for i in 0..xs.len() {
        for (slot, &e) in cache.selected[i].iter().enumerate() {
            let serial = expert_forward_with_threads(&cache.hn2[i], &layer.experts[e], d, d_hid, 1);
            for (c, (actual, expected)) in cache.expert_out[i][slot].iter().zip(&serial).enumerate()
            {
                assert_eq!(
                    actual.to_bits(),
                    expected.to_bits(),
                    "token {i} slot {slot} expert {e} row {c}"
                );
            }
        }
    }
}

/// Every parameter of a whole layer against a central difference: two norms, the routing, the experts,
/// and the four attention projections. The residuals are included by construction, because dropping
/// one changes `dxs` and every norm gradient.
#[test]
fn layer_gradients_match_finite_differences() {
    let l = build();
    let t = 2usize;
    let d = l.d;
    let xs: Vec<Vec<f32>> = (0..t).map(|i| vals(d, 450 + i as u64, -2.0, 2.0)).collect();
    let ws: Vec<Vec<f32>> = (0..t).map(|i| vals(d, 460 + i as u64, -2.0, 2.0)).collect();
    let h = 5e-3f32;

    let loss = |l: &Layer, xs: &[Vec<f32>]| -> f32 {
        let c = l.forward(xs);
        c.out
            .iter()
            .zip(&ws)
            .map(|(o, w)| o.iter().zip(w).map(|(a, x)| a * x).sum::<f32>())
            .sum()
    };

    let c = l.forward(&xs);
    let g = l.backward(&c, &ws);
    let mut pairs: Vec<(String, f32, f32)> = Vec::new();

    for i in 0..t {
        for k in 0..d {
            let mut xp = xs.clone();
            xp[i][k] += h;
            let mut xm = xs.clone();
            xm[i][k] -= h;
            let num = (loss(&l, &xp) - loss(&l, &xm)) / (2.0 * h);
            pairs.push((format!("dx[{i}][{k}]"), g.dxs[i][k], num));
        }
    }
    for k in 0..d {
        let mut lp = build();
        let mut lm = build();
        lp.norm1[k] += h;
        lm.norm1[k] -= h;
        let num = (loss(&lp, &xs) - loss(&lm, &xs)) / (2.0 * h);
        pairs.push((format!("dnorm1[{k}]"), g.d_norm1[k], num));

        let mut lp = build();
        let mut lm = build();
        lp.norm2[k] += h;
        lm.norm2[k] -= h;
        let num = (loss(&lp, &xs) - loss(&lm, &xs)) / (2.0 * h);
        pairs.push((format!("dnorm2[{k}]"), g.d_norm2[k], num));
    }
    for e in 0..l.router.len() {
        for k in 0..d {
            let mut lp = build();
            let mut lm = build();
            lp.router[e][k] += h;
            lm.router[e][k] -= h;
            let num = (loss(&lp, &xs) - loss(&lm, &xs)) / (2.0 * h);
            pairs.push((format!("drouter[{e}][{k}]"), g.d_router[e][k], num));
        }
    }
    for e in 0..l.experts.len() {
        for k in 0..l.experts[e].gate.len() {
            let (mut lp, mut lm) = (build(), build());
            lp.experts[e].gate[k] += h;
            lm.experts[e].gate[k] -= h;
            let num = (loss(&lp, &xs) - loss(&lm, &xs)) / (2.0 * h);
            pairs.push((format!("dgate[{e}][{k}]"), g.d_experts[e].0[k], num));

            let (mut lp, mut lm) = (build(), build());
            lp.experts[e].up[k] += h;
            lm.experts[e].up[k] -= h;
            let num = (loss(&lp, &xs) - loss(&lm, &xs)) / (2.0 * h);
            pairs.push((format!("dup[{e}][{k}]"), g.d_experts[e].1[k], num));
        }
        for k in 0..l.experts[e].down.len() {
            let (mut lp, mut lm) = (build(), build());
            lp.experts[e].down[k] += h;
            lm.experts[e].down[k] -= h;
            let num = (loss(&lp, &xs) - loss(&lm, &xs)) / (2.0 * h);
            pairs.push((format!("ddown[{e}][{k}]"), g.d_experts[e].2[k], num));
        }
    }
    // All four attention projections, not only `wq`: the wiring here hands `AttnBlock` its upstream
    // gradient, and a mistake in that hand-off can leave `dwk` or `dwo` wrong while `dwq` looks fine.
    for which in 0..4usize {
        let n = l.attn.wq.len();
        for k in 0..n {
            let (mut lp, mut lm) = (build(), build());
            {
                let (a, b) = match which {
                    0 => (&mut lp.attn.wq, &mut lm.attn.wq),
                    1 => (&mut lp.attn.wk, &mut lm.attn.wk),
                    2 => (&mut lp.attn.wv, &mut lm.attn.wv),
                    _ => (&mut lp.attn.wo, &mut lm.attn.wo),
                };
                a[k] += h;
                b[k] -= h;
            }
            let num = (loss(&lp, &xs) - loss(&lm, &xs)) / (2.0 * h);
            let got = match which {
                0 => g.d_attn.dwq[k],
                1 => g.d_attn.dwk[k],
                2 => g.d_attn.dwv[k],
                _ => g.d_attn.dwo[k],
            };
            pairs.push((format!("dattn{which}[{k}]"), got, num));
        }
    }

    let scale = pairs.iter().map(|(_, _, n)| n.abs()).fold(0f32, f32::max);
    assert!(
        scale > 1e-2,
        "the loss is too flat to test anything: {scale}"
    );
    for (name, got, num) in &pairs {
        assert!(
            (got - num).abs() <= 1e-2 * num.abs() + 1e-4 * scale,
            "{name}: {got} vs {num}"
        );
    }
}

/// `d_lora` has to come out of the layer's own `backward`, not just out of the expert helper.
///
/// The wiring is the part that can silently do nothing: a `d_lora` field that stays `None` because the
/// accumulation was forgotten looks exactly like "no adapters in this layer".
#[test]
fn the_layer_backward_reports_the_mlp_adapter_gradients() {
    let mut l = build();
    let d = l.d;
    let d_hid = l.d_hid;
    let mk = |seed: u64, din: usize, dout: usize| crate::lora::Update {
        name: "exp".into(),
        rank: 2,
        d_in: din,
        d_out: dout,
        scale: 1.0,
        a: vals(2 * din, seed, -0.3, 0.3),
        b: vals(dout * 2, seed + 40, -0.3, 0.3),
    };
    for (e, ex) in l.experts.iter_mut().enumerate() {
        ex.lora = Some(Box::new([
            mk(1900 + e as u64, d, d_hid),
            mk(1910 + e as u64, d, d_hid),
            mk(1920 + e as u64, d_hid, d),
        ]));
    }

    let xs: Vec<Vec<f32>> = (0..2).map(|i| vals(d, 1950 + i, -0.5, 0.5)).collect();
    let cache = l.forward(&xs);
    let dout: Vec<Vec<f32>> = (0..2).map(|i| vals(d, 1960 + i, -0.2, 0.2)).collect();
    let g = l.backward(&cache, &dout);

    let with_grad = g.d_lora.iter().filter(|x| x.is_some()).count();
    assert!(
        with_grad > 0,
        "the layer reported no adapter gradient at all for {} experts",
        l.experts.len()
    );
    // at least one expert must have a non-zero entry, otherwise the accumulation is wired to allocates only
    let mut total = 0f32;
    for slot in g.d_lora.iter().flatten() {
        for gr in slot.iter() {
            total += gr.d_a.iter().chain(&gr.d_b).map(|v| v.abs()).sum::<f32>();
        }
    }
    assert!(total > 1e-8, "the adapter gradients are all zero: {total}");
}
