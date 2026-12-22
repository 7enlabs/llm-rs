use super::*;
use crate::train::support::vals;

fn block(d: usize, n_head: usize) -> AttnBlock {
    AttnBlock {
        d,
        n_head,
        n_head_kv: n_head,
        wq: vals(d * d, 200, -0.5, 0.5),
        wk: vals(d * d, 201, -0.5, 0.5),
        wv: vals(d * d, 202, -0.5, 0.5),
        wo: vals(d * d, 203, -0.5, 0.5),
        rope_base: 10_000.0,
        rope_interleaved: true,
        q_norm: None,
        k_norm: None,
        lora: None,
    }
}

/// Qwen3 carries `attn_q_norm` and `attn_k_norm`, and a loader that dropped them moved the logits by 18. A block
/// that ignores the two vectors answers exactly the same with them and without them, so this test is the one
/// that would have been red on that loader. Two tokens, because with a single key the softmax cancels any
/// per-head scale and a position-0 rotation is the identity: one token cannot see the norm at all.
#[test]
fn a_qk_norm_that_is_present_moves_the_answer() {
    let (d, n_head, t) = (8usize, 2usize, 2usize);
    let hd = d / n_head;
    let xs: Vec<Vec<f32>> = (0..t).map(|i| vals(d, 320 + i as u64, -1.5, 1.5)).collect();
    let a = block(d, n_head).forward(&xs, 1e-6).out;
    // Each vector on its own: with both set, dropping one still leaves the other moving the output, and the
    // test would stay green on exactly the loader bug it is here to catch.
    for (name, q, k) in [
        ("q_norm", Some(vals(hd, 330, -0.9, 0.9)), None),
        ("k_norm", None, Some(vals(hd, 340, -0.9, 0.9))),
    ] {
        let mut m = block(d, n_head);
        m.q_norm = q;
        m.k_norm = k;
        let b = m.forward(&xs, 1e-6).out;
        let moved = b
            .iter()
            .flatten()
            .zip(a.iter().flatten())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(
            moved > 1e-3,
            "{name} moved the block output by only {moved}, so the vector is not applied"
        );
    }
}

/// The training rotation and the engine rotation must pair the same values, for every architecture either side
/// claims to read. They agree at position 0 whatever the layout, so the comparison starts at position 1, and the
/// second half proves the two layouts really diverge there, otherwise this test could not see a wrong choice.
#[test]
fn rope_head_and_the_engine_rotate_the_same_pairs() {
    let base = 10_000.0f32;
    let v: Vec<f32> = (0..8).map(|i| 0.2 + i as f32 * 0.11).collect();
    for arch in ["qwen3", "llama", "gemma2", "mistral"] {
        let interleaved = crate::model::rope_is_interleaved(arch);
        let mut a = v.clone();
        rope_head(&mut a, 1, base, interleaved);
        let mut b = v.clone();
        crate::model::rope_style(&mut b, 1, base, interleaved);
        let diff = a
            .iter()
            .zip(&b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(
            diff < 1e-5,
            "{arch}: the training rotation and the engine rotation differ by {diff}"
        );
    }
    let mut interleaved = v.clone();
    rope_head(&mut interleaved, 1, base, true);
    let mut half = v.clone();
    rope_head(&mut half, 1, base, false);
    let apart = interleaved
        .iter()
        .zip(&half)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    assert!(
        apart > 1e-2,
        "the two layouts differ by only {apart} at position 1, so this fixture cannot tell them apart"
    );

    // The rotation alone is only half the guard: the block has to pass the flag the architecture asked for.
    // A block that hardcodes one layout still rotates correctly, so the two blocks below would answer the
    // same and the test would be blind to the choice. Two tokens again, because position 0 is the identity.
    let xs: Vec<Vec<f32>> = (0..2).map(|i| vals(8, 350 + i as u64, -1.5, 1.5)).collect();
    let mut half_split = block(8, 2);
    half_split.rope_interleaved = false;
    let mut interleaved = block(8, 2);
    interleaved.rope_interleaved = true;
    let a = half_split.forward(&xs, 1e-6).out;
    let b = interleaved.forward(&xs, 1e-6).out;
    let moved = b
        .iter()
        .flatten()
        .zip(a.iter().flatten())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    assert!(
        moved > 1e-2,
        "the block answers {moved} apart with the two rope layouts, so it is not passing the flag through"
    );
}

/// The whole block, every parameter, against a central difference. The mask, the head split and the
/// rotation all sit inside this one comparison, so a wrong mask or an un-rotated gradient shows up.
#[test]
fn block_gradients_match_finite_differences() {
    let (d, n_head, t) = (4usize, 2usize, 3usize);
    let b = block(d, n_head);
    let xs: Vec<Vec<f32>> = (0..t).map(|i| vals(d, 210 + i as u64, -2.5, 2.5)).collect();
    let ws: Vec<Vec<f32>> = (0..t).map(|i| vals(d, 220 + i as u64, -2.5, 2.5)).collect();
    // h = 5e-3 balances truncation against f32 roundoff for a central difference here;
    // at 1e-3 the roundoff alone was about 1% on the smaller gradients.
    let h = 5e-3f32;

    let loss = |b: &AttnBlock, xs: &[Vec<f32>]| -> f32 {
        let c = b.forward(xs, 1e-6);
        c.out
            .iter()
            .zip(&ws)
            .map(|(o, w)| o.iter().zip(w).map(|(a, x)| a * x).sum::<f32>())
            .sum()
    };

    let c = b.forward(&xs, 1e-6);
    let g = b.backward(&c, &ws);

    // Collected, then compared: the floor has to scale with the gradients in this run, because some
    // of them are 1e-5 and an absolute floor at 0.02 (the first version) let a broken piece pass.
    let mut pairs: Vec<(String, f32, f32)> = Vec::new();
    let mut check = |name: String, got: f32, num: f32| {
        pairs.push((name, got, num));
    };

    for i in 0..t {
        for c2 in 0..d {
            let mut xp = xs.clone();
            xp[i][c2] += h;
            let mut xm = xs.clone();
            xm[i][c2] -= h;
            let num = (loss(&b, &xp) - loss(&b, &xm)) / (2.0 * h);
            check(format!("dx[{i}][{c2}]"), g.dxs[i][c2], num);
        }
    }
    for k in 0..d * d {
        for which in 0..4 {
            let mut bp = b.clone();
            let mut bm = b.clone();
            {
                let m = match which {
                    0 => (&mut bp.wq, &mut bm.wq),
                    1 => (&mut bp.wk, &mut bm.wk),
                    2 => (&mut bp.wv, &mut bm.wv),
                    _ => (&mut bp.wo, &mut bm.wo),
                };
                m.0[k] += h;
                m.1[k] -= h;
            }
            let num = (loss(&bp, &xs) - loss(&bm, &xs)) / (2.0 * h);
            let got = match which {
                0 => g.dwq[k],
                1 => g.dwk[k],
                2 => g.dwv[k],
                _ => g.dwo[k],
            };
            check(format!("d{which}[{k}]"), got, num);
        }
    }

    let scale = pairs.iter().map(|(_, _, n)| n.abs()).fold(0f32, f32::max);
    assert!(
        scale > 1e-3,
        "the loss is too flat to test anything: {scale}"
    );
    for (name, got, num) in &pairs {
        assert!(
            (got - num).abs() <= 1e-2 * num.abs() + 1e-4 * scale,
            "{name}: {got} vs {num}"
        );
    }
}
