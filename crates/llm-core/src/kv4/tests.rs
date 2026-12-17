use super::*;
/// Deterministic noise: no dependency, and the same bytes every run.
fn noise(n: usize, seed: u32) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((s >> 8) as f32 / 8_388_608.0) - 1.0
        })
        .collect()
}

#[test]
fn a_wide_row_round_trips_head_by_head() {
    let (layers, ctx, kv_dim, v_dim) = (2, 8, 1024, 1024);
    let mut c = KvCache4::new(layers, ctx, kv_dim, v_dim, 128).unwrap();
    let mut v = noise(v_dim, 11);
    v[3] = 40.0;
    let k = noise(kv_dim, 13);
    c.store(0, 0, &k, &v).unwrap();
    let hd = 128;
    let per = (hd / Q4_BLOCK) * Q4_BLOCK_BYTES;
    let mut row = vec![0f32; hd];
    for h in 0..v_dim / hd {
        let vo = h * per;
        load_v4(&mut row, &c.v[vo..vo + per]);
        let want = &v[h * hd..(h + 1) * hd];
        let err: f32 = want.iter().zip(&row).map(|(a, b)| (a - b) * (a - b)).sum();
        let norm: f32 = want.iter().map(|a| a * a).sum();
        let rel = (err / norm).sqrt();
        // Q4_0's own RMS error after rotation is about 9% on this noise; a rotation that
        // mixes heads reads back above 50% here.
        assert!(
            rel <= 0.12,
            "head {h} reads back at {rel:.4} relative error"
        );
    }
}

#[test]
fn the_rotation_is_its_own_inverse() {
    let x = noise(128, 7);
    let mut y = x.clone();
    fwht(&mut y);
    let norm_after: f32 = y.iter().map(|v| v * v).sum();
    let norm_before: f32 = x.iter().map(|v| v * v).sum();
    assert!(
        (norm_after - norm_before).abs() <= norm_before * 1e-5,
        "{norm_after} vs {norm_before}"
    );
    fwht(&mut y);
    let err = x
        .iter()
        .zip(&y)
        .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
    assert!(err < 1e-5, "round trip error {err}");
}

#[test]
fn one_cell_is_204_bytes_at_head_dim_128() {
    let c = KvCache4::new(28, 4096, 8 * 128, 8 * 128, 128).expect("valid widths");
    // One head: 128 key bytes + two f16 scales + four Q4_0 blocks of 18 = 204 bytes.
    let per_layer = c.bytes_per_cell() / 28;
    assert_eq!(per_layer, 8 * 204, "unexpected cell size");
    // The f16 cache the same model uses: 2 * 8 * 128 * 2 bytes.
    let ratio = per_layer as f32 / (2 * 8 * 128 * 2) as f32;
    eprintln!("cell {per_layer} B vs f16 4096 B, ratio {ratio:.4}");
    assert!((ratio - 0.3984).abs() < 1e-4, "ratio {ratio}");
}

#[test]
fn k8_scores_stay_close_to_f16() {
    let hd = 128;
    let q = noise(hd, 11);
    let mut q8 = vec![0i8; hd];
    let mut qs = vec![0f32; hd / Q8_GROUP];
    quantize_query(&q, &mut q8, &mut qs);
    let mut worst = 0f32;
    for t in 0..8 {
        let k = noise(hd, 100 + t);
        let exact: f32 = q.iter().zip(&k).map(|(a, b)| a * b).sum();
        let mut codes = vec![0i8; hd];
        let mut scales = vec![0u16; hd / Q8_GROUP];
        store_k8(&mut codes, &mut scales, &k);
        let got = dot_k8_q8(&q8, &qs, &codes, &scales);
        let qn: f32 = q.iter().map(|a| a * a).sum::<f32>().sqrt();
        let kn: f32 = k.iter().map(|a| a * a).sum::<f32>().sqrt();
        worst = worst.max((got - exact).abs() / (qn * kn));
    }
    eprintln!("k8 vs f16 score error over |q||k|: worst {worst:.5}");
    assert!(worst < 0.01, "score error {worst}");
}

#[test]
fn rotation_beats_plain_q4_on_a_spiky_row() {
    let hd = 128;
    let (mut rot_total, mut plain_total) = (0f32, 0f32);
    for seed in 0..8 {
        // One coordinate an order of magnitude above the rest is what a value row looks like
        // after a few layers of residual stream.
        let mut v = noise(hd, 21 + seed);
        v[(seed as usize * 13) % hd] *= 12.0;
        let mut packed = vec![0u8; (hd / Q4_BLOCK) * Q4_BLOCK_BYTES];
        let mut back = vec![0f32; hd];
        store_v4(&mut packed, &v);
        load_v4(&mut back, &packed);
        rot_total += v.iter().zip(&back).map(|(a, b)| (a - b).abs()).sum::<f32>();

        // The same packing without the rotation.
        let mut plain = vec![0f32; hd];
        let mut raw = vec![0u8; (hd / Q4_BLOCK) * Q4_BLOCK_BYTES];
        for (block, out) in v
            .chunks(Q4_BLOCK)
            .zip(raw.as_chunks_mut::<Q4_BLOCK_BYTES>().0)
        {
            let amax = block.iter().fold(0f32, |m, x| m.max(x.abs()));
            let d = amax / 8.0;
            out[0..2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
            let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
            let mut codes = [0u8; Q4_BLOCK];
            for (c, x) in codes.iter_mut().zip(block) {
                *c = ((*x * inv).round().clamp(-8.0, 7.0) as i32 + 8) as u8;
            }
            let half = Q4_BLOCK / 2;
            for i in 0..half {
                out[2 + i] = codes[i] | (codes[i + half] << 4);
            }
        }
        for (block, packed) in plain
            .chunks_mut(Q4_BLOCK)
            .zip(raw.as_chunks::<Q4_BLOCK_BYTES>().0)
        {
            let d = f16_to_f32_scalar(u16::from_le_bytes([packed[0], packed[1]]));
            let half = block.len() / 2;
            for i in 0..half {
                let byte = packed[2 + i];
                block[i] = ((byte & 0x0f) as i32 - 8) as f32 * d;
                block[i + half] = ((byte >> 4) as i32 - 8) as f32 * d;
            }
        }
        plain_total += v
            .iter()
            .zip(&plain)
            .map(|(a, b)| (a - b).abs())
            .sum::<f32>();
    }
    let cut = 1.0 - rot_total / plain_total;
    eprintln!(
        "q4 row error over 8 seeds: rotated {rot_total:.4} plain {plain_total:.4}, cut {:.1}%",
        cut * 100.0
    );
    assert!(
        cut > 0.02,
        "the rotation should cut the error, got {:.2}%",
        cut * 100.0
    );
}
#[test]
fn the_packed_cache_holds_a_prefix_and_reads_it_back() {
    let (layers, hd) = (2, 128);
    let mut c = KvCache4::new(layers, 8, hd, hd, hd).expect("valid widths");
    let mut rows_k = Vec::new();
    let mut rows_v = Vec::new();
    for pos in 0..3 {
        for l in 0..layers {
            let kk = noise(hd, (l * 10 + pos) as u32);
            let vv = noise(hd, (l * 10 + pos + 5) as u32);
            c.store(l, pos, &kk, &vv).expect("store");
            if l == 0 {
                rows_k.push(kk);
                rows_v.push(vv);
            }
        }
    }
    assert_eq!(c.len, 3);

    let mut sc = vec![0f32; 3];
    let mut q8 = vec![0i8; hd];
    let mut qs = vec![0f32; hd / Q8_GROUP];
    quantize_query(&rows_k[2], &mut q8, &mut qs);
    c.scores(
        0,
        0,
        hd,
        0,
        2,
        Q8Query {
            codes: &q8,
            scales: &qs,
        },
        &mut sc,
    );
    for (t, s) in sc.iter().enumerate() {
        let exact: f32 = rows_k[2].iter().zip(&rows_k[t]).map(|(a, b)| a * b).sum();
        let denom: f32 = rows_k[2].iter().map(|a| a * a).sum::<f32>().sqrt()
            * rows_k[t].iter().map(|a| a * a).sum::<f32>().sqrt();
        assert!(
            (s - exact).abs() / denom < 0.01,
            "score {t} off: {s} vs {exact}"
        );
    }

    let w = [0.5f32, 0.25, 0.25];
    let mut out = vec![0f32; hd];
    c.accumulate(0, 0, hd, 0, 2, &w, &mut out);
    let truth: Vec<f32> = (0..hd)
        .map(|i| 0.5 * rows_v[0][i] + 0.25 * rows_v[1][i] + 0.25 * rows_v[2][i])
        .collect();
    let err = truth
        .iter()
        .zip(&out)
        .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
    let scale = truth.iter().fold(0f32, |m, a| m.max(a.abs()));
    eprintln!("value row worst error {err:.4} on a row of peak {scale:.2}");
    assert!(err < scale * 0.2, "value row error {err}");
    assert_eq!(c.bytes_used(), 3 * c.bytes_per_cell());
}
/// A window pass leaves the positions before `from` alone and scores the rest exactly as a full
/// pass would. The packed cache used to fill them, which made a windowed model pay for every
/// masked position and left two code paths disagreeing about what `out` holds on entry.
#[test]
fn a_windowed_pass_skips_the_masked_positions() {
    let (layers, hd) = (1usize, 128usize);
    let ctx = 8;
    let mut c = KvCache4::new(layers, ctx, hd, hd, hd).expect("valid widths");
    for pos in 0..5 {
        let k = noise(hd, 40 + pos as u32);
        let v = noise(hd, 90 + pos as u32);
        c.store(0, pos, &k, &v).expect("store");
    }
    let q = noise(hd, 7);
    let mut q8 = vec![0i8; hd];
    let mut qs = vec![0f32; hd / Q8_GROUP];
    quantize_query(&q, &mut q8, &mut qs);
    let query = Q8Query {
        codes: &q8,
        scales: &qs,
    };

    let mut full = vec![0f32; 5];
    c.scores(0, 0, hd, 0, 4, query, &mut full);
    let mut window = vec![f32::NAN; 5];
    c.scores(0, 0, hd, 3, 4, query, &mut window);
    for (t, s) in window.iter().take(3).enumerate() {
        assert!(s.is_nan(), "position {t} was written by a window pass");
    }
    for (t, (a, b)) in window.iter().zip(&full).enumerate().skip(3) {
        assert_eq!(a, b, "position {t} differs from the full pass");
    }

    // The same weights, with the masked positions at exactly zero, must give the same sum.
    let w_full = [0f32, 0.0, 0.0, 0.5, 0.5];
    let mut out_full = vec![0f32; hd];
    let mut out_win = vec![0f32; hd];
    c.accumulate(0, 0, hd, 0, 4, &w_full, &mut out_full);
    c.accumulate(0, 0, hd, 3, 4, &w_full, &mut out_win);
    let err = out_full
        .iter()
        .zip(&out_win)
        .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
    assert!(err < 1e-5, "windowed sum differs by {err}");
}

/// Phi-3's head is 96 wide, and 3072 keys is a multiple of 64, so a width-only check accepts it
/// and then scores 96 values against a single 64-wide scale. The head width itself has to be
/// the thing that refuses.
#[test]
fn a_head_dim_that_cannot_hold_the_grouping_is_refused() {
    let err = KvCache4::new(4, 16, 96, 96, 96).unwrap_err();
    assert!(err.contains("96"), "{err}");
    assert!(KvCache4::new(4, 16, 8 * 128, 8 * 128, 128).is_ok());
}

/// The SIMD paths must agree with the scalar dot exactly, including -128 and a tail.
#[test]
fn simd_dots_match_scalar_on_every_byte_value() {
    let mut a = Vec::new();
    let mut b = Vec::new();
    for i in 0..130usize {
        a.push(((i * 37) % 256) as u8 as i8);
        b.push(((i * 91 + 7) % 256) as u8 as i8);
    }
    a[5] = i8::MIN;
    b[5] = i8::MAX;
    let want: i32 = a.iter().zip(&b).map(|(x, y)| *x as i32 * *y as i32).sum();
    assert_eq!(dot_i8_scalar(&a, &b), want);
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            assert_eq!(unsafe { dot_i8_avx2(&a, &b) }, want);
        }
    }
    let q: Vec<i8> = (0..128).map(|i| ((i * 17) % 255) as u8 as i8).collect();
    let k: Vec<i8> = (0..128).map(|i| ((i * 53 + 3) % 255) as u8 as i8).collect();
    let mut s = vec![0u16; k.len() / Q8_GROUP];
    for (g, sc) in s.iter_mut().enumerate() {
        *sc = f32_to_f16(0.25 + g as f32);
    }
    let qs = vec![0.5f32; q.len() / Q8_GROUP];
    let got = dot_k8_q8(&q, &qs, &k, &s);
    let mut want_f = 0f32;
    for (g, (qa, ka)) in q.chunks(Q8_GROUP).zip(k.chunks(Q8_GROUP)).enumerate() {
        want_f += dot_i8_scalar(qa, ka) as f32 * qs[g] * f16_to_f32_scalar(s[g]);
    }
    assert!((got - want_f).abs() < 1e-4, "{got} vs {want_f}");
}

#[test]
fn batched_k8_scores_match_single_row_scores() {
    let (layers, ctx, heads, hd) = (2usize, 11usize, 2usize, 128usize);
    let kv_dim = heads * hd;
    let mut cache = KvCache4::new(layers, ctx, kv_dim, kv_dim, hd).expect("2 heads of 128 fit");
    let k = noise(kv_dim, 41);
    let v = noise(kv_dim, 42);
    for layer in 0..layers {
        for pos in 0..10 {
            cache
                .store(layer, pos, &k, &v)
                .expect("store inside the cache");
        }
    }
    let q = noise(hd, 43);
    let mut codes = vec![0i8; hd];
    let mut scales = vec![0f32; hd / Q8_GROUP];
    quantize_query(&q, &mut codes, &mut scales);
    let query = Q8Query {
        codes: &codes,
        scales: &scales,
    };
    let (layer, kvh) = (1usize, 1usize);
    let mut got = vec![0f32; ctx];
    for (from, pos) in [(0usize, 10usize), (2, 10), (3, 3)] {
        cache.scores(layer, kvh, hd, from, pos, query, &mut got);
        let kbase = layer * ctx * kv_dim + kvh * hd;
        let sbase = layer * ctx * (kv_dim / Q8_GROUP) + kvh * (hd / Q8_GROUP);
        for (t, slot) in got.iter().enumerate().take(pos + 1).skip(from) {
            let ko = kbase + t * kv_dim;
            let so = sbase + t * (kv_dim / Q8_GROUP);
            let want = dot_k8_q8(
                &codes,
                &scales,
                &cache.k[ko..ko + hd],
                &cache.ks[so..so + hd / Q8_GROUP],
            );
            assert_eq!(*slot, want, "score mismatch at span {from}..={pos}, t {t}");
        }
    }
}

/// Not part of the gate: prints the cost of one attention score and one value row so the
/// numbers in the pull request come from a run, not from an estimate.
#[test]
#[ignore]
fn bench_score_and_row() {
    use std::time::Instant;
    let hd = 128;
    let q = noise(hd, 3);
    let k = noise(hd, 4);
    let v = noise(hd, 5);
    let mut codes = vec![0i8; hd];
    let mut scales = vec![0u16; hd / Q8_GROUP];
    store_k8(&mut codes, &mut scales, &k);
    let k16: Vec<u16> = k.iter().map(|x| f32_to_f16(*x)).collect();
    let mut v16: Vec<u16> = v.iter().map(|x| f32_to_f16(*x)).collect();
    let mut packed = vec![0u8; (hd / Q4_BLOCK) * Q4_BLOCK_BYTES];
    store_v4(&mut packed, &v);
    let reps = 1_000_000usize;
    let mut acc = 0f32;

    let t = Instant::now();
    for _ in 0..reps {
        acc += q.iter().zip(&k).map(|(a, b)| a * b).sum::<f32>();
    }
    let f32_ns = t.elapsed().as_nanos() as f64 / reps as f64;

    let t = Instant::now();
    for _ in 0..reps {
        acc += q
            .iter()
            .zip(&k16)
            .map(|(a, b)| a * f16_to_f32_scalar(*b))
            .sum::<f32>();
    }
    let f16_ns = t.elapsed().as_nanos() as f64 / reps as f64;

    let mut q8 = vec![0i8; hd];
    let mut qs = vec![0f32; hd / Q8_GROUP];
    quantize_query(&q, &mut q8, &mut qs);
    let t = Instant::now();
    for _ in 0..reps {
        acc += dot_k8_q8(&q8, &qs, &codes, &scales);
    }
    let k8_ns = t.elapsed().as_nanos() as f64 / reps as f64;

    // What the model actually runs: `dot_f16` for one head and `dot8_f16` for eight.
    let t = Instant::now();
    for _ in 0..reps {
        acc += crate::model::dot_f16(&q, &k16);
    }
    let dotf16_ns = t.elapsed().as_nanos() as f64 / reps as f64;

    let k16x8: Vec<u16> = (0..8).flat_map(|_| k16.clone()).collect();
    let t = Instant::now();
    for _ in 0..reps {
        acc += crate::model::dot8_f16(&q, &k16x8, hd, 0, hd)[0];
    }
    let dot8_ns = t.elapsed().as_nanos() as f64 / reps as f64;

    let t = Instant::now();
    for _ in 0..reps {
        for (o, x) in v16.iter_mut().zip(&v) {
            *o = f32_to_f16(*x);
        }
        let back: Vec<f32> = v16.iter().map(|h| f16_to_f32_scalar(*h)).collect();
        acc += back[0];
    }
    let f16_row_ns = t.elapsed().as_nanos() as f64 / reps as f64;

    // A pooled buffer: this is what a cache does, it writes into the buffer it already owns.
    let mut row = vec![0u8; (hd / Q4_BLOCK) * Q4_BLOCK_BYTES];
    let t = Instant::now();
    for _ in 0..reps {
        store_v4(&mut row, &v);
        acc += row[0] as f32;
    }
    let v4_ns = t.elapsed().as_nanos() as f64 / reps as f64;

    eprintln!(
        "score ns: f32 {f32_ns:.1} f16-scalar {f16_ns:.1} k8 {k8_ns:.1} dot_f16 {dotf16_ns:.1} dot8_f16 {dot8_ns:.1} (8 heads) | row ns: f16 {f16_row_ns:.1} v4 {v4_ns:.1} | acc {acc:.2}"
    );
}
