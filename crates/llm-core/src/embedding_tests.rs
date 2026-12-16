//! Embedding and contrastive-head tests, split out of `embedding.rs` the way `pool_tests.rs` was
//! split out of `pool.rs`, so both files stay under the size limit.

use super::*;

/// A row of `n` values from a seeded generator, so a failing test can be re-run as it was.
fn rows(n: usize, dim: usize, seed: u64) -> Vec<Vec<f32>> {
    let mut rng = Rng::new(seed);
    (0..n)
        .map(|_| (0..dim).map(|_| rng.normal()).collect())
        .collect()
}

#[test]
fn pooling_takes_the_last_row_or_the_mean() {
    let hidden = vec![vec![1.0, 0.0], vec![3.0, 0.0], vec![8.0, 0.0]];
    assert_eq!(pool_rows(&hidden, Pool::Last), vec![8.0, 0.0]);
    assert_eq!(pool_rows(&hidden, Pool::Mean), vec![4.0, 0.0]);
    assert_eq!(Pool::parse("mean"), Some(Pool::Mean));
    assert_eq!(Pool::parse(Pool::Last.name()), Some(Pool::Last));
    assert_eq!(Pool::parse("avg"), None);
}

#[test]
fn an_empty_sequence_pools_to_nothing() {
    assert!(pool_rows(&[], Pool::Last).is_empty());
    assert!(pool_rows(&[], Pool::Mean).is_empty());
    assert!(centroid(&[]).is_empty());
}

#[test]
fn a_unit_row_has_length_one_and_a_zero_row_stays_zero() {
    let mut v = vec![3.0f32, 4.0];
    assert!((l2_unit(&mut v) - 5.0).abs() < 1e-6);
    assert!((dot(&v, &v) - 1.0).abs() < 1e-6);

    let mut zero = vec![0.0f32, 0.0];
    assert_eq!(l2_unit(&mut zero), 0.0);
    assert_eq!(zero, vec![0.0, 0.0]);
}

#[test]
fn centering_moves_the_mean_to_the_origin() {
    let x = rows(24, 8, 1);
    let mean = centroid(&x);
    let centred = subtract(&x, &mean);
    for v in centroid(&centred).iter() {
        assert!(v.abs() < 1e-5, "the centred mean is not zero: {v}");
    }
}

#[test]
fn a_head_is_reproducible_from_its_seed() {
    let a = Head::random(16, 4, 7, 0.01);
    let b = Head::random(16, 4, 7, 0.01);
    let c = Head::random(16, 4, 8, 0.01);
    assert_eq!(a.w, b.w);
    assert_ne!(a.w, c.w);
}

#[test]
fn a_head_round_trips_through_a_file() {
    std::fs::create_dir_all("target").expect("test setup");
    let path = "target/embedding-head-test.f32";
    let head = Head::random(9, 5, 3, 0.5);
    head.write(path).expect("write");
    let back = Head::read(path, 9, 5).expect("read");
    assert_eq!(head.w, back.w);

    // the shape is not in the file, so a size that does not match has to be an error, not a reinterpretation
    assert!(Head::read(path, 9, 6).is_err());
    assert!(Head::read("target/embedding-head-missing.f32", 9, 5).is_err());
}

#[test]
fn a_head_that_learned_nothing_scores_at_the_floor() {
    let a = rows(8, 6, 11);
    let b = rows(8, 6, 12);
    let untrained = Head::zeros(6, 4);
    let p: Vec<Vec<f32>> = a.iter().map(|r| untrained.apply(r)).collect();
    assert!(
        retrieval_at(&p, &b, 1) == 0.0,
        "a constant map must not read as a perfect ranking"
    );
}

#[test]
fn a_tied_row_counts_as_a_miss() {
    // row 0 matches b[0] alone; row 1 ties with b[0], which outranks it, so it misses
    let a = vec![vec![1.0f32, 0.0], vec![1.0, 0.0]];
    let b = vec![vec![1.0f32, 0.0], vec![0.0, 1.0]];
    assert!((retrieval_at(&a, &b, 1) - 0.5).abs() < 1e-6);
    assert!((retrieval_at(&a, &b, 2) - 1.0).abs() < 1e-6);
}

#[test]
fn training_lifts_retrieval_above_the_random_control() {
    // Two views of one latent: a linear map from a to b exists, so a projector can find it, while a
    // random map of the same shape cannot.
    const N: usize = 64;
    const IN: usize = 24;
    const LATENT: usize = 4;
    const OUT: usize = 12;
    let mut rng = Rng::new(5);
    let za: Vec<Vec<f32>> = (0..N)
        .map(|_| (0..IN).map(|_| rng.normal()).collect())
        .collect();
    let zb: Vec<Vec<f32>> = (0..OUT)
        .map(|_| (0..LATENT).map(|_| rng.normal()).collect())
        .collect();
    let ja: Vec<Vec<f32>> = (0..IN)
        .map(|_| (0..LATENT).map(|_| rng.normal()).collect())
        .collect();
    let jb: Vec<Vec<f32>> = (0..OUT)
        .map(|_| (0..LATENT).map(|_| rng.normal()).collect())
        .collect();
    let a: Vec<Vec<f32>> = za
        .iter()
        .map(|x| ja.iter().map(|j| dot(j, x)).collect())
        .collect();
    let b: Vec<Vec<f32>> = zb
        .iter()
        .map(|x| jb.iter().map(|j| dot(j, x) + 0.01 * rng.normal()).collect())
        .collect();

    let (train, test) = split(N, 7, 0.25);
    let xm = centroid(&gather(&a, &train));
    let ym = centroid(&gather(&b, &train));
    let xs = subtract(&gather(&a, &train), &xm);
    let ys = subtract(&gather(&b, &train), &ym);

    let mut head = Head::random(IN, OUT, 7, 0.01);
    let mut sc = Scratch::default();
    let mut first = 0.0f32;
    let mut last = 0.0f32;
    for epoch in 0..600 {
        let loss = head.info_nce_step(&xs, &ys, 0.05, 0.07, &mut sc);
        assert!(loss.is_finite(), "loss went to {loss} at epoch {epoch}");
        if epoch == 0 {
            first = loss;
        }
        last = loss;
    }
    assert!(last < first, "loss did not fall: {first} -> {last}");

    let pred = subtract(&gather(&a, &test), &xm);
    let tgt = subtract(&gather(&b, &test), &ym);
    let trained = retrieval_at(
        &pred.iter().map(|r| head.apply(r)).collect::<Vec<_>>(),
        &tgt,
        1,
    );
    let control_head = Head::random(IN, OUT, 99, 1.0 / (IN as f32).sqrt());
    let control = retrieval_at(
        &pred
            .iter()
            .map(|r| control_head.apply(r))
            .collect::<Vec<_>>(),
        &tgt,
        1,
    );
    let chance = 1.0 / test.len() as f32;
    assert!(
        trained > control + 0.25,
        "trained {trained} vs control {control}"
    );
    assert!(
        trained > 0.7,
        "trained retrieval@1 {trained} is too low to call this aligned (chance {chance})"
    );
}

#[test]
fn the_step_stays_finite_at_a_very_small_temperature() {
    let a = rows(6, 5, 21);
    let b = rows(6, 5, 22);
    let mut head = Head::random(5, 3, 21, 0.01);
    let mut sc = Scratch::default();
    let loss = head.info_nce_step(&a, &b, 0.05, 0.001, &mut sc);
    assert!(loss.is_finite(), "loss {loss}");
    assert!(head.w.iter().all(|w| w.is_finite()));
    assert!(head.w.iter().any(|w| *w != 0.0), "no weight moved");
}

#[test]
fn the_split_keeps_every_row_exactly_once() {
    let (train, test) = split(37, 3, 0.25);
    assert_eq!(test.len(), 9);
    assert_eq!(train.len(), 28);
    let mut all: Vec<usize> = train.iter().chain(test.iter()).copied().collect();
    all.sort_unstable();
    assert_eq!(all, (0..37).collect::<Vec<_>>());

    // a tiny set still holds at least one row back
    let (train, test) = split(2, 3, 0.25);
    assert_eq!((train.len(), test.len()), (1, 1));
}

#[test]
fn a_rotated_batch_has_the_same_rows_and_no_pairing_left() {
    let b = rows(5, 3, 31);
    let r = rotated(&b);
    assert_eq!(r.len(), b.len());
    assert_eq!(r[0], b[1]);
    assert_eq!(r[4], b[0]);
    assert_eq!(rotated(&[]).len(), 0);
}

#[test]
fn an_empty_mask_is_the_ordinary_step() {
    let a = rows(9, 6, 51);
    let b = rows(9, 4, 52);
    let mut plain = Head::random(6, 4, 53, 0.02);
    let mut masked = Head::random(6, 4, 53, 0.02);
    let mut sc = Scratch::default();
    let l1 = plain.info_nce_step(&a, &b, 0.05, 0.07, &mut sc);
    let l2 = masked.info_nce_step_masked(&a, &b, &[false; 81], 0.05, 0.07, &mut sc);
    assert!((l1 - l2).abs() < 1e-6, "plain {l1}, masked {l2}");
    assert_eq!(plain.w, masked.w);
}

#[test]
fn ignoring_every_false_negative_leaves_the_head_alone() {
    // Every off-diagonal is another valid partner; the diagonal is the only denominator entry,
    // so the loss is zero and there is no gradient to take.
    let n = 4;
    let a = rows(n, 5, 61);
    let b = rows(n, 3, 62);
    let mut head = Head::random(5, 3, 63, 0.02);
    let before = head.w.clone();
    let mut sc = Scratch::default();
    let loss = head.info_nce_step_masked(&a, &b, &vec![true; n * n], 0.05, 0.07, &mut sc);
    assert!(loss.abs() < 1e-7, "loss {loss}");
    assert_eq!(head.w, before, "weights moved with no negatives left");
}

#[test]
fn masking_one_pair_removes_only_that_row_term() {
    // n = 2, identity map, orthogonal rows: each row has diag score 1 and off-diag 0 at temp 1.
    // Ignoring row 0's only negative makes that row's loss zero; row 1 still pays its full term.
    let a = vec![vec![1.0f32, 0.0], vec![0.0, 1.0]];
    let b = a.clone();
    let identity = || Head {
        in_dim: 2,
        out_dim: 2,
        w: vec![1.0, 0.0, 0.0, 1.0],
    };
    let mut full = identity();
    let mut masked = identity();
    let mut sc = Scratch::default();
    let l_full = full.info_nce_step(&a, &b, 0.0, 1.0, &mut sc);
    let mask = [false, true, false, false];
    let l_masked = masked.info_nce_step_masked(&a, &b, &mask, 0.0, 1.0, &mut sc);
    assert!(
        (l_masked - l_full / 2.0).abs() < 1e-6,
        "masked {l_masked}, full {l_full}"
    );
}

#[test]
#[should_panic(expected = "ignore must be empty or an n*n row-major mask")]
fn a_mask_of_the_wrong_shape_is_rejected() {
    let a = rows(3, 4, 71);
    let b = rows(3, 4, 72);
    let mut head = Head::random(4, 4, 73, 0.02);
    let mut sc = Scratch::default();
    head.info_nce_step_masked(&a, &b, &[true; 8], 0.05, 0.07, &mut sc);
}

#[test]
fn same_labels_mark_both_false_negative_directions() {
    // rows 0 and 2 share a caption; rows 1 and 3 are unique
    let m = same_label_mask(&[7, 8, 7, 9]);
    let mut marked = Vec::new();
    for i in 0..4 {
        for j in 0..4 {
            if m[i * 4 + j] {
                marked.push((i, j));
            }
        }
    }
    assert_eq!(marked, vec![(0, 2), (2, 0)]);
}
