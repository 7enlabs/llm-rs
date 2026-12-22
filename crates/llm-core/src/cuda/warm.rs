//! Paying the first-touch cost of every weight once, at load, instead of inside whichever
//! prefill arrives first. Split out of `cuda.rs` because that file is close to the size the
//! quality gate allows.

use super::*;

/// Pay the first-touch cost of every weight before the first token.
///
/// A Q8 weight reaches the device only when `run` first sees it, and that first sight costs a
/// dequantise of the whole matrix plus `cudaMalloc` plus `cudaMemcpy`. Measured on a T4 with
/// `Qwen3-0.6B-Q8_0.gguf`, prefill is flat in prompt length because of it: 2.17 s for a one
/// token prompt and 2.38 s for nineteen, against 0.07 s to 1.01 s on the CPU over the same
/// range. llama.cpp charges the same work once at load and its prompt eval is 30.69 ms.
///
/// The cost does not change with prompt length, so it belongs at load, where a caller can
/// print it once, instead of in whichever prefill happens to arrive first.
///
/// A zero activation is enough: the upload is keyed by the matrix pointer and does not depend
/// on the values, so the device ends up holding the same bytes it would after a real matvec.
/// Returns `(visited, uploaded, bytes)`: `visited` counts the matrices the walk reached, which
/// is what a test can hold to account on a machine with no card, and `uploaded` counts the ones
/// the device took.
// `vram_bytes` and `try_gemv` are reached from `llm-gen`, which is a separate crate, so the
// same helper does not trip dead-code analysis there.
pub fn warm_weights(model: &crate::model::Model) -> (usize, usize, usize) {
    let mut visited = 0usize;
    let mut count = 0usize;
    let mut bytes = 0usize;
    let mut touch = |m: &crate::model::Mat| {
        let cols = m.cols();
        if cols == 0 || !cols.is_multiple_of(32) {
            return;
        }
        visited += 1;
        let act = ActQ8 {
            q: vec![0i8; cols],
            d: vec![1.0f32; cols / 32],
            ..Default::default()
        };
        if try_gemv(m, &act).is_some() {
            count += 1;
            bytes += m.read_bytes();
        }
    };
    touch(&model.tok_embd);
    if let Some(o) = &model.output {
        touch(o);
    }
    for l in &model.layers {
        for m in [&l.wq, &l.wk, &l.wv, &l.wo, &l.gate, &l.up, &l.down] {
            touch(m);
        }
    }
    (visited, count, bytes)
}

#[cfg(test)]
mod warm_tests {
    use super::*;

    /// The walk has to reach every weight, and it has to say so on a machine with no card: on a
    /// model whose matrices are f32 the device refuses all of them, so `uploaded` is zero while
    /// `visited` still counts what the warm-up looked at. Without the visited count this test
    /// would pass on a walk that touched nothing.
    #[test]
    fn warm_weights_visits_every_weight_in_the_model() {
        // `n_head * head_dim` has to be a multiple of the 32-value block as well, or the output
        // projection is 8 wide and the walk skips it on purpose: with `n_head = 2, head_dim = 4`
        // the count came to 13 instead of 15 and this test failed for the right reason.
        let n_embd = 32;
        let n_head = 8;
        let head_dim = 4;
        let model = crate::model::tests::tiny_llama_sized(n_embd, n_head, head_dim, 32);
        let (visited, uploaded, bytes) = warm_weights(&model);
        let layers = model.layers.len();
        assert_eq!(
            visited,
            layers * 7 + 1,
            "warm-up must reach the seven matrices in each of the {layers} layers plus token_embd"
        );
        let zero = ActQ8 {
            q: vec![0i8; n_embd],
            d: vec![1.0f32; n_embd / 32],
            ..Default::default()
        };
        if try_gemv(&model.tok_embd, &zero).is_none() {
            assert_eq!(
                (uploaded, bytes),
                (0, 0),
                "no device means nothing was uploaded"
            );
        }
    }
}
