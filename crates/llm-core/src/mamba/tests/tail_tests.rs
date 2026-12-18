use super::*;

#[test]
fn the_mamba2_tail_matches_llama_cpp_ggml_numbers() {
    use crate::gguf::Value;
    use crate::gguf_write::{write, File_, Tensor};
    // Same inputs and graph as a harness built against ggml 1.3.0 (llama.cpp 0e66cad):
    // ggml_swiglu_split(z, y) -> reshape [2,2] -> ggml_rms_norm(1e-5) * ssm_norm
    // -> reshape [4] -> ggml_mul_mat(ssm_out, y).
    // ggml printed y  = [1.079434395, -0.7638283, -2.8193457, 0.16963588]
    // ggml printed out = [1.079434395, -0.7638283, -2.3341038].
    let path = scratch_gguf("ggmltail.gguf");
    let cfg = MambaConfig {
        inner: 4,
        state: 1,
        groups: 2,
        heads: 2,
    };
    let w = [1.0f32; 32];
    let b = [0.0f32; 8];
    let dt = [0.0f32; 2];
    let a = [-1.0f32; 2];
    let d = [1.0f32; 2];
    let proj = [0.0f32; 14];
    let norm = [1.2f32, 0.7, 2.0, 1.5];
    let out = [
        1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0,
    ];
    let tensors = [
        Tensor {
            name: "blk.0.ssm_conv1d.weight",
            dims: &[4, 8],
            data: &w,
            quantised: None,
        },
        Tensor {
            name: "blk.0.ssm_conv1d.bias",
            dims: &[8],
            data: &b,
            quantised: None,
        },
        Tensor {
            name: "blk.0.ssm_dt.bias",
            dims: &[2],
            data: &dt,
            quantised: None,
        },
        Tensor {
            name: "blk.0.ssm_a",
            dims: &[2],
            data: &a,
            quantised: None,
        },
        Tensor {
            name: "blk.0.ssm_d",
            dims: &[2],
            data: &d,
            quantised: None,
        },
        Tensor {
            name: "blk.0.ssm_in.weight",
            dims: &[1, 14],
            data: &proj,
            quantised: None,
        },
        Tensor {
            name: "blk.0.ssm_norm.weight",
            dims: &[2, 2],
            data: &norm,
            quantised: None,
        },
        Tensor {
            name: "blk.0.ssm_out.weight",
            dims: &[4, 3],
            data: &out,
            quantised: None,
        },
    ];
    write(
        &path,
        &File_ {
            metadata: &[("general.architecture", Value::Str("nemotron_h".into()))],
            tensors: &tensors,
        },
    )
    .unwrap();
    let g = crate::gguf::Gguf::open(&path).unwrap();
    let layer = SsmLayer::load(&g, &path, 0, &cfg, 4).unwrap();
    let mut y = [1.0f32, 2.0, -1.5, 0.8];
    let z = [0.5f32, -0.5, 1.0, 0.2];
    layer.finish(&cfg, &mut y, &z, 1e-5).unwrap();
    for (got, want) in y
        .iter()
        .zip([1.0794344f32, -0.7638283, -2.8193457, 0.16963588])
    {
        assert!((got - want).abs() < 1e-6, "got {got}, ggml {want}");
    }
    let o = layer.out_proj(&y).unwrap();
    for (got, want) in o.iter().zip([1.0794344f32, -0.7638283, -2.3341038]) {
        assert!((got - want).abs() < 1e-6, "got {got}, ggml {want}");
    }
}
