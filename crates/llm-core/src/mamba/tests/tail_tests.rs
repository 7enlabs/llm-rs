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

#[test]
fn the_mamba2_conv_and_scan_match_llama_cpp_ggml_numbers() {
    use crate::gguf::Value;
    use crate::gguf_write::{write, File_, Tensor};
    // One token through ggml 1.3.0 (llama.cpp 0e66cad): ggml_ssm_conv on a zero
    // [d_conv-1, channels] state, bias, ggml_silu, then ggml_ssm_scan with A per head,
    // B/C from the same conv output and y + x * D. inner 4, state 2, groups 1, heads 2,
    // kernel 3, channels 8.
    // ggml y     = [-0.009644648, -0.006704120, 0.000368221, -0.000618625]
    // ggml state = [-0.000140352, -0.000255620, -0.000097561, -0.000177685,
    //               -0.000037102, -0.000067572, 0.000062333, 0.000113524]
    let path = scratch_gguf("ggmlblock.gguf");
    let cfg = MambaConfig {
        inner: 4,
        state: 2,
        groups: 1,
        heads: 2,
    };
    let channels = cfg.conv_channels();
    let kernel = 3;
    let mut w = vec![0.0f32; channels * kernel];
    let mut cb = vec![0.0f32; channels];
    let mut xbc = vec![0.0f32; channels];
    for c in 0..channels {
        w[c * kernel] = 0.1 * (c as f32 + 1.0);
        w[c * kernel + 1] = -0.05 * (c as f32 + 1.0);
        w[c * kernel + 2] = 0.02 * (c as f32 + 1.0);
        cb[c] = 0.01 * c as f32 - 0.02;
        xbc[c] = 0.1 * (c as f32 - 3.0);
    }
    let dt_bias = [-0.05f32, 0.03];
    let a = [-0.5f32, -0.25];
    let d = [0.75f32, -0.125];
    let proj = [0.0f32; 14];
    let norm = [1.0f32; 4];
    let tensors = [
        Tensor {
            name: "blk.0.ssm_conv1d.weight",
            dims: &[3, 8],
            data: &w,
            quantised: None,
        },
        Tensor {
            name: "blk.0.ssm_conv1d.bias",
            dims: &[8],
            data: &cb,
            quantised: None,
        },
        Tensor {
            name: "blk.0.ssm_dt.bias",
            dims: &[2],
            data: &dt_bias,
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
            dims: &[1, 4],
            data: &norm,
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
    let mut layer = SsmLayer::load(&g, &path, 0, &cfg, kernel).unwrap();
    let mut st = MambaState::new(&cfg);
    let mut y = [0.0f32; 4];
    layer
        .step_token(&mut st, &cfg, &xbc, &[0.1, 0.2], &mut y)
        .unwrap();
    let want_y = [
        -0.009_644_648f32,
        -0.006_704_12,
        0.000_368_221,
        -0.000_618_625,
    ];
    for (got, want) in y.iter().zip(want_y) {
        assert!((got - want).abs() < 1e-7, "y got {got}, ggml {want}");
    }
    let want_state = [
        -0.000_140_352f32,
        -0.000_255_62,
        -0.000_097_561,
        -0.000_177_685,
        -0.000_037_102,
        -0.000_067_572,
        0.000_062_333,
        0.000_113_524,
    ];
    for (got, want) in st.h().iter().zip(want_state) {
        assert!((got - want).abs() < 1e-7, "state got {got}, ggml {want}");
    }
}

#[test]
fn the_mamba2_multi_token_conv_and_scan_match_llama_cpp_ggml_numbers() {
    use crate::gguf::Value;
    use crate::gguf_write::{write, File_, Tensor};
    // Three tokens through the same ggml 1.3.0 graph (llama.cpp 0e66cad) from a zero state:
    // inner 4, d_state 2, groups 2, heads 2, kernel 3, channels 12, tokens 3.
    // ggml y     = [-0.015468055, -0.012645573, 0.001193698, 0.000234149,
    //               -0.009325406, -0.002557250, -0.000641962, -0.001557316,
    //               -0.019667974, -0.019201359, 0.001831458, 0.001110119]
    // ggml state = [-0.000276541, -0.000820064, -0.000173645, -0.000662320,
    //               -0.000954456, -0.001588613, -0.000207183, -0.000464321]
    let path = scratch_gguf("ggmlmulti.gguf");
    let cfg = MambaConfig {
        inner: 4,
        state: 2,
        groups: 2,
        heads: 2,
    };
    let channels = cfg.conv_channels();
    let kernel = 3;
    let nt = 3;
    let mut w = vec![0.0f32; channels * kernel];
    let mut cb = vec![0.0f32; channels];
    for c in 0..channels {
        w[c * kernel] = 0.07 * (c as f32 + 1.0);
        w[c * kernel + 1] = -0.04 * (c as f32 + 1.0);
        w[c * kernel + 2] = 0.03 * (c as f32 + 1.0);
        cb[c] = 0.015 * c as f32 - 0.03;
    }
    let mut xbc = vec![0.0f32; channels * nt];
    let mut dt_raw = vec![0.0f32; 2 * nt];
    for t in 0..nt {
        for c in 0..channels {
            xbc[t * channels + c] = 0.08 * (c as f32 - 5.0) + 0.03 * t as f32;
        }
        dt_raw[t * 2] = 0.10 + 0.05 * t as f32;
        dt_raw[t * 2 + 1] = 0.20 - 0.02 * t as f32;
    }
    let dt_bias = [-0.05f32, 0.03];
    let a = [-0.5f32, -0.25];
    let d = [0.75f32, -0.125];
    let proj = vec![0.0f32; 18];
    let norm = [1.0f32; 4];
    let tensors = [
        Tensor {
            name: "blk.0.ssm_conv1d.weight",
            dims: &[3, 12],
            data: &w,
            quantised: None,
        },
        Tensor {
            name: "blk.0.ssm_conv1d.bias",
            dims: &[12],
            data: &cb,
            quantised: None,
        },
        Tensor {
            name: "blk.0.ssm_dt.bias",
            dims: &[2],
            data: &dt_bias,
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
            dims: &[1, 18],
            data: &proj,
            quantised: None,
        },
        Tensor {
            name: "blk.0.ssm_norm.weight",
            dims: &[1, 4],
            data: &norm,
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
    let mut layer = SsmLayer::load(&g, &path, 0, &cfg, kernel).unwrap();
    let mut st = MambaState::new(&cfg);
    let mut all_y = Vec::new();
    for t in 0..nt {
        let mut y = [0.0f32; 4];
        layer
            .step_token(
                &mut st,
                &cfg,
                &xbc[t * channels..(t + 1) * channels],
                &dt_raw[t * 2..t * 2 + 2],
                &mut y,
            )
            .unwrap();
        all_y.extend_from_slice(&y);
    }
    let want_y = [
        -0.015_468_055f32,
        -0.012_645_573,
        0.001_193_698,
        0.000_234_149,
        -0.009_325_406,
        -0.002_557_25,
        -0.000_641_962,
        -0.001_557_316,
        -0.019_667_974,
        -0.019_201_359,
        0.001_831_458,
        0.001_110_119,
    ];
    for (got, want) in all_y.iter().zip(want_y) {
        assert!((got - want).abs() < 1e-7, "y got {got}, ggml {want}");
    }
    let want_state = [
        -0.000_276_541f32,
        -0.000_820_064,
        -0.000_173_645,
        -0.000_662_32,
        -0.000_954_456,
        -0.001_588_613,
        -0.000_207_183,
        -0.000_464_321,
    ];
    for (got, want) in st.h().iter().zip(want_state) {
        assert!((got - want).abs() < 1e-7, "state got {got}, ggml {want}");
    }
}

#[test]
fn silu_matches_the_ggml_avx512_float_bits() {
    for (x, want) in [
        (-1.5f32, 0xbe8c_1a52u32),
        (-0.25, 0xbde0_2a65),
        (0.1, 0x3d57_080fu32),
        (2.3, 0x4005_c965),
    ] {
        let got = crate::mamba::silu_ggml(x).to_bits();
        assert_eq!(got, want, "silu({x}) got {got:#x}, ggml {want:#x}");
    }
}
