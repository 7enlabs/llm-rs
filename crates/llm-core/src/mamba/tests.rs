use super::*;

fn cfg() -> MambaConfig {
    MambaConfig {
        inner: 2,
        state: 2,
        groups: 1,
        heads: 2,
    }
}

#[test]
fn first_step_matches_hand_arithmetic() {
    let c = cfg();
    let mut st = MambaState::new(&c);
    let x = [2.0, -1.0];
    let dt = [0.5, 1.0];
    let a = [-1.0, -2.0];
    let b = [1.0, 2.0];
    let cc = [3.0, 0.5];
    let d = [0.25, 0.0];
    let mut y = [0.0; 2];
    let p = Step {
        x: &x,
        dt: &dt,
        a: &a,
        b: &b,
        c: &cc,
        d: &d,
    };
    step(&mut st, &c, &p, &mut y).unwrap();
    // channel 0: decay e=exp(-0.5), h = 0 + 0.5*2*b = b, y = 3*1 + 0.5*2*0.25
    let want0 = 0.5 * 2.0;
    assert!((st.h()[0] - want0 * b[0]).abs() < 1e-6);
    assert!((st.h()[1] - want0 * b[1]).abs() < 1e-6);
    let want_y0 = 3.0 * want0 * b[0] + 0.5 * want0 * b[1] + 0.25 * 2.0;
    assert!((y[0] - want_y0).abs() < 1e-5, "{} {}", y[0], want_y0);
    // channel 1: decay e=exp(-2), h = 0 + 1*(-1)*b
    let want1 = -1.0;
    assert!((st.h()[2] - want1 * b[0]).abs() < 1e-6);
    let want_y1 = 3.0 * want1 * b[0] + 0.5 * want1 * b[1];
    assert!((y[1] - want_y1).abs() < 1e-5);
}

#[test]
fn zero_input_decays_the_state_without_adding() {
    let c = cfg();
    let mut st = MambaState::new(&c);
    st.h[0] = 1.0;
    st.h[1] = 2.0;
    st.h[2] = 3.0;
    st.h[3] = 4.0;
    let x = [0.0, 0.0];
    let dt = [0.5, 1.0];
    let a = [-1.0, -1.0];
    let b = [0.0, 0.0];
    let cc = [0.0, 0.0];
    let d = [0.0, 0.0];
    let mut y = [9.0; 2];
    let p = Step {
        x: &x,
        dt: &dt,
        a: &a,
        b: &b,
        c: &cc,
        d: &d,
    };
    step(&mut st, &c, &p, &mut y).unwrap();
    assert!((st.h()[0] - (-0.5f32).exp()).abs() < 1e-6);
    assert!((st.h()[2] - 3.0 * (-1.0f32).exp()).abs() < 1e-6);
    assert_eq!(y, [0.0, 0.0]);
}

#[test]
fn a_group_shares_its_b_and_c_vectors() {
    let c = MambaConfig {
        inner: 4,
        state: 1,
        groups: 2,
        heads: 4,
    };
    let mut st = MambaState::new(&c);
    let x = [1.0, 1.0, 1.0, 1.0];
    let dt = [1.0; 4];
    let a = [0.0; 4];
    let b = [1.0, 10.0];
    let cc = [1.0, 2.0];
    let d = [0.0; 4];
    let mut y = [0.0; 4];
    let p = Step {
        x: &x,
        dt: &dt,
        a: &a,
        b: &b,
        c: &cc,
        d: &d,
    };
    step(&mut st, &c, &p, &mut y).unwrap();
    // channels 0,1 are group 0; channels 2,3 are group 1
    assert_eq!(y, [1.0, 1.0, 20.0, 20.0]);
}

#[test]
fn the_skip_term_passes_the_input_through() {
    let c = cfg();
    let mut st = MambaState::new(&c);
    let x = [3.0, 4.0];
    let dt = [0.0; 2];
    let a = [-1.0; 2];
    let b = [0.0; 2];
    let cc = [0.0; 2];
    let d = [2.0, -1.0];
    let mut y = [0.0; 2];
    let p = Step {
        x: &x,
        dt: &dt,
        a: &a,
        b: &b,
        c: &cc,
        d: &d,
    };
    step(&mut st, &c, &p, &mut y).unwrap();
    assert_eq!(y, [6.0, -4.0]);
}

#[test]
fn shapes_and_signs_are_refused() {
    let c = cfg();
    let mut st = MambaState::new(&c);
    let mut y = [0.0; 2];
    let (x, dt, a, b, cc, d) = (
        [0.0f32; 2],
        [0.5f32; 2],
        [-1.0f32; 2],
        [1.0f32; 2],
        [1.0f32; 2],
        [0.0f32; 2],
    );
    let bad = Step {
        x: &x[..1],
        dt: &dt,
        a: &a,
        b: &b,
        c: &cc,
        d: &d,
    };
    assert!(step(&mut st, &c, &bad, &mut y).is_err());
    let positive = [0.1f32, -1.0];
    let p = Step {
        x: &x,
        dt: &dt,
        a: &positive,
        b: &b,
        c: &cc,
        d: &d,
    };
    let err = step(&mut st, &c, &p, &mut y).unwrap_err();
    assert!(err.contains("decay"), "{err}");
    let bad_cfg = MambaConfig {
        inner: 3,
        state: 2,
        groups: 2,
        heads: 1,
    };
    assert!(bad_cfg.check().is_err());
}

#[test]
fn per_head_parameters_repeat_over_the_head_channels() {
    // inner 4, heads 2: channels 0-1 use head 0, channels 2-3 use head 1
    let c = MambaConfig {
        inner: 4,
        state: 1,
        groups: 1,
        heads: 2,
    };
    assert_eq!(
        (c.head_of(0), c.head_of(1), c.head_of(2), c.head_of(3)),
        (0, 0, 1, 1)
    );
    let x = [1.0, 2.0, 3.0, 4.0];
    let dt_h = [0.5, 1.0];
    let a_h = [-1.0, -2.0];
    let d_h = [0.1, 0.2];
    let b = [2.0];
    let cc = [1.0];
    let mut y_head = [0.0; 4];
    let mut st_head = MambaState::new(&c);
    let p = Step {
        x: &x,
        dt: &dt_h,
        a: &a_h,
        b: &b,
        c: &cc,
        d: &d_h,
    };
    step(&mut st_head, &c, &p, &mut y_head).unwrap();
    // spelling the same head values out per channel gives the same numbers
    let dt = [0.5, 0.5, 1.0, 1.0];
    let a = [-1.0, -1.0, -2.0, -2.0];
    let d = [0.1, 0.1, 0.2, 0.2];
    let mut y_flat = [0.0; 4];
    let mut st_flat = MambaState::new(&c);
    let q = Step {
        x: &x,
        dt: &dt,
        a: &a,
        b: &b,
        c: &cc,
        d: &d,
    };
    step(&mut st_flat, &c, &q, &mut y_flat).unwrap();
    assert_eq!(y_head, y_flat);
    assert_eq!(st_head.h(), st_flat.h());
    // channel 0: h = 0.5*1*2 = 1, y = 1 + 0.1*1; channel 2: h = 1*3*2 = 6, y = 6 + 0.2*3
    assert!((y_head[0] - 1.1).abs() < 1e-5, "{}", y_head[0]);
    assert!((y_head[2] - 6.6).abs() < 1e-5, "{}", y_head[2]);
}

#[test]
fn a_second_token_builds_on_the_first() {
    let c = cfg();
    let mut st = MambaState::new(&c);
    let x = [1.0, 1.0];
    let dt = [1.0, 1.0];
    let a = [0.0, 0.0];
    let b = [1.0, 1.0];
    let cc = [1.0, 0.0];
    let d = [0.0, 0.0];
    let mut y1 = [0.0; 2];
    let mut y2 = [0.0; 2];
    let p = Step {
        x: &x,
        dt: &dt,
        a: &a,
        b: &b,
        c: &cc,
        d: &d,
    };
    step(&mut st, &c, &p, &mut y1).unwrap();
    step(&mut st, &c, &p, &mut y2).unwrap();
    assert_eq!(y1, [1.0, 1.0]);
    assert_eq!(y2, [2.0, 2.0]);
}

#[test]
fn conv_reads_the_last_kernel_inputs_oldest_first() {
    // one channel, kernel 3, weight [1, 2, 3] oldest tap first, no bias
    let mut c = DepthwiseConv::new(1, 3, vec![1.0, 2.0, 3.0], vec![0.0]).unwrap();
    let mut y = [0.0; 1];
    // t=0: hist [0,0,5] -> 15
    c.step(&[5.0], &mut y).unwrap();
    assert_eq!(y, [15.0]);
    // t=1: hist [0,5,7] -> 2*5 + 3*7 = 31
    c.step(&[7.0], &mut y).unwrap();
    assert_eq!(y, [31.0]);
    // t=2: hist [5,7,11] -> 5 + 14 + 33 = 52
    c.step(&[11.0], &mut y).unwrap();
    assert_eq!(y, [52.0]);
    // the extra-old input (5) leaves after three steps: t=3 hist [7,11,2] -> 7+22+6
    c.step(&[2.0], &mut y).unwrap();
    assert_eq!(y, [35.0]);
}

#[test]
fn conv_channels_never_read_each_other() {
    // two channels, kernel 2: channel 0 weight [1,0], channel 1 weight [0,10], no bias
    let mut c = DepthwiseConv::new(2, 2, vec![1.0, 0.0, 0.0, 10.0], vec![0.0, 0.0]).unwrap();
    let mut y = [0.0; 2];
    c.step(&[3.0, 4.0], &mut y).unwrap();
    // channel 0 reads its previous input (0) with tap 1; channel 1 reads its current input
    assert_eq!(y, [0.0, 40.0]);
    c.step(&[5.0, 6.0], &mut y).unwrap();
    assert_eq!(y, [3.0, 60.0]);
}

#[test]
fn conv_adds_its_bias_and_reset_forgets_history() {
    let mut c = DepthwiseConv::new(1, 2, vec![1.0, 1.0], vec![0.5]).unwrap();
    let mut y = [0.0; 1];
    c.step(&[2.0], &mut y).unwrap();
    assert_eq!(y, [2.5]);
    c.step(&[4.0], &mut y).unwrap();
    assert_eq!(y, [6.5]);
    c.reset();
    assert_eq!(c.hist(), &[0.0, 0.0]);
    c.step(&[4.0], &mut y).unwrap();
    assert_eq!(y, [4.5]);
}

#[test]
fn conv_refuses_bad_shapes() {
    assert!(DepthwiseConv::new(0, 2, vec![], vec![]).is_err());
    assert!(DepthwiseConv::new(1, 0, vec![], vec![0.0]).is_err());
    assert!(DepthwiseConv::new(2, 2, vec![1.0; 3], vec![0.0; 2]).is_err());
    assert!(DepthwiseConv::new(2, 2, vec![1.0; 4], vec![0.0; 1]).is_err());
    let mut c = DepthwiseConv::new(2, 2, vec![1.0; 4], vec![0.0; 2]).unwrap();
    let mut y = [0.0; 2];
    assert!(c.step(&[1.0], &mut y).is_err());
    assert!(c.step(&[1.0, 2.0], &mut [0.0; 1]).is_err());
}

#[test]
fn silu_maps_zero_to_zero_and_matches_the_formula() {
    let mut v = [0.0f32, 1.0, -1.0, 2.5];
    silu_in_place(&mut v);
    assert_eq!(v[0], 0.0);
    assert!((v[1] - 0.731_058_6).abs() < 1e-6, "{}", v[1]);
    assert!((v[2] - -0.268_941_4).abs() < 1e-6, "{}", v[2]);
    let want = 2.5 / (1.0 + (-2.5f32).exp());
    assert!((v[3] - want).abs() < 1e-6);
}

fn scratch_gguf(name: &str) -> String {
    let d = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("target")
        .join("mamba-tests");
    std::fs::create_dir_all(&d).unwrap();
    d.join(name).to_str().unwrap().to_string()
}

/// Shapes of the fixture: inner 2, state 2, groups 1 -> 6 conv channels; 2 heads.
fn ssm_cfg() -> MambaConfig {
    MambaConfig {
        inner: 2,
        state: 2,
        groups: 1,
        heads: 2,
    }
}

/// Writes a minimal Nemotron-H-like file with one SSM block, using the shapes the real
/// Nemotron3-Nano-4B file records: conv channels = inner + 2 * groups * state (6 here), and
/// ssm_a / ssm_d / ssm_dt.bias sized per head (2 here).
fn write_ssm_file(name: &str, transpose: bool) -> String {
    use crate::gguf::Value;
    use crate::gguf_write::{write, File_, Tensor};
    let path = scratch_gguf(name);
    let (channels, kernel, heads) = (6usize, 3usize, 2usize);
    // weight[channel][tap] = channel*10 + tap
    let mut w = vec![0.0f32; channels * kernel];
    for c in 0..channels {
        for j in 0..kernel {
            w[c * kernel + j] = (c * 10 + j) as f32;
        }
    }
    let w_data: Vec<f32> = if transpose {
        // store channel-fastest: entry (c, j) at c + j*channels
        let mut out = vec![0.0f32; channels * kernel];
        for c in 0..channels {
            for j in 0..kernel {
                out[c + j * channels] = w[c * kernel + j];
            }
        }
        out
    } else {
        w
    };
    let dims: [u64; 2] = if transpose {
        [channels as u64, kernel as u64]
    } else {
        [kernel as u64, channels as u64]
    };
    let mut bias = vec![0.0f32; channels];
    bias[0] = 1.0;
    let dt = [0.1f32, 0.2];
    let a = [-1.0f32, -2.0];
    let d = [0.0f32, 1.0];
    let meta = [("general.architecture", Value::Str("nemotron_h".into()))];
    let tensors = [
        Tensor {
            name: "blk.0.ssm_conv1d.weight",
            dims: &dims,
            data: &w_data,
            quantised: None,
        },
        Tensor {
            name: "blk.0.ssm_conv1d.bias",
            dims: &[channels as u64],
            data: &bias,
            quantised: None,
        },
        Tensor {
            name: "blk.0.ssm_dt.bias",
            dims: &[heads as u64],
            data: &dt,
            quantised: None,
        },
        Tensor {
            name: "blk.0.ssm_a",
            dims: &[1, heads as u64],
            data: &a,
            quantised: None,
        },
        Tensor {
            name: "blk.0.ssm_d",
            dims: &[1, heads as u64],
            data: &d,
            quantised: None,
        },
        Tensor {
            name: "blk.0.ssm_in.weight",
            dims: &[3, 10],
            data: &[0.0f32; 30],
            quantised: None,
        },
        Tensor {
            name: "blk.0.ssm_norm.weight",
            dims: &[1, 2],
            data: &[0.0f32; 2],
            quantised: None,
        },
    ];
    write(
        &path,
        &File_ {
            metadata: &meta,
            tensors: &tensors,
        },
    )
    .unwrap();
    path
}

fn conv_step(c: &mut DepthwiseConv, x: [f32; 6]) -> [f32; 6] {
    let mut y = [0.0; 6];
    c.step(&x, &mut y).unwrap();
    y
}

#[test]
fn a_file_with_ssm_tensors_loads_its_layer() {
    let path = write_ssm_file("one.gguf", false);
    let g = crate::gguf::Gguf::open(&path).unwrap();
    let mut l = SsmLayer::load(&g, &path, 0, &ssm_cfg(), 3).unwrap();
    // channel 0 weight [0,1,2], bias 1: hist [0,0,1] -> 2*1 + 1 = 3; other channels see zeros
    assert_eq!(
        conv_step(&mut l.conv, [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        [3.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    );
    // c0 hist [0,1,0] -> 1*1 + bias 1 = 2
    assert_eq!(
        conv_step(&mut l.conv, [0.0; 6]),
        [2.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    );
    assert_eq!(l.dt_bias, [0.1, 0.2]);
    assert_eq!(l.a, [-1.0, -2.0]);
    assert_eq!(l.d, [0.0, 1.0]);
}

#[test]
fn the_transposed_conv_layout_lands_the_same_weights() {
    let path = write_ssm_file("transposed.gguf", true);
    let g = crate::gguf::Gguf::open(&path).unwrap();
    let mut l = SsmLayer::load(&g, &path, 0, &ssm_cfg(), 3).unwrap();
    assert_eq!(
        conv_step(&mut l.conv, [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        [3.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    );
    assert_eq!(
        conv_step(&mut l.conv, [0.0; 6]),
        [2.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    );
}

#[test]
fn a_missing_ssm_tensor_is_named() {
    use crate::gguf::Value;
    use crate::gguf_write::{write, File_, Tensor};
    let path = scratch_gguf("missing.gguf");
    let data = [1.0f32; 18];
    let tensors = [Tensor {
        name: "blk.0.ssm_conv1d.weight",
        dims: &[3, 6],
        data: &data,
        quantised: None,
    }];
    write(
        &path,
        &File_ {
            metadata: &[("general.architecture", Value::Str("nemotron_h".into()))],
            tensors: &tensors,
        },
    )
    .unwrap();
    let g = crate::gguf::Gguf::open(&path).unwrap();
    let err = SsmLayer::load(&g, &path, 0, &ssm_cfg(), 3).unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::NotFound);
    assert!(err.to_string().contains("ssm_conv1d.bias"), "{err}");
}

#[test]
fn a_conv_weight_with_the_wrong_dims_is_refused() {
    use crate::gguf::Value;
    use crate::gguf_write::{write, File_, Tensor};
    let path = scratch_gguf("baddims.gguf");
    let data = [1.0f32; 18];
    let tensors = [Tensor {
        name: "blk.0.ssm_conv1d.weight",
        dims: &[18],
        data: &data,
        quantised: None,
    }];
    write(
        &path,
        &File_ {
            metadata: &[("general.architecture", Value::Str("nemotron_h".into()))],
            tensors: &tensors,
        },
    )
    .unwrap();
    let g = crate::gguf::Gguf::open(&path).unwrap();
    let err = SsmLayer::load(&g, &path, 0, &ssm_cfg(), 3).unwrap_err();
    assert!(err.to_string().contains("dims"), "{err}");
}

#[test]
fn a_projection_without_the_z_xbc_dt_width_is_refused() {
    use crate::gguf::Value;
    use crate::gguf_write::{write, File_, Tensor};
    let path = scratch_gguf("badproj.gguf");
    let w = [0.0f32; 18];
    let b = [0.0f32; 6];
    let dt = [0.0f32; 2];
    let a = [-1.0f32; 2];
    let d = [1.0f32; 2];
    let tensors = [
        Tensor {
            name: "blk.0.ssm_conv1d.weight",
            dims: &[3, 6],
            data: &w,
            quantised: None,
        },
        Tensor {
            name: "blk.0.ssm_conv1d.bias",
            dims: &[6],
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
            dims: &[3, 9],
            data: &[0.0f32; 27],
            quantised: None,
        },
        Tensor {
            name: "blk.0.ssm_norm.weight",
            dims: &[1, 2],
            data: &[0.0f32; 2],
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
    let err = SsmLayer::load(&g, &path, 0, &ssm_cfg(), 3).unwrap_err();
    assert!(err.to_string().contains("inner + conv + heads"), "{err}");
}

fn write_meta_file(name: &str, meta: &[(&str, crate::gguf::Value)]) -> String {
    use crate::gguf_write::{write, File_};
    let path = scratch_gguf(name);
    write(
        &path,
        &File_ {
            metadata: meta,
            tensors: &[],
        },
    )
    .unwrap();
    path
}

#[test]
fn the_ssm_shapes_come_from_the_metadata() {
    use crate::gguf::Value;
    let path = write_meta_file(
        "meta.gguf",
        &[
            ("general.architecture", Value::Str("nemotron_h".into())),
            ("nemotron_h.ssm.conv_kernel", Value::U(4)),
            ("nemotron_h.ssm.inner_size", Value::U(16)),
            ("nemotron_h.ssm.state_size", Value::U(8)),
            ("nemotron_h.ssm.group_count", Value::U(2)),
            ("nemotron_h.ssm.time_step_rank", Value::U(8)),
        ],
    );
    let g = crate::gguf::Gguf::open(&path).unwrap();
    let (cfg, kernel) = MambaConfig::from_gguf(&g, "nemotron_h").unwrap();
    assert_eq!(
        cfg,
        MambaConfig {
            inner: 16,
            state: 8,
            groups: 2,
            heads: 8
        }
    );
    assert_eq!(kernel, 4);
}

#[test]
fn a_missing_ssm_shape_key_is_named_and_bad_shapes_are_refused() {
    use crate::gguf::Value;
    let path = write_meta_file(
        "meta-missing.gguf",
        &[
            ("nemotron_h.ssm.conv_kernel", Value::U(4)),
            ("nemotron_h.ssm.inner_size", Value::U(16)),
            ("nemotron_h.ssm.state_size", Value::U(8)),
        ],
    );
    let g = crate::gguf::Gguf::open(&path).unwrap();
    let err = MambaConfig::from_gguf(&g, "nemotron_h").unwrap_err();
    assert!(err.to_string().contains("ssm.group_count"), "{err}");

    let path = write_meta_file(
        "meta-bad.gguf",
        &[
            ("nemotron_h.ssm.conv_kernel", Value::U(4)),
            ("nemotron_h.ssm.inner_size", Value::U(7)),
            ("nemotron_h.ssm.state_size", Value::U(8)),
            ("nemotron_h.ssm.group_count", Value::U(2)),
            ("nemotron_h.ssm.time_step_rank", Value::U(1)),
        ],
    );
    let g = crate::gguf::Gguf::open(&path).unwrap();
    let err = MambaConfig::from_gguf(&g, "nemotron_h").unwrap_err();
    assert!(err.to_string().contains("do not divide"), "{err}");

    let path = write_meta_file(
        "meta-zero.gguf",
        &[("nemotron_h.ssm.conv_kernel", Value::U(0))],
    );
    let g = crate::gguf::Gguf::open(&path).unwrap();
    assert!(MambaConfig::from_gguf(&g, "nemotron_h").is_err());
}

#[test]
fn step_token_runs_conv_silu_split_and_per_head_dt() {
    let path = write_ssm_file("token.gguf", false);
    let g = crate::gguf::Gguf::open(&path).unwrap();
    let cfg = ssm_cfg();
    let mut layer = SsmLayer::load(&g, &path, 0, &cfg, 3).unwrap();
    let mut st1 = MambaState::new(&cfg);
    let xbc = [1.0f32; 6];
    let dt_raw = [0.0f32, 0.0];
    let mut y1 = [0.0f32; 2];
    layer
        .step_token(&mut st1, &cfg, &xbc, &dt_raw, &mut y1)
        .unwrap();

    // same token spelled out with the pieces step_token is built from
    let mut conv_out = [0.0f32; 6];
    layer.conv.reset();
    let mut layer2 = SsmLayer::load(&g, &path, 0, &cfg, 3).unwrap();
    layer2.conv.step(&xbc, &mut conv_out).unwrap();
    silu_in_place(&mut conv_out);
    let dt = [
        softplus(dt_raw[0] + layer.dt_bias[0]),
        softplus(dt_raw[1] + layer.dt_bias[1]),
    ];
    let p = Step {
        x: &conv_out[..2],
        dt: &dt,
        a: &layer.a,
        b: &conv_out[2..4],
        c: &conv_out[4..6],
        d: &layer.d,
    };
    let mut st2 = MambaState::new(&cfg);
    let mut y2 = [0.0f32; 2];
    step(&mut st2, &cfg, &p, &mut y2).unwrap();
    assert_eq!(y1, y2);
    assert_eq!(st1.h(), st2.h());
    assert!(y1.iter().any(|v| v.abs() > 1e-3), "{y1:?}");

    // shapes are checked before indexing
    assert!(layer
        .step_token(&mut st1, &cfg, &xbc[..5], &dt_raw, &mut y1)
        .unwrap_err()
        .contains("xbc"));
    assert!(layer
        .step_token(&mut st1, &cfg, &xbc, &dt_raw[..1], &mut y1)
        .unwrap_err()
        .contains("dt_raw"));
}

#[test]
fn project_does_the_row_dot_and_splits_z_xbc_dt() {
    use crate::gguf::Value;
    use crate::gguf_write::{write, File_, Tensor};
    let path = scratch_gguf("projdot.gguf");
    let w = [1.0f32; 18];
    let b = [0.0f32; 6];
    let dt = [0.0f32; 2];
    let a = [-1.0f32; 2];
    let d = [1.0f32; 2];
    // 10 output rows x 3 input features, weight(c) = r*3 + c + 1, stored as rows of F32
    let mut proj_w = Vec::new();
    for r in 0..10 {
        for c in 0..3 {
            proj_w.push((r * 3 + c) as f32 + 1.0);
        }
    }
    let tensors = [
        Tensor {
            name: "blk.0.ssm_conv1d.weight",
            dims: &[3, 6],
            data: &w,
            quantised: None,
        },
        Tensor {
            name: "blk.0.ssm_conv1d.bias",
            dims: &[6],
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
            dims: &[3, 10],
            data: &proj_w,
            quantised: None,
        },
        Tensor {
            name: "blk.0.ssm_norm.weight",
            dims: &[1, 2],
            data: &[0.0f32; 2],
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
    let layer = SsmLayer::load(&g, &path, 0, &ssm_cfg(), 3).unwrap();
    let p = layer.project(&ssm_cfg(), &[1.0, 1.0, 1.0]).unwrap();
    // row r of ssm_in is [3r+1, 3r+2, 3r+3], so y[r] = 9r + 6
    assert_eq!(p.z, [6.0, 15.0]);
    assert_eq!(p.xbc, [24.0, 33.0, 42.0, 51.0, 60.0, 69.0]);
    assert_eq!(p.dt_raw, [78.0, 87.0]);
    // wrong input length is refused before reading the tensor
    let err = layer.project(&ssm_cfg(), &[1.0]).unwrap_err();
    assert!(err.contains("input features"), "{err}");
}

#[test]
fn finish_gates_with_silu_z_then_applies_the_grouped_rms_norm() {
    use crate::gguf::Value;
    use crate::gguf_write::{write, File_, Tensor};
    let path = scratch_gguf("finish.gguf");
    let w = [1.0f32; 18];
    let b = [0.0f32; 6];
    let dt = [0.0f32; 2];
    let a = [-1.0f32; 2];
    let d = [1.0f32; 2];
    let proj_w = [0.0f32; 30];
    let norm_w = [2.0f32, 3.0];
    let tensors = [
        Tensor {
            name: "blk.0.ssm_conv1d.weight",
            dims: &[3, 6],
            data: &w,
            quantised: None,
        },
        Tensor {
            name: "blk.0.ssm_conv1d.bias",
            dims: &[6],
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
            dims: &[3, 10],
            data: &proj_w,
            quantised: None,
        },
        Tensor {
            name: "blk.0.ssm_norm.weight",
            dims: &[1, 2],
            data: &norm_w,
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
    let layer = SsmLayer::load(&g, &path, 0, &ssm_cfg(), 3).unwrap();
    let mut y = [1.0f32, 2.0];
    let z = [1.0f32, 1.0];
    layer.finish(&ssm_cfg(), &mut y, &z, 1e-5).unwrap();
    // silu(1) = 0.7310586; rms of [0.7310586, 1.4621172] with eps 1e-5 = 1.155909
    assert!((y[0] - 1.26494).abs() < 5e-4, "{}", y[0]);
    assert!((y[1] - 3.79472).abs() < 5e-4, "{}", y[1]);
    assert!(layer
        .finish(&ssm_cfg(), &mut y[..1], &z, 1e-5)
        .unwrap_err()
        .contains("expected 2"));
}

#[test]
fn out_proj_dots_each_row_and_forward_composes_the_block() {
    use crate::gguf::Value;
    use crate::gguf_write::{write, File_, Tensor};
    let path = scratch_gguf("outproj.gguf");
    let w = [1.0f32; 18];
    let b = [0.0f32; 6];
    let dt = [0.0f32; 2];
    let a = [-1.0f32; 2];
    let d = [1.0f32; 2];
    let proj_w = [0.0f32; 30];
    let norm_w = [1.0f32, 1.0];
    // ssm_out: 3 output rows x 2 input values, rows [1,0], [0,1], [1,1]
    let out_w = [1.0f32, 0.0, 0.0, 1.0, 1.0, 1.0];
    let tensors = [
        Tensor {
            name: "blk.0.ssm_conv1d.weight",
            dims: &[3, 6],
            data: &w,
            quantised: None,
        },
        Tensor {
            name: "blk.0.ssm_conv1d.bias",
            dims: &[6],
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
            dims: &[3, 10],
            data: &proj_w,
            quantised: None,
        },
        Tensor {
            name: "blk.0.ssm_norm.weight",
            dims: &[1, 2],
            data: &norm_w,
            quantised: None,
        },
        Tensor {
            name: "blk.0.ssm_out.weight",
            dims: &[2, 3],
            data: &out_w,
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
    let cfg = ssm_cfg();
    let mut layer = SsmLayer::load(&g, &path, 0, &cfg, 3).unwrap();
    assert_eq!(layer.out_proj(&[2.0, 3.0]).unwrap(), [2.0, 3.0, 5.0]);

    // forward is the four pieces in order
    let mut st1 = MambaState::new(&cfg);
    let got = layer
        .forward(&cfg, &mut st1, &[1.0, 0.5, -0.5], 1e-5)
        .unwrap();
    let p = layer.project(&cfg, &[1.0, 0.5, -0.5]).unwrap();
    let mut st2 = MambaState::new(&cfg);
    let mut y = vec![0.0f32; cfg.inner];
    layer
        .step_token(&mut st2, &cfg, &p.xbc, &p.dt_raw, &mut y)
        .unwrap();
    layer.finish(&cfg, &mut y, &p.z, 1e-5).unwrap();
    let want = layer.out_proj(&y).unwrap();
    assert_eq!(got, want);
    assert_eq!(st1.h(), st2.h());
    assert_eq!(got.len(), 3);
}

#[test]
fn project_keeps_the_input_projection_type_when_the_norm_tensor_is_f32() {
    use crate::gguf::Value;
    use crate::gguf_write::{write, File_, Tensor};
    let path = scratch_gguf("q8proj.gguf");
    let w = [1.0f32; 18];
    let b = [0.0f32; 6];
    let dt = [0.0f32; 2];
    let a = [-1.0f32; 2];
    let d = [1.0f32; 2];
    let norm_w = [1.0f32, 1.0];
    // The GGUF writer emits type 12 (Q4_K) for a quantised payload: 256 values in 144 zero bytes.
    let proj = vec![0u8; 10 * 144];
    let tensors = [
        Tensor {
            name: "blk.0.ssm_conv1d.weight",
            dims: &[3, 6],
            data: &w,
            quantised: None,
        },
        Tensor {
            name: "blk.0.ssm_conv1d.bias",
            dims: &[6],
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
            dims: &[256, 10],
            data: &[],
            quantised: Some(&proj),
        },
        Tensor {
            name: "blk.0.ssm_norm.weight",
            dims: &[1, 2],
            data: &norm_w,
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
    let layer = SsmLayer::load(&g, &path, 0, &ssm_cfg(), 3).unwrap();
    let p = layer.project(&ssm_cfg(), &[0.0f32; 256]).unwrap();
    assert_eq!((p.z.len(), p.xbc.len(), p.dt_raw.len()), (2, 6, 2));
}

mod tail_tests;
