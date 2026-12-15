use std::io;

    /// `llama3` scaling matches the reference wavelength blend: high frequency pairs untouched, low
    /// frequency divided by the factor, the middle eased on wavelength. Numbers came from
    /// `_compute_llama3_parameters` with dim 8, base 1e6, factor 8, low 1, high 4, orig 4096.
    #[test]
    fn a_llama3_scale_matches_the_reference_wavelength_blend() {
        let block = r#""rope_scaling":{"type":"llama3","factor":8.0,"low_freq_factor":1.0,"high_freq_factor":4.0,"original_max_position_embeddings":4096}"#;
        let text = QWEN3.replace(
            r#""tie_word_embeddings":false"#,
            &format!(r#""tie_word_embeddings":false,{block}"#),
        );
        let m = build(&ModelConfig::parse(&text).expect("config"), &tiny(0.1)).expect("build");
        let l3 = m
            .rope_llama3
            .expect("a llama3 block has to reach the model");
        assert_eq!(m.rope_pos_scale, 1.0, "llama3 is not a position division");
        assert!(m.rope_yarn.is_none());
        let want_inv = [1.0f32, 0.031_622_78, 0.000_125, 0.000_003_952_846_8];
        let got = l3.inv_freq(8, 1_000_000.0);
        for (i, (g, w)) in got.iter().zip(want_inv.iter()).enumerate() {
            assert!((g - w).abs() < 1e-6, "pair {i}: got {g}, want {w}");
        }
        let pos = 7.0;
        let table = l3.table_at(pos, 8, 1_000_000.0);
        let want = [
            (0.656_986_6f64, 0.753_902_3f64),
            (0.219_556_11, 0.975_599_9),
            (0.000_875, 0.999_999_64),
            (0.000_027_669_93, 1.0),
        ];
        for (i, (sin, cos)) in want.iter().enumerate() {
            let g = table[i];
            assert!(
                (g.0 as f64 - sin).abs() < 2e-6 && (g.1 as f64 - cos).abs() < 2e-6,
                "pair {i}: got {g:?}, want ({sin}, {cos})"
            );
        }
    }

    /// A llama3 block missing its wavelengths or window is invalid data, not a silent plain table.
    #[test]
    fn a_llama3_scale_without_its_numbers_is_an_error() {
        for block in [
            r#""rope_scaling":{"type":"llama3","low_freq_factor":1.0,"high_freq_factor":4.0,"original_max_position_embeddings":4096}"#,
            r#""rope_scaling":{"type":"llama3","factor":8.0,"high_freq_factor":4.0,"original_max_position_embeddings":4096}"#,
            r#""rope_scaling":{"type":"llama3","factor":8.0,"low_freq_factor":1.0,"high_freq_factor":4.0}"#,
            r#""rope_scaling":{"type":"llama3","factor":8.0,"low_freq_factor":4.0,"high_freq_factor":1.0,"original_max_position_embeddings":4096}"#,
        ] {
            let text = QWEN3.replace(
                r#""tie_word_embeddings":false"#,
                &format!(r#""tie_word_embeddings":false,{block}"#),
            );
            let e = err_of(build(
                &ModelConfig::parse(&text).expect("config"),
                &tiny(0.1),
            ));
            assert_eq!(e.kind(), io::ErrorKind::InvalidData, "{block}");
        }
    }

    /// The branch has to reach the forward pass: llama3 scaling at the same positions must move logits.
    #[test]
    fn a_llama3_scale_reaches_the_forward_pass() {
        let mut l = spread(0.3);
        // Both projections share one generated shape, so without this every q head equals its k
        // partner and rotating both leaves their dot product unchanged: the test would pass by
        // never testing rope at all.
        if let Some(k) = l.tensors.get_mut("model.layers.0.self_attn.k_proj.weight") {
            k.rotate_left(1);
        }
        let block = r#""rope_scaling":{"type":"llama3","factor":8.0,"low_freq_factor":1.0,"high_freq_factor":4.0,"original_max_position_embeddings":512}"#;
        let text = QWEN3.replace(
            r#""tie_word_embeddings":false"#,
            &format!(r#""tie_word_embeddings":false,{block}"#),
        );
        let small_base = text.replace("\"rope_theta\":1000000.0", "\"rope_theta\":10000.0");
        let plain_text = QWEN3.replace("\"rope_theta\":1000000.0", "\"rope_theta\":10000.0");
        let scaled = build(&ModelConfig::parse(&small_base).expect("config"), &l).expect("build");
        let plain = build(&ModelConfig::parse(&plain_text).expect("config"), &l).expect("build");
        let mut ks = vec![Vec::new(); scaled.cfg.n_layer];
        let mut vs = vec![Vec::new(); scaled.cfg.n_layer];
        forward_exact(&scaled, 3, 3, &mut ks, &mut vs);
        let a = forward_exact(&scaled, 4, 7, &mut ks, &mut vs);
        let mut kp = vec![Vec::new(); plain.cfg.n_layer];
        let mut vp = vec![Vec::new(); plain.cfg.n_layer];
        forward_exact(&plain, 3, 7, &mut kp, &mut vp);
        let b = forward_exact(&plain, 4, 7, &mut kp, &mut vp);
        let worst = a
            .iter()
            .zip(&b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(
            worst > 1e-4,
            "llama3 changed nothing in the forward pass, worst {worst}"
        );
    }

    /// The safetensors forward has to apply `resid_scale` to both branch outputs, not just carry the field.
    #[test]
    fn residual_scale_changes_the_huggingface_forward() {
        let hf = ModelConfig::parse(QWEN3).expect("config");
        let plain = build(&hf, &tiny(0.1)).expect("build");
        let mut scaled = build(&hf, &tiny(0.1)).expect("build");
        scaled.resid_scale = 0.5;
        let n = plain.layers.len();
        let (mut k1, mut v1, mut k2, mut v2) = (
            vec![Vec::new(); n],
            vec![Vec::new(); n],
            vec![Vec::new(); n],
            vec![Vec::new(); n],
        );
        let a = forward_exact(&plain, 1, 0, &mut k1, &mut v1);
        let b = forward_exact(&scaled, 1, 0, &mut k2, &mut v2);
        let worst = a
            .iter()
            .zip(&b)
            .fold(0.0f32, |w, (x, y)| w.max((x - y).abs()));
        assert!(
            worst > 1e-6,
            "forward ignored the residual scale (worst {worst})"
        );
    }
