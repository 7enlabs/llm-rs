//! What SSM shapes and tensors does a GGUF file carry?
//!
//! The detailed loader is in `llm_core::mamba`; this binary prints what it found so a real
//! Nemotron-H file can be checked before the model wiring is written: which `ssm.*` metadata keys
//! exist and which of `ssm_conv1d`, `ssm_dt`, `ssm_A`, `ssm_D` are present for a layer. A file
//! missing one of them fails with the tensor name rather than a guess.
//!
//! usage: llm-ssm <model.gguf> [--arch nemotron_h] [--layer 0]

use llm_core::gguf::{Gguf, Value};

const USAGE: &str = "llm-ssm <model.gguf> [--arch nemotron_h] [--layer 0]";

fn main() {
    let mut file: Option<String> = None;
    let mut arch: Option<String> = None;
    let mut layer = 0usize;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--arch" => arch = args.next(),
            "--layer" => layer = args.next().and_then(|v| v.parse().ok()).unwrap_or(0),
            "-h" | "--help" => {
                println!("{USAGE}");
                return;
            }
            other if other.starts_with('-') => {
                eprintln!("llm-ssm: unknown argument {other}\n{USAGE}");
                std::process::exit(1);
            }
            other => file = Some(other.to_string()),
        }
    }
    let Some(path) = file else {
        eprintln!("{USAGE}");
        std::process::exit(1);
    };
    if let Err(e) = run(&path, arch.as_deref(), layer) {
        eprintln!("llm-ssm: {e}");
        std::process::exit(1);
    }
}

fn run(path: &str, arch: Option<&str>, layer: usize) -> Result<(), String> {
    let g = Gguf::open(path).map_err(|e| e.to_string())?;
    let arch = match arch {
        Some(a) => a.to_string(),
        None => match g.kv.get("general.architecture") {
            Some(Value::Str(s)) => s.clone(),
            _ => return Err("no general.architecture and no --arch".to_string()),
        },
    };
    let (cfg, kernel) =
        llm_core::mamba::MambaConfig::from_gguf(&g, &arch).map_err(|e| e.to_string())?;
    println!(
        "arch {arch} inner {} state {} groups {} heads {} kernel {kernel}",
        cfg.inner, cfg.state, cfg.groups, cfg.heads
    );
    match llm_core::nemotron::pattern(&g, &arch) {
        Ok(p) => println!("hybrid layers: {} ({p})", p.len()),
        Err(e) => println!("hybrid layers: {e}"),
    }
    let l = llm_core::mamba::SsmLayer::load(&g, path, layer, &cfg, kernel)
        .map_err(|e| e.to_string())?;
    println!(
        "layer {layer}: ssm_conv1d {}x{kernel}, ssm_dt.bias {}, ssm_a {}, ssm_d {}",
        cfg.conv_channels(),
        l.dt_bias.len(),
        l.a.len(),
        l.d.len()
    );
    Ok(())
}
