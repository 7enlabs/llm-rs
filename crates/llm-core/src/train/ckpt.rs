//! A checkpoint is the weights **and** the optimiser.
//!
//! Saving only weights looks like enough until a run resumes: AdamW keeps a first and a second moment
//! per parameter and a step clock that drives the bias correction, and Muon keeps one momentum per
//! matrix. A resumed run without them takes a different next hundred steps, not a different next
//! step. The tests below prove the two-phase loss curve is the one-phase curve for both optimisers.
//!
//! Format history: version 1 is magic, version, step, lr, n, then weights, AdamW `m` and `v`.
//! Version 2 adds an optimiser kind after the version (`0` AdamW, `1` Muon) and, for Muon, the matrix
//! momentum after `v`. Version 1 stays readable.

use super::layer::Layer;
use super::optim::{AdamW, MuonHybrid, OptimState};
use super::runner::muon_ranges;
use super::stack::Model;
use std::fs::File;
use std::io::{self, BufWriter, Read, Write};
use std::path::Path;

const MAGIC: [u8; 4] = *b"LLMC";
const VERSION: u32 = 2;
const VERSION_1: u32 = 1;
const HEADER_1: u64 = 4 + 4 + 4 + 4 + 8;
const HEADER: u64 = HEADER_1 + 4;
const KIND_ADAM: u32 = 0;
const KIND_MUON: u32 = 1;

fn bad(msg: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

fn le32(b: &[u8]) -> u32 {
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

fn le64(b: &[u8]) -> u64 {
    u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
}

/// Read `count` f32 values at `at`, advancing the cursor; a short file is an error, never a partial read.
fn read_f32s(bytes: &[u8], at: &mut usize, count: usize) -> io::Result<Vec<f32>> {
    let len = count
        .checked_mul(4)
        .ok_or_else(|| bad("checkpoint count overflows".into()))?;
    let end = at
        .checked_add(len)
        .ok_or_else(|| bad("checkpoint offset overflows".into()))?;
    if end > bytes.len() {
        return Err(bad("checkpoint ends before its declared state".into()));
    }
    let out = bytes[*at..end]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    *at = end;
    Ok(out)
}

/// Write weights, optimiser state and the step clock. Returns the bytes written.
///
/// The bytes go to a sibling temp file, are flushed to disk, and only then replace the
/// target by `rename`. Writing straight into the target is what a crashed or killed run
/// leaves behind as a short file: measured on a Lightning box, a run killed while saving
/// left a 32768-byte checkpoint where 56088 bytes was the only valid length, and the next
/// resume failed with "is 32768 bytes, expected 56088". A rename is atomic on the same
/// filesystem, so a reader sees either the previous complete checkpoint or the new one.
pub fn save(path: &Path, model: &Model<Layer>, state: &OptimState) -> io::Result<u64> {
    let weights = model.flatten();
    let (kind, adam, momentum) = match state {
        OptimState::AdamW(a) => (KIND_ADAM, a, None),
        OptimState::Muon(h) => {
            let (a, m) = h.state();
            (KIND_MUON, a, Some(m))
        }
    };
    let (m, v) = adam.state();
    if m.len() != weights.len() || v.len() != weights.len() {
        return Err(bad("optimiser state and weights disagree on size".into()));
    }
    let mut size = HEADER + 12 * weights.len() as u64;
    if let Some(momentum) = momentum {
        size += 8 + 4 * momentum.len() as u64;
    }
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(".tmp");
    let tmp = std::path::PathBuf::from(tmp);
    {
        let mut f = BufWriter::new(File::create(&tmp)?);
        f.write_all(&MAGIC)?;
        f.write_all(&VERSION.to_le_bytes())?;
        f.write_all(&kind.to_le_bytes())?;
        f.write_all(&adam.step_count.to_le_bytes())?;
        f.write_all(&adam.lr.to_le_bytes())?;
        f.write_all(&(weights.len() as u64).to_le_bytes())?;
        for x in weights.iter().chain(m.iter()).chain(v.iter()) {
            f.write_all(&x.to_le_bytes())?;
        }
        if let Some(momentum) = momentum {
            f.write_all(&(momentum.len() as u64).to_le_bytes())?;
            for x in momentum {
                f.write_all(&x.to_le_bytes())?;
            }
        }
        f.flush()?;
        // BufWriter::flush only reaches the OS; the durability that matters here is the
        // file's contents, so sync them before the rename makes the name point at them.
        f.get_ref().sync_all()?;
    }
    if let Err(e) = std::fs::rename(&tmp, path) {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    Ok(size)
}

/// Read a checkpoint into an existing model of the same shape, and rebuild its optimiser.
pub fn load(path: &Path, model: &mut Model<Layer>) -> io::Result<OptimState> {
    let mut bytes = Vec::new();
    File::open(path)?.read_to_end(&mut bytes)?;
    if bytes.len() < HEADER_1 as usize {
        return Err(bad(format!("{path:?} is shorter than a checkpoint header")));
    }
    if bytes[..4] != MAGIC {
        return Err(bad(format!("{path:?} is not a checkpoint")));
    }
    let version = le32(&bytes[4..8]);
    let (kind, step, lr, n) = match version {
        VERSION_1 => (
            KIND_ADAM,
            le32(&bytes[8..12]),
            f32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]),
            le64(&bytes[16..24]) as usize,
        ),
        VERSION => {
            if bytes.len() < HEADER as usize {
                return Err(bad(format!("{path:?} is shorter than a checkpoint header")));
            }
            (
                le32(&bytes[8..12]),
                le32(&bytes[12..16]),
                f32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]),
                le64(&bytes[20..28]) as usize,
            )
        }
        other => {
            return Err(bad(format!(
                "checkpoint version {other}, expected {VERSION_1} or {VERSION}"
            )));
        }
    };
    if n != model.n_params() {
        return Err(bad(format!(
            "checkpoint holds {n} parameters, this model has {}",
            model.n_params()
        )));
    }
    let mut at = if version == VERSION_1 {
        HEADER_1 as usize
    } else {
        HEADER as usize
    };
    let weights = read_f32s(&bytes, &mut at, n)?;
    let m = read_f32s(&bytes, &mut at, n)?;
    let v = read_f32s(&bytes, &mut at, n)?;
    let adam = AdamW::restore(n, lr, step, m, v)
        .ok_or_else(|| bad("optimiser state has the wrong length".into()))?;
    match kind {
        KIND_ADAM => {
            let want = if version == VERSION_1 {
                HEADER_1 + 12 * n as u64
            } else {
                HEADER + 12 * n as u64
            };
            if bytes.len() as u64 != want {
                return Err(bad(format!(
                    "{path:?} is {} bytes, expected {want}",
                    bytes.len()
                )));
            }
            model.unflatten(&weights);
            Ok(OptimState::AdamW(adam))
        }
        KIND_MUON if version == VERSION => {
            if bytes.len() < at + 8 {
                return Err(bad(format!(
                    "{path:?} is {} bytes, expected a momentum length",
                    bytes.len()
                )));
            }
            let count = le64(&bytes[at..at + 8]) as usize;
            at += 8;
            let want = at as u64 + 4 * count as u64;
            if bytes.len() as u64 != want {
                return Err(bad(format!(
                    "{path:?} is {} bytes, expected {want}",
                    bytes.len()
                )));
            }
            let momentum = read_f32s(&bytes, &mut at, count)?;
            model.unflatten(&weights);
            let matrices = muon_ranges(model);
            let expected: usize = matrices.iter().map(|r| r.len()).sum();
            if count != expected {
                return Err(bad(format!(
                    "checkpoint holds {count} momentum values, this model's matrices have {expected}"
                )));
            }
            MuonHybrid::restore(adam, matrices, momentum)
                .map(OptimState::Muon)
                .ok_or_else(|| bad("momentum does not fit the matrix layout".into()))
        }
        other => Err(bad(format!("unknown optimiser kind {other}"))),
    }
}

#[cfg(test)]
mod tests {
    use super::super::optim::Optim;
    use super::*;
    use crate::train::runner::{run_with, TrainConfig};
    use crate::train::scratch::{model, ScratchCfg};

    fn cfg() -> ScratchCfg {
        ScratchCfg {
            vocab: 32,
            d: 16,
            n_layers: 1,
            d_hid: 32,
            n_head: 2,
            n_head_kv: 2,
            seed: 5,
        }
    }

    fn batches() -> Vec<(Vec<usize>, Vec<usize>, Vec<bool>)> {
        (0..4)
            .map(|i| {
                let ids: Vec<usize> = (0..4).map(|j| (i * 3 + j) % 32).collect();
                (ids.clone(), ids, vec![true; 4])
            })
            .collect()
    }

    fn tmp(name: &str) -> std::path::PathBuf {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/ckpt-tests");
        std::fs::create_dir_all(&dir).unwrap();
        dir.join(name)
    }

    /// A save must not expose a partially written file under the target name. The old
    /// writer opened the target directly, so a kill during a save left a short file: a
    /// Lightning box produced "is 32768 bytes, expected 56088" from exactly that. Here the
    /// target is pre-populated with a valid checkpoint and the directory is inspected
    /// after a save, so a leftover temp file or a truncated target is visible.
    #[test]
    fn a_save_leaves_no_partial_file_and_replaces_atomically() {
        let path = tmp("atomic.ckpt");
        let mut m = model(&cfg());
        let b = batches();
        let (_, opt) = run_with(
            &mut m,
            &b,
            &TrainConfig {
                epochs: 1,
                ..Default::default()
            },
            None,
        );
        let opt = opt.expect("a step allocates the optimiser");
        let n = save(&path, &m, &opt).expect("save");
        assert_eq!(std::fs::metadata(&path).unwrap().len(), n);

        // A reader that opened the old name keeps a complete old file, and after the
        // rename the name points at a complete new one. The length is the whole contract.
        save(&path, &m, &opt).expect("save again");
        assert_eq!(std::fs::metadata(&path).unwrap().len(), n);

        // Nothing named "<target>.tmp" may survive a successful save.
        let mut leftover = path.as_os_str().to_owned();
        leftover.push(".tmp");
        assert!(
            !std::path::Path::new(&leftover).exists(),
            "a temp file was left behind: {leftover:?}"
        );
    }

    #[test]
    fn a_checkpoint_round_trips_weights_and_moments() {
        let path = tmp("round.ckpt");
        let mut m = model(&cfg());
        let b = batches();
        let (_, opt) = run_with(
            &mut m,
            &b,
            &TrainConfig {
                epochs: 1,
                ..Default::default()
            },
            None,
        );
        let opt = opt.expect("a step allocates the optimiser");
        let wrote = save(&path, &m, &opt).unwrap();
        assert_eq!(wrote, HEADER + 12 * m.n_params() as u64);

        let OptimState::AdamW(opt) = &opt else {
            panic!("the default optimiser is AdamW")
        };
        let mut other = model(&cfg());
        let back = load(&path, &mut other).unwrap();
        assert_eq!(m.flatten(), other.flatten());
        let OptimState::AdamW(back) = back else {
            panic!("an AdamW checkpoint came back as Muon")
        };
        assert_eq!(back.step_count, opt.step_count);
        assert_eq!(back.state().0, opt.state().0);
    }

    /// Two phases with a checkpoint must produce the losses one uninterrupted run produces.
    #[test]
    fn resuming_gives_the_same_loss_curve_as_not_stopping() {
        use super::super::runner::run_horizon;
        let path = tmp("resume2.ckpt");
        let b = batches();
        let tc = TrainConfig {
            epochs: 2,
            lr: 1e-2,
            ..Default::default()
        };
        let mut straight = model(&cfg());
        let one = super::super::runner::run(&mut straight, &b, &tc);

        let mut phased = model(&cfg());
        let (first, opt) = run_horizon(&mut phased, &b, &TrainConfig { epochs: 1, ..tc }, None, 8);
        save(&path, &phased, opt.as_ref().unwrap()).unwrap();

        let mut resumed = model(&cfg());
        let opt = load(&path, &mut resumed).unwrap();
        let (second, _) = run_horizon(
            &mut resumed,
            &b,
            &TrainConfig { epochs: 1, ..tc },
            Some(opt),
            8,
        );

        let mut joined = first.loss.clone();
        joined.extend_from_slice(&second.loss);
        assert_eq!(joined.len(), one.loss.len());
        for (i, (x, y)) in joined.iter().zip(one.loss.iter()).enumerate() {
            assert!((x - y).abs() < 1e-6, "step {i}: {x} against {y}");
        }
    }

    #[test]
    fn a_muon_checkpoint_round_trips_momentum_and_tail_state() {
        let path = tmp("muon-round.ckpt");
        let mut m = model(&cfg());
        let b = batches();
        let (_, state) = run_with(
            &mut m,
            &b,
            &TrainConfig {
                epochs: 2,
                lr: 1e-2,
                optim: Optim::Muon,
                ..Default::default()
            },
            None,
        );
        let state = state.expect("a step allocates the optimiser");
        let wrote = save(&path, &m, &state).unwrap();
        let OptimState::Muon(before) = &state else {
            panic!("expected a Muon state")
        };
        let (_, momentum) = before.state();
        assert!(
            momentum.iter().any(|x| *x != 0.0),
            "matrix momentum must be non-zero after two epochs"
        );
        assert_eq!(
            wrote,
            HEADER + 12 * m.n_params() as u64 + 8 + 4 * momentum.len() as u64
        );

        let mut other = model(&cfg());
        let back = load(&path, &mut other).unwrap();
        assert_eq!(m.flatten(), other.flatten());
        let OptimState::Muon(after) = back else {
            panic!("the checkpoint lost the Muon optimiser kind")
        };
        assert_eq!(after.step_count(), before.step_count());
        assert_eq!(after.state().1, before.state().1);
        assert_eq!(after.state().0.state().0, before.state().0.state().0);
    }

    /// A Muon run split across a checkpoint must match the same run without the stop. Only the
    /// matrix momentum and the AdamW tail carry that; dropping either diverges at the next step.
    #[test]
    fn resuming_a_muon_run_gives_the_same_loss_curve_as_not_stopping() {
        use super::super::runner::run_horizon;
        let path = tmp("resume-muon.ckpt");
        let b = batches();
        let tc = TrainConfig {
            epochs: 2,
            lr: 1e-2,
            optim: Optim::Muon,
            ..Default::default()
        };
        let mut straight = model(&cfg());
        let one = super::super::runner::run(&mut straight, &b, &tc);

        let mut phased = model(&cfg());
        let (first, opt) = run_horizon(&mut phased, &b, &TrainConfig { epochs: 1, ..tc }, None, 8);
        save(&path, &phased, opt.as_ref().unwrap()).unwrap();

        let mut resumed = model(&cfg());
        let opt = load(&path, &mut resumed).unwrap();
        let (second, _) = run_horizon(
            &mut resumed,
            &b,
            &TrainConfig { epochs: 1, ..tc },
            Some(opt),
            8,
        );

        let mut joined = first.loss.clone();
        joined.extend_from_slice(&second.loss);
        assert_eq!(joined.len(), one.loss.len());
        for (i, (x, y)) in joined.iter().zip(one.loss.iter()).enumerate() {
            assert!((x - y).abs() < 1e-6, "step {i}: {x} against {y}");
        }
    }

    #[test]
    fn version_one_checkpoints_still_load_as_adamw() {
        let path = tmp("v1.ckpt");
        let m = model(&cfg());
        let n = m.n_params();
        let mut opt = AdamW::new(n, 2e-3);
        opt.step_count = 3;
        let weights = m.flatten();
        let (mm, vv) = opt.state();
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&MAGIC);
        bytes.extend_from_slice(&VERSION_1.to_le_bytes());
        bytes.extend_from_slice(&opt.step_count.to_le_bytes());
        bytes.extend_from_slice(&opt.lr.to_le_bytes());
        bytes.extend_from_slice(&(n as u64).to_le_bytes());
        for x in weights.iter().chain(mm.iter()).chain(vv.iter()) {
            bytes.extend_from_slice(&x.to_le_bytes());
        }
        std::fs::write(&path, bytes).unwrap();

        let mut other = model(&cfg());
        let back = load(&path, &mut other).unwrap();
        assert_eq!(m.flatten(), other.flatten());
        let OptimState::AdamW(back) = back else {
            panic!("a version 1 checkpoint must load as AdamW")
        };
        assert_eq!(back.step_count, 3);
        assert_eq!(back.lr, 2e-3);
    }
}
