//! A checkpoint is the weights **and** the optimiser.
//!
//! Saving only weights looks like enough until a run resumes: AdamW keeps a first and a second moment
//! per parameter and a step clock that drives the bias correction, and Muon keeps one momentum per
//! matrix. A resumed run without them takes a different next hundred steps, not a different next
//! step. The tests below prove the two-phase loss curve is the one-phase curve for both optimisers.
//!
//! Format history: v1 stores AdamW; v2 adds optimizer kind and Muon momentum; v3 adds
//! layer depth and caller-owned epoch/batch/RNG progress. Versions 1 and 2 remain readable
//! for dense `Layer` models.

use super::layer::LayerLike;
use super::optim::{AdamW, MuonHybrid, OptimState};
use super::runner::muon_ranges;
use super::stack::Model;
use std::fs::File;
use std::io::{self, BufWriter, Read, Write};
use std::path::Path;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CheckpointProgress {
    pub epoch: u64,
    pub next_batch: u64,
    pub total_steps: u64,
    pub rng_state: Vec<u8>,
}

const MAGIC: [u8; 4] = *b"LLMC";
const VERSION: u32 = 3;
const VERSION_2: u32 = 2;
const VERSION_1: u32 = 1;
const HEADER_1: u64 = 4 + 4 + 4 + 4 + 8;
const HEADER_2: u64 = HEADER_1 + 4;
const HEADER_3: u64 = HEADER_2 + 40;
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

fn le_f32(b: &[u8]) -> io::Result<f32> {
    let raw: [u8; 4] = b
        .try_into()
        .map_err(|_| bad("checkpoint f32 field has invalid width".into()))?;
    Ok(f32::from_le_bytes(raw))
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
pub fn save<L: LayerLike>(path: &Path, model: &Model<L>, state: &OptimState) -> io::Result<u64> {
    save_layer(path, model, state, &CheckpointProgress::default())
}

pub fn save_with_progress<L: LayerLike>(
    path: &Path,
    model: &Model<L>,
    state: &OptimState,
    progress: &CheckpointProgress,
) -> io::Result<u64> {
    save_layer(path, model, state, progress)
}

fn save_layer<L: LayerLike>(
    path: &Path,
    model: &Model<L>,
    state: &OptimState,
    progress: &CheckpointProgress,
) -> io::Result<u64> {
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
    let mut size = HEADER_3
        + 16 * model.layers.len() as u64
        + progress.rng_state.len() as u64
        + 12 * weights.len() as u64;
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
        {
            f.write_all(&(model.layers.len() as u64).to_le_bytes())?;
            f.write_all(&progress.epoch.to_le_bytes())?;
            f.write_all(&progress.next_batch.to_le_bytes())?;
            f.write_all(&progress.total_steps.to_le_bytes())?;
            f.write_all(&(progress.rng_state.len() as u64).to_le_bytes())?;
            for layer in &model.layers {
                f.write_all(&layer.checkpoint_kind().to_le_bytes())?;
                f.write_all(&layer.checkpoint_depth().to_le_bytes())?;
                f.write_all(&(layer.n_params() as u64).to_le_bytes())?;
            }
            f.write_all(&progress.rng_state)?;
        }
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
        f.get_ref().sync_all()?;
    }
    if let Err(e) = std::fs::rename(&tmp, path) {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    Ok(size)
}

/// Legacy dense API remains readable. New loop checkpoints use `load_with_progress`.
pub fn load<L: LayerLike>(path: &Path, model: &mut Model<L>) -> io::Result<OptimState> {
    load_layer(path, model).map(|(state, _)| state)
}

pub fn load_with_progress<L: LayerLike>(
    path: &Path,
    model: &mut Model<L>,
) -> io::Result<(OptimState, CheckpointProgress)> {
    load_layer(path, model)
}

fn load_layer<L: LayerLike>(
    path: &Path,
    model: &mut Model<L>,
) -> io::Result<(OptimState, CheckpointProgress)> {
    let mut bytes = Vec::new();
    File::open(path)?.read_to_end(&mut bytes)?;
    if bytes.len() < HEADER_1 as usize {
        return Err(bad(format!("{path:?} is shorter than a checkpoint header")));
    }
    if bytes[..4] != MAGIC {
        return Err(bad(format!("{path:?} is not a checkpoint")));
    }
    let version = le32(&bytes[4..8]);
    let mut progress = CheckpointProgress::default();
    let (kind, step, lr, n, mut at) = match version {
        VERSION_1 => (
            KIND_ADAM,
            le32(&bytes[8..12]),
            le_f32(&bytes[12..16])?,
            le64(&bytes[16..24]) as usize,
            HEADER_1 as usize,
        ),
        VERSION_2 => {
            if bytes.len() < HEADER_2 as usize {
                return Err(bad(format!("{path:?} is shorter than a v2 header")));
            }
            (
                le32(&bytes[8..12]),
                le32(&bytes[12..16]),
                le_f32(&bytes[16..20])?,
                le64(&bytes[20..28]) as usize,
                HEADER_2 as usize,
            )
        }
        VERSION => {
            if bytes.len() < HEADER_3 as usize {
                return Err(bad(format!("{path:?} is shorter than a v3 header")));
            }
            let kind = le32(&bytes[8..12]);
            let step = le32(&bytes[12..16]);
            let lr = le_f32(&bytes[16..20])?;
            let n = usize::try_from(le64(&bytes[20..28]))
                .map_err(|_| bad("parameter count overflows usize".into()))?;
            if le64(&bytes[28..36]) != model.layers.len() as u64 {
                return Err(bad("checkpoint layer count differs from model".into()));
            }
            let mut end = HEADER_3 as usize;
            for layer in &model.layers {
                let desc = bytes
                    .get(end..)
                    .and_then(|b| b.get(..16))
                    .ok_or_else(|| bad("missing layer descriptor".into()))?;
                if le32(&desc[..4]) != layer.checkpoint_kind()
                    || le32(&desc[4..8]) != layer.checkpoint_depth()
                    || le64(&desc[8..]) != layer.n_params() as u64
                {
                    return Err(bad(
                        "checkpoint layer kind, depth or size differs from model".into(),
                    ));
                }
                end += 16;
            }
            progress.epoch = le64(&bytes[36..44]);
            progress.next_batch = le64(&bytes[44..52]);
            progress.total_steps = le64(&bytes[52..60]);
            let rng_len = usize::try_from(le64(&bytes[60..68]))
                .map_err(|_| bad("RNG state length overflows usize".into()))?;
            let rng_end = end
                .checked_add(rng_len)
                .ok_or_else(|| bad("RNG state offset overflows".into()))?;
            if rng_end > bytes.len() {
                return Err(bad("checkpoint ends inside RNG state".into()));
            }
            progress.rng_state.extend_from_slice(&bytes[end..rng_end]);
            (kind, step, lr, n, rng_end)
        }
        other => {
            return Err(bad(format!(
                "checkpoint version {other}, expected 1, 2 or 3"
            )));
        }
    };
    if n != model.n_params() {
        return Err(bad(format!(
            "checkpoint holds {n} parameters, this model has {}",
            model.n_params()
        )));
    }
    if version != VERSION
        && model
            .layers
            .iter()
            .any(|layer| layer.checkpoint_kind() != 1)
    {
        return Err(bad("legacy checkpoint has no loop metadata".into()));
    }
    let weights = read_f32s(&bytes, &mut at, n)?;
    let m = read_f32s(&bytes, &mut at, n)?;
    let v = read_f32s(&bytes, &mut at, n)?;
    let adam = AdamW::restore(n, lr, step, m, v)
        .ok_or_else(|| bad("optimiser state has the wrong length".into()))?;
    let state = match kind {
        KIND_ADAM => {
            let want = at as u64;
            if bytes.len() as u64 != want {
                return Err(bad(format!(
                    "{path:?} is {} bytes, expected {want}",
                    bytes.len()
                )));
            }
            OptimState::AdamW(adam)
        }
        KIND_MUON if version >= VERSION_2 => {
            if bytes.len() < at + 8 {
                return Err(bad(format!(
                    "{path:?} is {} bytes, expected a momentum length",
                    bytes.len()
                )));
            }
            let count = usize::try_from(le64(&bytes[at..at + 8]))
                .map_err(|_| bad("momentum count overflows usize".into()))?;
            at += 8;
            let momentum = read_f32s(&bytes, &mut at, count)?;
            if bytes.len() != at {
                return Err(bad(format!(
                    "{path:?} is {} bytes, expected {at}",
                    bytes.len()
                )));
            }
            let matrices = muon_ranges(model);
            let expected: usize = matrices.iter().map(|range| range.len()).sum();
            if count != expected {
                return Err(bad(format!(
                    "checkpoint holds {count} momentum values, this model's matrices have {expected}"
                )));
            }
            OptimState::Muon(
                MuonHybrid::restore(adam, matrices, momentum)
                    .ok_or_else(|| bad("momentum does not fit the matrix layout".into()))?,
            )
        }
        other => return Err(bad(format!("unknown optimiser kind {other}"))),
    };
    model.unflatten(&weights);
    Ok((state, progress))
}

#[cfg(test)]
mod tests {
    use super::super::optim::Optim;
    use super::*;
    use crate::train::runner::{run_with, TrainConfig};
    use crate::train::scratch::{model, ScratchCfg};
    use crate::train::{LoopCore, Model};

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
        assert_eq!(wrote, HEADER_3 + 16 + 12 * m.n_params() as u64);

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
            HEADER_3 + 16 + 12 * m.n_params() as u64 + 8 + 4 * momentum.len() as u64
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
    fn loop_checkpoint_round_trips_depth_cursor_rng_and_optimizer() {
        use crate::train::runner::run_horizon;
        let path = tmp("loop-v3.ckpt");
        let mut base = model(&cfg());
        let layer = base.layers.remove(0);
        let mut looped = Model {
            vocab: base.vocab,
            d: base.d,
            eps: base.eps,
            embed: base.embed,
            layers: vec![LoopCore::new(layer, 2).unwrap()],
            norm_f: base.norm_f,
            head: base.head,
        };
        let config = TrainConfig {
            epochs: 2,
            lr: 1e-2,
            ..Default::default()
        };
        let mut straight_base = model(&cfg());
        let straight_layer = straight_base.layers.remove(0);
        let mut straight = Model {
            vocab: straight_base.vocab,
            d: straight_base.d,
            eps: straight_base.eps,
            embed: straight_base.embed,
            layers: vec![LoopCore::new(straight_layer, 2).unwrap()],
            norm_f: straight_base.norm_f,
            head: straight_base.head,
        };
        let (whole, _) = run_horizon(&mut straight, &batches(), &config, None, 8);
        let one_epoch = TrainConfig {
            epochs: 1,
            ..config
        };
        let (first, state) = run_horizon(&mut looped, &batches(), &one_epoch, None, 8);
        let state = state.unwrap();
        let progress = CheckpointProgress {
            epoch: 1,
            next_batch: 0,
            total_steps: 8,
            rng_state: vec![0, 1, 0xfe, 0xff],
        };
        save_with_progress(&path, &looped, &state, &progress).unwrap();

        let mut same = Model {
            vocab: looped.vocab,
            d: looped.d,
            eps: looped.eps,
            embed: looped.embed.clone(),
            layers: vec![LoopCore::new(model(&cfg()).layers.remove(0), 2).unwrap()],
            norm_f: looped.norm_f.clone(),
            head: looped.head.clone(),
        };
        let (restored, cursor) = load_with_progress(&path, &mut same).unwrap();
        assert_eq!(same.flatten(), looped.flatten());
        assert_eq!(cursor, progress);
        assert_eq!(restored.step_count(), state.step_count());
        let (second, final_state) = run_horizon(
            &mut same,
            &batches(),
            &TrainConfig {
                epochs: 1,
                ..config
            },
            Some(restored),
            8,
        );
        let mut joined = first.loss.clone();
        joined.extend_from_slice(&second.loss);
        assert_eq!(joined.len(), whole.loss.len());
        for (step, (a, b)) in joined.iter().zip(&whole.loss).enumerate() {
            assert!(
                (a - b).abs() < 1e-6,
                "resumed loss at step {step}: {a} vs {b}"
            );
        }
        assert_eq!(
            same.flatten(),
            straight.flatten(),
            "resumed weights match uninterrupted training"
        );
        assert_eq!(final_state.unwrap().step_count() as usize, whole.loss.len());

        let mut wrong_depth = Model {
            vocab: same.vocab,
            d: same.d,
            eps: same.eps,
            embed: same.embed.clone(),
            layers: vec![LoopCore::new(model(&cfg()).layers.remove(0), 3).unwrap()],
            norm_f: same.norm_f.clone(),
            head: same.head.clone(),
        };
        let before = wrong_depth.flatten();
        assert!(matches!(
            load_with_progress(&path, &mut wrong_depth),
            Err(ref error) if error.kind() == io::ErrorKind::InvalidData
        ));
        assert_eq!(
            wrong_depth.flatten(),
            before,
            "reject depth before mutating weights"
        );
    }

    #[test]
    fn version_two_checkpoints_still_load_as_adamw() {
        let path = tmp("v2.ckpt");
        let original = model(&cfg());
        let n = original.n_params();
        let mut opt = AdamW::new(n, 3e-3);
        opt.step_count = 4;
        let weights = original.flatten();
        let (m, v) = opt.state();
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&MAGIC);
        bytes.extend_from_slice(&VERSION_2.to_le_bytes());
        bytes.extend_from_slice(&KIND_ADAM.to_le_bytes());
        bytes.extend_from_slice(&opt.step_count.to_le_bytes());
        bytes.extend_from_slice(&opt.lr.to_le_bytes());
        bytes.extend_from_slice(&(n as u64).to_le_bytes());
        for value in weights.iter().chain(m.iter()).chain(v.iter()) {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        std::fs::write(&path, bytes).unwrap();

        let mut restored_model = model(&cfg());
        let restored = load(&path, &mut restored_model).unwrap();
        assert_eq!(restored_model.flatten(), weights);
        let OptimState::AdamW(restored) = restored else {
            panic!("a version 2 AdamW checkpoint changed optimizer kind")
        };
        assert_eq!(restored.step_count, 4);
        assert_eq!(restored.lr, 3e-3);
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
