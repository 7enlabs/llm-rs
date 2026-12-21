//! A checkpoint is the weights **and** the optimiser.
//!
//! Saving only weights looks like enough until a run resumes: AdamW keeps a first and a second moment
//! per parameter and a step clock that drives the bias correction, and a resumed run without them takes
//! a different next hundred steps, not a different next step. The test below proves the two-phase loss
//! curve is the one-phase curve.

use super::layer::Layer;
use super::optim::AdamW;
use super::stack::Model;
use std::fs::File;
use std::io::{self, BufWriter, Read, Write};
use std::path::Path;

const MAGIC: [u8; 4] = *b"LLMC";
const VERSION: u32 = 1;
const HEADER: u64 = 4 + 4 + 4 + 4 + 8;

fn bad(msg: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

fn le32(b: &[u8]) -> u32 {
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

fn le64(b: &[u8]) -> u64 {
    u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
}

/// Write weights, moments and the step clock. Returns the bytes written.
///
/// The bytes go to a sibling temp file, are flushed to disk, and only then replace the
/// target by `rename`. Writing straight into the target is what a crashed or killed run
/// leaves behind as a short file: measured on a Lightning box, a run killed while saving
/// left a 32768-byte checkpoint where 56088 bytes was the only valid length, and the next
/// resume failed with "is 32768 bytes, expected 56088". A rename is atomic on the same
/// filesystem, so a reader sees either the previous complete checkpoint or the new one.
pub fn save(path: &Path, model: &Model<Layer>, opt: &AdamW) -> io::Result<u64> {
    let weights = model.flatten();
    let (m, v) = opt.state();
    if m.len() != weights.len() || v.len() != weights.len() {
        return Err(bad("optimiser state and weights disagree on size".into()));
    }
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(".tmp");
    let tmp = std::path::PathBuf::from(tmp);
    {
        let mut f = BufWriter::new(File::create(&tmp)?);
        f.write_all(&MAGIC)?;
        f.write_all(&VERSION.to_le_bytes())?;
        f.write_all(&opt.step_count.to_le_bytes())?;
        f.write_all(&opt.lr.to_le_bytes())?;
        f.write_all(&(weights.len() as u64).to_le_bytes())?;
        for x in weights.iter().chain(m.iter()).chain(v.iter()) {
            f.write_all(&x.to_le_bytes())?;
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
    Ok(HEADER + 12 * weights.len() as u64)
}

/// Read a checkpoint into an existing model of the same shape, and rebuild its optimiser.
pub fn load(path: &Path, model: &mut Model<Layer>) -> io::Result<AdamW> {
    let mut bytes = Vec::new();
    File::open(path)?.read_to_end(&mut bytes)?;
    if bytes.len() < HEADER as usize {
        return Err(bad(format!("{path:?} is shorter than a checkpoint header")));
    }
    if bytes[..4] != MAGIC {
        return Err(bad(format!("{path:?} is not a checkpoint")));
    }
    let version = le32(&bytes[4..8]);
    if version != VERSION {
        return Err(bad(format!(
            "checkpoint version {version}, expected {VERSION}"
        )));
    }
    let step = le32(&bytes[8..12]);
    let lr = f32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
    let n = le64(&bytes[16..24]) as usize;
    if n != model.n_params() {
        return Err(bad(format!(
            "checkpoint holds {n} parameters, this model has {}",
            model.n_params()
        )));
    }
    if bytes.len() as u64 != HEADER + 12 * n as u64 {
        return Err(bad(format!(
            "{path:?} is {} bytes, expected {}",
            bytes.len(),
            HEADER + 12 * n as u64
        )));
    }
    let mut at = HEADER as usize;
    let mut take = |count: usize| -> Vec<f32> {
        let out = bytes[at..at + 4 * count]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        at += 4 * count;
        out
    };
    let weights = take(n);
    let m = take(n);
    let v = take(n);
    model.unflatten(&weights);
    AdamW::restore(n, lr, step, m, v)
        .ok_or_else(|| bad("optimiser state has the wrong length".into()))
}

#[cfg(test)]
mod tests {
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

        let mut other = model(&cfg());
        let back = load(&path, &mut other).unwrap();
        assert_eq!(m.flatten(), other.flatten());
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
}
