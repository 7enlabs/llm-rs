//! Token shards: a run reads ids from disk in batches instead of holding the corpus in RAM.
//!
//! A shard is a fixed header followed by little-endian `u32` ids:
//!
//! ```text
//! magic "LLMS" | version u32 | vocab u32 | count u64 | count ids
//! ```
//!
//! The count is written last, by seeking back over the header, so a writer that dies mid-run leaves a
//! file whose count does not match its length. `open` refuses that file rather than reading garbage
//! tokens, which is the difference between a resumed run and a silently corrupted one.

use std::fs::File;
use std::io::{self, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

const MAGIC: [u8; 4] = *b"LLMS";
const VERSION: u32 = 1;
const HEADER: u64 = 4 + 4 + 4 + 8;

fn le32(b: &[u8]) -> u32 {
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

fn bad(msg: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

/// Writes a shard. Ids are validated against the vocabulary as they go, so a token from another
/// model cannot land in the file.
pub struct ShardWriter {
    file: BufWriter<File>,
    vocab: u32,
    count: u64,
}

impl ShardWriter {
    pub fn create(path: &Path, vocab_size: u32) -> io::Result<Self> {
        if vocab_size == 0 {
            return Err(bad("vocabulary size must be positive".into()));
        }
        let mut file = BufWriter::new(File::create(path)?);
        file.write_all(&MAGIC)?;
        file.write_all(&VERSION.to_le_bytes())?;
        file.write_all(&vocab_size.to_le_bytes())?;
        file.write_all(&0u64.to_le_bytes())?;
        Ok(Self {
            file,
            vocab: vocab_size,
            count: 0,
        })
    }

    /// Append ids. Everything is written or nothing is: validation happens before the write.
    pub fn push(&mut self, ids: &[u32]) -> io::Result<()> {
        if let Some(bad_id) = ids.iter().find(|id| **id >= self.vocab) {
            return Err(bad(format!(
                "token {bad_id} is outside a vocabulary of {}",
                self.vocab
            )));
        }
        for id in ids {
            self.file.write_all(&id.to_le_bytes())?;
        }
        self.count += ids.len() as u64;
        Ok(())
    }

    /// Flush, write the real count over the placeholder, and return how many tokens the shard holds.
    pub fn finish(mut self) -> io::Result<u64> {
        self.file.flush()?;
        let file = self.file.get_mut();
        file.seek(SeekFrom::Start(HEADER - 8))?;
        file.write_all(&self.count.to_le_bytes())?;
        file.flush()?;
        Ok(self.count)
    }
}

/// A shard opened for reading. Token `i` lives at `HEADER + 4 * i`.
pub struct Shard {
    file: File,
    vocab: u32,
    count: u64,
}

impl Shard {
    pub fn open(path: &Path) -> io::Result<Self> {
        let mut file = File::open(path)?;
        let len = file.metadata()?.len();
        if len < HEADER {
            return Err(bad(format!(
                "{path:?} is {len} bytes, shorter than the header"
            )));
        }
        let mut head = [0u8; HEADER as usize];
        file.read_exact(&mut head)?;
        if head[..4] != MAGIC {
            return Err(bad(format!("{path:?} is not a shard: bad magic")));
        }
        let version = le32(&head[4..8]);
        if version != VERSION {
            return Err(bad(format!(
                "{path:?} is version {version}, expected {VERSION}"
            )));
        }
        let vocab = le32(&head[8..12]);
        let count = u64::from_le_bytes([
            head[12], head[13], head[14], head[15], head[16], head[17], head[18], head[19],
        ]);
        let expected = HEADER + 4 * count;
        if len != expected {
            return Err(bad(format!(
                "{path:?} says {count} tokens, which needs {expected} bytes, but the file is {len}. A writer that died mid-run leaves this."
            )));
        }
        Ok(Self { file, vocab, count })
    }

    pub fn len(&self) -> u64 {
        self.count
    }

    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    pub fn vocab_size(&self) -> u32 {
        self.vocab
    }

    /// Read up to `out.len()` tokens starting at `start`, and return how many were filled.
    ///
    /// Past the end the call fills nothing and returns 0, which is the signal a training loop uses to
    /// stop rather than an error to unwind.
    pub fn read(&mut self, start: u64, out: &mut [u32]) -> io::Result<usize> {
        if start >= self.count {
            return Ok(0);
        }
        let n = ((self.count - start) as usize).min(out.len());
        self.file.seek(SeekFrom::Start(HEADER + 4 * start))?;
        let mut buf = vec![0u8; 4 * n];
        self.file.read_exact(&mut buf)?;
        for (i, chunk) in buf.as_chunks::<4>().0.iter().enumerate() {
            out[i] = u32::from_le_bytes(*chunk);
        }
        Ok(n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A scratch path under the build directory. Compile-time, so the environment is not read here:
    /// `scripts/check-hotpath.sh` allows that only in `config.rs`.
    fn tmp(name: &str) -> std::path::PathBuf {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/shard-tests");
        std::fs::create_dir_all(&dir).unwrap();
        dir.join(name)
    }

    #[test]
    fn a_shard_round_trips_and_the_count_is_the_real_one() {
        let path = tmp("round.bin");
        let ids: Vec<u32> = (0..1000).map(|i| (i * 7 % 300) as u32).collect();
        let mut w = ShardWriter::create(&path, 300).unwrap();
        w.push(&ids[..400]).unwrap();
        w.push(&ids[400..]).unwrap();
        assert_eq!(w.finish().unwrap(), 1000);

        let mut s = Shard::open(&path).unwrap();
        assert_eq!(s.len(), 1000);
        assert_eq!(s.vocab_size(), 300);
        let mut got = vec![0u32; 1000];
        assert_eq!(s.read(0, &mut got).unwrap(), 1000);
        assert_eq!(got, ids);
        assert_eq!(
            s.read(990, &mut got[..5]).unwrap(),
            5,
            "a batch is clipped at the end"
        );
        assert_eq!(s.read(1000, &mut got).unwrap(), 0);
    }

    #[test]
    fn a_token_outside_the_vocabulary_is_refused_before_anything_is_written() {
        let path = tmp("badid.bin");
        let mut w = ShardWriter::create(&path, 10).unwrap();
        assert!(w.push(&[1, 2, 10]).is_err());
        w.push(&[1, 2]).unwrap();
        assert_eq!(w.finish().unwrap(), 2);
        assert_eq!(Shard::open(&path).unwrap().len(), 2);
    }

    #[test]
    fn a_truncated_shard_is_refused_rather_than_read_as_tokens() {
        let path = tmp("short.bin");
        let mut w = ShardWriter::create(&path, 100).unwrap();
        w.push(&[1, 2, 3, 4]).unwrap();
        w.finish().unwrap();
        let mut f = std::fs::OpenOptions::new()
            .append(true)
            .open(&path)
            .unwrap();
        f.write_all(&[0u8; 3]).unwrap();
        drop(f);
        assert!(
            Shard::open(&path).is_err(),
            "extra bytes mean the count lies"
        );
    }

    #[test]
    fn a_foreign_file_is_refused_by_its_magic() {
        let path = tmp("foreign.bin");
        std::fs::write(&path, b"NOPE and some bytes after it").unwrap();
        assert!(Shard::open(&path).is_err());
    }
}
