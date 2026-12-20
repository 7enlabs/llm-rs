//! Saving and restoring a session: the tokens already past the model, and the KV cache they own.
//!
//! The point is the second turn of a conversation. Without this, every turn pays the whole prompt
//! again: 480 ms for 129 tokens on the reference box. With it, a turn that only adds a sentence
//! prefills the sentence.
//!
//! The file is little endian and self describing, because a cache is only valid together with the
//! shape that produced it: layers, context length and kv width all have to match, and the token
//! list has to be a prefix of the new prompt for any of it to be reused.

use crate::model::KvCache;
use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;

const MAGIC: &[u8; 8] = b"LRSKVC01";
const VERSION: u32 = 1;

/// A cache plus the tokens it holds.
pub struct Saved {
    pub tokens: Vec<u32>,
    pub kv: KvCache,
}

/// Write the first `kv.len` positions of every layer, and the tokens that go with them.
///
/// Only the live part of the cache is written: a 4096 token context that used 50 tokens should cost
/// 50 tokens of file, not 4096. Returns the number of bytes written so the caller can report it.
pub fn save(path: &Path, tokens: &[u32], kv: &KvCache) -> io::Result<u64> {
    if tokens.len() != kv.len {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "{} tokens against a cache holding {} positions",
                tokens.len(),
                kv.len
            ),
        ));
    }
    let layers = kv.k.len().checked_div(kv.ctx * kv.kv_dim).unwrap_or(0);
    let f = File::create(path)?;
    let mut w = BufWriter::new(f);
    w.write_all(MAGIC)?;
    for v in [
        VERSION,
        layers as u32,
        kv.ctx as u32,
        kv.kv_dim as u32,
        kv.len as u32,
        tokens.len() as u32,
    ] {
        w.write_all(&v.to_le_bytes())?;
    }
    for t in tokens {
        w.write_all(&t.to_le_bytes())?;
    }
    let live = kv.len * kv.kv_dim;
    let stride = kv.ctx * kv.kv_dim;
    for layer in 0..layers {
        let base = layer * stride;
        for buf in [&kv.k, &kv.v] {
            for w16 in &buf[base..base + live] {
                w.write_all(&w16.to_le_bytes())?;
            }
        }
    }
    let n = w
        .flush()
        .map(|_| ())
        .and_then(|_| File::open(path).and_then(|f| f.metadata()).map(|m| m.len()))?;
    Ok(n)
}

/// Read only the token list of a state file.
///
/// A prompt cache has to know what a session holds before paying to load its KV: the token list is
/// 4 bytes per position against 4 bytes per element for every layer of the cache, so scanning a
/// directory of them costs a file open each and nothing else.
pub fn peek_tokens(path: &Path) -> io::Result<Vec<u32>> {
    let mut r = BufReader::new(File::open(path)?);
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)?;
    if &magic != MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "not a session file",
        ));
    }
    let mut u = [0u8; 4];
    let mut field = |r: &mut BufReader<File>| -> io::Result<u32> {
        r.read_exact(&mut u)?;
        Ok(u32::from_le_bytes(u))
    };
    let version = field(&mut r)?;
    if version != VERSION {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("session version {version}, this build writes {VERSION}"),
        ));
    }
    let _layers = field(&mut r)?;
    let _ctx = field(&mut r)?;
    let _kv = field(&mut r)?;
    let len = field(&mut r)? as usize;
    let ntok = field(&mut r)? as usize;
    if len > 1 << 24 || ntok != len {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("session claims {len} positions and {ntok} tokens"),
        ));
    }
    let mut tokens = Vec::with_capacity(ntok);
    for _ in 0..ntok {
        tokens.push(field(&mut r)?);
    }
    Ok(tokens)
}

/// Write a session without a flat cache: the caller supplies each layer's rows.
///
/// The scheduler keeps prompt KV in blocks, so materialising a whole `KvCache` just to save it
/// would cost `layers * ctx * dim` f16 twice. Here the caller fills one layer's buffers at a
/// time, and the file is the same format `save` writes. The file records the live window only,
/// so the same shape rule applies: `ctx` is the model context the rows belong to.
pub fn save_rows(
    path: &Path,
    tokens: &[u32],
    ctx: usize,
    kv_dim: usize,
    layers: usize,
    mut rows: impl FnMut(usize, &mut [u16], &mut [u16]),
) -> io::Result<u64> {
    let f = File::create(path)?;
    let mut w = BufWriter::new(f);
    let mut written = 0u64;
    let mut put = |w: &mut BufWriter<File>, b: &[u8]| -> io::Result<()> {
        w.write_all(b)?;
        written += b.len() as u64;
        Ok(())
    };
    put(&mut w, MAGIC)?;
    for v in [
        VERSION,
        layers as u32,
        ctx as u32,
        kv_dim as u32,
        tokens.len() as u32,
        tokens.len() as u32,
    ] {
        put(&mut w, &v.to_le_bytes())?;
    }
    for t in tokens {
        put(&mut w, &t.to_le_bytes())?;
    }
    let live = tokens.len() * kv_dim;
    let mut k = vec![0u16; live];
    let mut v = vec![0u16; live];
    for layer in 0..layers {
        k.iter_mut().for_each(|x| *x = 0);
        v.iter_mut().for_each(|x| *x = 0);
        rows(layer, &mut k, &mut v);
        for slot in &k {
            put(&mut w, &slot.to_le_bytes())?;
        }
        for slot in &v {
            put(&mut w, &slot.to_le_bytes())?;
        }
    }
    w.flush()?;
    Ok(written)
}

/// Read a state file back, refusing anything that does not describe this model shape.
pub fn load(path: &Path, ctx: usize, kv_dim: usize) -> io::Result<Saved> {
    let mut r = BufReader::new(File::open(path)?);
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)?;
    if &magic != MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "not a session file",
        ));
    }
    let mut u = [0u8; 4];
    let mut field = |r: &mut BufReader<File>| -> io::Result<u32> {
        r.read_exact(&mut u)?;
        Ok(u32::from_le_bytes(u))
    };
    let version = field(&mut r)?;
    if version != VERSION {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("session version {version}, this build writes {VERSION}"),
        ));
    }
    let layers = field(&mut r)? as usize;
    let file_ctx = field(&mut r)? as usize;
    let file_kv = field(&mut r)? as usize;
    let len = field(&mut r)? as usize;
    let ntok = field(&mut r)? as usize;
    if file_ctx != ctx || file_kv != kv_dim {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "session is {file_kv} wide in {file_ctx} positions, model is {kv_dim} in {ctx}"
            ),
        ));
    }
    if len > ctx || ntok != len {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("session holds {len} positions and {ntok} tokens, ctx is {ctx}"),
        ));
    }
    let mut tokens = Vec::with_capacity(ntok);
    for _ in 0..ntok {
        tokens.push(field(&mut r)?);
    }
    let mut kv = KvCache::new(layers, ctx, kv_dim);
    let live = len * kv_dim;
    let stride = ctx * kv_dim;
    for layer in 0..layers {
        let base = layer * stride;
        for buf in [&mut kv.k, &mut kv.v] {
            for slot in buf[base..base + live].iter_mut() {
                let mut b = [0u8; 2];
                r.read_exact(&mut b)?;
                *slot = u16::from_le_bytes(b);
            }
        }
    }
    kv.len = len;
    Ok(Saved { tokens, kv })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cache(layers: usize, ctx: usize, kv_dim: usize, len: usize) -> KvCache {
        let mut c = KvCache::new(layers, ctx, kv_dim);
        c.len = len;
        for (i, slot) in c.k.iter_mut().enumerate() {
            *slot = (i as u16).wrapping_mul(7).wrapping_add(1);
        }
        for (i, slot) in c.v.iter_mut().enumerate() {
            *slot = (i as u16).wrapping_mul(13).wrapping_add(5);
        }
        c
    }

    // What the feature is for: a restored cache has to be the same cache, bit for bit, or the
    // second turn answers differently from the first for no visible reason.
    #[test]
    fn a_saved_cache_restores_bit_for_bit() {
        let dir = Path::new("/tmp/lrs-state-roundtrip");
        std::fs::create_dir_all(dir).unwrap();
        let path = dir.join("s1.bin");
        let src = cache(2, 16, 4, 3);
        let tokens = vec![11u32, 22, 33];
        let n = save(&path, &tokens, &src).unwrap();
        assert!(n > 0, "save reported no bytes");
        let back = load(&path, 16, 4).unwrap();
        assert_eq!(back.tokens, tokens);
        assert_eq!(back.kv.len, 3);
        let live_k = 3 * 4;
        let stride = 16 * 4;
        for layer in 0..2 {
            let base = layer * stride;
            assert_eq!(
                &back.kv.k[base..base + live_k],
                &src.k[base..base + live_k],
                "layer {layer} k differs"
            );
            assert_eq!(
                &back.kv.v[base..base + live_k],
                &src.v[base..base + live_k],
                "layer {layer} v differs"
            );
        }
        assert_eq!(std::fs::metadata(&path).unwrap().len(), n);
        std::fs::remove_file(&path).ok();
    }

    // A cache from a different model is not a cache, it is a wrong answer waiting to happen.
    #[test]
    fn a_session_for_another_shape_is_refused() {
        let dir = Path::new("/tmp/lrs-state-shape");
        std::fs::create_dir_all(dir).unwrap();
        let path = dir.join("s2.bin");
        save(&path, &[1u32], &cache(1, 8, 4, 1)).unwrap();
        let err = load(&path, 8, 8).err().expect("wider kv must be refused");
        assert!(err.to_string().contains("wide"), "{err}");
        let err = load(&path, 16, 4).err().expect("other ctx must be refused");
        assert!(err.to_string().contains("positions"), "{err}");
        std::fs::remove_file(&path).ok();
    }

    // Tokens and positions are written together; a mismatch is a bug at the caller, not a file.
    #[test]
    fn saving_tokens_that_do_not_match_the_cache_is_refused() {
        let dir = Path::new("/tmp/lrs-state-mismatch");
        std::fs::create_dir_all(dir).unwrap();
        let path = dir.join("s3.bin");
        let err = save(&path, &[1u32, 2], &cache(1, 8, 4, 3))
            .expect_err("two tokens against three positions");
        assert!(err.to_string().contains("positions"), "{err}");
        std::fs::remove_file(&path).ok();
    }

    // Only the live window should cost disk time: a 4096 context with 3 tokens is a small file.
    #[test]
    fn the_file_holds_the_live_window_only() {
        let dir = Path::new("/tmp/lrs-state-trim");
        std::fs::create_dir_all(dir).unwrap();
        let path = dir.join("s4.bin");
        let small = save(&path, &[1u32, 2, 3], &cache(1, 4096, 8, 3)).unwrap();
        let bound = 8 + 6 * 4 + 3 * 4 + 2 * 3 * 8 * 2;
        assert!(
            small <= bound as u64,
            "file is {small} bytes for 3 positions, bound was {bound}"
        );
        std::fs::remove_file(&path).ok();
    }
}
