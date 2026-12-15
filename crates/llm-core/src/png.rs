//! Minimal PNG reader: 8-bit grey, RGB, palette and RGBA, non-interlaced.
//!
//! The VLM path needs to turn a screenshot into RGB floats without pulling a
//! compression crate into a workspace that has no dependencies. This is the
//! small slice of PNG that covers real screenshots: one IDAT run of zlib data,
//! filters 0-4, bit depth 8. Older bit depths and Adam7 are refused with a
//! message instead of being guessed.

pub struct Image {
    pub width: usize,
    pub height: usize,
    /// Row-major RGB, three bytes per pixel.
    pub rgb: Vec<u8>,
}

fn be32(b: &[u8]) -> u32 {
    u32::from_be_bytes([b[0], b[1], b[2], b[3]])
}

/// Decode a PNG file to RGB.
pub fn decode(bytes: &[u8]) -> Result<Image, String> {
    if bytes.len() < 8 || &bytes[..8] != b"\x89PNG\r\n\x1a\n" {
        return Err("not a png file".into());
    }
    let mut pos = 8usize;
    let (mut w, mut h, mut depth, mut color) = (0usize, 0usize, 0u8, 0u8);
    let mut idat: Vec<u8> = Vec::new();
    let mut palette: Vec<[u8; 3]> = Vec::new();
    while pos + 8 <= bytes.len() {
        let len = be32(&bytes[pos..pos + 4]) as usize;
        let kind = &bytes[pos + 4..pos + 8];
        let end = pos
            .checked_add(12)
            .and_then(|p| p.checked_add(len))
            .ok_or("chunk length overflow")?;
        if end > bytes.len() {
            return Err("truncated chunk".into());
        }
        let data = &bytes[pos + 8..pos + 8 + len];
        pos = end;
        match kind {
            b"IHDR" => {
                if data.len() < 13 {
                    return Err("short IHDR".into());
                }
                w = be32(&data[0..4]) as usize;
                h = be32(&data[4..8]) as usize;
                depth = data[8];
                color = data[9];
                if data[12] != 0 {
                    return Err("interlaced png not supported".into());
                }
            }
            b"PLTE" => {
                palette = data
                    .chunks(3)
                    .map(|c| {
                        [
                            c[0],
                            c.get(1).copied().unwrap_or(0),
                            c.get(2).copied().unwrap_or(0),
                        ]
                    })
                    .collect();
            }
            b"IDAT" => idat.extend_from_slice(data),
            b"IEND" => break,
            _ => {}
        }
    }
    if w == 0 || h == 0 {
        return Err("png has no size".into());
    }
    if depth != 8 {
        return Err(format!("png bit depth {depth} not supported"));
    }
    let channels = match color {
        0 | 3 => 1,
        4 => 2,
        2 => 3,
        6 => 4,
        _ => return Err(format!("png color type {color} not supported")),
    };
    let raw = inflate(&idat)?;
    let stride = w * channels;
    if raw.len() < (stride + 1) * h {
        return Err("short png data".into());
    }
    let mut planes = vec![0u8; stride * h];
    let mut prev = vec![0u8; stride];
    for y in 0..h {
        let base = y * (stride + 1);
        let filter = raw[base];
        let src = &raw[base + 1..base + 1 + stride];
        let (head, tail) = planes.split_at_mut(y * stride);
        let cur = &mut tail[..stride];
        unfilter(filter, src, cur, &prev, channels)?;
        prev.copy_from_slice(cur);
        let _ = head;
    }
    let mut rgb = Vec::with_capacity(w * h * 3);
    for i in 0..w * h {
        let p = &planes[i * channels..(i + 1) * channels];
        let px = match color {
            0 | 4 => [p[0], p[0], p[0]],
            2 | 6 => [p[0], p[1], p[2]],
            _ => {
                let idx = p[0] as usize;
                *palette
                    .get(idx)
                    .ok_or_else(|| format!("palette index {idx} out of range"))?
            }
        };
        rgb.extend_from_slice(&px);
    }
    Ok(Image {
        width: w,
        height: h,
        rgb,
    })
}

fn unfilter(filter: u8, src: &[u8], cur: &mut [u8], prev: &[u8], bpp: usize) -> Result<(), String> {
    for i in 0..cur.len() {
        let a = if i >= bpp { cur[i - bpp] } else { 0 };
        let b = prev[i];
        let c = if i >= bpp { prev[i - bpp] } else { 0 };
        cur[i] = match filter {
            0 => src[i],
            1 => src[i].wrapping_add(a),
            2 => src[i].wrapping_add(b),
            3 => src[i].wrapping_add(((a as u16 + b as u16) / 2) as u8),
            4 => src[i].wrapping_add(paeth(a, b, c)),
            f => return Err(format!("unknown png filter {f}")),
        };
    }
    Ok(())
}

fn paeth(a: u8, b: u8, c: u8) -> u8 {
    let (pa, pb, pc) = (
        (b as i32 - c as i32).abs(),
        (a as i32 - c as i32).abs(),
        (a as i32 + b as i32 - 2 * c as i32).abs(),
    );
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

struct Bits<'a> {
    data: &'a [u8],
    pos: usize,
    acc: u32,
    n: u32,
}

impl<'a> Bits<'a> {
    fn new(data: &'a [u8]) -> Self {
        Bits {
            data,
            pos: 0,
            acc: 0,
            n: 0,
        }
    }

    fn bit(&mut self) -> Result<u32, String> {
        if self.n == 0 {
            let b = *self.data.get(self.pos).ok_or("zlib data ended")?;
            self.pos += 1;
            self.acc = b as u32;
            self.n = 8;
        }
        let v = self.acc & 1;
        self.acc >>= 1;
        self.n -= 1;
        Ok(v)
    }

    fn bits(&mut self, count: u32) -> Result<u32, String> {
        let mut v = 0u32;
        for i in 0..count {
            v |= self.bit()? << i;
        }
        Ok(v)
    }

    fn align(&mut self) {
        self.n = 0;
    }
}

/// Canonical Huffman table: per code length, the first code and its symbol index.
struct Huff {
    counts: [u16; 16],
    symbols: Vec<u16>,
}

impl Huff {
    fn new(lengths: &[u8]) -> Self {
        let mut counts = [0u16; 16];
        for &l in lengths {
            counts[l as usize] += 1;
        }
        counts[0] = 0;
        let mut offs = [0u16; 16];
        for i in 1..16 {
            offs[i] = offs[i - 1] + counts[i - 1];
        }
        let mut symbols = vec![0u16; lengths.len()];
        for (sym, &l) in lengths.iter().enumerate() {
            if l != 0 {
                symbols[offs[l as usize] as usize] = sym as u16;
                offs[l as usize] += 1;
            }
        }
        Huff { counts, symbols }
    }

    fn decode(&self, r: &mut Bits) -> Result<u16, String> {
        let (mut code, mut first, mut index) = (0i32, 0i32, 0i32);
        for len in 1..16 {
            code |= r.bit()? as i32;
            let count = self.counts[len] as i32;
            if code - first < count {
                return Ok(self.symbols[(index + (code - first)) as usize]);
            }
            index += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err("bad huffman code".into())
    }
}

fn fixed_tables() -> (Huff, Huff) {
    let mut lit = [0u8; 288];
    for (i, l) in lit.iter_mut().enumerate() {
        *l = match i {
            0..=143 => 8,
            144..=255 => 9,
            256..=279 => 7,
            _ => 8,
        };
    }
    let mut dist = [5u8; 30];
    for d in dist.iter_mut() {
        *d = 5;
    }
    (Huff::new(&lit), Huff::new(&dist))
}

const LEN_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LEN_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];
const CLEN_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

fn dynamic_tables(r: &mut Bits) -> Result<(Huff, Huff), String> {
    let hlit = r.bits(5)? as usize + 257;
    let hdist = r.bits(5)? as usize + 1;
    let hclen = r.bits(4)? as usize + 4;
    let mut clen = [0u8; 19];
    for &slot in CLEN_ORDER.iter().take(hclen) {
        clen[slot] = r.bits(3)? as u8;
    }
    let cl = Huff::new(&clen);
    let mut lengths = vec![0u8; hlit + hdist];
    let mut i = 0usize;
    while i < lengths.len() {
        let sym = cl.decode(r)?;
        match sym {
            0..=15 => {
                lengths[i] = sym as u8;
                i += 1;
            }
            16 => {
                let prev = *lengths
                    .get(i.wrapping_sub(1))
                    .ok_or("repeat with no history")?;
                let n = 3 + r.bits(2)? as usize;
                for _ in 0..n {
                    if i >= lengths.len() {
                        return Err("repeat past table end".into());
                    }
                    lengths[i] = prev;
                    i += 1;
                }
            }
            17 => i += 3 + r.bits(3)? as usize,
            18 => i += 11 + r.bits(7)? as usize,
            _ => return Err("bad code length symbol".into()),
        }
    }
    Ok((Huff::new(&lengths[..hlit]), Huff::new(&lengths[hlit..])))
}

/// Inflate a zlib stream (RFC 1950 wrapper, RFC 1951 blocks).
pub fn inflate(data: &[u8]) -> Result<Vec<u8>, String> {
    if data.len() < 2 {
        return Err("empty zlib stream".into());
    }
    let mut r = Bits::new(&data[2..]);
    let mut out: Vec<u8> = Vec::new();
    loop {
        let last = r.bit()?;
        let kind = r.bits(2)?;
        match kind {
            0 => {
                r.align();
                let len = r.bits(16)? as usize;
                let nlen = r.bits(16)? as usize;
                if len != (!nlen & 0xffff) {
                    return Err("stored block length mismatch".into());
                }
                for _ in 0..len {
                    out.push(r.bits(8)? as u8);
                }
            }
            kind => {
                let (lit, dist) = if kind == 1 {
                    fixed_tables()
                } else {
                    dynamic_tables(&mut r)?
                };
                loop {
                    let sym = lit.decode(&mut r)?;
                    match sym {
                        0..=255 => out.push(sym as u8),
                        256 => break,
                        _ => {
                            let li = sym as usize - 257;
                            if li >= LEN_BASE.len() {
                                return Err("bad length symbol".into());
                            }
                            let len =
                                LEN_BASE[li] as usize + r.bits(LEN_EXTRA[li] as u32)? as usize;
                            let ds = dist.decode(&mut r)? as usize;
                            if ds >= DIST_BASE.len() {
                                return Err("bad distance symbol".into());
                            }
                            let back =
                                DIST_BASE[ds] as usize + r.bits(DIST_EXTRA[ds] as u32)? as usize;
                            if back == 0 || back > out.len() {
                                return Err("distance before start of output".into());
                            }
                            let start = out.len() - back;
                            for k in 0..len {
                                let b = out[start + k];
                                out.push(b);
                            }
                        }
                    }
                }
            }
        }
        if last == 1 {
            return Ok(out);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 3x2 RGB png: red, green, blue then 10/20/30, 40/50/60, 70/80/90.
    const TINY: &[u8] = &[
        0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44,
        0x52, 0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00, 0x02, 0x08, 0x02, 0x00, 0x00, 0x00, 0x12,
        0x16, 0xf1, 0x4d, 0x00, 0x00, 0x00, 0x17, 0x49, 0x44, 0x41, 0x54, 0x78, 0xda, 0x63, 0xf8,
        0xcf, 0xc0, 0xc0, 0x00, 0xc1, 0x5c, 0x22, 0x72, 0x1a, 0x46, 0x36, 0x6e, 0x01, 0x51, 0x00,
        0x33, 0x59, 0x04, 0xc0, 0x5c, 0x9b, 0xe1, 0x8c, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e,
        0x44, 0xae, 0x42, 0x60, 0x82,
    ];

    #[test]
    fn decodes_a_small_png() {
        let img = decode(TINY).unwrap();
        assert_eq!((img.width, img.height), (3, 2));
        assert_eq!(
            img.rgb,
            vec![255, 0, 0, 0, 255, 0, 0, 0, 255, 10, 20, 30, 40, 50, 60, 70, 80, 90]
        );
    }

    #[test]
    fn refuses_junk() {
        assert!(decode(b"not a png at all").is_err());
    }
}
