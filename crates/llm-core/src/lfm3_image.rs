//! LFM3-VL image preprocessing: smart resize, bicubic resize, normalize, patchify.
//!
//! Mirrors `Lfm3VlImageProcessor`: both sides round each side to a multiple of
//! `patch_size * merge_size`, resize with torchvision's bicubic filter with
//! antialiasing (`a = -0.75`, support scaled by the downsample ratio), map to
//! [-1, 1] with mean and std 0.5, then lay the patches out in the merge order
//! the vision tower expects.

/// Round both sides to a multiple of `factor`, keeping the pixel count inside
/// `[min_pixels, max_pixels]` and the aspect ratio as close as the grid allows.
pub fn smart_resize(
    height: usize,
    width: usize,
    factor: usize,
    min_pixels: usize,
    max_pixels: usize,
) -> Result<(usize, usize), String> {
    if height == 0 || width == 0 {
        return Err("image has a zero side".into());
    }
    if height.max(width) as f64 / height.min(width) as f64 > 200.0 {
        return Err("aspect ratio over 200".into());
    }
    let f = factor as f64;
    let mut h_bar = ((height as f64 / f).round() * f) as usize;
    let mut w_bar = ((width as f64 / f).round() * f) as usize;
    let pixels = (h_bar * w_bar) as f64;
    if pixels > max_pixels as f64 {
        let beta = ((height * width) as f64 / max_pixels as f64).sqrt();
        h_bar = factor.max((height as f64 / beta / f).floor() as usize * factor);
        w_bar = factor.max((width as f64 / beta / f).floor() as usize * factor);
    } else if pixels < min_pixels as f64 {
        let beta = (min_pixels as f64 / (height * width) as f64).sqrt();
        h_bar = (height as f64 * beta / f).ceil() as usize * factor;
        w_bar = (width as f64 * beta / f).ceil() as usize * factor;
    }
    Ok((h_bar, w_bar))
}

fn cubic(x: f64) -> f64 {
    const A: f64 = -0.5;
    let x = x.abs();
    if x <= 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        ((A * x - 5.0 * A) * x + 8.0 * A) * x - 4.0 * A
    } else {
        0.0
    }
}

/// Weights and first source index for one output coordinate, torch style.
fn taps(input: usize, output: usize, i: usize) -> (i64, Vec<f64>) {
    let scale = input as f64 / output as f64;
    let k = scale.max(1.0);
    let support = 2.0 * k;
    let center = (i as f64 + 0.5) * scale - 0.5;
    let first = (center - support + 0.5).floor() as i64;
    let last = (center + support + 0.5).floor() as i64;
    let mut w: Vec<f64> = (first..last)
        .map(|j| cubic((j as f64 - center) / k))
        .collect();
    let total: f64 = w.iter().sum();
    if total != 0.0 {
        for v in w.iter_mut() {
            *v /= total;
        }
    }
    (first, w)
}

/// Bicubic resize of an interleaved 8-bit image, matching torchvision's
/// `interpolate(mode="bicubic", antialias=True)` on a uint8 tensor.
pub fn resize_u8(
    src: &[u8],
    channels: usize,
    height: usize,
    width: usize,
    new_h: usize,
    new_w: usize,
) -> Vec<u8> {
    if new_h == height && new_w == width {
        return src.to_vec();
    }
    let mut rows = vec![0f64; new_h * width * channels];
    for y in 0..new_h {
        let (first, wy) = taps(height, new_h, y);
        for x in 0..width {
            for c in 0..channels {
                let mut acc = 0f64;
                for (n, &w) in wy.iter().enumerate() {
                    let sy = (first + n as i64).clamp(0, height as i64 - 1) as usize;
                    acc += w * src[(sy * width + x) * channels + c] as f64;
                }
                rows[(y * width + x) * channels + c] = acc;
            }
        }
    }
    let mut out = vec![0u8; new_h * new_w * channels];
    for y in 0..new_h {
        for x in 0..new_w {
            let (first, wx) = taps(width, new_w, x);
            for c in 0..channels {
                let mut acc = 0f64;
                for (n, &w) in wx.iter().enumerate() {
                    let sx = (first + n as i64).clamp(0, width as i64 - 1) as usize;
                    acc += w * rows[(y * width + sx) * channels + c];
                }
                out[(y * new_w + x) * channels + c] = (acc + 0.5).clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}

/// Normalized patch layout: rows of `channel * temporal * patch * patch`.
pub struct Patches {
    pub values: Vec<f32>,
    pub grid_h: usize,
    pub grid_w: usize,
}

impl Patches {
    pub fn rows(&self) -> usize {
        self.grid_h * self.grid_w
    }
}

/// Resize, normalize and patchify an RGB image the way the HF processor does.
#[allow(clippy::too_many_arguments)]
pub fn prepare(
    rgb: &[u8],
    height: usize,
    width: usize,
    patch: usize,
    merge: usize,
    temporal: usize,
    min_pixels: usize,
    max_pixels: usize,
) -> Result<Patches, String> {
    let factor = patch * merge;
    let (new_h, new_w) = smart_resize(height, width, factor, min_pixels, max_pixels)?;
    let resized = resize_u8(rgb, 3, height, width, new_h, new_w);
    let grid_h = new_h / patch;
    let grid_w = new_w / patch;
    if !grid_h.is_multiple_of(merge) || !grid_w.is_multiple_of(merge) {
        return Err("patch grid is not a multiple of merge size".into());
    }
    let row_len = 3 * temporal * patch * patch;
    let mut values = vec![0f32; grid_h * grid_w * row_len];
    for i in 0..grid_h / merge {
        for j in 0..grid_w / merge {
            for a in 0..merge {
                for b in 0..merge {
                    let block =
                        ((i * (grid_w / merge) + j) * merge * merge + a * merge + b) * row_len;
                    for c in 0..3 {
                        for p in 0..patch {
                            for q in 0..patch {
                                let y = (i * merge + a) * patch + p;
                                let x = (j * merge + b) * patch + q;
                                let raw = resized[(y * new_w + x) * 3 + c] as f32;
                                let norm = raw / 255.0 * 2.0 - 1.0;
                                let base = block + (c * temporal * patch + p) * patch + q;
                                for t in 0..temporal {
                                    values[base + t * patch * patch] = norm;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(Patches {
        values,
        grid_h,
        grid_w,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gauge_snaps_to_the_patch_grid() {
        // 500x420 gauge scene, same numbers the HF processor picks: 26x32 patches.
        let (h, w) = smart_resize(420, 500, 32, 65_536, 16_777_216).unwrap();
        assert_eq!((h, w), (416, 512));
        assert_eq!((h / 16, w / 16), (26, 32));
    }

    #[test]
    fn small_image_scales_up_to_min_pixels() {
        let (h, w) = smart_resize(100, 100, 32, 65_536, 16_777_216).unwrap();
        assert_eq!((h, w), (256, 256));
    }

    #[test]
    fn patch_rows_follow_the_merge_order() {
        // 64x64 rgb, one 4x4 block of 16x16 patches, merge 2, temporal 2.
        let rgb: Vec<u8> = (0..64 * 64).flat_map(|i| [i as u8, 0, 0]).collect();
        let p = prepare(&rgb, 64, 64, 16, 2, 2, 16 * 16, 1 << 20).unwrap();
        assert_eq!((p.grid_h, p.grid_w), (4, 4));
        assert_eq!(p.rows(), 16);
        assert_eq!(p.values.len(), 16 * 3 * 2 * 16 * 16);
        // first row of the first patch is the top-left pixel, replicated twice.
        let first = p.values[0];
        let second = p.values[16 * 16];
        assert_eq!(first, second);
        assert_eq!(first, -1.0);
    }
}
