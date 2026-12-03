use llm_core::dequant::Q8_0_SIZE;
use llm_core::packed::pack_q8_0;
use llm_core::quant::quantize;

fn main() {
    let rows = 8;
    let cols = 256;
    let mut w = vec![0u8; rows * (cols / 32) * Q8_0_SIZE];
    let mut s: u64 = 7;
    let mut rnd = move || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
        s >> 33
    };
    for blk in 0..rows * (cols / 32) {
        let off = blk * Q8_0_SIZE;
        w[off..off + 2].copy_from_slice(&0x2c00u16.to_le_bytes());
        for j in 0..32 {
            w[off + 2 + j] = (rnd() % 251) as i8 as u8;
        }
    }
    let p = pack_q8_0(&w, rows, cols);
    let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.05).sin()).collect();
    let act = quantize(&x);
    let a = llm_core::packed::gemv(&p, &act);
    let b = llm_core::packed::gemv_fast(&p, &act);
    for i in 0..rows {
        let d = (a[i] - b[i]).abs();
        println!(
            "row {i}: scalar={:.9} fast={:.9} diff={:.3e}",
            a[i], b[i], d
        );
    }
}
