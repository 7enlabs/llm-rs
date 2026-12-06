use llm_core::formats::{block_size, dequant_by_name};

fn main() {
    std::fs::create_dir_all("/tmp/qt").unwrap();
    let types = [
        ("Q2_K", 10usize),
        ("Q3_K", 11),
        ("Q5_K", 13),
        ("Q4_1", 3),
        ("Q5_0", 6),
        ("Q5_1", 7),
        ("Q8_1", 9),
        ("Q4_0", 2),
        ("Q8_0", 8),
    ];
    let mut s: u64 = 12345;
    let mut rnd = move || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
        s >> 33
    };
    for (kind, _id) in types {
        let size = block_size(kind).unwrap();
        let mut b = vec![0u8; size];
        for slot in b.iter_mut() {
            *slot = (rnd() % 256) as u8;
        }
        // ghi d (va dmin/m) dung offset cua tung layout
        let (d_off, dm_off) = match kind {
            "Q2_K" => (80, Some(82)),
            "Q3_K" => (108, None),
            "Q5_K" => (0, Some(2)),
            "Q4_1" => (0, Some(2)),
            "Q5_1" => (0, Some(2)),
            _ => (0, None),
        };
        b[d_off] = 0x00;
        b[d_off + 1] = 0x1c;
        if let Some(o) = dm_off {
            b[o] = 0x00;
            b[o + 1] = 0x18;
        }
        std::fs::write(format!("/tmp/qt/v_{kind}.bin"), &b).unwrap();
        let y = dequant_by_name(kind, &b).unwrap();
        print!("ours {kind}:");
        for v in &y[..12] {
            print!(" {v:.6}");
        }
        println!();
    }
}
