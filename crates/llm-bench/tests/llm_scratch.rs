//! `llm-scratch` va viec cuu ho: mot luot chay bi giet giua duong phai tiep tuc duoc, khong lam lai tu dau.
//!
//! Test nay chung minh bang so: giet tien trinh ngay sau khi no in `step 4/8`, resume tu checkpoint, va loss
//! cuoi phai trung voi luot chay lien mot mach. Checkpoint duoc ghi truoc khi in dong step, nen moc 4 chac
//! chan da nam tren dia luc dong do ra.

use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use llm_core::shard::ShardWriter;

/// Duong dan binary do Cargo dung cho test nay, khai bao tuong minh de sua source la rebuild.
fn bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_llm-scratch"))
}

fn dir(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("llmrs-scratch-it-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).expect("mkdir");
    d
}

/// Shard 4 cua so: 129 id, du cho 4 buoc moi vong.
fn shard(dir: &Path) -> PathBuf {
    let p = dir.join("s.bin");
    let mut s = ShardWriter::create(&p, 64).expect("tao shard");
    let ids: Vec<u32> = (0..129u32).map(|i| (i * 7 + 3) % 64).collect();
    s.push(&ids).expect("ghi id");
    s.finish().expect("dong shard");
    p
}

fn base(s: &Path) -> Vec<String> {
    vec![
        "--shard".into(),
        s.display().to_string(),
        "--vocab".into(),
        "64".into(),
        "--d".into(),
        "16".into(),
        "--layers".into(),
        "1".into(),
        "--hid".into(),
        "32".into(),
        "--heads".into(),
        "2".into(),
        "--kv".into(),
        "2".into(),
        "--window".into(),
        "32".into(),
        "--epochs".into(),
        "2".into(),
        "--lr".into(),
        "3e-3".into(),
    ]
}

fn run(args: &[String]) -> String {
    let out = Command::new(bin())
        .args(args)
        .output()
        .expect("chay llm-scratch");
    assert!(
        out.status.success(),
        "llm-scratch that bai: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).to_string()
}

/// Chay den khi thay `marker` trong stdout roi giet tien trinh. Tra ve nhung gi da in.
fn run_until(args: &[String], marker: &str) -> String {
    let mut child = Command::new(bin())
        .args(args)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn llm-scratch");
    let stdout = child.stdout.take().expect("stdout");
    let mut seen = String::new();
    for line in BufReader::new(stdout).lines() {
        let line = line.expect("doc dong");
        seen.push_str(&line);
        seen.push('\n');
        if line.starts_with(marker) {
            break;
        }
    }
    let _ = child.kill();
    let _ = child.wait();
    seen
}

/// Loss cuoi cung trong mot dong `step n/total loss a -> b`.
fn last_loss(out: &str) -> f64 {
    let line = out
        .lines()
        .rfind(|l| l.starts_with("step "))
        .expect("khong thay dong step nao");
    line.split_whitespace()
        .filter_map(|v| v.parse::<f64>().ok())
        .next_back()
        .expect("dong step khong co so loss")
}

#[test]
fn resuming_after_a_kill_matches_an_uninterrupted_run() {
    let d = dir("resume");
    let s = shard(&d);
    let ck = d.join("c.ckpt");

    // Luot lien mot mach, 8 buoc.
    let straight = run(&base(&s));

    // Luot bi giet o buoc 4: luu moi buoc de moc 4 chac chan co tren dia.
    let mut a = base(&s);
    a.push("--save".into());
    a.push(ck.display().to_string());
    a.push("--save-every".into());
    a.push("1".into());
    let killed = run_until(&a, "step 4/8");
    assert!(
        killed.contains("step 4/8"),
        "khong giet duoc dung buoc 4: {killed}"
    );
    assert!(ck.exists(), "checkpoint khong duoc ghi truoc khi in step");

    // Resume: phai tiep tu dung buoc ma checkpoint dang giu, khong phai tu 0.
    //
    // The child does not stop the instant it prints "step 4/8": it can write steps 5..8 before the
    // kill lands, and `--save-every 1` means the file on disk is whatever it last wrote. Asserting
    // "resumed at step 4" therefore asserted a race. The invariant that matters is that the resume
    // point is the checkpoint's own step, at least 4 and at most 8, and that the run continues from
    // there rather than repeating it.
    a.push("--resume".into());
    a.push(ck.display().to_string());
    let resumed = run(&a);
    let at = resumed
        .split("resumed at step ")
        .nth(1)
        .and_then(|rest| rest.split_whitespace().next())
        .and_then(|n| n.parse::<usize>().ok())
        .unwrap_or_else(|| panic!("khong doc duoc buoc resume: {resumed}"));
    assert!(
        (4..=8).contains(&at),
        "resume bat dau o buoc {at}, ngoai khoang checkpoint co the ghi [4, 8]: {resumed}"
    );
    assert!(
        !resumed.contains(&format!("step {at}/8 loss")),
        "resume chay lai buoc {at}: {resumed}"
    );

    let (x, y) = (last_loss(&straight), last_loss(&resumed));
    assert!(
        (x - y).abs() < 1e-5,
        "loss cuoi lech: lien mach {x} vs resume {y}"
    );
}
