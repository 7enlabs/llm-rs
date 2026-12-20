"""Checks for bench-record.py that do not need a model or a build."""

import csv
import importlib.util
import os
import pathlib
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("bench_record", HERE / "bench-record.py")
bench_record = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench_record)


def gguf_header(out_path, file_type):
    """Smallest GGUF that carries only `general.file_type`."""

    def s(text):
        raw = text.encode()
        return len(raw).to_bytes(8, "little") + raw

    kv = (
        s("general.file_type")
        + (4).to_bytes(4, "little")
        + file_type.to_bytes(4, "little")
    )
    body = b"GGUF" + (3).to_bytes(4, "little") + (0).to_bytes(8, "little")
    body += (1).to_bytes(8, "little") + kv
    pathlib.Path(out_path).write_bytes(body)


class Quant(unittest.TestCase):
    def test_header_decides(self):
        gguf_header("t.gguf", 15)  # q4_k_m, whatever the name says
        self.addCleanup(pathlib.Path("t.gguf").unlink)
        self.assertEqual(bench_record.quant_of("t.gguf"), "q4_k_m")

    def test_header_beats_a_misleading_name(self):
        gguf_header("gemma-q8_0.gguf", 1)  # named q8_0, actually f16
        self.addCleanup(pathlib.Path("gemma-q8_0.gguf").unlink)
        self.assertEqual(bench_record.quant_of("gemma-q8_0.gguf"), "f16")

    def test_name_is_the_fallback(self):
        self.assertEqual(bench_record.quant_of("/m/Qwen3-0.6B-Q8_0.gguf"), "q8_0")
        self.assertEqual(bench_record.quant_of("/m/gemma-q4_k_m.gguf"), "q4_k_m")
        self.assertEqual(bench_record.quant_of("/m/panel-iq3_s.gguf"), "iq3_s")

    def test_no_name_says_unknown(self):
        # A wrong guess is worse than "unknown": the sha256 already pins the file.
        self.assertEqual(bench_record.quant_of("/m/model.gguf"), "unknown")


class Replay(unittest.TestCase):
    def setUp(self):
        self.dir = pathlib.Path(self.id().replace(".", "_"))
        self.dir.mkdir(exist_ok=True)
        self.model = self.dir / "m.gguf"
        self.model.write_bytes(b"x")
        self.csv = self.dir / "r.csv"
        with open(self.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=bench_record.FIELDS)
            w.writeheader()
            for i, rate in enumerate((10.0, 11.0, 12.0)):
                w.writerow(
                    {
                        "commit": "abc1234",
                        "model": "m.gguf",
                        "model_sha": bench_record.sha256(self.model),
                        "quant": "q4_k",
                        "threads": "1",
                        "tokens": 32,
                        "run": i + 1,
                        "tok_s": rate,
                        "utc": "2026-12-20T00:00:00Z",
                    }
                )

    def tearDown(self):
        for p in (self.csv, self.model):
            p.unlink(missing_ok=True)
        self.dir.rmdir()

    def test_refuses_a_different_file(self):
        other = self.dir / "other.gguf"
        other.write_bytes(b"y")
        args = type(
            "A",
            (),
            {
                "inp": str(self.csv),
                "model": str(other),
                "tolerance": 15.0,
                "binary": "x",
            },
        )
        with self.assertRaises(SystemExit) as e:
            bench_record.cmd_replay(args)
        self.assertIn("not in", str(e.exception))
        other.unlink()


if __name__ == "__main__":
    unittest.main()
