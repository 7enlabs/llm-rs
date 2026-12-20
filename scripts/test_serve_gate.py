"""Checks for the replay half of serve-gate.py. No server needed."""

import importlib.util
import json
import os
import pathlib
import statistics
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.argv = ["serve-gate.py", "1"]  # the module parses argv at import time
spec = importlib.util.spec_from_file_location("serve_gate", HERE / "serve-gate.py")
serve_gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(serve_gate)


def record(**over):
    base = {
        "host": os.uname().nodename,
        "cpus": os.cpu_count(),
        "max_tokens": serve_gate.MAX_TOKENS,
        "clients": serve_gate.N,
        "ratio_median": 3.0,
        "p95_s": 4.0,
    }
    base.update(over)
    return base


class ModelIdentity(unittest.TestCase):
    def test_missing_path_is_none(self):
        self.assertEqual(serve_gate.model_identity(""), (None, None))
        self.assertEqual(serve_gate.model_identity("/nonexistent.gguf"), (None, None))

    def test_sha_and_quant_come_from_the_file(self):
        # Smallest GGUF that carries general.file_type = 15 (q4_k_m).
        key = b"general.file_type"
        kv = (
            len(key).to_bytes(8, "little")
            + key
            + (4).to_bytes(4, "little")
            + (15).to_bytes(4, "little")
        )
        body = (
            b"GGUF"
            + (3).to_bytes(4, "little")
            + (0).to_bytes(8, "little")
            + (1).to_bytes(8, "little")
            + kv
        )
        p = pathlib.Path("m.gguf")
        p.write_bytes(body)
        self.addCleanup(p.unlink)
        sha, quant = serve_gate.model_identity(str(p))
        self.assertEqual(len(sha), 64)
        self.assertEqual(quant, "q4_k_m")


class Replay(unittest.TestCase):
    def write(self, data):
        p = pathlib.Path("gate-record.json")
        p.write_text(json.dumps(data))
        self.addCleanup(p.unlink)
        return str(p)

    def test_matching_record_passes(self):
        ok, detail = serve_gate.replay_check(self.write(record()), [2.9, 3.0, 3.1], 4.0)
        self.assertTrue(ok, detail)

    def test_ratio_drop_fails(self):
        ok, detail = serve_gate.replay_check(self.write(record()), [2.0], 2.0)
        self.assertFalse(ok)
        self.assertIn("ratio", detail)

    def test_other_model_fails(self):
        p = pathlib.Path("gate-model.gguf")
        p.write_bytes(b"GGUF")
        self.addCleanup(p.unlink)
        old = serve_gate.args.model
        serve_gate.args.model = str(p)
        try:
            ok, detail = serve_gate.replay_check(
                self.write(record(model_sha="deadbeef" * 8)), [3.0], 4.0
            )
        finally:
            serve_gate.args.model = old
        self.assertFalse(ok)
        self.assertIn("model sha", detail)

    def test_other_host_fails(self):
        ok, detail = serve_gate.replay_check(
            self.write(record(host="some-other-box")), [3.0], 3.0
        )
        self.assertFalse(ok)
        self.assertIn("not this host", detail)

    def test_other_shape_fails(self):
        ok, detail = serve_gate.replay_check(
            self.write(record(max_tokens=serve_gate.MAX_TOKENS + 1)), [3.0], 3.0
        )
        self.assertFalse(ok)
        self.assertIn("different max_tokens", detail)

    def test_missing_file_fails(self):
        ok, detail = serve_gate.replay_check("/nonexistent/gate.json", [3.0], 3.0)
        self.assertFalse(ok)
        self.assertIn("cannot read", detail)


if __name__ == "__main__":
    unittest.main()
