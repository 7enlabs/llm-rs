"""Checks for scale-probe.py parsing and rate maths. No server needed."""

import importlib.util
import pathlib
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent


def load(port="9222", tokens="16"):
    spec = importlib.util.spec_from_file_location(
        "scale_probe", HERE / "scale-probe.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Config(unittest.TestCase):
    def test_port_and_tokens(self):
        mod = load()
        self.assertEqual(
            mod.config(["x", "8123", "48"]), (8123, 48, "http://127.0.0.1:8123")
        )

    def test_default_tokens(self):
        mod = load()
        self.assertEqual(
            mod.config(["x", "8124"]), (8124, mod.MAX_TOKENS, "http://127.0.0.1:8124")
        )

    def test_import_without_args(self):
        mod = load()
        self.assertEqual(mod.BASE, "")


class Rates(unittest.TestCase):
    def test_aggregate_uses_wall_time_and_reports_median(self):
        mod = load()
        mod.MAX_TOKENS = 4

        def fake_one(tokens_out):
            return tokens_out

        mod.one = fake_one
        clock = iter([0.0, 1.0, 10.0, 11.0, 20.0, 21.0])
        mod.time.time = lambda: next(clock)
        med, lo, hi = mod.run(2, rounds=3)
        self.assertEqual(med, 8.0)  # 2 clients x 4 tokens / 1 s
        self.assertEqual((lo, hi), (8.0, 8.0))


if __name__ == "__main__":
    unittest.main()
