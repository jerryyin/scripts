"""Tests of agentx_frontier.py on synthetic InferenceX AgentX results (no GPU, no network)."""
import csv
import json
import tempfile
import unittest
from pathlib import Path

import agentx_frontier as af


def result(conc, total, p90, e2e, engine="tokenspeed", tp=2, ep=1, dpa=True):
    return {"framework": engine, "conc": conc, "num_gpus": tp, "tp": tp, "ep": ep, "dp_attention": str(dpa).lower(),
            "num_requests_successful": 100,
            "request_metrics": {"throughput": {"per_gpu": {"total_tput_tps": total, "output_tput_tps": total / 130}},
                                "latency": {"intvty": {"p90": p90}, "e2e_norm_intvty": {"p90": e2e},
                                            "ttft": {"p90": 1.0}, "itl": {"p50": 0.02}}}}


class Frontier(unittest.TestCase):
    def test_keeps_points_that_raise_throughput_as_interactivity_falls(self):
        pts = [{"tput_per_gpu": t, "x": x} for t, x in ((100, 50), (90, 40), (200, 20), (150, 10))]
        self.assertEqual([p["tput_per_gpu"] for p in af.frontier(pts, "x")], [100, 200])

    def test_layout_names(self):
        self.assertEqual(af.layout(2, 1, True), "dp2")
        self.assertEqual(af.layout(8, 8, True), "dep8")
        self.assertEqual(af.layout(4, 1, False), "tp4")


class Cli(unittest.TestCase):
    def test_csv_rows_series_and_published_range(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            for c, t, p in ((64, 126043, 47.0), (128, 177458, 27.5)):
                (d / f"ts-c{c}.json").write_text(json.dumps(result(c, t, p, p / 2)))
            (d / "vllm-c128.json").write_text(json.dumps(result(128, 265387, 42.9, 34.6, engine="vllm")))
            (d / "table.json").write_text(json.dumps({"rows": [
                {"id": 1, "engine": "vllm", "layout": "TP8/EP8+DPA", "gpus": 8, "conc": 256, "tput_per_gpu": 206961,
                 "intvty_p90": 200.0, "date": "2026-12-03"},
                {"id": 2, "engine": "vllm", "layout": "TP2", "gpus": 2, "conc": 8, "tput_per_gpu": 3e4,
                 "intvty_p90": 150.0, "date": "2026-12-03"}]}))
            out = d / "p.csv"
            af.main(["--point", f"tokenspeed={d}/ts-c*.json", "--point", f"vllm={d}/vllm-c128.json",
                     "--published", str(d / "table.json"), "--min-conc", "64", "--csv", str(out)])
            rows = list(csv.DictReader(out.open()))
            self.assertEqual([(r["series"], r["conc"], r["layout"]) for r in rows],
                             [("tokenspeed", "64", "dp2"), ("tokenspeed", "128", "dp2"), ("vllm", "128", "dp2"),
                              ("vllm (InferenceX)", "256", "dep8")])

    def test_png_is_written(self):
        try:
            import matplotlib  # noqa: F401
        except ImportError:
            self.skipTest("matplotlib missing")
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "a.json").write_text(json.dumps(result(64, 1e5, 40, 20)))
            af.main(["--point", f"tokenspeed={d}/a.json", "--out", str(d / "f.png")])
            self.assertGreater((d / "f.png").stat().st_size, 1000)


if __name__ == "__main__":
    unittest.main()
