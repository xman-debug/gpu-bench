import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import gpu_bench as gb


class BenchTests(unittest.TestCase):
    def test_python_workloads(self):
        self.assertEqual(gb.workload(None, "cpu", "matmul", 2, 1)(), [[0.25] * 2] * 2)
        pixels = gb.workload(None, "cpu", "image", 2, 3)()
        self.assertEqual(len(pixels), 12)
        self.assertAlmostEqual(pixels[0], 0.35)

    @patch("gpu_bench.load_torch", return_value=None)
    @patch("gpu_bench.subprocess.run")
    def test_smi_only(self, run, load):
        run.return_value.stdout = '"Demo, A", 8192\nbad\nDemo B, [N/A]\n'
        info, _ = gb.probe()
        self.assertEqual(info["device"], "cpu")
        self.assertEqual(info["nvidia_smi"], [
            dict(name="Demo, A", vram_total_mib=8192),
            dict(name="Demo B", vram_total_mib=None)])
        with self.assertRaises(ValueError):
            gb.probe("cuda")

    @patch("gpu_bench.subprocess.run", side_effect=FileNotFoundError)
    @patch("gpu_bench.load_torch", return_value=None)
    def test_cli_cpu(self, load, run):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            gb.main(["probe"])
        self.assertFalse(json.loads(out.getvalue())["cuda_available"])
        with tempfile.TemporaryDirectory(dir=".") as temp:
            path = Path(temp) / "test.json"
            md = path.with_suffix(".md")
            gb.main(["bench", "--sizes", "8", "16", "--matrix-sizes", "4",
                     "--repeats", "2", "-o", str(path)])
            data = json.loads(path.read_text())
            self.assertEqual([r["size"] for r in data["cases"]], [4, 8, 16])
            for row in data["cases"]:
                self.assertEqual(len(row["samples_ms"]), 2)
                self.assertIsNone(row["peak_vram_mib"])
                self.assertGreater(row["throughput"], 0)
            gb.main(["report", str(path), "-o", str(md)])
            self.assertIn("MPix/s", md.read_text(encoding="utf-8"))

    @patch("gpu_bench.nvidia_gpus", return_value=[])
    @patch("gpu_bench.load_torch")
    def test_cuda_oom_then_success(self, load, smi):
        torch = load.return_value
        torch.__version__ = "demo"
        cuda = torch.cuda
        cuda.get_device_properties.return_value = Mock(total_memory=8 * 2**30)
        cuda.get_device_properties.return_value.name = "Demo"
        cuda.OutOfMemoryError = type("FakeOOM", (RuntimeError,), {})
        cuda.max_memory_allocated.return_value = 7 * 2**20
        info, _ = gb.probe()
        self.assertEqual(info["vram_total_mib"], 8192)
        self.assertEqual(info["device"], "cuda:0")
        args = Mock(device="auto", sizes=[512, 1024, 2048], channels=2,
                    matrix_sizes=[4], repeats=1)
        with patch.object(gb, "workload", side_effect=[
                Mock(), cuda.OutOfMemoryError(), Mock(side_effect=RuntimeError("out of memory")),
                Mock()]):
            data = gb.bench(args)
        rows = data["cases"]
        self.assertEqual([r["status"] for r in rows], ["ok", "oom", "oom", "ok"])
        self.assertIsNone(rows[1]["throughput"])
        self.assertEqual(rows[-1]["peak_vram_mib"], 7)
        self.assertEqual(cuda.reset_peak_memory_stats.call_count, 4)
        self.assertEqual(cuda.synchronize.call_count, 8)
        self.assertEqual(cuda.empty_cache.call_count, 4)
        self.assertIn("| oom |", gb.markdown(data))

    def test_throughput(self):
        with patch.object(gb.time, "perf_counter", side_effect=[0, 0.001, 1, 1.003]):
            row = gb.measure(None, "cpu", "image", 10, 2, 2)
        self.assertAlmostEqual(row["median_ms"], 2)
        self.assertAlmostEqual(row["throughput"], 0.05)

    def test_unrelated_error_propagates(self):
        with patch.object(gb, "workload", side_effect=RuntimeError("other")):
            with self.assertRaisesRegex(RuntimeError, "other"):
                gb.measure(None, "cpu", "matmul", 4, 1, 1)

    def test_invalid_repeats(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            gb.main(["bench", "--repeats", "0"])


if __name__ == "__main__":
    unittest.main()
