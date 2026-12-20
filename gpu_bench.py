"""Synthetic matrix and image benchmarks with optional PyTorch acceleration."""
import argparse
from array import array
import csv
from datetime import datetime, timezone
import gc
import json
from operator import mul
from pathlib import Path
import statistics
import subprocess
import time


def nvidia_gpus():
    try:
        output = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True, timeout=5,
        ).stdout
    except (OSError, subprocess.SubprocessError, UnicodeError):
        return []
    devices = []
    for row in csv.reader(output.splitlines(), skipinitialspace=True):
        if len(row) == 2 and row[0].strip():
            memory = row[1].strip()
            devices.append({"name": row[0].strip(),
                            "vram_total_mib": int(memory) if memory.isdecimal() else None})
    return devices


def load_torch():
    try:
        import torch
        return torch
    except (ImportError, OSError, RuntimeError):
        return None


def probe(device="auto"):
    torch = load_torch()
    info = dict(nvidia_smi=nvidia_gpus(), torch_version=None, cuda_available=False,
                gpu_name=None, vram_total_mib=None, backend="python", device="cpu")
    if torch is not None:
        info.update(torch_version=str(torch.__version__), backend="torch")
        try:
            if torch.cuda.is_available():
                props = torch.cuda.get_device_properties(0)
                info.update(cuda_available=True, gpu_name=props.name,
                            vram_total_mib=props.total_memory / 2**20)
                if device != "cpu":
                    info["device"] = "cuda:0"
        except (RuntimeError, OSError, AssertionError):
            info["cuda_probe_error"] = True
    if device == "cuda" and not info["cuda_available"]:
        raise ValueError("CUDA device unavailable")
    return info, torch


def workload(torch, device, kind, size, channels):
    """Build inputs once. Each invocation returns a fresh result."""
    if torch is not None:
        shape = (size, size) if kind == "matmul" else (channels, size, size)
        x = torch.full(shape, 0.5, dtype=torch.float32, device=device)
        if kind == "matmul":
            y = torch.full_like(x, 0.25)
            return lambda: x @ y
        return lambda: x * x + 0.1

    if kind == "matmul":
        a = [[0.5] * size for _ in range(size)]
        b = [[0.25] * size for _ in range(size)]
        columns = list(zip(*b))
        return lambda: [[sum(map(mul, row, col)) for col in columns]
                        for row in a]
    pixels = array("f", [0.5]) * (size * size * channels)
    return lambda: array("f", (v * v + 0.1 for v in pixels))


def measure(torch, device, kind, size, channels, repeats):
    cuda = torch.cuda if device.startswith("cuda") else None
    row = dict(case=kind, size=size, channels=channels if kind == "image" else None,
               status="ok", samples_ms=[], median_ms=None, peak_vram_mib=None,
               throughput=None, unit="GFLOP/s" if kind == "matmul" else "MPix/s")
    try:
        if cuda:
            cuda.synchronize(device)
            cuda.reset_peak_memory_stats(device)
        run = workload(torch, device, kind, size, channels)
        run()  # warm up kernels and allocator
        if cuda:
            cuda.synchronize(device)
        for _ in range(repeats):
            start = time.perf_counter()
            result = run()
            if cuda:
                cuda.synchronize(device)
            elapsed = time.perf_counter() - start
            del result
            row["samples_ms"].append(elapsed * 1000)
        median = statistics.median(row["samples_ms"])
        work = 2 * size**3 / 1e9 if kind == "matmul" else size**2 / 1e6
        row.update(median_ms=median, throughput=work * 1000 / median if median else None)
    except (RuntimeError, MemoryError) as exc:
        if not (isinstance(exc, MemoryError) or
                isinstance(exc, getattr(cuda, "OutOfMemoryError", ())) or
                "out of memory" in str(exc).lower() or
                "can't allocate memory" in str(exc).lower()):
            raise
        row["status"] = "oom"
    if cuda:
        row["peak_vram_mib"] = cuda.max_memory_allocated(device) / 2**20
        # Release captured inputs after leaving the exception handler.
        run = result = None
        gc.collect()
        cuda.empty_cache()
    return row


def bench(args):
    info, torch = probe(args.device)
    gpu = info["device"].startswith("cuda")
    channels = args.channels or (64 if gpu else 1)
    matrices = args.matrix_sizes or ([512, 1024, 2048] if torch else [32, 64, 128])
    data = dict(timestamp_utc=datetime.now(timezone.utc).isoformat(),
                environment=info, repeats=args.repeats, cases=[])
    for kind, sizes in (("matmul", matrices), ("image", args.sizes)):
        for size in sizes:
            data["cases"].append(measure(torch, info["device"], kind, size,
                                         channels, args.repeats))
    return data


def number(value):
    return "—" if value is None else f"{value:.5g}"


def markdown(data):
    env = data["environment"]
    lines = ["# gpu-bench", "", f"- UTC {data['timestamp_utc']}",
             f"- Backend {env['backend']} / {env['device']}",
             f"- PyTorch {env['torch_version'] or '—'}",
             f"- CUDA GPU {env['gpu_name'] or '—'}",
             f"- Total VRAM (MiB) {number(env['vram_total_mib'])}",
             f"- Repeats {data['repeats']} after one warm-up"]
    for gpu in env["nvidia_smi"]:
        lines.append(f"- nvidia-smi {gpu['name']} ({number(gpu['vram_total_mib'])} MiB)")
    lines.extend(["", "| Case | Side | Channels | Status | Median ms | Peak VRAM MiB | Throughput |",
                  "|---|---:|---:|---|---:|---:|---:|"])
    for row in data["cases"]:
        rate = number(row["throughput"])
        if row["throughput"] is not None:
            rate += " " + row["unit"]
        lines.append(f"| {row['case']} | {row['size']} | {row['channels'] or '—'} "
                     f"| {row['status']} | {number(row['median_ms'])} "
                     f"| {number(row['peak_vram_mib'])} | {rate} |")
    lines.extend(["", "Peak includes PyTorch CUDA tensor inputs and warm-up. "
                  "OOM peaks count successful allocations only. — means unavailable.", ""])
    return "\n".join(lines)


def positive(value):
    value = int(value)
    if value <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(prog="gpu-bench", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("probe", help="print device metadata as JSON")
    p.add_argument("-o", "--output", type=Path)
    b = commands.add_parser("bench", help="run synthetic workloads")
    b.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    b.add_argument("--sizes", type=positive, nargs="+", default=[512, 1024, 2048],
                   help="image side lengths")
    b.add_argument("--matrix-sizes", type=positive, nargs="+")
    b.add_argument("--channels", type=positive, help="image channels (CUDA 64, CPU 1)")
    b.add_argument("--repeats", type=positive, default=3)
    b.add_argument("-o", "--output", type=Path, default=Path("results.json"))
    r = commands.add_parser("report", help="convert benchmark JSON to Markdown")
    r.add_argument("input", type=Path)
    r.add_argument("-o", "--output", type=Path, default=Path("benchmark.md"))
    args = parser.parse_args(argv)
    try:
        if args.command == "report":
            if args.input.resolve() == args.output.resolve():
                parser.error("choose a different output file")
            output = markdown(json.loads(args.input.read_text(encoding="utf-8")))
        else:
            data = probe()[0] if args.command == "probe" else bench(args)
            output = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
        if args.output:
            args.output.write_text(output, encoding="utf-8")
        else:
            print(output, end="")
    except (OSError, ValueError, KeyError, TypeError, OverflowError, RuntimeError) as exc:
        parser.error(f"{args.command} failed ({type(exc).__name__}). Check input, device and output.")


if __name__ == "__main__":
    main()
