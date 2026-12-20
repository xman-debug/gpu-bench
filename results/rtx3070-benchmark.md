# gpu-bench

- UTC 2026-12-20T17:17:06.217823+00:00
- Backend torch / cuda:0
- PyTorch 2.11.0+cu128
- CUDA GPU NVIDIA GeForce RTX 3070
- Total VRAM (MiB) 8191.5
- Repeats 3 after one warm-up
- nvidia-smi NVIDIA GeForce RTX 3070 (8192 MiB)

| Case | Side | Channels | Status | Median ms | Peak VRAM MiB | Throughput |
|---|---:|---:|---|---:|---:|---:|
| matmul | 512 | — | ok | 0.0712 | 11.125 | 3770.2 GFLOP/s |
| matmul | 1024 | — | ok | 0.2409 | 20.125 | 8914.4 GFLOP/s |
| matmul | 2048 | — | ok | 1.4896 | 56.125 | 11533 GFLOP/s |
| image | 512 | 64 | ok | 0.7685 | 200.12 | 341.11 MPix/s |
| image | 1024 | 64 | ok | 2.7253 | 776.12 | 384.76 MPix/s |
| image | 2048 | 64 | ok | 10.958 | 3080.1 | 382.78 MPix/s |

Peak includes PyTorch CUDA tensor inputs and warm-up. OOM peaks count successful allocations only. — means unavailable.
