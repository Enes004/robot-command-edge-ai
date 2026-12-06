# Edge Benchmark Summary (6 Model Variants)

- **Device:** Raspberry Pi 5 Model B Rev 1.1 (`aarch64`)
- **OS / Kernel:** Debian GNU/Linux 13 (trixie) (`6.18.50+rpt-rpi-2712`)
- **Cooling:** Dual-fan active heatsink block (PWM)
- **Threads:** ONNX intra=4, inter=1, ML=1
- **Protocol:** batch_size=1, warmup=30, cold_runs=3, test_rows=1879

| Model | Precision | Macro F1 (%) | Accuracy (%) | Disk Size (MiB) | Cold Start (ms) | Warm p50 (ms) | Warm p95 (ms) | Throughput (cmd/s) | Peak RAM (MiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | FP64 | 93.44 | 93.08 | 0.77 | 577.4 | 2.59 | 2.62 | 384.9 | 120.7 |
| Linear SVM | FP64 | 93.60 | 93.29 | 0.77 | 577.6 | 2.18 | 2.21 | 457.8 | 120.3 |
| BERT (FP32) | FP32 | 94.21 | 93.99 | 417.87 | 829.9 | 44.14 | 54.99 | 21.8 | 709.8 |
| BERT (INT8) | INT8 | 93.98 | 93.72 | 105.09 | 300.7 | 14.86 | 19.46 | 64.5 | 249.2 |
| DistilBERT (FP32) | FP32 | 94.16 | 93.93 | 255.54 | 497.6 | 22.54 | 27.82 | 42.9 | 438.2 |
| DistilBERT (INT8) | INT8 | 93.98 | 93.72 | 64.21 | 194.6 | 7.66 | 9.89 | 125.7 | 156.6 |
