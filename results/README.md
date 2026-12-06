# Measured experiment results

This directory contains copies of the recorded ALFRED evaluation outputs.
All four models were evaluated on the same 1,879 held-out commands.
Transformer checkpoints were selected by validation Macro F1. Both selected
checkpoints came from epoch 1.

- `comparison/` contains aggregate metrics, per-class F1 scores and
  four-model plots.
- `ml-baselines/` contains the Logistic Regression and Linear SVM reports,
  validation search results, feature weights, and confusion matrices.
- `transformers/` contains the BERT and DistilBERT reports, token lengths,
  training configuration, epoch history, and plots of loss, validation accuracy
  and validation Macro F1.
- `edge-benchmark/` contains FP32 ONNX parity verification, dynamic INT8
  quantization audit, full 6-variant Raspberry Pi 5 benchmark JSON/CSVs,
  Markdown summary table, and 300 dpi edge comparison plots (`tradeoff_f1_vs_latency.png`,
  `latency_comparison.png`, `size_and_ram_comparison.png`, `fp32_vs_int8_impact.png`,
  `per_class_f1_6models.png`, `confusion_int8_normalized.png`).
- `edge-benchmark-reverse/` contains the full reverse-order (ABBA) Raspberry Pi 5
  verification run confirming ≤ 0.73% latency drift and zero thermal throttling (`0x0`).

Confusion matrix rows are true labels and columns are predicted labels.
Normalized rows report fractions of each true class. Evaluation plots in the
four model directories, `comparison/`, and `edge-benchmark/` are 300 dpi. The
baseline-only validation search and comparison plots retain their original resolution.

See [HANDOVER.md](../HANDOVER.md) for deployment archive layout and offline inference examples.
