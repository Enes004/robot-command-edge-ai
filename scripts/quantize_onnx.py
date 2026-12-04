"""Apply dynamic INT8 quantization to FP32 ONNX transformers and evaluate against FP32."""

import argparse
import csv
from importlib.metadata import version
import json
from pathlib import Path
import platform
import shutil
import tempfile

import numpy as np
import onnx
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.quantization.shape_inference import quant_pre_process

from scripts.edge_runtime import (
    BUNDLE_METADATA_FILES,
    EXPECTED_TEST_SHA256,
    TRANSFORMER_MODELS,
    FastOnnxClassifier,
    compute_classification_metrics,
    directory_size_bytes,
    load_test_split,
    sha256_file,
    write_json,
)

WEIGHT_TYPES = {
    "qint8": QuantType.QInt8,
    "quint8": QuantType.QUInt8,
}


def verify_dynamic_shapes(clf: FastOnnxClassifier) -> list[dict]:
    checks = []
    for batch_size, seq_len in ((1, 5), (1, clf.max_length), (4, 13)):
        feed = {
            name: (
                np.ones((batch_size, seq_len), dtype=np.int64)
                if name != "token_type_ids"
                else np.zeros((batch_size, seq_len), dtype=np.int64)
            )
            for name in clf.input_names
        }
        logits = clf.run_logits(feed)
        expected_shape = (batch_size, len(clf.label_order))
        if logits.shape != expected_shape or not np.all(np.isfinite(logits)):
            raise ValueError(
                f"Dynamic shape check failed for {(batch_size, seq_len)}: got {logits.shape}"
            )
        checks.append({"input_shape": [batch_size, seq_len], "output_shape": list(logits.shape)})
    return checks


def quantize_single_model(
    fp32_dir: Path,
    int8_dir: Path,
    weight_type_name: str = "qint8",
    per_channel: bool = False,
    op_types: list[str] | None = None,
) -> dict:
    fp32_model = fp32_dir / "model.onnx"
    if not fp32_model.is_file():
        raise FileNotFoundError(f"FP32 ONNX model not found: {fp32_model}")

    int8_dir.mkdir(parents=True, exist_ok=True)
    int8_model = int8_dir / "model.onnx"

    preprocess_mode = "symbolic_auto_merge"
    with tempfile.TemporaryDirectory() as tmp_dir:
        preprocessed_path = Path(tmp_dir) / "preprocessed.onnx"
        try:
            quant_pre_process(
                input_model_path=str(fp32_model),
                output_model_path=str(preprocessed_path),
                skip_symbolic_shape=False,
                auto_merge=True,
            )
        except Exception:
            preprocess_mode = "onnx_shape_only"
            quant_pre_process(
                input_model_path=str(fp32_model),
                output_model_path=str(preprocessed_path),
                skip_symbolic_shape=True,
                skip_onnx_shape=False,
            )
        kwargs = {
            "model_input": str(preprocessed_path),
            "model_output": str(int8_model),
            "weight_type": WEIGHT_TYPES[weight_type_name],
            "per_channel": per_channel,
        }
        if op_types:
            kwargs["op_types_to_quantize"] = op_types
        quantize_dynamic(**kwargs)

    onnx.checker.check_model(str(int8_model))
    external_sidecars = [
        p.name for p in int8_dir.iterdir() if p.is_file() and p.name.startswith("model.onnx.")
    ]
    if external_sidecars:
        raise RuntimeError(f"Unexpected external ONNX data files created: {external_sidecars}")

    for filename in BUNDLE_METADATA_FILES:
        src = fp32_dir / filename
        if not src.is_file():
            raise FileNotFoundError(f"Missing required bundle metadata file: {src}")
        shutil.copy2(src, int8_dir / filename)

    training_config = json.loads((int8_dir / "training_config.json").read_text(encoding="utf-8"))
    clf = FastOnnxClassifier(int8_dir)
    metadata = {
        "model": training_config["model"],
        "precision": "int8",
        "quantization_mode": "dynamic",
        "preprocess_mode": preprocess_mode,
        "weight_type": weight_type_name,
        "per_channel": per_channel,
        "op_types_to_quantize": op_types if op_types else "default",
        "max_length": clf.max_length,
        "input_names": clf.input_names,
        "output_names": clf.output_names,
        "weight_bytes": int8_model.stat().st_size,
        "bundle_bytes": directory_size_bytes(int8_dir),
        "onnx_sha256": sha256_file(int8_model),
        "python": platform.python_version(),
        "dependencies": {
            pkg: version(pkg) for pkg in ("onnx", "onnxruntime", "tokenizers", "numpy")
        },
    }
    write_json(int8_dir / "quantization_metadata.json", metadata)
    return metadata


def evaluate_fp32_vs_int8(
    fp32_dir: Path,
    int8_dir: Path,
    texts: list[str],
    truth: list[str],
    batch_size: int = 64,
) -> dict:
    fp32_clf = FastOnnxClassifier(fp32_dir)
    int8_clf = FastOnnxClassifier(int8_dir)
    shape_checks = verify_dynamic_shapes(int8_clf)

    fp32_logits, fp32_preds = fp32_clf.predict_all(texts, batch_size=batch_size)
    int8_logits, int8_preds = int8_clf.predict_all(texts, batch_size=batch_size)

    single_logits = np.vstack([int8_clf.run_logits(int8_clf.encode_one(t)) for t in texts[:64]])
    single_vs_batch_diff = float(np.max(np.abs(single_logits - int8_logits[:64])))

    fp32_eval = compute_classification_metrics(truth, fp32_preds, fp32_clf.label_order)
    int8_eval = compute_classification_metrics(truth, int8_preds, int8_clf.label_order)

    abs_diff = np.abs(fp32_logits - int8_logits)
    matches = sum(a == b for a, b in zip(fp32_preds, int8_preds))

    fp32_weight = (fp32_dir / "model.onnx").stat().st_size
    int8_weight = (int8_dir / "model.onnx").stat().st_size
    fp32_bundle = directory_size_bytes(fp32_dir)
    int8_bundle = directory_size_bytes(int8_dir)

    per_class_delta = {
        label: {
            "fp32_f1": fp32_eval["per_class"][label]["f1-score"],
            "int8_f1": int8_eval["per_class"][label]["f1-score"],
            "delta_f1": int8_eval["per_class"][label]["f1-score"] - fp32_eval["per_class"][label]["f1-score"],
        }
        for label in int8_clf.label_order
    }

    return {
        "dynamic_shape_checks": shape_checks,
        "size_comparison": {
            "fp32_weight_bytes": fp32_weight,
            "int8_weight_bytes": int8_weight,
            "weight_reduction_pct": (1.0 - int8_weight / fp32_weight) * 100.0,
            "weight_compression_ratio": fp32_weight / int8_weight,
            "fp32_bundle_bytes": fp32_bundle,
            "int8_bundle_bytes": int8_bundle,
            "bundle_reduction_pct": (1.0 - int8_bundle / fp32_bundle) * 100.0,
        },
        "fp32_vs_int8_agreement": {
            "label_matches": matches,
            "total_rows": len(texts),
            "label_agreement": matches / len(texts),
            "max_abs_logit_diff": float(np.max(abs_diff)),
            "mean_abs_logit_diff": float(np.mean(abs_diff)),
            "single_vs_batch_int8_max_diff": single_vs_batch_diff,
            "macro_f1_delta": int8_eval["test_metrics"]["macro_f1"] - fp32_eval["test_metrics"]["macro_f1"],
            "accuracy_delta": int8_eval["test_metrics"]["accuracy"] - fp32_eval["test_metrics"]["accuracy"],
        },
        "fp32_test_metrics": fp32_eval["test_metrics"],
        "int8_test_metrics": int8_eval["test_metrics"],
        "per_class_comparison": per_class_delta,
        "int8_per_class": int8_eval["per_class"],
        "int8_confusion_raw": int8_eval["confusion_raw"],
        "int8_confusion_normalized": int8_eval["confusion_normalized"],
    }


def write_summary_csv(path: Path, report: dict) -> None:
    rows = []
    for model_name, entry in report["models"].items():
        ev = entry["evaluation"]
        size = ev["size_comparison"]
        agree = ev["fp32_vs_int8_agreement"]
        for precision, metrics, weight_bytes, bundle_bytes in (
            ("fp32", ev["fp32_test_metrics"], size["fp32_weight_bytes"], size["fp32_bundle_bytes"]),
            ("int8", ev["int8_test_metrics"], size["int8_weight_bytes"], size["int8_bundle_bytes"]),
        ):
            rows.append({
                "model": model_name,
                "precision": precision,
                "weight_bytes": weight_bytes,
                "weight_mib": round(weight_bytes / (1024**2), 2),
                "bundle_mib": round(bundle_bytes / (1024**2), 2),
                "size_reduction_pct": 0.0 if precision == "fp32" else round(size["weight_reduction_pct"], 2),
                "accuracy": round(metrics["accuracy"], 5),
                "macro_precision": round(metrics["macro_precision"], 5),
                "macro_recall": round(metrics["macro_recall"], 5),
                "macro_f1": round(metrics["macro_f1"], 5),
                "weighted_f1": round(metrics["weighted_f1"], 5),
                "macro_f1_delta": 0.0 if precision == "fp32" else round(agree["macro_f1_delta"], 5),
                "fp32_label_agreement_pct": 100.0 if precision == "fp32" else round(agree["label_agreement"] * 100.0, 2),
            })
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(args):
    texts, truth, _, test_sha = load_test_split(
        args.test_csv, expected_sha256=None if args.skip_hash_check else EXPECTED_TEST_SHA256
    )
    report = {
        "test_csv": str(args.test_csv),
        "test_rows": len(texts),
        "test_sha256": test_sha,
        "weight_type": args.weight_type,
        "per_channel": args.per_channel,
        "op_types_to_quantize": args.op_types if args.op_types else "default",
        "models": {},
    }

    for model_name in args.models:
        fp32_dir = args.onnx_dir / model_name / "fp32"
        int8_dir = args.onnx_dir / model_name / "int8"
        print(
            f"Quantizing {model_name} FP32 -> INT8 ({args.weight_type}, per_channel={args.per_channel})...",
            flush=True,
        )
        quant_meta = quantize_single_model(
            fp32_dir,
            int8_dir,
            weight_type_name=args.weight_type,
            per_channel=args.per_channel,
            op_types=args.op_types,
        )
        print(f"Evaluating {model_name} INT8 vs FP32 on {len(texts)} test rows...", flush=True)
        evaluation = evaluate_fp32_vs_int8(
            fp32_dir, int8_dir, texts, truth, batch_size=args.batch_size
        )
        report["models"][model_name] = {
            "quantization": quant_meta,
            "evaluation": evaluation,
        }
        sz = evaluation["size_comparison"]
        ag = evaluation["fp32_vs_int8_agreement"]
        m_fp32 = evaluation["fp32_test_metrics"]
        m_int8 = evaluation["int8_test_metrics"]
        print(
            f"  [OK] {model_name}: {sz['fp32_weight_bytes']/(1024**2):.2f} MiB -> "
            f"{sz['int8_weight_bytes']/(1024**2):.2f} MiB (-{sz['weight_reduction_pct']:.1f}%, "
            f"{sz['weight_compression_ratio']:.2f}x) | "
            f"Macro F1: {m_fp32['macro_f1']:.5f} -> {m_int8['macro_f1']:.5f} "
            f"({ag['macro_f1_delta']:+.5f}) | "
            f"agreement: {ag['label_matches']}/{ag['total_rows']} ({ag['label_agreement']*100:.2f}%)",
            flush=True,
        )

    write_json(args.report_path, report)
    write_summary_csv(args.summary_csv, report)
    print(f"Quantization report saved to {args.report_path}", flush=True)
    print(f"Summary CSV saved to {args.summary_csv}", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx-dir", type=Path, default=Path("models/onnx"))
    parser.add_argument("--test-csv", type=Path, default=Path("data/processed/test.csv"))
    parser.add_argument(
        "--report-path",
        type=Path,
        default=Path("results/edge-benchmark/int8_quantization_report.json"),
    )
    parser.add_argument(
        "--summary-csv",
        type=Path,
        default=Path("results/edge-benchmark/fp32_vs_int8_summary.csv"),
    )
    parser.add_argument("--models", nargs="+", choices=TRANSFORMER_MODELS, default=list(TRANSFORMER_MODELS))
    parser.add_argument("--weight-type", choices=tuple(WEIGHT_TYPES), default="qint8")
    parser.add_argument("--per-channel", action="store_true")
    parser.add_argument("--op-types", nargs="+", default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--skip-hash-check", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
