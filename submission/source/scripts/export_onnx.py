"""Export fine-tuned ALFRED transformers to FP32 ONNX and verify PyTorch/tokenizer parity."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import platform
import shutil

import numpy as np
import onnx
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from scripts.edge_runtime import (
    BUNDLE_METADATA_FILES,
    EXPECTED_TEST_SHA256,
    ML_MODELS,
    TRANSFORMER_MODELS,
    FastOnnxClassifier,
    MlPipelineClassifier,
    compute_classification_metrics,
    directory_size_bytes,
    load_test_split,
    sha256_file,
    write_json,
)


class LogitsWrapper(torch.nn.Module):
    """Return raw classification logits tensor for a clean single-output ONNX graph."""

    def __init__(self, model, input_names: tuple[str, ...]):
        super().__init__()
        self.model = model
        self.input_names = input_names

    def forward(self, *tensors):
        kwargs = dict(zip(self.input_names, tensors))
        return self.model(**kwargs).logits


def export_single_model(checkpoint_dir: Path, output_dir: Path, opset: int = 17) -> dict:
    training_config = json.loads((checkpoint_dir / "training_config.json").read_text(encoding="utf-8"))
    max_length = int(training_config["max_length"])

    tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir, local_files_only=True)
    # Use eager attention for standard MatMul/Softmax ONNX ops compatible with ORT INT8 quantization.
    model = AutoModelForSequenceClassification.from_pretrained(
        checkpoint_dir, local_files_only=True, attn_implementation="eager"
    )
    model.eval()
    model.to("cpu")

    sample_batch = tokenizer(
        ["Put the book on the shelf.", "Heat a mug in the microwave and place it on the table."],
        padding=True,
        truncation=True,
        max_length=max_length,
        return_attention_mask=True,
        return_tensors="pt",
    )
    input_names = tuple(sample_batch.keys())
    sample_tensors = tuple(sample_batch[name].to(dtype=torch.long) for name in input_names)
    dynamic_axes = {
        name: {0: "batch_size", 1: "sequence_length"} for name in input_names
    }
    dynamic_axes["logits"] = {0: "batch_size"}

    output_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = output_dir / "model.onnx"
    wrapper = LogitsWrapper(model, input_names)
    wrapper.eval()

    with torch.inference_mode():
        torch.onnx.export(
            wrapper,
            sample_tensors,
            str(onnx_path),
            export_params=True,
            opset_version=opset,
            do_constant_folding=True,
            input_names=list(input_names),
            output_names=["logits"],
            dynamic_axes=dynamic_axes,
            dynamo=False,
        )

    # Confirm single-file model integrity (no external tensor sidecar files).
    onnx.checker.check_model(str(onnx_path))
    external_sidecars = [
        p.name for p in output_dir.iterdir() if p.is_file() and p.name.startswith("model.onnx.")
    ]
    if external_sidecars:
        raise RuntimeError(f"Unexpected external ONNX data files created: {external_sidecars}")

    for filename in BUNDLE_METADATA_FILES:
        src = checkpoint_dir / filename
        if not src.is_file():
            raise FileNotFoundError(f"Missing required bundle metadata file: {src}")
        shutil.copy2(src, output_dir / filename)

    metadata = {
        "model": training_config["model"],
        "precision": "fp32",
        "opset_version": opset,
        "max_length": max_length,
        "input_names": list(input_names),
        "output_names": ["logits"],
        "weight_bytes": onnx_path.stat().st_size,
        "bundle_bytes": directory_size_bytes(output_dir),
        "onnx_sha256": sha256_file(onnx_path),
        "python": platform.python_version(),
        "dependencies": {
            pkg: version(pkg) for pkg in ("torch", "transformers", "tokenizers", "onnx", "onnxruntime")
        },
    }
    write_json(output_dir / "export_metadata.json", metadata)
    return metadata


def verify_tokenizer_parity(checkpoint_dir: Path, onnx_dir: Path, texts: list[str], batch_size: int = 64) -> dict:
    hf_tok = AutoTokenizer.from_pretrained(checkpoint_dir, local_files_only=True)
    edge_clf = FastOnnxClassifier(onnx_dir)
    max_length = edge_clf.max_length

    single_mismatches = 0
    for text in texts:
        hf_enc = hf_tok(
            text,
            padding=False,
            truncation=True,
            max_length=max_length,
            return_attention_mask=True,
            return_tensors="np",
        )
        fast_enc = edge_clf.encode_one(text)
        for key in edge_clf.input_names:
            if not np.array_equal(hf_enc[key].astype(np.int64), fast_enc[key]):
                single_mismatches += 1
                break

    batch_mismatches = 0
    for start in range(0, len(texts), batch_size):
        chunk = texts[start : start + batch_size]
        hf_enc = hf_tok(
            chunk,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_attention_mask=True,
            return_tensors="np",
        )
        fast_enc = edge_clf.encode_batch(chunk)
        for key in edge_clf.input_names:
            if not np.array_equal(hf_enc[key].astype(np.int64), fast_enc[key]):
                batch_mismatches += 1
                break

    if single_mismatches or batch_mismatches:
        raise ValueError(
            f"Tokenizer parity failed for {onnx_dir}: "
            f"single_mismatches={single_mismatches}, batch_mismatches={batch_mismatches}"
        )
    return {
        "rows_checked": len(texts),
        "single_mismatches": single_mismatches,
        "batch_mismatches": batch_mismatches,
    }


def verify_dynamic_shapes(edge_clf: FastOnnxClassifier) -> list[dict]:
    checks = []
    for batch_size, seq_len in ((1, 5), (1, edge_clf.max_length), (4, 13)):
        feed = {
            name: (
                np.ones((batch_size, seq_len), dtype=np.int64)
                if name != "token_type_ids"
                else np.zeros((batch_size, seq_len), dtype=np.int64)
            )
            for name in edge_clf.input_names
        }
        logits = edge_clf.run_logits(feed)
        expected_shape = (batch_size, len(edge_clf.label_order))
        if logits.shape != expected_shape or not np.all(np.isfinite(logits)):
            raise ValueError(
                f"Dynamic shape check failed for {(batch_size, seq_len)}: got {logits.shape}"
            )
        checks.append({"input_shape": [batch_size, seq_len], "output_shape": list(logits.shape)})
    return checks


def pytorch_predict_all(checkpoint_dir: Path, texts: list[str], batch_size: int = 64) -> tuple[np.ndarray, list[str]]:
    training_config = json.loads((checkpoint_dir / "training_config.json").read_text(encoding="utf-8"))
    max_length = int(training_config["max_length"])
    tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir, local_files_only=True)
    # Match HANDOVER.md default loading (FP32) with strict IEEE matmul (TF32 disabled).
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint_dir, local_files_only=True)
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    model.to(device)

    all_logits = []
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            batch = tokenizer(
                texts[start : start + batch_size],
                padding=True,
                truncation=True,
                max_length=max_length,
                return_attention_mask=True,
                return_tensors="pt",
            )
            batch = {key: value.to(device) for key, value in batch.items()}
            logits = model(**batch).logits.detach().cpu().numpy()
            all_logits.append(logits)
    merged = np.concatenate(all_logits, axis=0)
    pred_ids = np.argmax(merged, axis=-1).tolist()
    preds = [model.config.id2label[index] for index in pred_ids]
    return merged, preds


def verify_onnx_against_pytorch(
    checkpoint_dir: Path,
    onnx_dir: Path,
    texts: list[str],
    truth: list[str],
    batch_size: int = 64,
    max_logit_tol: float = 1e-3,
) -> dict:
    tok_parity = verify_tokenizer_parity(checkpoint_dir, onnx_dir, texts, batch_size=batch_size)
    edge_clf = FastOnnxClassifier(onnx_dir)
    shape_checks = verify_dynamic_shapes(edge_clf)

    pt_logits, pt_preds = pytorch_predict_all(checkpoint_dir, texts, batch_size=batch_size)
    ort_logits, ort_preds = edge_clf.predict_all(texts, batch_size=batch_size)

    # Also verify batch_size=1 single-command inference matches batched ONNX on the first 64 rows.
    single_logits = np.vstack([edge_clf.run_logits(edge_clf.encode_one(t)) for t in texts[:64]])
    single_vs_batch_diff = float(np.max(np.abs(single_logits - ort_logits[:64])))

    abs_diff = np.abs(pt_logits - ort_logits)
    max_abs_diff = float(np.max(abs_diff))
    mean_abs_diff = float(np.mean(abs_diff))
    matches = sum(a == b for a, b in zip(pt_preds, ort_preds))
    agreement = matches / len(texts)

    if max_abs_diff > max_logit_tol:
        raise ValueError(
            f"Logit mismatch exceeds tolerance ({max_logit_tol}) for {onnx_dir}: max_abs_diff={max_abs_diff}"
        )

    pt_eval = compute_classification_metrics(truth, pt_preds, edge_clf.label_order)
    ort_eval = compute_classification_metrics(truth, ort_preds, edge_clf.label_order)

    return {
        "tokenizer_parity": tok_parity,
        "dynamic_shape_checks": shape_checks,
        "pytorch_vs_onnx": {
            "max_abs_logit_diff": max_abs_diff,
            "mean_abs_logit_diff": mean_abs_diff,
            "single_vs_batch_onnx_max_diff": single_vs_batch_diff,
            "label_matches": matches,
            "total_rows": len(texts),
            "label_agreement": agreement,
        },
        "pytorch_test_metrics": pt_eval["test_metrics"],
        "onnx_fp32_test_metrics": ort_eval["test_metrics"],
        "onnx_fp32_per_class": ort_eval["per_class"],
    }


def verify_ml_baselines(models_dir: Path, texts: list[str], truth: list[str], label_order: list[str]) -> dict:
    ml_results = {}
    for name in ML_MODELS:
        model_path = models_dir / "ml" / f"{name}.joblib"
        clf = MlPipelineClassifier(model_path, threads=1)
        preds = clf.predict_all(texts)
        scored = compute_classification_metrics(truth, preds, label_order)
        ml_results[name] = {
            "weight_bytes": model_path.stat().st_size,
            "test_metrics": scored["test_metrics"],
        }
    return ml_results


def run(args):
    texts, truth, _, test_sha = load_test_split(
        args.test_csv, expected_sha256=None if args.skip_hash_check else EXPECTED_TEST_SHA256
    )
    report = {
        "test_csv": str(args.test_csv),
        "test_rows": len(texts),
        "test_sha256": test_sha,
        "opset_version": args.opset,
        "transformers": {},
    }

    label_order = None
    for model_name in args.models:
        checkpoint_dir = args.models_dir / model_name / "best_model"
        onnx_dir = args.output_dir / model_name / "fp32"
        print(f"Exporting {model_name} -> {onnx_dir} (opset {args.opset})...", flush=True)
        export_meta = export_single_model(checkpoint_dir, onnx_dir, opset=args.opset)
        print(f"Verifying {model_name} FP32 ONNX against PyTorch on {len(texts)} test rows...", flush=True)
        verification = verify_onnx_against_pytorch(
            checkpoint_dir,
            onnx_dir,
            texts,
            truth,
            batch_size=args.batch_size,
            max_logit_tol=args.logit_tol,
        )
        if label_order is None:
            label_order = sorted(verification["onnx_fp32_per_class"].keys())
        report["transformers"][model_name] = {
            "export": export_meta,
            "verification": verification,
        }
        v = verification["pytorch_vs_onnx"]
        m = verification["onnx_fp32_test_metrics"]
        print(
            f"  [OK] {model_name}: size={export_meta['weight_bytes'] / (1024**2):.2f} MiB, "
            f"Macro F1={m['macro_f1']:.5f}, max_logit_diff={v['max_abs_logit_diff']:.2e}, "
            f"agreement={v['label_matches']}/{v['total_rows']} ({v['label_agreement']*100:.2f}%)",
            flush=True,
        )

    if args.verify_ml and label_order is not None:
        print("Verifying classical ML pipelines on the same test split...", flush=True)
        report["ml_baselines"] = verify_ml_baselines(args.models_dir, texts, truth, label_order)
        for name, res in report["ml_baselines"].items():
            print(
                f"  [OK] {name}: size={res['weight_bytes'] / 1024:.1f} KiB, "
                f"Macro F1={res['test_metrics']['macro_f1']:.5f}",
                flush=True,
            )

    write_json(args.report_path, report)
    print(f"Verification report saved to {args.report_path}", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--output-dir", type=Path, default=Path("models/onnx"))
    parser.add_argument("--test-csv", type=Path, default=Path("data/processed/test.csv"))
    parser.add_argument(
        "--report-path",
        type=Path,
        default=Path("results/edge-benchmark/fp32_export_verification.json"),
    )
    parser.add_argument("--models", nargs="+", choices=TRANSFORMER_MODELS, default=list(TRANSFORMER_MODELS))
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--logit-tol", type=float, default=1e-3)
    parser.add_argument("--skip-hash-check", action="store_true")
    parser.add_argument("--no-verify-ml", dest="verify_ml", action="store_false", default=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
