"""Offline unit tests for edge runtime, ONNX quantization, benchmarking, and plotting."""

import csv
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
import torch

from scripts.benchmark_edge import run as run_benchmark
from scripts.edge_runtime import FastOnnxClassifier, load_test_split
from scripts.plot_edge_benchmark import generate_all as generate_plots
from scripts.quantize_onnx import evaluate_fp32_vs_int8, quantize_single_model

TOY_LABELS = {
    "look_at_obj_in_light": 0,
    "pick_and_place_simple": 1,
    "pick_heat_then_place_in_recep": 2,
}


class TinyClassifier(torch.nn.Module):
    def __init__(self, vocab_size: int, hidden: int, num_labels: int):
        super().__init__()
        self.emb = torch.nn.Embedding(vocab_size, hidden)
        self.fc1 = torch.nn.Linear(hidden, hidden)
        self.fc2 = torch.nn.Linear(hidden, num_labels)

    def forward(self, input_ids, attention_mask):
        mask = attention_mask.unsqueeze(-1).to(dtype=torch.float32)
        h = (self.emb(input_ids) * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return self.fc2(torch.relu(self.fc1(h)))


def build_toy_bundle(bundle_dir: Path, model_name: str, num_labels: int = 3):
    vocab = {
        "[PAD]": 0,
        "[UNK]": 1,
        "look": 2,
        "lamp": 3,
        "put": 4,
        "book": 5,
        "heat": 6,
        "mug": 7,
        "microwave": 8,
        "table": 9,
    }
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = Whitespace()

    bundle_dir.mkdir(parents=True, exist_ok=True)
    tok.save(str(bundle_dir / "tokenizer.json"))
    (bundle_dir / "tokenizer_config.json").write_text(
        json.dumps({"pad_token": "[PAD]"}), encoding="utf-8"
    )
    (bundle_dir / "label_mapping.json").write_text(
        json.dumps(TOY_LABELS), encoding="utf-8"
    )
    (bundle_dir / "training_config.json").write_text(
        json.dumps({"model": model_name, "max_length": 12}), encoding="utf-8"
    )

    torch.manual_seed(42)
    model = TinyClassifier(len(vocab), 16, num_labels).eval()
    sample_ids = torch.tensor([[2, 3, 0], [6, 7, 8]], dtype=torch.long)
    sample_mask = torch.tensor([[1, 1, 0], [1, 1, 1]], dtype=torch.long)
    with torch.inference_mode():
        torch.onnx.export(
            model,
            (sample_ids, sample_mask),
            str(bundle_dir / "model.onnx"),
            opset_version=17,
            input_names=["input_ids", "attention_mask"],
            output_names=["logits"],
            dynamic_axes={
                "input_ids": {0: "batch_size", 1: "sequence_length"},
                "attention_mask": {0: "batch_size", 1: "sequence_length"},
                "logits": {0: "batch_size"},
            },
            dynamo=False,
        )


def write_toy_dataset(csv_path: Path):
    rows = [
        ("look lamp", "look_at_obj_in_light", "t1"),
        ("look lamp table", "look_at_obj_in_light", "t2"),
        ("put book table", "pick_and_place_simple", "t3"),
        ("put mug table", "pick_and_place_simple", "t4"),
        ("heat mug microwave", "pick_heat_then_place_in_recep", "t5"),
        ("heat book microwave", "pick_heat_then_place_in_recep", "t6"),
    ] * 2
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["task_desc", "task_type", "task_id"])
        writer.writerows(rows)
    return rows


class EdgePipelineTests(unittest.TestCase):
    def test_load_test_split_checks_sha256(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "test.csv"
            write_toy_dataset(csv_path)
            texts, labels, _, digest = load_test_split(csv_path, expected_sha256=None)
            self.assertEqual(len(texts), 12)
            self.assertEqual(len(set(labels)), 3)
            self.assertEqual(len(digest), 64)
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                load_test_split(csv_path, expected_sha256="0" * 64)

    def test_quantize_benchmark_and_plot_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            csv_path = root / "data" / "processed" / "test.csv"
            rows = write_toy_dataset(csv_path)
            texts = [r[0] for r in rows]
            truth = [r[1] for r in rows]

            models_dir = root / "models"
            ml_dir = models_dir / "ml"
            ml_dir.mkdir(parents=True)
            for name, clf in (
                ("logistic_regression", LogisticRegression(max_iter=200, random_state=42)),
                ("linear_svc", LinearSVC(random_state=42)),
            ):
                pipe = Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2))), ("clf", clf)])
                pipe.fit(texts, truth)
                joblib.dump(pipe, ml_dir / f"{name}.joblib")

            for model_name in ("bert-base-uncased", "distilbert-base-uncased"):
                fp32_dir = models_dir / "onnx" / model_name / "fp32"
                int8_dir = models_dir / "onnx" / model_name / "int8"
                build_toy_bundle(fp32_dir, model_name)
                meta = quantize_single_model(fp32_dir, int8_dir, weight_type_name="qint8")
                self.assertEqual(meta["precision"], "int8")
                self.assertTrue((int8_dir / "model.onnx").is_file())

                clf = FastOnnxClassifier(int8_dir)
                self.assertIn(clf.predict_one("heat mug microwave"), TOY_LABELS)
                ev = evaluate_fp32_vs_int8(fp32_dir, int8_dir, texts, truth, batch_size=4)
                self.assertEqual(ev["fp32_vs_int8_agreement"]["total_rows"], len(texts))

            out_dir = root / "results"
            bench_args = SimpleNamespace(
                models_dir=models_dir,
                test_csv=csv_path,
                output_dir=out_dir,
                variants=[
                    "logistic_regression",
                    "linear_svc",
                    "bert_fp32",
                    "bert_int8",
                    "distilbert_fp32",
                    "distilbert_int8",
                ],
                threads=1,
                inter_threads=1,
                ml_threads=1,
                warmup=2,
                cold_runs=2,
                cooling="unit-test",
                max_samples=None,
                skip_hash_check=True,
            )
            report = run_benchmark(bench_args)
            self.assertEqual(len(report["models"]), 6)
            for vid, entry in report["models"].items():
                self.assertGreater(entry["warm_latency"]["median_ms"], 0.0)
                self.assertGreater(entry["cold_start"]["median_cold_total_ms"], 0.0)
                self.assertGreater(entry["memory"]["peak_rss_mib"], 0.0)
                self.assertLess(entry["memory"]["peak_rss_mib"], 300.0)
                self.assertEqual(entry["cold_start"]["runs"], 2)

            self.assertTrue((out_dir / "summary_6models.csv").is_file())
            self.assertTrue((out_dir / "per_class_f1_6models.csv").is_file())
            self.assertTrue((out_dir / "test_predictions_6models.csv").is_file())

            artifacts = generate_plots(out_dir / "benchmark_results.json", out_dir)
            pngs = [p for p in artifacts if p.suffix == ".png"]
            self.assertEqual(len(pngs), 6)
            for png in pngs:
                self.assertTrue(png.read_bytes().startswith(b"\x89PNG"))
            md_text = (out_dir / "summary_table.md").read_text(encoding="utf-8")
            for expected_name in ("Logistic Regression", "Linear SVM", "BERT (INT8)", "DistilBERT (INT8)"):
                self.assertIn(expected_name, md_text)


if __name__ == "__main__":
    unittest.main()
