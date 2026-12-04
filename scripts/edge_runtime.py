"""Lightweight inference and evaluation utilities for edge deployment (no PyTorch dependency)."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

EXPECTED_TEST_SHA256 = "dc7c5a1992f97f946d707a9006d54dc12fdb9808fae1bb2a1ca0e38f0b4c54cb"
TRANSFORMER_MODELS = ("bert-base-uncased", "distilbert-base-uncased")
ML_MODELS = ("logistic_regression", "linear_svc")
BUNDLE_METADATA_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "label_mapping.json",
    "training_config.json",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_test_split(path: Path, expected_sha256: str | None = EXPECTED_TEST_SHA256):
    file_hash = sha256_file(path)
    if expected_sha256 is not None and file_hash != expected_sha256:
        raise ValueError(
            f"Test CSV SHA-256 mismatch for {path}: got {file_hash}, expected {expected_sha256}"
        )
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    texts = [row["task_desc"] for row in rows]
    labels = [row["task_type"] for row in rows]
    task_ids = [row["task_id"] for row in rows]
    return texts, labels, task_ids, file_hash


def compute_classification_metrics(truth, predictions, label_order):
    from sklearn.metrics import classification_report, confusion_matrix

    report = classification_report(
        truth, predictions, labels=label_order, output_dict=True, zero_division=0
    )
    metrics = {
        "accuracy": float(report["accuracy"]),
        "macro_precision": float(report["macro avg"]["precision"]),
        "macro_recall": float(report["macro avg"]["recall"]),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "weighted_f1": float(report["weighted avg"]["f1-score"]),
    }
    per_class = {
        label: {
            "precision": float(report[label]["precision"]),
            "recall": float(report[label]["recall"]),
            "f1-score": float(report[label]["f1-score"]),
            "support": float(report[label]["support"]),
        }
        for label in label_order
    }
    raw = confusion_matrix(truth, predictions, labels=label_order).tolist()
    normalized = confusion_matrix(
        truth, predictions, labels=label_order, normalize="true"
    ).tolist()
    return {
        "test_metrics": metrics,
        "per_class": per_class,
        "confusion_raw": raw,
        "confusion_normalized": normalized,
    }


def directory_size_bytes(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


class FastOnnxClassifier:
    """Self-contained ONNX Runtime + Rust tokenizers classifier for edge CPU inference."""

    def __init__(
        self,
        bundle_dir: Path,
        intra_threads: int | None = None,
        inter_threads: int = 1,
        model_filename: str = "model.onnx",
    ):
        self.bundle_dir = Path(bundle_dir)
        self.model_path = self.bundle_dir / model_filename
        if not self.model_path.is_file():
            raise FileNotFoundError(f"ONNX model not found: {self.model_path}")

        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.label2id = json.loads((self.bundle_dir / "label_mapping.json").read_text(encoding="utf-8"))
        self.id2label = {int(index): label for label, index in self.label2id.items()}
        self.label_order = [self.id2label[index] for index in sorted(self.id2label)]

        training_config = json.loads(
            (self.bundle_dir / "training_config.json").read_text(encoding="utf-8")
        )
        self.max_length = int(training_config["max_length"])

        tok_config_path = self.bundle_dir / "tokenizer_config.json"
        tok_config = (
            json.loads(tok_config_path.read_text(encoding="utf-8"))
            if tok_config_path.is_file()
            else {}
        )
        self.pad_token = tok_config.get("pad_token", "[PAD]")

        self.tokenizer = Tokenizer.from_file(str(self.bundle_dir / "tokenizer.json"))
        pad_id = self.tokenizer.token_to_id(self.pad_token)
        self.pad_token_id = 0 if pad_id is None else int(pad_id)
        self.tokenizer.enable_truncation(max_length=self.max_length)
        self.tokenizer.no_padding()

        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if intra_threads is not None:
            sess_options.intra_op_num_threads = int(intra_threads)
        if inter_threads is not None:
            sess_options.inter_op_num_threads = int(inter_threads)

        self.session = ort.InferenceSession(
            str(self.model_path),
            sess_options=sess_options,
            providers=["CPUExecutionProvider"],
        )
        self.input_names = [inp.name for inp in self.session.get_inputs()]
        self.output_names = [out.name for out in self.session.get_outputs()]

    def encode_one(self, text: str) -> dict[str, np.ndarray]:
        self.tokenizer.no_padding()
        encoded = self.tokenizer.encode(text)
        arrays = {
            "input_ids": np.asarray([encoded.ids], dtype=np.int64),
            "attention_mask": np.asarray([encoded.attention_mask], dtype=np.int64),
            "token_type_ids": np.asarray([encoded.type_ids], dtype=np.int64),
        }
        return {name: arrays[name] for name in self.input_names}

    def encode_batch(self, texts: list[str]) -> dict[str, np.ndarray]:
        self.tokenizer.enable_padding(pad_id=self.pad_token_id, pad_token=self.pad_token)
        try:
            encoded_batch = self.tokenizer.encode_batch(texts)
        finally:
            self.tokenizer.no_padding()
        arrays = {
            "input_ids": np.asarray([item.ids for item in encoded_batch], dtype=np.int64),
            "attention_mask": np.asarray([item.attention_mask for item in encoded_batch], dtype=np.int64),
            "token_type_ids": np.asarray([item.type_ids for item in encoded_batch], dtype=np.int64),
        }
        return {name: arrays[name] for name in self.input_names}

    def run_logits(self, feed: dict[str, np.ndarray]) -> np.ndarray:
        return self.session.run(self.output_names, feed)[0]

    def predict_one(self, text: str) -> str:
        logits = self.run_logits(self.encode_one(text))
        return self.id2label[int(np.argmax(logits[0]))]

    def predict_all(self, texts: list[str], batch_size: int = 32) -> tuple[np.ndarray, list[str]]:
        all_logits = []
        for start in range(0, len(texts), batch_size):
            batch_texts = texts[start : start + batch_size]
            logits = self.run_logits(self.encode_batch(batch_texts))
            all_logits.append(logits)
        merged = np.concatenate(all_logits, axis=0)
        pred_ids = np.argmax(merged, axis=-1).tolist()
        return merged, [self.id2label[index] for index in pred_ids]


class MlPipelineClassifier:
    """Wrapper around a saved scikit-learn TF-IDF + linear classifier pipeline."""

    def __init__(self, model_path: Path, threads: int = 1):
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(f"ML pipeline not found: {self.model_path}")
        import joblib
        from threadpoolctl import threadpool_limits

        self._threadpool_limits = threadpool_limits
        self.threads = int(threads)
        self.pipeline = joblib.load(self.model_path)

    def predict_one(self, text: str) -> str:
        with self._threadpool_limits(limits=self.threads):
            return str(self.pipeline.predict([text])[0])

    def predict_all(self, texts: list[str]) -> list[str]:
        with self._threadpool_limits(limits=self.threads):
            return [str(label) for label in self.pipeline.predict(texts)]
