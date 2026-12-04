"""Benchmark classical ML and ONNX (FP32/INT8) robot command classifiers on edge hardware."""

import argparse
import csv
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import platform
import resource
import shutil
import subprocess
import sys
import tempfile
from time import perf_counter

import numpy as np
import psutil

from scripts.edge_runtime import (
    EXPECTED_TEST_SHA256,
    FastOnnxClassifier,
    MlPipelineClassifier,
    compute_classification_metrics,
    directory_size_bytes,
    load_test_split,
    write_json,
)

VARIANTS = (
    {
        "id": "logistic_regression",
        "display_name": "Logistic Regression",
        "family": "ml",
        "precision": "fp64",
        "rel_path": Path("ml/logistic_regression.joblib"),
    },
    {
        "id": "linear_svc",
        "display_name": "Linear SVM",
        "family": "ml",
        "precision": "fp64",
        "rel_path": Path("ml/linear_svc.joblib"),
    },
    {
        "id": "bert_fp32",
        "display_name": "BERT (FP32)",
        "family": "onnx",
        "precision": "fp32",
        "rel_path": Path("onnx/bert-base-uncased/fp32"),
    },
    {
        "id": "bert_int8",
        "display_name": "BERT (INT8)",
        "family": "onnx",
        "precision": "int8",
        "rel_path": Path("onnx/bert-base-uncased/int8"),
    },
    {
        "id": "distilbert_fp32",
        "display_name": "DistilBERT (FP32)",
        "family": "onnx",
        "precision": "fp32",
        "rel_path": Path("onnx/distilbert-base-uncased/fp32"),
    },
    {
        "id": "distilbert_int8",
        "display_name": "DistilBERT (INT8)",
        "family": "onnx",
        "precision": "int8",
        "rel_path": Path("onnx/distilbert-base-uncased/int8"),
    },
)
VARIANT_MAP = {entry["id"]: entry for entry in VARIANTS}


def safe_version(package: str) -> str | None:
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def read_proc_status_bytes(key: str) -> int | None:
    status_path = Path("/proc/self/status")
    if not status_path.is_file():
        return None
    for line in status_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith(f"{key}:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                return int(parts[1]) * 1024
    return None


def current_rss_bytes() -> int:
    proc_rss = read_proc_status_bytes("VmRSS")
    if proc_rss is not None:
        return proc_rss
    return int(psutil.Process().memory_info().rss)


def peak_rss_bytes() -> int:
    # On Linux, /proc/self/status VmHWM resets cleanly on execve(), avoiding
    # parent RSS inheritance that can inflate ru_maxrss after fork().
    vm_hwm = read_proc_status_bytes("VmHWM")
    if vm_hwm is not None:
        return max(current_rss_bytes(), vm_hwm)
    ru_max = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return max(current_rss_bytes(), int(ru_max))
    return max(current_rss_bytes(), int(ru_max) * 1024)


def read_thermal_snapshot() -> dict:
    snapshot = {"cpu_temp_c": None, "throttled_hex": None}
    vcgencmd = shutil.which("vcgencmd")
    if vcgencmd:
        try:
            out = subprocess.check_output([vcgencmd, "measure_temp"], text=True, timeout=3).strip()
            # Format: temp=48.2'C
            if "=" in out:
                value = out.split("=", 1)[1].split("'")[0]
                snapshot["cpu_temp_c"] = float(value)
        except Exception:
            pass
        try:
            out = subprocess.check_output([vcgencmd, "get_throttled"], text=True, timeout=3).strip()
            if "=" in out:
                snapshot["throttled_hex"] = out.split("=", 1)[1].strip()
        except Exception:
            pass
    if snapshot["cpu_temp_c"] is None:
        thermal_zone = Path("/sys/class/thermal/thermal_zone0/temp")
        if thermal_zone.is_file():
            try:
                raw = thermal_zone.read_text(encoding="utf-8").strip()
                if raw.isdigit():
                    snapshot["cpu_temp_c"] = round(int(raw) / 1000.0, 2)
            except Exception:
                pass
    return snapshot


def read_os_pretty_name() -> str:
    os_release = Path("/etc/os-release")
    if os_release.is_file():
        for line in os_release.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("PRETTY_NAME="):
                return line.split("=", 1)[1].strip().strip('"')
    return platform.platform()


def read_device_model() -> str | None:
    dt_model = Path("/proc/device-tree/model")
    if dt_model.is_file():
        try:
            return dt_model.read_bytes().replace(b"\x00", b"").decode("utf-8", errors="ignore").strip()
        except Exception:
            pass
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or None


def read_cpu_governor() -> str | None:
    gov = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
    if gov.is_file():
        try:
            return gov.read_text(encoding="utf-8").strip()
        except Exception:
            pass
    return None


def collect_system_metadata(args) -> dict:
    mem = psutil.virtual_memory()
    freq = psutil.cpu_freq()
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "hostname": platform.node(),
        "os": read_os_pretty_name(),
        "kernel": platform.release(),
        "architecture": platform.machine(),
        "device_model": read_device_model(),
        "cpu_cores_logical": psutil.cpu_count(logical=True),
        "cpu_cores_physical": psutil.cpu_count(logical=False),
        "cpu_governor": read_cpu_governor(),
        "cpu_freq_mhz": {
            "current": round(freq.current, 1) if freq else None,
            "min": round(freq.min, 1) if freq else None,
            "max": round(freq.max, 1) if freq else None,
        },
        "total_ram_bytes": int(mem.total),
        "total_ram_gib": round(mem.total / (1024**3), 2),
        "cooling_setup": args.cooling,
        "onnx_intra_threads": args.threads,
        "onnx_inter_threads": args.inter_threads,
        "ml_threads": args.ml_threads,
        "python": platform.python_version(),
        "dependencies": {
            pkg: safe_version(pkg)
            for pkg in (
                "onnxruntime",
                "tokenizers",
                "scikit-learn",
                "joblib",
                "numpy",
                "scipy",
                "threadpoolctl",
                "psutil",
            )
        },
    }


def summarize_ms(values_ms: list[float]) -> dict:
    arr = np.asarray(values_ms, dtype=np.float64)
    return {
        "count": int(arr.size),
        "median_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "mean_ms": float(np.mean(arr)),
        "std_ms": float(np.std(arr)),
        "min_ms": float(np.min(arr)),
        "max_ms": float(np.max(arr)),
    }


def load_variant(spec: dict, models_dir: Path, onnx_threads: int, inter_threads: int, ml_threads: int):
    target = models_dir / spec["rel_path"]
    if spec["family"] == "ml":
        clf = MlPipelineClassifier(target, threads=ml_threads)
        weight_bytes = target.stat().st_size
        bundle_bytes = weight_bytes
    else:
        clf = FastOnnxClassifier(target, intra_threads=onnx_threads, inter_threads=inter_threads)
        weight_bytes = (target / "model.onnx").stat().st_size
        bundle_bytes = directory_size_bytes(target)
    return clf, weight_bytes, bundle_bytes


def run_cold_probe(args) -> dict:
    spec = VARIANT_MAP[args.worker]
    texts, _, _, _ = load_test_split(
        args.test_csv, expected_sha256=None if args.skip_hash_check else EXPECTED_TEST_SHA256
    )
    probe_text = texts[0]

    rss_before = current_rss_bytes()
    t0 = perf_counter()
    clf, _, _ = load_variant(spec, args.models_dir, args.threads, args.inter_threads, args.ml_threads)
    t_loaded = perf_counter()
    _ = clf.predict_one(probe_text)
    t_done = perf_counter()

    return {
        "variant": spec["id"],
        "load_ms": (t_loaded - t0) * 1000.0,
        "first_inference_ms": (t_done - t_loaded) * 1000.0,
        "cold_total_ms": (t_done - t0) * 1000.0,
        "rss_before_load_bytes": rss_before,
        "peak_rss_bytes": peak_rss_bytes(),
    }


def select_subset(texts, truth, task_ids, max_samples: int | None):
    if max_samples is None or max_samples >= len(texts):
        return texts, truth, task_ids
    indices = np.linspace(0, len(texts) - 1, max_samples, dtype=int).tolist()
    return (
        [texts[i] for i in indices],
        [truth[i] for i in indices],
        [task_ids[i] for i in indices],
    )


def run_worker(args) -> dict:
    spec = VARIANT_MAP[args.worker]
    texts, truth, task_ids, test_sha = load_test_split(
        args.test_csv, expected_sha256=None if args.skip_hash_check else EXPECTED_TEST_SHA256
    )
    texts, truth, task_ids = select_subset(texts, truth, task_ids, args.max_samples)
    label_order = sorted(set(truth))

    thermal_before = read_thermal_snapshot()
    rss_before_load = current_rss_bytes()

    # Cold start: load model + first batch_size=1 inference
    t0 = perf_counter()
    clf, weight_bytes, bundle_bytes = load_variant(
        spec, args.models_dir, args.threads, args.inter_threads, args.ml_threads
    )
    t_loaded = perf_counter()
    rss_after_load = current_rss_bytes()

    _ = clf.predict_one(texts[0])
    t_cold_done = perf_counter()

    # Warmup (untimed, batch_size=1)
    for idx in range(args.warmup):
        _ = clf.predict_one(texts[idx % len(texts)])
    rss_after_warmup = current_rss_bytes()

    # Warm steady-state benchmark + full test predictions (batch_size=1 end-to-end)
    predictions = []
    e2e_ms = []
    tokenize_ms = []
    infer_ms = []

    wall_start = perf_counter()
    if spec["family"] == "onnx":
        for text in texts:
            t_a = perf_counter()
            feed = clf.encode_one(text)
            t_b = perf_counter()
            logits = clf.run_logits(feed)
            pred = clf.id2label[int(np.argmax(logits[0]))]
            t_c = perf_counter()
            predictions.append(pred)
            tokenize_ms.append((t_b - t_a) * 1000.0)
            infer_ms.append((t_c - t_b) * 1000.0)
            e2e_ms.append((t_c - t_a) * 1000.0)
    else:
        for text in texts:
            t_a = perf_counter()
            pred = clf.predict_one(text)
            t_b = perf_counter()
            predictions.append(pred)
            e2e_ms.append((t_b - t_a) * 1000.0)
    wall_total_s = perf_counter() - wall_start

    rss_after_eval = current_rss_bytes()
    rss_peak = peak_rss_bytes()
    thermal_after = read_thermal_snapshot()

    # Ensure 7-class order matches ONNX label mapping if available, else sorted truth labels.
    if spec["family"] == "onnx":
        eval_labels = clf.label_order
    else:
        eval_labels = sorted(set(truth) | {str(c) for c in clf.pipeline.classes_})

    scored = compute_classification_metrics(truth, predictions, eval_labels)

    payload = {
        "id": spec["id"],
        "display_name": spec["display_name"],
        "family": spec["family"],
        "precision": spec["precision"],
        "model_path": str(args.models_dir / spec["rel_path"]),
        "test_rows": len(texts),
        "test_sha256": test_sha,
        "warmup_runs": args.warmup,
        "threads": args.threads if spec["family"] == "onnx" else args.ml_threads,
        "size": {
            "weight_bytes": weight_bytes,
            "weight_mib": round(weight_bytes / (1024**2), 3),
            "bundle_bytes": bundle_bytes,
            "bundle_mib": round(bundle_bytes / (1024**2), 3),
        },
        "cold_start_worker": {
            "load_ms": (t_loaded - t0) * 1000.0,
            "first_inference_ms": (t_cold_done - t_loaded) * 1000.0,
            "cold_total_ms": (t_cold_done - t0) * 1000.0,
        },
        "warm_latency": {
            **summarize_ms(e2e_ms),
            "total_wall_seconds": wall_total_s,
            "throughput_cmd_per_sec": len(texts) / wall_total_s if wall_total_s > 0 else 0.0,
        },
        "latency_breakdown": (
            {
                "tokenize": summarize_ms(tokenize_ms),
                "onnx_inference": summarize_ms(infer_ms),
            }
            if spec["family"] == "onnx"
            else None
        ),
        "memory": {
            "rss_before_load_bytes": rss_before_load,
            "rss_after_load_bytes": rss_after_load,
            "rss_after_warmup_bytes": rss_after_warmup,
            "rss_after_eval_bytes": rss_after_eval,
            "peak_rss_bytes": rss_peak,
            "peak_rss_mib": round(rss_peak / (1024**2), 2),
            "load_rss_delta_mib": round((rss_after_load - rss_before_load) / (1024**2), 2),
        },
        "thermal": {
            "before": thermal_before,
            "after": thermal_after,
        },
        "classification": scored,
        "predictions": predictions,
    }
    return payload


def invoke_isolated(base_args, variant_id: str, cold_only: bool = False) -> dict:
    with tempfile.TemporaryDirectory() as tmp_dir:
        out_file = Path(tmp_dir) / "worker_out.json"
        cmd = [
            sys.executable,
            "-m",
            "scripts.benchmark_edge",
            "--worker",
            variant_id,
            "--worker-output",
            str(out_file),
            "--models-dir",
            str(base_args.models_dir),
            "--test-csv",
            str(base_args.test_csv),
            "--threads",
            str(base_args.threads),
            "--inter-threads",
            str(base_args.inter_threads),
            "--ml-threads",
            str(base_args.ml_threads),
            "--warmup",
            str(base_args.warmup),
        ]
        if base_args.max_samples is not None:
            cmd.extend(["--max-samples", str(base_args.max_samples)])
        if base_args.skip_hash_check:
            cmd.append("--skip-hash-check")
        if cold_only:
            cmd.append("--cold-only")
        subprocess.run(cmd, check=True)
        return json.loads(out_file.read_text(encoding="utf-8"))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(args) -> dict:
    texts, truth, task_ids, test_sha = load_test_split(
        args.test_csv, expected_sha256=None if args.skip_hash_check else EXPECTED_TEST_SHA256
    )
    texts, truth, task_ids = select_subset(texts, truth, task_ids, args.max_samples)

    system_info = collect_system_metadata(args)
    results = {}
    prediction_rows = [
        {"task_id": tid, "task_type": label} for tid, label in zip(task_ids, truth)
    ]

    for variant_id in args.variants:
        spec = VARIANT_MAP[variant_id]
        target_path = args.models_dir / spec["rel_path"]
        if not target_path.exists():
            raise FileNotFoundError(f"Missing model artifact for {variant_id}: {target_path}")

        print(f"Benchmarking {spec['display_name']} ({variant_id}) in isolated subprocess...", flush=True)
        worker_res = invoke_isolated(args, variant_id, cold_only=False)

        cold_trials = [worker_res.pop("cold_start_worker")]
        for _ in range(max(0, args.cold_runs - 1)):
            probe = invoke_isolated(args, variant_id, cold_only=True)
            cold_trials.append({
                "load_ms": probe["load_ms"],
                "first_inference_ms": probe["first_inference_ms"],
                "cold_total_ms": probe["cold_total_ms"],
            })

        worker_res["cold_start"] = {
            "runs": len(cold_trials),
            "median_load_ms": float(np.median([t["load_ms"] for t in cold_trials])),
            "median_first_inference_ms": float(np.median([t["first_inference_ms"] for t in cold_trials])),
            "median_cold_total_ms": float(np.median([t["cold_total_ms"] for t in cold_trials])),
            "trials": cold_trials,
        }

        preds = worker_res.pop("predictions")
        for row, pred in zip(prediction_rows, preds):
            row[variant_id] = pred

        results[variant_id] = worker_res
        wl = worker_res["warm_latency"]
        cs = worker_res["cold_start"]
        mem = worker_res["memory"]
        m = worker_res["classification"]["test_metrics"]
        print(
            f"  [OK] {spec['display_name']}: "
            f"Macro F1={m['macro_f1']:.5f} | "
            f"Size={worker_res['size']['weight_mib']:.2f} MiB | "
            f"Cold={cs['median_cold_total_ms']:.1f} ms | "
            f"Warm p50={wl['median_ms']:.2f} ms, p95={wl['p95_ms']:.2f} ms | "
            f"Throughput={wl['throughput_cmd_per_sec']:.1f} cmd/s | "
            f"Peak RSS={mem['peak_rss_mib']:.1f} MiB",
            flush=True,
        )

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "system": system_info,
        "benchmark_config": {
            "test_csv": str(args.test_csv),
            "test_rows": len(texts),
            "test_sha256": test_sha,
            "batch_size": 1,
            "warmup_runs": args.warmup,
            "cold_runs": args.cold_runs,
            "onnx_intra_threads": args.threads,
            "onnx_inter_threads": args.inter_threads,
            "ml_threads": args.ml_threads,
            "dry_run": args.max_samples is not None,
        },
        "models": results,
    }
    write_json(output_dir / "benchmark_results.json", report)

    summary_rows = []
    per_class_rows = []
    for variant_id in args.variants:
        entry = results[variant_id]
        m = entry["classification"]["test_metrics"]
        wl = entry["warm_latency"]
        cs = entry["cold_start"]
        summary_rows.append({
            "id": variant_id,
            "model": entry["display_name"],
            "family": entry["family"],
            "precision": entry["precision"],
            "threads": entry["threads"],
            "weight_bytes": entry["size"]["weight_bytes"],
            "weight_mib": entry["size"]["weight_mib"],
            "bundle_mib": entry["size"]["bundle_mib"],
            "accuracy": round(m["accuracy"], 5),
            "macro_precision": round(m["macro_precision"], 5),
            "macro_recall": round(m["macro_recall"], 5),
            "macro_f1": round(m["macro_f1"], 5),
            "weighted_f1": round(m["weighted_f1"], 5),
            "cold_load_ms": round(cs["median_load_ms"], 2),
            "cold_first_infer_ms": round(cs["median_first_inference_ms"], 2),
            "cold_total_ms": round(cs["median_cold_total_ms"], 2),
            "warm_median_ms": round(wl["median_ms"], 3),
            "warm_p95_ms": round(wl["p95_ms"], 3),
            "warm_p99_ms": round(wl["p99_ms"], 3),
            "warm_mean_ms": round(wl["mean_ms"], 3),
            "throughput_cmd_per_sec": round(wl["throughput_cmd_per_sec"], 2),
            "peak_rss_mib": entry["memory"]["peak_rss_mib"],
            "load_rss_delta_mib": entry["memory"]["load_rss_delta_mib"],
            "temp_before_c": entry["thermal"]["before"]["cpu_temp_c"],
            "temp_after_c": entry["thermal"]["after"]["cpu_temp_c"],
            "throttled_after": entry["thermal"]["after"]["throttled_hex"],
        })
        per_class_rows.append({
            "id": variant_id,
            "model": entry["display_name"],
            **{
                label: round(vals["f1-score"], 5)
                for label, vals in entry["classification"]["per_class"].items()
            },
        })

    write_csv(output_dir / "summary_6models.csv", summary_rows)
    write_csv(output_dir / "per_class_f1_6models.csv", per_class_rows)
    write_csv(output_dir / "test_predictions_6models.csv", prediction_rows)
    print(f"Benchmark outputs written to {output_dir}", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--test-csv", type=Path, default=Path("data/processed/test.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/edge-benchmark"))
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=[entry["id"] for entry in VARIANTS],
        default=[entry["id"] for entry in VARIANTS],
    )
    parser.add_argument("--threads", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--inter-threads", type=int, default=1)
    parser.add_argument("--ml-threads", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--cold-runs", type=int, default=3)
    parser.add_argument("--cooling", default="unspecified")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--skip-hash-check", action="store_true")
    # Internal worker mode for isolated subprocess measurement
    parser.add_argument("--worker", choices=[entry["id"] for entry in VARIANTS], default=None)
    parser.add_argument("--worker-output", type=Path, default=None)
    parser.add_argument("--cold-only", action="store_true")
    args = parser.parse_args()

    if args.worker is not None:
        if args.worker_output is None:
            raise ValueError("--worker-output is required when --worker is set")
        payload = run_cold_probe(args) if args.cold_only else run_worker(args)
        write_json(args.worker_output, payload)
        return

    run(args)


if __name__ == "__main__":
    main()
