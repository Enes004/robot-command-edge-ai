"""Generate publication-ready 300 dpi charts and Markdown tables from edge benchmark results."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

PALETTE = {
    "logistic_regression": "#2b6cb0",
    "linear_svc": "#1f9d55",
    "bert_fp32": "#c53030",
    "bert_int8": "#ed8936",
    "distilbert_fp32": "#6b46c1",
    "distilbert_int8": "#d53f8c",
}
SHORT_LABELS = {
    "look_at_obj_in_light": "look_at_light",
    "pick_and_place_simple": "place_simple",
    "pick_and_place_with_movable_recep": "movable_recep",
    "pick_clean_then_place_in_recep": "clean_place",
    "pick_cool_then_place_in_recep": "cool_place",
    "pick_heat_then_place_in_recep": "heat_place",
    "pick_two_obj_and_place": "pick_two",
}


def save_figure(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def write_markdown_table(report: dict, path: Path) -> None:
    sys_info = report["system"]
    cfg = report["benchmark_config"]
    lines = [
        "# Edge Benchmark Summary (6 Model Variants)",
        "",
        f"- **Device:** {sys_info.get('device_model') or 'Unknown'} (`{sys_info.get('architecture')}`)",
        f"- **OS / Kernel:** {sys_info.get('os')} (`{sys_info.get('kernel')}`)",
        f"- **Cooling:** {sys_info.get('cooling_setup')}",
        f"- **Threads:** ONNX intra={cfg['onnx_intra_threads']}, inter={cfg['onnx_inter_threads']}, ML={cfg['ml_threads']}",
        f"- **Protocol:** batch_size={cfg['batch_size']}, warmup={cfg['warmup_runs']}, cold_runs={cfg['cold_runs']}, test_rows={cfg['test_rows']}",
        "",
        "| Model | Precision | Macro F1 (%) | Accuracy (%) | Disk Size (MiB) | Cold Start (ms) | Warm p50 (ms) | Warm p95 (ms) | Throughput (cmd/s) | Peak RAM (MiB) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for vid, entry in report["models"].items():
        m = entry["classification"]["test_metrics"]
        wl = entry["warm_latency"]
        cs = entry["cold_start"]
        lines.append(
            f"| {entry['display_name']} | {entry['precision'].upper()} "
            f"| {m['macro_f1'] * 100:.2f} | {m['accuracy'] * 100:.2f} "
            f"| {entry['size']['weight_mib']:.2f} | {cs['median_cold_total_ms']:.1f} "
            f"| {wl['median_ms']:.2f} | {wl['p95_ms']:.2f} "
            f"| {wl['throughput_cmd_per_sec']:.1f} | {entry['memory']['peak_rss_mib']:.1f} |"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_tradeoff_pareto(report: dict, output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 6.2), layout="constrained")
    entries = list(report["models"].items())

    xs = [e["warm_latency"]["median_ms"] for _, e in entries]
    ys = [e["classification"]["test_metrics"]["macro_f1"] * 100.0 for _, e in entries]
    sizes_mib = [e["size"]["weight_mib"] for _, e in entries]

    # Per-variant callout offsets to avoid label overlap across clustered transformer points.
    label_layout = {
        "logistic_regression": ((12, -32), "left"),
        "linear_svc": ((12, 16), "left"),
        "distilbert_int8": ((-6, -46), "center"),
        "bert_int8": ((0, 28), "center"),
        "distilbert_fp32": ((0, -46), "center"),
        "bert_fp32": ((-10, 28), "right"),
    }

    # Bubble area scaled gracefully across 0.79 MiB .. 418 MiB
    bubble_areas = [80 + 18 * np.sqrt(max(s, 0.1)) for s in sizes_mib]
    for (vid, entry), x, y, s_mib, area in zip(entries, xs, ys, sizes_mib, bubble_areas):
        color = PALETTE.get(vid, "#333333")
        ax.scatter(x, y, s=area, color=color, alpha=0.85, edgecolors="black", linewidth=1.1, zorder=3)
        offset, ha = label_layout.get(vid, ((8, 12), "left"))
        ax.annotate(
            f"{entry['display_name']}\n{y:.2f}% | {x:.2f} ms | {s_mib:.1f} MiB",
            (x, y),
            textcoords="offset points",
            xytext=offset,
            ha=ha,
            fontsize=8.5,
            bbox={"boxstyle": "round,pad=0.28", "fc": "white", "ec": color, "alpha": 0.94},
            arrowprops={"arrowstyle": "-", "color": color, "lw": 1.0, "shrinkA": 2, "shrinkB": 6},
        )

    ax.set_xscale("log")
    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    y_span = max(max(ys) - min(ys), 1.0)
    ax.set(
        xlabel="Warm Median End-to-End Latency (ms, batch_size=1, log scale)",
        ylabel="Test Macro F1 (%)",
        xlim=(min(xs) * 0.72, max(xs) * 1.45),
        ylim=(min(ys) - y_span * 0.35, max(ys) + y_span * 0.38),
        title="Accuracy vs. Edge Latency & Model Size Trade-off (ALFRED 7-Class)",
    )
    save_figure(fig, output_dir / "tradeoff_f1_vs_latency.png")


def plot_latency_comparison(report: dict, output_dir: Path) -> None:
    entries = list(report["models"].items())
    names = [e["display_name"] for _, e in entries]
    p50 = [e["warm_latency"]["median_ms"] for _, e in entries]
    p95 = [e["warm_latency"]["p95_ms"] for _, e in entries]
    cold = [e["cold_start"]["median_cold_total_ms"] for _, e in entries]
    y = np.arange(len(names))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), layout="constrained", sharey=True)
    h = 0.36
    ax1.barh(y - h / 2, p50, height=h, color="#2b6cb0", label="Warm Median (p50)")
    ax1.barh(y + h / 2, p95, height=h, color="#ed8936", label="Warm p95")
    ax1.set_xscale("log")
    ax1.set_yticks(y, names)
    ax1.invert_yaxis()
    ax1.grid(True, axis="x", which="both", linestyle="--", alpha=0.35)
    ax1.set(xlabel="Latency (ms, log scale)", title="Warm End-to-End Latency (batch_size=1)")
    ax1.legend(loc="lower right")
    for idx, (v50, v95) in enumerate(zip(p50, p95)):
        ax1.text(v50 * 1.12, idx - h / 2, f"{v50:.2f} ms", va="center", fontsize=8)
        ax1.text(v95 * 1.12, idx + h / 2, f"{v95:.2f} ms", va="center", fontsize=8)

    colors = [PALETTE.get(vid, "#4a5568") for vid, _ in entries]
    ax2.barh(y, cold, height=0.55, color=colors, alpha=0.88)
    ax2.set_xscale("log")
    ax2.grid(True, axis="x", which="both", linestyle="--", alpha=0.35)
    ax2.set(xlabel="Cold Start Time (ms, log scale)", title="Cold Start (Load + First Inference)")
    for idx, vc in enumerate(cold):
        ax2.text(vc * 1.12, idx, f"{vc:.1f} ms", va="center", fontsize=8.5)

    ax1.set_xlim(right=max(p95) * 4.0)
    ax2.set_xlim(right=max(cold) * 4.0)
    save_figure(fig, output_dir / "latency_comparison.png")


def plot_size_and_ram(report: dict, output_dir: Path) -> None:
    entries = list(report["models"].items())
    names = [e["display_name"] for _, e in entries]
    sizes = [e["size"]["weight_mib"] for _, e in entries]
    rams = [e["memory"]["peak_rss_mib"] for _, e in entries]
    colors = [PALETTE.get(vid, "#4a5568") for vid, _ in entries]
    y = np.arange(len(names))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.0), layout="constrained", sharey=True)
    ax1.barh(y, sizes, height=0.58, color=colors, alpha=0.88)
    ax1.set_yticks(y, names)
    ax1.invert_yaxis()
    ax1.grid(True, axis="x", linestyle="--", alpha=0.35)
    ax1.set(xlabel="Model Weight Size (MiB)", title="Disk Footprint")
    ax1.set_xlim(0, max(sizes) * 1.28)
    for idx, val in enumerate(sizes):
        ax1.text(val + max(sizes) * 0.02, idx, f"{val:.2f} MiB", va="center", fontsize=8.5)

    ax2.barh(y, rams, height=0.58, color=colors, alpha=0.88)
    ax2.grid(True, axis="x", linestyle="--", alpha=0.35)
    ax2.set(xlabel="Peak Process RSS (MiB)", title="Peak RAM Usage (Isolated Process)")
    ax2.set_xlim(0, max(rams) * 1.25)
    for idx, val in enumerate(rams):
        ax2.text(val + max(rams) * 0.02, idx, f"{val:.1f} MiB", va="center", fontsize=8.5)

    save_figure(fig, output_dir / "size_and_ram_comparison.png")


def plot_fp32_vs_int8_impact(report: dict, output_dir: Path) -> None:
    models = report["models"]
    pairs = [
        ("BERT", "bert_fp32", "bert_int8"),
        ("DistilBERT", "distilbert_fp32", "distilbert_int8"),
    ]
    available = [(label, f, q) for label, f, q in pairs if f in models and q in models]
    if not available:
        return

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.5), layout="constrained")
    x = np.arange(len(available))
    w = 0.34
    labels = [label for label, _, _ in available]

    panels = [
        (
            axes[0, 0],
            "Model Weight Size (MiB)",
            [models[f]["size"]["weight_mib"] for _, f, _ in available],
            [models[q]["size"]["weight_mib"] for _, _, q in available],
            lambda a, b: f"-{(1 - b / a) * 100:.1f}%",
            None,
        ),
        (
            axes[0, 1],
            "Warm Median Latency (ms)",
            [models[f]["warm_latency"]["median_ms"] for _, f, _ in available],
            [models[q]["warm_latency"]["median_ms"] for _, _, q in available],
            lambda a, b: f"{a / b:.2f}x" if b > 0 else "",
            None,
        ),
        (
            axes[1, 0],
            "Peak Process RSS (MiB)",
            [models[f]["memory"]["peak_rss_mib"] for _, f, _ in available],
            [models[q]["memory"]["peak_rss_mib"] for _, _, q in available],
            lambda a, b: f"{(b - a) / a * 100:+.1f}%",
            None,
        ),
        (
            axes[1, 1],
            "Test Macro F1 (%)",
            [models[f]["classification"]["test_metrics"]["macro_f1"] * 100.0 for _, f, _ in available],
            [models[q]["classification"]["test_metrics"]["macro_f1"] * 100.0 for _, _, q in available],
            lambda a, b: f"{b - a:+.2f} pp",
            "f1",
        ),
    ]

    for ax, title, fp32_vals, int8_vals, delta_fn, mode in panels:
        b1 = ax.bar(x - w / 2, fp32_vals, width=w, color="#4a5568", label="FP32")
        b2 = ax.bar(x + w / 2, int8_vals, width=w, color="#dd6b20", label="INT8")
        ax.set_xticks(x, labels)
        ax.set_title(title)
        ax.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax.legend()
        if mode == "f1":
            low = max(0.0, min(fp32_vals + int8_vals) - 2.0)
            high = min(100.5, max(fp32_vals + int8_vals) + 1.5)
            ax.set_ylim(low, high)
        else:
            ax.set_ylim(0, max(fp32_vals + int8_vals) * 1.25)

        for bar_a, bar_b, va, vb in zip(b1, b2, fp32_vals, int8_vals):
            fmt = "{:.2f}" if mode == "f1" else "{:.1f}"
            ax.text(
                bar_a.get_x() + bar_a.get_width() / 2,
                va,
                fmt.format(va),
                ha="center",
                va="bottom",
                fontsize=8.5,
            )
            ax.text(
                bar_b.get_x() + bar_b.get_width() / 2,
                vb,
                f"{fmt.format(vb)}\n({delta_fn(va, vb)})",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )

    fig.suptitle("Impact of Dynamic INT8 Quantization (FP32 vs. INT8)", fontsize=13)
    save_figure(fig, output_dir / "fp32_vs_int8_impact.png")


def plot_per_class_heatmap(report: dict, output_dir: Path) -> None:
    entries = list(report["models"].items())
    first_classes = list(entries[0][1]["classification"]["per_class"].keys())
    matrix = np.array(
        [
            [entry["classification"]["per_class"][cls]["f1-score"] for cls in first_classes]
            for _, entry in entries
        ],
        dtype=np.float64,
    )
    model_names = [entry["display_name"] for _, entry in entries]
    col_names = [SHORT_LABELS.get(cls, cls) for cls in first_classes]

    fig, ax = plt.subplots(figsize=(11, 5.2), layout="constrained")
    vmin = max(0.0, float(np.min(matrix)) - 0.03)
    im = ax.imshow(matrix, cmap="YlGnBu", aspect="auto", vmin=vmin, vmax=1.0)
    ax.set_xticks(np.arange(len(col_names)), col_names, rotation=25, ha="right")
    ax.set_yticks(np.arange(len(model_names)), model_names)
    ax.set_title("Per-Class Test F1 Score Across All 6 Model Variants")

    threshold = (vmin + 1.0) / 2.0
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            val = matrix[i, j]
            ax.text(
                j,
                i,
                f"{val:.3f}",
                ha="center",
                va="center",
                fontsize=9,
                color="white" if val > threshold else "black",
                fontweight="bold",
            )

    fig.colorbar(im, ax=ax, label="F1 Score")
    save_figure(fig, output_dir / "per_class_f1_6models.png")


def plot_int8_confusion_matrices(report: dict, output_dir: Path) -> None:
    models = report["models"]
    targets = [vid for vid in ("bert_int8", "distilbert_int8") if vid in models]
    if not targets:
        return

    fig, axes = plt.subplots(1, len(targets), figsize=(8.5 * len(targets), 7.5), layout="constrained")
    if len(targets) == 1:
        axes = [axes]
    for ax, vid in zip(axes, targets):
        entry = models[vid]
        labels = [SHORT_LABELS.get(cls, cls) for cls in entry["classification"]["per_class"]]
        mat = np.asarray(entry["classification"]["confusion_normalized"], dtype=np.float64)
        ConfusionMatrixDisplay(mat, display_labels=labels).plot(
            ax=ax, cmap="Blues", xticks_rotation=35, values_format=".2f", colorbar=False
        )
        ax.set_title(f"{entry['display_name']} | Normalized Confusion Matrix")

    save_figure(fig, output_dir / "confusion_int8_normalized.png")


def generate_all(input_json: Path, output_dir: Path) -> list[Path]:
    report = json.loads(input_json.read_text(encoding="utf-8"))
    output_dir.mkdir(parents=True, exist_ok=True)
    write_markdown_table(report, output_dir / "summary_table.md")
    plot_tradeoff_pareto(report, output_dir)
    plot_latency_comparison(report, output_dir)
    plot_size_and_ram(report, output_dir)
    plot_fp32_vs_int8_impact(report, output_dir)
    plot_per_class_heatmap(report, output_dir)
    plot_int8_confusion_matrices(report, output_dir)
    return sorted(output_dir.glob("*.png")) + [output_dir / "summary_table.md"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("results/edge-benchmark/benchmark_results.json"),
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    out_dir = args.output_dir or args.input.parent
    artifacts = generate_all(args.input, out_dir)
    print(f"Generated {len(artifacts)} benchmark artifacts in {out_dir}")


if __name__ == "__main__":
    main()
